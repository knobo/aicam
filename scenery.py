"""What a rendered background is made of, and how to say which.

A background has three slots: one **wall** (its colours and drifting glows),
a **cast** (what floats in front of it: any mix of groups and single
figures) and a **sky** (layers behind you: stars, aurora, and anything that
falls). A **material** says what the polyhedra are made of.

It is written as one string, so everything that carries a background - the
command line, the control socket, the history, the startup defaults - carries
a mix without knowing it is one:

    shapes:night+stars+christmas+snow        name+name+..., in any order
    shapes:dusk+nisse=2+egg=5+aurora=0.5     name=number: how many, or how much

A spec that is exactly one name is a preset, and the presets are the
backgrounds there were before there was a mix. Anything with a `+` in it is
ingredients only, so `christmas` in a mix is the figures and nothing else. A
lone ingredient is written with a `+` after it: `shapes:night+`.

Everything here is plain data and no torch, so the panel and aicamctl can
import it. `~/.config/aicam/scenery.json` adds walls, materials, casts and
presets of your own; see `registries`.
"""

import dataclasses
import datetime
import json
import math
import os
import re

import history

PREFIX = "shapes"
# How many figures a background is built with. The count slider shows some of
# them; 24 is a limit for the eye, not the GPU.
MOST = 24
# Several groups in a cast share this many between them unless told otherwise.
MIXED = 12

# A wall: the backdrop's inner and outer colour, two glows drifting behind
# the figures and how strong, and the material polyhedra are made of on it.
WALLS = {
    "noir":    dict(inner="#0d0c0b", outer="#000000", glows=("#2a1f0a", "#1f0a0a"),
                    glow=0.35, material="gold"),
    "dusk":    dict(inner="#2c2452", outer="#0b0a18", glows=("#ff4f8b", "#3f6cff"),
                    glow=0.22, material="candy"),
    "studio":  dict(inner="#f6f3ee", outer="#d3cdc4", glows=("#ffc6d6", "#bcdcff"),
                    glow=0.35, material="candy"),
    "evening": dict(inner="#1a2c44", outer="#050a14", glows=("#5a3410", "#0e3d2c"),
                    glow=0.4, material="gold"),
    "cream":   dict(inner="#fff6dc", outer="#f1d3a2", glows=("#ffd1e3", "#c9f2d6"),
                    glow=0.45, material="candy"),
    "night":   dict(inner="#0c1230", outer="#02030a", glows=("#1d1648", "#0a2433"),
                    glow=0.3, material="gold"),
    "polar":   dict(inner="#081226", outer="#010308", glows=("#0c2a2a", "#150f33"),
                    glow=0.25, material="gold"),
}

# Materials: the two ends of a gradient, and how metallic. Metal reflects in
# its own colour and has almost no diffuse; lacquer is a coloured base under a
# clear, white-reflecting coat. In between is candy paint.
GOLD = ("#fff1b8", "#e0a12e", 1.0)
MATERIALS = {
    "gold":  [GOLD, ("#fff27a", "#ffb000", 0.35), ("#ff4a4a", "#a8001c", 0.45),
              GOLD, ("#5dffa0", "#00874a", 0.45)],
    "candy": [("#ff5f6d", "#ffc371", 0.0), ("#5b5cff", "#c86cf0", 0.0),
              ("#00c6ff", "#0058ff", 0.0), ("#f7797d", "#b26cf0", 0.0),
              ("#3ee98a", "#2cd9e0", 0.0), ("#ffd27a", "#ff6f91", 0.0)],
}

# Everything that can float, one at a time. shapes3d and seasons know how to
# draw them; tests/test_scenery.py keeps these in step with what they have.
POLYHEDRA = ("hat", "spectre", "cube", "tetrahedron", "octahedron", "prism")
FIGURES = ("present", "gingerbread", "nisse", "reindeer", "sleigh", "tree", "bauble",
           "star", "egg", "chick", "bunny", "daffodil", "orange")
SIZES = {True: (0.5, 0.85), False: (0.8, 1.05)}     # a polyhedron, a figure
HOLLOW = 0.45                                        # of the polyhedra are frames

# A group: who comes, everyone once, then the rest from `more` for as long as
# there is room, so a swarm is never short of presents.
CASTS = {
    "shapes":    dict(members=list(POLYHEDRA) + ["hat"], more=list(POLYHEDRA)),
    "christmas": dict(members=["present", "gingerbread", "nisse", "reindeer", "sleigh",
                               "tree", "bauble", "present", "star", "present"],
                      more=["present", "bauble", "gingerbread"], sizes=(0.85, 1.1)),
    "easter":    dict(members=["egg", "chick", "bunny", "daffodil", "egg", "orange",
                               "egg", "chick", "egg"],
                      more=["egg"], sizes=(0.7, 0.95)),
}
# As a cast: whichever season it is, and the polyhedra between them.
BY_DATE = "season"

# A sky layer, and the stage of the frame that draws it: `wall` is added to
# the wall at a quarter of the frame, `sky` at full size after it is scaled
# up, and `flakes` fall either side of the figures (weather.KINDS has them).
SKY = {"stars": "sky", "aurora": "wall", "snow": "flakes", "rain": "flakes",
       "leaves": "flakes", "petals": "flakes", "fireflies": "flakes"}

PRESETS = {
    "noir":      "noir+gold+shapes",
    "dusk":      "dusk+candy+shapes",
    "studio":    "studio+candy+shapes",
    "christmas": "evening+christmas+snow",
    "easter":    "cream+easter",
    "snow":      "evening+snow",
    "stars":     "night+stars",
    "aurora":    "polar+stars+aurora",
}
DEFAULT = "noir"


def is_spec(path):
    return path == PREFIX or (path or "").startswith(PREFIX + ":")


# ---------------------------------------------------------------- the calendar

def easter(year):
    """Easter Sunday, by the anonymous Gregorian algorithm (Meeus/Jones/Butcher)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    m = (32 + 2 * e + 2 * i - h - k) % 7
    n = (a + 11 * h + 22 * m) // 451
    month = (h + m - 7 * n + 114) // 31
    day = (h + m - 7 * n + 114) % 31 + 1
    return datetime.date(year, month, day)


def first_advent(year):
    """The fourth Sunday before Christmas Day."""
    christmas = datetime.date(year, 12, 25)
    sunday_before = christmas - datetime.timedelta(days=(christmas.weekday() + 1) % 7 or 7)
    return sunday_before - datetime.timedelta(weeks=3)


def season_of(day=None):
    """christmas from the first Sunday of Advent to Epiphany, easter from
    two weeks before Easter Sunday to Easter Monday, otherwise None."""
    day = day or datetime.date.today()
    if day >= first_advent(day.year) or day <= datetime.date(day.year, 1, 6):
        return "christmas"
    e = easter(day.year)
    if e - datetime.timedelta(days=14) <= day <= e + datetime.timedelta(days=1):
        return "easter"
    return None


# ---------------------------------------------------------------- your own

def default_path():
    return os.path.join(os.path.dirname(history.default_path()), "scenery.json")


_HEX = re.compile(r"#[0-9a-fA-F]{6}$")
_NAME = re.compile(r"[a-z0-9_-]+$")
_loaded = {}


def _hex(value):
    return isinstance(value, str) and bool(_HEX.match(value))


def _number(value, low=0.0, high=float("inf")):
    return isinstance(value, (int, float)) and not isinstance(value, bool) \
        and low <= value <= high


def _wall(raw, materials):
    if not isinstance(raw, dict) or not _hex(raw.get("inner")) or not _hex(raw.get("outer")):
        raise ValueError("needs inner and outer, as #rrggbb")
    glows = raw.get("glows", [raw["inner"], raw["inner"]])
    if not isinstance(glows, list) or len(glows) != 2 or not all(_hex(g) for g in glows):
        raise ValueError("glows is two colours, as #rrggbb")
    glow, material = raw.get("glow", 0.3), raw.get("material", "gold")
    if not _number(glow, 0, 1):
        raise ValueError("glow is a number from 0 to 1")
    if material not in materials:
        raise ValueError(f"there is no material {material!r}")
    return dict(inner=raw["inner"], outer=raw["outer"], glows=tuple(glows),
                glow=float(glow), material=material)


def _material(raw):
    if not isinstance(raw, list) or not raw or not all(
            isinstance(m, list) and len(m) == 3 and _hex(m[0]) and _hex(m[1])
            and _number(m[2], 0, 1) for m in raw):
        raise ValueError("is a list of [light #rrggbb, dark #rrggbb, metal 0-1]")
    return [(m[0], m[1], float(m[2])) for m in raw]


def _cast(raw):
    if not isinstance(raw, list) or not raw or not all(isinstance(m, str) for m in raw):
        raise ValueError("is a list of figure names")
    members = []
    for item in raw:
        name, count = _token(item)
        if name not in POLYHEDRA and name not in FIGURES:
            raise ValueError(f"there is no figure {name!r} "
                             f"(have {', '.join(POLYHEDRA + FIGURES)})")
        members += [name] * int(1 if count is None else min(count, MOST))
    if not members:
        raise ValueError("has nobody in it")
    return dict(members=members, more=members)


def registries(path=None):
    """The walls, materials, casts and presets there are: the built-in ones
    with `~/.config/aicam/scenery.json` over them, plus `problems`, what in
    that file was skipped and why.

        {"walls":     {"mint": {"inner": "#d8fff0", "outer": "#7fd8c0",
                                "glows": ["#ffffff", "#99eeff"], "glow": 0.3}},
         "materials": {"neon": [["#ff4fd8", "#5a00ff", 0.3]]},
         "casts":     {"zoo": ["reindeer", "bunny", "chick=3", "hat"]},
         "presets":   {"space-christmas": "night+stars+aurora+christmas"}}

    An entry that is wrong is left out and the rest still load: a typo must
    not cost you the camera. The file is read again when it changes, so a
    new wall is there the next time a background is opened.
    """
    path = path or default_path()
    try:
        stamp = os.stat(path).st_mtime_ns
    except OSError:
        stamp = None
    if _loaded.get("key") == (path, stamp):
        return _loaded["value"]

    reg = dict(walls=dict(WALLS), materials=dict(MATERIALS), casts=dict(CASTS),
               presets=dict(PRESETS), problems=[])
    raw = {}
    if stamp is not None:
        try:
            with open(path) as f:
                raw = json.load(f)
            if not isinstance(raw, dict):
                raise ValueError("is not an object")
        except (OSError, ValueError) as exc:
            reg["problems"].append(f"{os.path.basename(path)}: {exc}")
            raw = {}

    def add(slot, check):
        entries = raw.get(slot, {})
        if not isinstance(entries, dict):
            reg["problems"].append(f"{slot}: is not an object")
            return
        for name, value in entries.items():
            taken = [s for s in ("walls", "materials", "casts") if s != slot and name in reg[s]]
            try:
                if not _NAME.match(name):
                    raise ValueError("a name is lower case letters, digits, - and _")
                if slot != "presets" and (taken or name in SKY or name in POLYHEDRA
                                          or name in FIGURES or name == BY_DATE):
                    raise ValueError("that name is already something else")
                reg[slot][name] = check(value)
            except ValueError as exc:
                reg["problems"].append(f"{slot[:-1]} {name!r}: {exc}")

    add("materials", _material)
    add("walls", lambda value: _wall(value, reg["materials"]))
    add("casts", _cast)

    def preset(value):
        if not isinstance(value, str):
            raise ValueError("is a recipe, like night+stars+christmas")
        _read(value.split("+"), reg, None, value)
        return value
    add("presets", preset)

    _loaded.update(key=(path, stamp), value=reg)
    return reg


# ---------------------------------------------------------------- a recipe

@dataclasses.dataclass
class Recipe:
    wall: str = "noir"
    material: str = None        # None: whatever the wall prefers
    cast: list = dataclasses.field(default_factory=list)    # (name, count or None)
    sky: dict = dataclasses.field(default_factory=dict)     # name -> how much

    def spec(self):
        """The string that says this recipe."""
        tokens = [self.wall] + ([self.material] if self.material else [])
        tokens += [name if count is None else f"{name}={count:g}" for name, count in self.cast]
        tokens += [name if amount == 1 else f"{name}={amount:g}"
                   for name, amount in self.sky.items()]
        # One name alone would be read as a preset; the + says it is not.
        return f"{PREFIX}:" + "+".join(tokens) + ("+" if len(tokens) == 1 else "")

    def toggled(self, name):
        """With `name` put in if it is not there and taken out if it is: a
        figure or a group in the cast, a layer in the sky. A wall or a
        material replaces the one there is. For the panel's tiles."""
        reg = registries()
        new = dataclasses.replace(self, cast=list(self.cast), sky=dict(self.sky))
        if name in reg["walls"]:
            new.wall, new.material = name, None
        elif name in reg["materials"]:
            new.material = None if self.material == name else name
        elif name in SKY:
            if new.sky.pop(name, None) is None:
                new.sky[name] = 1.0
        elif any(n == name for n, _ in self.cast):
            new.cast = [(n, c) for n, c in self.cast if n != name]
        else:
            new.cast.append((name, None))
        return new


def _token(text):
    name, eq, number = text.strip().partition("=")
    if not eq:
        return name, None
    try:
        value = float(number)
    except ValueError:
        value = -1.0
    if not (math.isfinite(value) and value >= 0):
        raise ValueError(f"{text!r}: after = comes a number, how many or how much")
    return name, value


def _read(tokens, reg, day, spec):
    recipe = Recipe()
    walls = []
    for text in tokens:
        if not text.strip():
            continue
        name, number = _token(text)
        if name in reg["walls"]:
            walls.append(name)
        elif name in reg["materials"]:
            recipe.material = name
        elif name in reg["casts"] or name in POLYHEDRA or name in FIGURES:
            recipe.cast.append((name, number))
        elif name == BY_DATE:
            recipe.cast.append((season_of(day) or "shapes", number))
        elif name in SKY:
            recipe.sky[name] = 1.0 if number is None else number
        else:
            raise ValueError(
                f"unknown ingredient {name!r} in {spec!r}. Walls: {', '.join(reg['walls'])}. "
                f"Figures: {', '.join(reg['casts'])}, {BY_DATE}, or one of "
                f"{', '.join(POLYHEDRA + FIGURES)}. Sky: {', '.join(SKY)}. "
                f"Materials: {', '.join(reg['materials'])}")
    if len(walls) > 1:
        raise ValueError(f"{spec!r} names {len(walls)} walls, {' and '.join(walls)}; "
                         "a background has one")
    if walls:
        recipe.wall = walls[0]
    return recipe


def parse(spec, day=None):
    """The recipe a background spec says. Raises ValueError, with what there
    is to choose from, for a name that is nothing."""
    reg = registries()
    name = spec.partition(":")[2] or DEFAULT
    if "+" not in name:
        if name == BY_DATE:
            name = season_of(day) or DEFAULT
        name = reg["presets"].get(name, name)
    return _read(name.split("+"), reg, day, spec)


def look(recipe):
    """The wall's colours and the polyhedra's materials, as shapes3d wants them."""
    reg = registries()
    wall = reg["walls"][recipe.wall]
    return wall, reg["materials"][recipe.material or wall["material"]]


def deal(recipe, seed=7, most=MOST):
    """Who floats, in the order they turn up as the count goes from none to
    `most`, and how many there are when nobody has touched the slider.

    Each is (kind, hollow, sizes). Figures and groups given a number come
    first, all of them; the groups without one are then dealt round-robin, so
    any count is a fair sample of the mix. A group alone brings everyone it
    has; several share MIXED between them.
    """
    reg = registries()
    seen, frames = {}, {}

    def body(name, group):
        poly = name in POLYHEDRA
        if poly:
            # Every 1/HOLLOW-th polyhedron of a group is a frame: the share is
            # exact and they are spread out, whatever the count.
            j = frames[id(group)] = frames.get(id(group), -1) + 1
            return name, int((j + 1) * HOLLOW) > int(j * HOLLOW), group.get("sizes", SIZES[True])
        # Every variant different, the way seasons.figure numbers them.
        seen[name] = seen.get(name, -1) + 1
        return f"{name}/{(seed + seen[name] * 5) % 97}", False, group.get("sizes", SIZES[False])

    def members(group):
        yield from group["members"]
        while True:
            yield from group["more"]

    fixed, loose = [], []
    for name, count in recipe.cast:
        group = reg["casts"].get(name) or dict(members=[name], more=[name])
        if count is None and name in reg["casts"]:
            loose.append((group, members(group)))
        else:
            source = members(group)
            fixed += [body(next(source), group)
                      for _ in range(int(1 if count is None else min(count, MOST)))]

    bodies = fixed[:most]
    natural = len(bodies)
    if loose:
        everyone = sum(len(group["members"]) for group, _ in loose)
        natural = min(most, natural + (everyone if len(loose) == 1 else min(everyone, MIXED)))
    turn = 0
    while loose and len(bodies) < most:
        group, source = loose[turn % len(loose)]
        bodies.append(body(next(source), group))
        turn += 1
    return bodies, natural
