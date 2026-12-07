# Mixing a rendered background: wall, figures and sky

Status: built. Where the build left the proposal:

- `gui.WEATHER` and the preset tiles stay literal lists in `gui.py`, since they
  carry glyphs and labels; tests keep them in step with `scenery` and `weather`.
- The count slider is reset to what a background brings when its cast changes,
  and kept when only the wall or sky does. The proposal did not say.
- A lone ingredient is written with a trailing `+` (`shapes:night+`), so it is
  not read as a preset of the same name.
- The recent list keeps only the latest mix.

## Why

Today a rendered background is one of nine fixed bundles. `shapes:christmas`
is a blue evening wall *and* the Christmas figures *and* snow; `shapes:stars`
is a dark wall *and* stars *and* nothing floating. You cannot have the
Christmas figures under the stars, Easter eggs in the snow, or the gold
polyhedra under the northern lights, because each name decides everything.

The goal is to pick each part separately, to add new parts without touching
the renderer, and to leave room for combinations nobody planned.

## Goals, non-goals, anti-goals

- Goal: any wall with any mix of figures and any set of sky layers.
- Goal: every background that works today keeps its name and its look.
- Goal: a new wall, cast, material or preset is one entry of data, in code or
  in a file of your own.
- Goal: how big the figures are and how many are showing are sliders, live.
- Non-goal: `--weather`. It stays the layer that falls around you, over any
  background, including images and video. Sky layers here are behind you.
- Non-goal: new figures or new renderers. This rearranges what exists.
- Anti-goal: a mix that needs a manual to write. The panel must be enough.

## Approaches

1. **A recipe in the spec string (chosen).** `shapes:night+stars+christmas+snow`.
   A background is still one string, so the command line, the control socket,
   the history, the startup defaults and RECENT all carry a mix with no
   change. The panel builds the string from toggles.
2. **A structured message**, `{"wall": "night", "cast": [...], "sky": [...]}`.
   Cleaner to validate, but a background stops being a string, and history,
   settings, `aicamctl background` and `@2` would each need a second form.
3. **Scene files only**, one JSON per look. The most expressive, but a mix
   becomes something you write in an editor, not something you click.

The first, with the third's file as an optional extra for what toggles cannot
express (your own colours, your own casts, named mixes).

## The model: three slots

| slot | holds | what there is today |
|---|---|---|
| **wall** | exactly one | `noir`, `dusk`, `studio`, `evening` (Christmas's blue), `cream` (Easter's), `night` (the stars' dark blue), `polar` (the aurora's) |
| **cast** | any number, mixed | groups `shapes`, `christmas`, `easter`, `season` (by the date); or single figures: `nisse`, `egg`, `hat`, `cube`, ... |
| **sky** | any number, layered | `stars`, `aurora`, `snow`; and `rain`, `leaves`, `petals`, `fireflies`, which are the same class as snow |

Plus one modifier, **material**, for the polyhedra: `gold` or `candy`. A wall
names the material it looks best with, and a material token overrides it.

## The grammar

    shapes:<token>+<token>+...        token = name  or  name=number

- Order does not matter. Two walls is an error that names both.
- `name=number` is "how much": a count for a cast (`nisse=3`, `christmas=4`),
  a strength for a sky layer (`aurora=0.5`, `snow=1.5`). `=`, not `*`: zsh
  would glob a `*`.
- No wall named: `noir`. No cast named: nothing floats.

A spec that is **exactly one name** is a preset, and the presets are today's
backgrounds, unchanged:

| preset | recipe |
|---|---|
| `shapes`, `shapes:noir` | `noir+gold+shapes` |
| `shapes:dusk` | `dusk+candy+shapes` |
| `shapes:studio` | `studio+candy+shapes` |
| `shapes:christmas` | `evening+christmas+snow` |
| `shapes:easter` | `cream+easter` |
| `shapes:snow` | `evening+snow` |
| `shapes:stars` | `night+stars` |
| `shapes:aurora` | `polar+stars+aurora` |
| `shapes:season` | the preset the date picks |

Anything with a `+` is ingredients only, so `christmas` in a mix means the
figures and nothing else. That is the one rule to remember, and the panel
hides it.

    shapes:night+stars+christmas              Christmas under the stars
    shapes:night+stars+christmas+snow+aurora  ... in snow, under northern lights
    shapes:polar+stars+aurora+easter          Easter under the aurora
    shapes:evening+snow+shapes+gold           gold polyhedra in the snow
    shapes:dusk+nisse=2+egg=5+hat             your own cast
    shapes:studio+fireflies+bunny=3

## Where the names live

One torch-free module, `scenery.py`, holds the registries as plain data and
the parser:

    WALLS      name -> inner, outer, glows, glow, the material it prefers
    MATERIALS  name -> list of (light, dark, metal)
    CASTS      name -> members, more, sizes        (seasons.SEASONS moves here)
    SKY        name -> which stage draws it, and its numbers
    PRESETS    name -> recipe string

    parse(spec, day=None) -> Recipe(wall, material, cast=[(kind, count)], sky={name: amount})

Torch-free on purpose: the panel and `aicamctl` import it, which retires the
hand-copied `gui.SHAPES` and `gui.WEATHER` lists and the tests that keep them
in step with the real ones.

`ShapesBackground` takes a `Recipe` instead of looking a name up in
`PALETTES`. It already draws in stages, and a sky layer names its stage:

| stage | resolution | today |
|---|---|---|
| `wall` | quarter, added to the wall | aurora |
| `sky` | full, added after scaling up | stars, shooting stars |
| `flakes` | far layer before the figures, near layer after | snow, and every `weather.KINDS` |

A new layer is a function for one of those stages and one line in `SKY`.

## Your own

`~/.config/aicam/scenery.json` is merged over the built-in registries, same
shape, same rules as `settings.json` (unknown keys and wrong types are
skipped, never fatal):

```json
{
  "walls":     {"mint": {"inner": "#d8fff0", "outer": "#7fd8c0",
                         "glows": ["#ffffff", "#99eeff"], "glow": 0.3}},
  "materials": {"neon": [["#ff4fd8", "#5a00ff", 0.3], ["#3ef0ff", "#0058ff", 0.3]]},
  "casts":     {"zoo": ["reindeer", "bunny", "chick=3", "hat"]},
  "presets":   {"space-christmas": "night+stars+aurora+christmas"}
}
```

Your presets become tiles in the panel next to the built-in ones.

## Size and number of figures

Two tunables, sliders like the others, saved with the startup defaults:

- `figure_size`, 0.4 to 2, 1 as designed: scales every figure and its reach
  in the physics, so bigger figures also keep further apart.
- `figure_count`, 0 to 24: how many are showing.

Count works the way the snow amount does. The swarm is built with the most
there can be and the slider says how many are present; the rest shrink to
nothing and are skipped, so dragging it fades figures in and out without
reshuffling the ones already there. In a mix the cast is dealt round-robin
across its groups, so any count is a fair sample: 6 of `christmas+easter+shapes`
is two of each. A `name=number` in the recipe pins that group and the slider
shares out what is left.

Measured at 1080p, with the user's own aicam running on the same GPU: Christmas
alone (10 figures) 12.0 ms, Christmas and Easter (19) 13.9 ms, both and the
polyhedra (26) 15.5 ms. Count is cheap; 24 is a limit for the eye, not the GPU.

## The panel

The BACKGROUND section keeps its preset tiles and gains a MIX block under them:

    WALL     [noir] [dusk] [studio] [evening] [cream] [night] [polar]     one of
    FIGURES  [3D shapes] [christmas] [easter]                            any of
    SKY      [stars] [aurora] [snow] [rain] [fireflies]                   any of
    FIGURE SIZE   ▮▮▮▮▮▯▯▯       HOW MANY   ▮▮▮▮▯▯▯▯

Clicking a preset sets the block to that preset's recipe; flipping anything in
the block sends the new recipe. The block always shows what is running, read
back from the state's `background`, so a mix set from `aicamctl` shows too.
The existing sliders for snow amount, aurora strength and shooting stars move
here, next to what they control.

## What it touches

- New `scenery.py` (data and parser), `tests/test_scenery.py`.
- `shapes3d.py`: `PALETTES`, `MATERIALS`, `palette_of` go; `ShapesBackground`
  and `Swarm` take a recipe; hollow and size become per figure, by its group.
- `seasons.py`: `SEASONS` and `cast()` move to `scenery`; the figures stay.
- `gui.py`: the MIX block; `SHAPES` and `WEATHER` lists come from `scenery`.
- `aicam.py`, `settings.py`: the two tunables.
- `control.py`, `history.py`, `overlays.py`, `aicamctl`: nothing but help text.
  A mix is still a string that starts with `shapes:`.

## Calls made here, open to change

- A lone name is a preset and a `+` means ingredients. The alternative,
  presets usable inside a mix with `-snow` to take parts away, reads worse.
- Snow, stars and aurora are drawn the same on every wall. On `studio` and
  `cream` white snow and additive stars barely show. Not solved here.
- `rain`, `leaves`, `petals`, `fireflies` as sky layers come free with the
  design, so they are in.
- The prefix stays `shapes:` although a mix may hold no shapes: every saved
  history and settings file already says `shapes:`.

## Left to the builder

- Names of the tunables and the exact slider ranges.
- How fast a figure fades in and out when the count changes.
- Whether the MIX block is always open or folds away.
