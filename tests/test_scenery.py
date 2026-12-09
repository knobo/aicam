"""A rendered background as a mix: the spec, the registries, who gets dealt in."""

import datetime
import json

import numpy as np
import pytest
import torch

import gui
import scenery
import seasons
import shapes3d
import weather
from scenery import Recipe

H, W = 54, 96


# ---------------------------------------------------------------- the spec

@pytest.mark.parametrize("spec,recipe", [
    ("shapes", Recipe("noir", "gold", [("shapes", None)])),
    ("shapes:dusk", Recipe("dusk", "candy", [("shapes", None)])),
    ("shapes:christmas", Recipe("evening", None, [("christmas", None)], {"snow": 1.0})),
    ("shapes:easter", Recipe("cream", None, [("easter", None)])),
    ("shapes:snow", Recipe("evening", None, [], {"snow": 1.0})),
    ("shapes:aurora", Recipe("polar", None, [], {"stars": 1.0, "aurora": 1.0})),
])
def test_one_name_is_the_background_it_always_was(spec, recipe):
    assert scenery.parse(spec) == recipe


def test_a_mix_is_ingredients_and_nothing_they_did_not_say():
    # Christmas alone snows; Christmas in a mix is the figures.
    assert scenery.parse("shapes:night+stars+christmas") == \
        Recipe("night", None, [("christmas", None)], {"stars": 1.0})
    assert scenery.parse("shapes:christmas+aurora+snow+polar+stars") == \
        Recipe("polar", None, [("christmas", None)], {"aurora": 1.0, "snow": 1.0, "stars": 1.0})


def test_a_number_is_how_many_or_how_much():
    r = scenery.parse("shapes:dusk+nisse=2+egg=5+hat+aurora=0.5")
    assert r.cast == [("nisse", 2.0), ("egg", 5.0), ("hat", None)]
    assert r.sky == {"aurora": 0.5}


def test_a_lone_ingredient_takes_a_plus():
    assert scenery.parse("shapes:night+") == Recipe("night")
    assert scenery.parse("shapes:night") == Recipe("night")       # no preset by that name
    assert scenery.parse("shapes:stars+") == Recipe("noir", sky={"stars": 1.0})
    assert Recipe("noir").spec() == "shapes:noir+"                 # or it would be the gold shapes


@pytest.mark.parametrize("spec", ["shapes:nope", "shapes:night+dusk", "shapes:night+nisse=two",
                                  "shapes:night+snow=-1", "shapes:night+christmas+mint"])
def test_what_is_not_a_recipe_says_so(spec):
    with pytest.raises(ValueError):
        scenery.parse(spec)


@pytest.mark.parametrize("spec", ["shapes", "shapes:christmas", "shapes:aurora",
                                  "shapes:dusk+gold+nisse=2+egg=5+hat+aurora=0.5+snow",
                                  "shapes:studio+shapes+easter+fireflies"])
def test_a_recipe_writes_the_spec_that_reads_back(spec):
    recipe = scenery.parse(spec)
    assert scenery.parse(recipe.spec()) == recipe


def test_the_season_is_also_a_cast():
    assert scenery.parse("shapes:night+stars+season", datetime.date(2026, 12, 24)).cast == \
        [("christmas", None)]
    assert scenery.parse("shapes:night+stars+season", datetime.date(2026, 6, 1)).cast == \
        [("shapes", None)]


def test_the_panels_chips_flip_one_thing_each():
    r = scenery.parse("shapes:christmas")                    # evening, christmas, snow
    assert r.toggled("snow").sky == {}
    assert r.toggled("aurora").sky == {"snow": 1.0, "aurora": 1.0}
    assert r.toggled("easter").cast == [("christmas", None), ("easter", None)]
    assert r.toggled("christmas").cast == []
    night = dict(r.__dict__, wall="night")
    assert r.toggled("candy").toggled("night") == Recipe(**night)   # a new wall, its own material
    assert r.toggled("candy").toggled("candy") == r
    assert r.sky == {"snow": 1.0} and r.cast == [("christmas", None)]   # and r itself is untouched


# ---------------------------------------------------------------- the registries

def test_the_names_are_what_the_renderer_has():
    assert set(scenery.POLYHEDRA) == set(shapes3d.TILES) | set(shapes3d.SHAPES)
    assert set(scenery.FIGURES) == set(seasons.FIGURES)
    assert {name for name, stage in scenery.SKY.items() if stage == "flakes"} == set(weather.KINDS)
    everyone = {m for cast in scenery.CASTS.values() for m in cast["members"] + cast["more"]}
    assert everyone <= set(scenery.POLYHEDRA) | set(scenery.FIGURES)
    assert all(wall["material"] in scenery.MATERIALS for wall in scenery.WALLS.values())


def test_every_preset_is_a_recipe_and_has_a_tile():
    for name in scenery.PRESETS:
        scenery.parse(f"shapes:{name}")
    tiles = {spec for spec, *_ in gui.SHAPES}
    assert {f"shapes:{name}" for name in scenery.PRESETS} - {"shapes:noir"} | {"shapes"} <= tiles
    for spec in tiles:
        scenery.parse(spec)


def test_your_own_file_adds_to_what_there_is(config_home):
    (config_home / "aicam").mkdir(parents=True)
    path = config_home / "aicam" / "scenery.json"
    path.write_text(json.dumps({
        "walls": {"mint": {"inner": "#d8fff0", "outer": "#7fd8c0", "material": "neon"},
                  "snow": {"inner": "#ffffff", "outer": "#000000"},      # a sky layer's name
                  "bad": {"inner": "green"}},
        "materials": {"neon": [["#ff4fd8", "#5a00ff", 0.3]], "dull": [["#fff", "#000", 2]]},
        "casts": {"zoo": ["reindeer", "bunny", "chick=3", "hat"], "ghosts": ["ghost"]},
        "presets": {"space-christmas": "night+stars+aurora+christmas", "broken": "night+nope"},
        "nonsense": 4,
    }))
    reg = scenery.registries()
    assert reg["walls"]["mint"]["glows"] == ("#d8fff0", "#d8fff0")
    assert "noir" in reg["walls"] and "bad" not in reg["walls"]
    assert reg["walls"]["noir"] == scenery.WALLS["noir"] and "snow" not in reg["walls"]
    assert reg["casts"]["zoo"]["members"] == ["reindeer", "bunny", "chick", "chick", "chick", "hat"]
    skipped = " ".join(reg["problems"])
    assert all(name in skipped for name in ("'snow'", "'bad'", "'dull'", "'ghosts'", "'broken'"))
    assert len(reg["problems"]) == 5

    assert scenery.parse("shapes:space-christmas") == \
        Recipe("night", None, [("christmas", None)], {"stars": 1.0, "aurora": 1.0})
    mine = scenery.parse("shapes:mint+zoo+snow")
    assert scenery.look(mine)[1] == [("#ff4fd8", "#5a00ff", 0.3)]
    assert [kind.split("/")[0] for kind, _, _ in scenery.deal(mine)[0][:6]] == \
        ["reindeer", "bunny", "chick", "chick", "chick", "hat"]

    # Read again when it changes: a new wall is there for the next background.
    path.write_text(json.dumps({"walls": {"plum": {"inner": "#402040", "outer": "#100010"}}}))
    assert "plum" in scenery.registries()["walls"] and "mint" not in scenery.registries()["walls"]
    path.write_text("{not json")
    assert scenery.registries()["problems"] and "noir" in scenery.registries()["walls"]


# ---------------------------------------------------------------- who floats

def names(bodies):
    return [kind.split("/")[0] for kind, _, _ in bodies]


def test_a_group_alone_brings_everyone_it_has():
    bodies, natural = scenery.deal(scenery.parse("shapes:christmas"))
    assert natural == 10 and len(bodies) == scenery.MOST
    assert names(bodies)[:10] == scenery.CASTS["christmas"]["members"]
    assert len({kind for kind, _, _ in bodies}) == scenery.MOST       # every variant different
    assert all(sizes == (0.85, 1.1) and not hollow for _, hollow, sizes in bodies)


def test_the_gold_shapes_are_seven_with_three_of_them_frames():
    bodies, natural = scenery.deal(scenery.parse("shapes"))
    assert natural == 7
    assert sum(hollow for _, hollow, _ in bodies[:7]) == 3
    assert {"hat", "spectre"} <= set(names(bodies[:7]))


def test_a_mix_is_dealt_fairly_at_any_count():
    bodies, natural = scenery.deal(scenery.parse("shapes:night+christmas+easter+shapes"))
    assert natural == scenery.MIXED
    for count in (3, 6, 12, 24):
        first = names(bodies[:count])
        per = [sum(n in scenery.CASTS[g]["members"] + scenery.CASTS[g]["more"]
                   and (g == "shapes") == (n in scenery.POLYHEDRA) for n in first)
               for g in ("christmas", "easter", "shapes")]
        assert per == [count // 3] * 3


def test_what_was_given_a_number_comes_first():
    bodies, natural = scenery.deal(scenery.parse("shapes:dusk+christmas+nisse=3+cube"))
    assert names(bodies)[:4] == ["nisse", "nisse", "nisse", "cube"]
    assert natural == 4 + 10
    assert scenery.deal(scenery.parse("shapes:night+stars")) == ([], 0)


# ---------------------------------------------------------------- on screen

def background(spec, **kwargs):
    return shapes3d.ShapesBackground(spec, "cpu", torch.float32, **kwargs)


def test_a_mix_renders_figures_and_polyhedra_together():
    bg = background("shapes:night+stars+christmas+shapes+snow+aurora")
    kinds = {kind.split("/")[0] for kind in bg.swarm.kind}
    assert "nisse" in kinds and "cube" in kinds
    assert any(bg.swarm.hollow) and not all(bg.swarm.hollow)
    assert set(bg.flakes) == {"snow"} and set(bg.sky) == {"stars", "snow", "aurora"}
    bg.observe(torch.zeros(1, 1, H, W))
    frame = bg.sample(H, W)
    assert frame.shape == (1, 3, H, W) and 0 <= float(frame.min()) <= float(frame.max()) <= 1


def test_the_count_dial_fades_figures_out_and_back_the_same():
    bg = background("shapes:night+christmas")
    sw = bg.swarm
    assert sw.count == 10 and sw.show.sum() == 10            # the rest wait, unseen
    before = sw.size.copy()
    bg.figures = 3
    for _ in range(60):
        bg.sample(H, W)
        bg._clock -= 1 / 30                                   # a thirtieth of a second a frame
    assert sw.show[:3].min() > 0.99 and sw.show[3:].max() < 0.01
    assert np.allclose(sw.size, before)

    # With none showing it is the bare wall, and nothing is traced.
    bare = background("shapes:night+")
    sw.count, sw.show[:] = 0, 0.0
    bare.swarm.t = sw.t
    assert torch.equal(bg.render(H, W), bare.render(H, W))


def test_the_size_dial_makes_them_bigger():
    def covered(scale):
        bg = background("shapes:studio+christmas")
        bare = background("shapes:studio+")
        bg.swarm.scale = scale
        return float((bg.render(H, W) - bare.render(H, W)).abs().sum())

    assert covered(1.6) > covered(1.0) > covered(0.5) > 0


def test_a_new_wall_or_sky_keeps_the_figures_where_they_were():
    old = background("shapes:night+christmas")
    old.figures = 4
    sky = background("shapes:polar+christmas+snow+aurora")
    sky.inherit(old)
    assert sky.swarm is old.swarm and sky.figures == 4
    other = background("shapes:night+easter")
    other.inherit(old)
    assert other.swarm is not old.swarm and other.figures == 9
    other.inherit(None)                                        # the first one has nothing to inherit


def test_a_count_out_of_all_proportion_is_refused_or_cut_to_what_is_drawn():
    for spec in ("shapes:cube=inf", "shapes:cube=nan"):
        with pytest.raises(ValueError):
            scenery.parse(spec)
    bodies, _ = scenery.deal(scenery.parse("shapes:cube=30000000"))
    assert len(bodies) == scenery.MOST
