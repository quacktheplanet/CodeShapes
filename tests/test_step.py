"""STEP files: shapes as exact solids, checked against the mesh and against hand calculations.

Needs CadQuery (`pip install -e ".[cad]"`); without it only the first tests run."""

import importlib.util
import math
import os
import re
import sys

import numpy as np
import pytest

from codeshapes import ExprError, cad, solids, step
from codeshapes.__main__ import main
from codeshapes.language import GEAR_COS, GEAR_INV
from test_partdown import CASES, read

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")
NINE = ["column", "fitting", "gear", "glazed", "housing", "knob", "pebble", "pot", "vase"]
needs_cadquery = pytest.mark.skipif(importlib.util.find_spec("cadquery") is None, reason="CadQuery isn't installed")


def example(name):
    return read(os.path.join(EXAMPLES, name + ".shape"))


def corners(made):
    p = np.array([q.toTuple() for q in made.tessellate(0.02, 0.1)[0]])
    return np.concatenate([p.min(axis=0), p.max(axis=0)])


def same_as_mesh(source, values=None, within=0.003, box=0.12):
    made, notes = step.solid(source, values)
    mesh = step._mesh(source, values, "fine")
    assert made.isValid() and not any("volume" in n for n in notes), notes
    assert step.volume(made) == pytest.approx(mesh.volume * 1e9, rel=within)
    assert np.allclose(corners(made), np.concatenate([mesh.verts.min(axis=0), mesh.verts.max(axis=0)]) * 1000, atol=box)
    return made, notes


def test_without_cadquery_it_says_what_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "cadquery", None)
    with pytest.raises(cad.CadError, match="pip install"):
        step.solid(example("pot"))


def test_a_strength_test_without_3d_built_says_so(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "built", None)
    monkeypatch.setitem(sys.modules, "built.__main__", None)
    assert main(["test", "x.shape", "--hold", "x < 1"]) == 1
    assert "3D Built" in capsys.readouterr().err


def test_a_strength_test_is_handed_over_word_for_word(monkeypatch):
    import types
    seen = []
    there = types.ModuleType("built.__main__")
    there.main = lambda words: seen.append(words) or 0
    monkeypatch.setitem(sys.modules, "built", types.ModuleType("built"))
    monkeypatch.setitem(sys.modules, "built.__main__", there)
    assert main(["test", "x.shape", "--hold", "x < 1", "--set", "w=2"]) == 0
    assert seen == [["test", "x.shape", "--hold", "x < 1", "--set", "w=2"]]


# ---- the nine examples ---------------------------------------------------------------------

@needs_cadquery
@pytest.mark.parametrize("name", NINE)
def test_an_example_is_one_valid_solid_the_size_of_its_mesh(name):
    made, _ = same_as_mesh(example(name))
    assert len(made.Solids()) == 1


@needs_cadquery
@pytest.mark.parametrize("name", NINE)
def test_and_at_both_ends_of_every_slider(name):
    params = step.parse(example(name)).params
    for end in (2, 3):
        made, notes = step.solid(example(name), {p[0]: p[end] for p in params})
        assert len(made.Solids()) == 1 and not any("volume" in n for n in notes), notes


@needs_cadquery
@pytest.mark.parametrize("name", list(CASES))
def test_the_shapes_the_other_export_is_tested_on(name):
    same_as_mesh(CASES[name])


@needs_cadquery
def test_the_file_has_true_cylinders_and_opens_again(tmp_path):
    import cadquery
    out = tmp_path / "fitting.step"
    assert main(["build", os.path.join(EXAMPLES, "fitting.shape"), "-o", str(out), "--set", "bolts=0.005"]) == 0
    text = out.read_text()
    assert "Flanged fitting" in text and len(re.findall(r"CYLINDRICAL_SURFACE", text)) == 10
    again = cadquery.importers.importStep(str(out)).val()
    holes = [f for f in again.Faces() if f.geomType() == "CYLINDER" and f._geomAdaptor().Cylinder().Radius() == pytest.approx(5)]
    assert len(again.Solids()) == 1 and len(holes) == 6         # millimetres, and the slider was used


# ---- against the maths, not the mesh ---------------------------------------------------------

def area(points):
    x, y = np.asarray(points).T
    return abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2


@needs_cadquery
@pytest.mark.parametrize("teeth, module, backlash", [(8, 3, 0), (18, 2, 0.1), (60, 1, 0.1)])
def test_gear_teeth_are_involutes(teeth, module, backlash):
    half = math.pi / (2 * teeth) + GEAR_INV - backlash / (module * teeth)
    foot = math.sqrt(max((1 - 2.5 / teeth) / GEAR_COS, 1) ** 2 - 1)
    s = np.linspace(foot, math.sqrt(((1 + 2 / teeth) / GEAR_COS) ** 2 - 1), 500)
    r, a, root = module * teeth / 2 * GEAR_COS * np.sqrt(1 + s * s), half - s + np.arctan(s), module * (teeth / 2 - 1.25)
    polar = []
    for c in np.arange(teeth) * math.tau / teeth:
        polar += [(root, c - a[0]), *zip(r, c - a), *((r[-1], q) for q in np.linspace(c - a[-1], c + a[-1], 60)),
                  *zip(r[::-1], c + a[::-1]), *((root, q) for q in np.linspace(c + a[0], c + math.tau / teeth - a[0], 60))]
    polar = np.array(polar)
    true = area(np.c_[polar[:, 0] * np.cos(polar[:, 1]), polar[:, 0] * np.sin(polar[:, 1])]) * 10
    made, _ = step.solid(f"part a\n  gear {teeth}, {module / 1000} backlash {backlash / 1000}\n  extrude 0.01\n")
    assert step.volume(made) == pytest.approx(true, rel=5e-5)


@needs_cadquery
def test_a_spline_is_the_languages_own_spline():
    points = [(0.03, 0), (0.02, 0.03), (-0.02, 0.02), (-0.03, -0.01), (0, -0.03), (0.03, 0)]
    made, _ = step.solid("part a\n  profile\n    move 0.03, 0\n    spline " + ", ".join(map(str, points[1:]))
                         + "\n    close\n  extrude 0.01\n")
    true = area(solids.spline_at(np.array(points), np.linspace(0, 1, 100001))[:-1]) * 1e7
    assert step.volume(made) == pytest.approx(true, rel=1e-6)


@needs_cadquery
@pytest.mark.parametrize("outline, size", [("circle 0.002", math.pi * 4), ("rect 0.003, 0.002", 6)])
def test_a_helix_keeps_its_full_width(outline, size):
    made, _ = step.solid(f"part a\n  {outline}\n  path\n    helix radius 0.02 pitch 0.01 turns 3\n  sweep\n")
    assert step.volume(made) == pytest.approx(size * 3 * math.hypot(math.tau * 20, 10), rel=2e-4)


@needs_cadquery
def test_a_surface_follows_its_maths_where_the_mesh_is_coarse():
    source, values = example("column"), {"height": 0.5, "twist": 360, "bulge": 0.03, "flutes": 0.1}
    a = np.arange(20000) / 20000 * math.tau

    def slice_(v):                                  # twisting doesn't change a slice's area
        p = 4 - 2 * v
        r = (np.abs(np.cos(a)) ** p + np.abs(np.sin(a)) ** p) ** (-1 / p) * (0.04 + 0.03 * math.sin(v * math.pi)) * (1 + 0.1 * np.cos(12 * a))
        return (r * r).mean() * math.pi
    x, w = np.polynomial.legendre.leggauss(60)
    true = sum(slice_((q + 1) / 2) * k / 2 for q, k in zip(x, w)) * 0.5 - math.pi * 0.025 ** 2 * 0.48
    assert step.volume(step.solid(source, values)[0]) == pytest.approx(true * 1e9, rel=2e-4)


@needs_cadquery
def test_a_ball_with_a_square_hole():
    made, _ = step.solid(BALL + "part c subtract\n  rect 0.03, 0.03\n  extrude 0.2\n  translate z -0.01\n")
    x, w = np.polynomial.legendre.leggauss(60)
    across, down = np.meshgrid(x * 15, x * 15)
    hole = (2 * np.sqrt(2500 - across ** 2 - down ** 2) * np.outer(w, w) * 225).sum()
    assert step.volume(made) == pytest.approx(4 / 3 * math.pi * 50 ** 3 - hole, rel=1e-5)


# ---- the rest of the language ------------------------------------------------------------------

BOX = "part a\n  rect 0.06, 0.04\n  extrude 0.02\n"
BOSS = BOX + "part b\n  rect 0.02, 0.02\n  extrude 0.04\nfinish\n"
BALL = "def b(u, v) = (0.05 * sin(v * pi) * cos(u * tau), 0.05 * sin(v * pi) * sin(u * tau), 0.05 - 0.05 * cos(v * pi))\npart a\n  surface b\n"
MORE = {
    "bevel": BOX + "  bevel 0.003 segments 6\n",
    "bevel top": BOX + "  bevel top 0.003 segments 1\n",
    "bevel vertical": BOX + "  bevel vertical 0.004 segments 8\n",
    "finish convex": BOSS + "  bevel convex 0.002 segments 1\n",
    "finish concave": BOSS + "  bevel concave 0.002 segments 6\n",
    "sweep round corners": "part a\n  rect 0.02, 0.01\n  path\n    move 0, 0, 0\n    line 0, 0, 0.05\n    line 0.06, 0, 0.05\n    line 0.06, 0.05, 0.05\n  sweep\n",
    "sweep line then curve": "part a\n  rect 0.006, 0.004\n  path\n    move 0, 0, 0\n    line 0, 0, 0.03\n"
                             "    curve x = 0.03 - 0.03 * cos(t * pi / 2)  y = 0  z = 0.03 + 0.03 * sin(t * pi / 2)\n  sweep\n",
    "sweep a ring": "part a\n  rect 0.006, 0.004\n  path\n    curve x = 0.03 * cos(t * tau)  y = 0.03 * sin(t * tau)  z = 0\n  sweep\n",
    "sweep a spline": "part a\n  circle 0.004\n  path\n    move 0, 0, 0\n    spline (0.03, 0, 0.02), (0.05, 0.03, 0.03), (0.02, 0.05, 0.06)\n  sweep\n",
    "ball": BALL,
    "stretched": "part a\n  circle 0.03\n  extrude 0.02\n  scale 1, 0.5, 2\n  rotate 30, 20, 10\n",
    "grown and turned": BOX + "  scale 1.5\n  rotate 20, 30, 40\n  translate 0.01, 0.02, 0.03\n",
    "moved after copies": "part a\n  circle 0.005\n  extrude 0.02\n  translate x 0.03\n  array 5 around z\n  rotate x 30\n  translate z 0.1\n"
                          "part b\n  circle 0.032\n  extrude 0.004\n  rotate x 30\n  translate z 0.1\n",
    "loft": "part a\n  circle 0.03\n  circle 0.02\n  circle 0.04\n  loft\n  scale 0.1\n",
    "pyramid": "part a\n  rect 0.05, 0.05\n  extrude 0.04 taper 0\n",
    "backwards along x": "part a\n  rect 0.03, 0.01 at 0.02, 0.01\n  extrude -0.05 axis x\n",
    "part turn about y": "part a\n  rect 0.01, 0.02 at 0.03, 0\n  revolve degrees -120 axis y\n",
    "round beside a spline": "part a\n  profile\n    move 0, 0\n    line 0.05, 0 round 0.001\n    spline (0.06, 0.03), (0.03, 0.06)\n"
                             "    line 0, 0.05 round 0.005\n    close\n  extrude 0.01\n",
    "chamfer beside a spline": "part a\n  profile\n    move 0, 0\n    line 0.05, 0 chamfer 0.001\n    spline (0.06, 0.03), (0.03, 0.06)\n"
                               "    line 0, 0.05\n    close\n  extrude 0.01\n",
    "fully rounded ends": "part a\n  rect 0.04, 0.03 round 0.008\n  extrude 0.01 round 0.005\n",
}


@needs_cadquery
@pytest.mark.parametrize("name", list(MORE))
def test_more_of_the_language(name):
    assert len(same_as_mesh(MORE[name])[0].Solids()) == 1


@needs_cadquery
@pytest.mark.parametrize("source, why", [
    (example("cloth"), "`drape`.*mesh"), (example("stone"), "`displace`.*mesh"), (example("meadow"), "`scatter`"),
    (example("confetti"), "`shell`"), ("part a\n  rect 1, 1 at 2, 0\n  revolve segments 6\n", "line 3: `segments 6`"),
    ("part a\n  circle 0.01\n  path\n    move 0, 0, 0\n    line 0, 0, 1\n  sweep twist 90\n", "line 6: a sweep that twists"),
])
def test_what_it_cannot_make_is_refused(source, why):
    with pytest.raises(ExprError, match=why):
        step.solid(source)


@needs_cadquery
def test_notes_say_what_is_left_behind_or_odd():
    notes = " ".join(step.solid(example("sparkler"))[1])
    assert "colours" in notes and "particles" in notes and "volume" not in notes
    assert "2 separate solids" in step.solid("part a\n  circle 0.01\n  extrude 0.01\n  at (0, 0, 0), (0.05, 0, 0)\n")[1][0]
    assert "overlap" in step.solid("part a\n  circle 0.03\n  extrude 0.02\n  mirror x\n")[1][0]
    made, notes = step.solid(BOX + "finish\n  bevel cut 0.002\n")
    assert "'cut' edges left out" in notes[0]


@needs_cadquery
def test_a_solid_that_disagrees_with_the_mesh_is_flagged(monkeypatch):
    monkeypatch.setattr(step, "volume", lambda made: 1.01 * step._volume(made.wrapped))
    assert any("1% more than the mesh's" in n for n in step.solid(BOX)[1])


@needs_cadquery
def test_a_moving_shape_is_written_at_its_moment(tmp_path):
    source = "part a\n  circle 0.01 + 0.01 * time\n  extrude 0.02\nanimate\n  length 2\n"
    made, notes = step.solid(source, {"time": 1})
    assert step.volume(made) == pytest.approx(math.pi * 400 * 20, rel=1e-5) and any("1 s" in n for n in notes)
    (tmp_path / "a.shape").write_text(source)
    assert main(["build", str(tmp_path / "a.shape"), "-o", str(tmp_path / "a.part"), "--time", "1"]) == 0
    assert "circle(r: 20)" in (tmp_path / "a.part").read_text()
