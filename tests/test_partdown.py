"""Shapes written as Partdown (3D Builds' CAD language).

The text is checked here. To also build it and compare it with the mesh, point PARTDOWN_CLI at
a command that runs the 3D Builds kernel on a project folder; without it those tests skip."""

import glob
import os
import re
import subprocess

import numpy as np
import pytest

from codeshapes import csg, parse, partdown

HERE = os.path.dirname(__file__)
EXAMPLES = sorted(glob.glob(os.path.join(HERE, "..", "examples", "*.shape")))
KERNEL = os.environ.get("PARTDOWN_CLI")
BOX = "  profile\n    move 0, 0\n    line 0.03, 0\n    line 0.03, 0.02\n    line 0, 0.012\n    close\n"

CASES = {
    "turned": "param tilt 25 0 60\nparam lift 0.01 0 0.03\npart a\n" + BOX
              + "  extrude 0.015\n  rotate 20, 0, 0\n  rotate z tilt\n  translate 0.01, 0.02, lift\n",
    "laid over": "part a\n" + BOX + "  extrude 0.05 axis x\n",
    "part turn": "param by 110 20 300\npart a\n  profile\n    move 0.01, 0\n    line 0.03, 0\n    line 0.03, 0.01\n"
                 "    line 0.01, 0.02\n    close\n  revolve degrees by\n",
    "spun fins": "param fins 7 3 12\npart hub\n  profile\n    move 0, 0\n    line 0.02, 0\n    line 0.02, 0.03\n    line 0, 0.03\n"
                 "  revolve\npart fin\n" + BOX + "  extrude 0.002 axis y\n  translate 0.015, 0.001, 0.004\n  array fins around z\n",
    "tapered cut": "part a\n  profile\n    move -0.05, -0.05\n    line 0.05, -0.05\n    line 0.05, 0.05\n    line -0.05, 0.05\n    close\n"
                   "  extrude 0.03\npart b subtract\n" + BOX + "  extrude 0.03 taper 0.5\n",
    "chamfers": "param c 0.003 0.001 0.005\npart a\n  profile\n    move 0, 0\n    line 0.03, 0 chamfer c\n    line 0.04, 0.03 round c\n"
                "    line 0, 0.02 chamfer 0.002\n    close\n  extrude 0.02\n",
    "arcs": "param r 0.02 0.016 0.04\npart a\n  profile\n    move 0, 0\n    line 0.03, 0\n    arc 0.03, 0.03 radius r\n    line 0, 0.03\n"
            "    arc 0, 0 radius r clockwise yes\n    close\n  extrude 0.01\n",
    "bent pipe": "part a\n  circle 0.003\n  path\n    move 0, 0, 0\n    line 0, 0, 0.04\n    line 0.05, 0, 0.06\n  sweep\n",
    "rect and circle": "param w 0.1 0.06 0.2\npart a\n  rect w, 0.06 round 0.008\n  extrude 0.01 round 0.002\npart b subtract\n"
                       "  circle 0.004 at w / 2 - 0.012, 0.015\n  extrude 0.03\n  translate z -0.01\n  mirror x y\n",
    "intersect": "part a\n" + BOX + "  extrude 0.02\npart b intersect\n  profile\n    move 0, -0.01\n    line 0.018, -0.01\n"
                 "    line 0.018, 0.05\n    line 0, 0.05\n  revolve\n  translate 0.01, 0.006, 0\n",
}


LOOP = """param tips 7 3 12
param r 0.03 0.02 0.05
part star
  profile
    repeat k tips
      line r * cos(k / tips * tau), r * sin(k / tips * tau)     round 0.001
      line r * 0.6 * cos((k + 0.5) / tips * tau), r * 0.6 * sin((k + 0.5) / tips * tau)
    close
  extrude 0.005
"""
CASES["star by a loop"] = LOOP


def read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def test_a_gear_keeps_its_sliders_and_gets_real_units():
    text, notes = partdown.convert(read(os.path.join(HERE, "..", "examples", "gear.shape")))
    assert notes == []
    assert 'param teeth: count = 18 in 8..40 "Teeth"' in text
    assert 'param module: length = 2 in 1..4 "Tooth size"' in text
    assert "gear(teeth, module: module, backlash: 0.1, arcs: true)" in text


def test_a_repeat_loop_keeps_its_count_slider():
    text, notes = partdown.convert(LOOP)
    assert notes == [] and "param tips: count = 7 in 3..12" in text
    assert "plot(i, from: 0" in text                  # the points are a formula, not a list


def test_a_share_stays_a_share_and_a_length_becomes_mm():
    text, _ = partdown.convert("param r 0.05 0.01 0.1\npart a\n  profile\n    move 0, 0\n    line r * 0.7 - 0.004, 0\n"
                               "    line r, 0.02\n    line 0, 0.03\n  revolve\n")
    assert "[r * 0.7 - 4, 0]" in text and "[r, 20]" in text


def test_a_drilled_hole_is_a_circle_and_a_curve_that_is_an_arc_is_an_arc():
    text, _ = partdown.convert(read(os.path.join(HERE, "..", "examples", "knob.shape")))
    assert "arc([" in text and "through:" in text and "spline(" not in text
    text, _ = partdown.convert(read(os.path.join(HERE, "..", "examples", "fitting.shape")))
    assert "circle(r: bolts)" in text


def test_what_cannot_follow_a_slider_is_said():
    text, notes = partdown.convert(read(os.path.join(HERE, "..", "examples", "pebble.shape")))
    assert "param" not in text.replace("partdown", "")
    assert any("size" in n and "wobble" in n for n in notes)


def test_a_slider_that_could_move_only_half_the_shape_moves_none_of_it():
    text, notes = partdown.convert(read(os.path.join(HERE, "..", "examples", "column.shape")))
    assert "param height" not in text and any("height" in n for n in notes)


@pytest.mark.parametrize("name", ["cloth", "stone"])
def test_mesh_only_words_are_refused(name):
    with pytest.raises(partdown.PartdownError, match="mesh"):
        partdown.convert(read(os.path.join(HERE, "..", "examples", name + ".shape")))


def test_the_command_line_writes_a_part(tmp_path):
    from codeshapes.__main__ import main
    out = tmp_path / "pot.part"
    assert main(["build", os.path.join(HERE, "..", "examples", "pot.shape"), "-o", str(out), "--set", "rim=0.06"]) == 0
    text = out.read_text()
    assert text.startswith("partdown 2") and "param rim: length = 60 in 30..80" in text


def _sources():
    for path in EXAMPLES:
        # mesh-only words, and three that use shapes this export doesn't write yet (an open surface, `shell`)
        if os.path.basename(path)[:-6] not in ("cloth", "stone", "fountain", "confetti", "meadow"):
            yield pytest.param(read(path), id=os.path.basename(path)[:-6])
    for name, source in CASES.items():
        yield pytest.param(source, id=name)


@pytest.mark.skipif(not KERNEL, reason="PARTDOWN_CLI isn't set")
@pytest.mark.parametrize("source", list(_sources()))
def test_the_solid_is_the_mesh(source, tmp_path):
    shape = parse(source)
    text, _ = partdown.convert(source)
    settings = [{}]
    moved = {n: d + 0.2 * (hi - d) for n, d, _lo, hi in shape.params if re.search(rf"param {n}: (length|ratio)", text)}
    settings.append(moved)
    shape.detail = ("fine", 0)
    for values in settings:
        live = text
        for name, value in values.items():
            k = 1000 if re.search(rf"param {name}: length", text) else 1
            live = re.sub(rf"(param {name}: \w+ = )\S+", rf"\g<1>{value * k:.6f}", live)
        folder = tmp_path / "project"
        folder.mkdir(exist_ok=True)
        (folder / "main.part.txt").write_text(live)
        (folder / "design.json").write_text('{"v":1,"title":"T","units":"metric","couldInjure":false}')
        said = subprocess.run([KERNEL, str(folder)], capture_output=True, text=True, timeout=300).stdout
        assert "ERROR main" not in said, said
        found = re.search(r"about x (\S+)\.\.(\S+), y (\S+)\.\.(\S+), z (\S+)\.\.(\S+) mm, ([\d.e+]+) mm3", said)
        assert found, said
        solid = csg.combine([p for p in shape.build_parts(values) if not p.solid.empty], shape.finish_options(values).get("bevels", []))
        lo, hi = solid.verts.min(axis=0) * 1000, solid.verts.max(axis=0) * 1000
        box = [float(found[i]) for i in range(1, 7)]
        assert np.allclose(box, [lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]], atol=0.15)
        assert float(found[7]) == pytest.approx(solid.volume * 1e9, rel=0.004)


def test_a_moving_shape_is_written_as_it_stands_at_one_moment():
    source = ("param h 0.3 0.1 1\nparam r 0.05 0.01 0.1\npart a\n  circle r + 0.01 * sin(time)\n  extrude h\n"
              "particles dust\n  count 10\n  from a\nanimate\n  length 2\n  key h 0: 0.3, 1: 0.6\n")
    text, notes = partdown.convert(source, {"time": 0.5})
    assert "param r: length = 50" in text and "param h" not in text       # h has keys, so it is a number here
    assert "450" in text and "r + 4.79" in text                            # h at half a second, and 0.01 * sin(0.5) in mm
    assert any("0.5 s" in n and "h" in n for n in notes) and any("dust" in n for n in notes)
    with pytest.raises(partdown.PartdownError, match="^line 7: `scatter`"):
        partdown.convert("part b\n  circle 1\n  extrude 1\npart a\n  circle 0.1\n  extrude 0.1\n  scatter 5 on b\n")
