"""Bevels built by the package: volumes worked out by hand, which edges the names pick,
and the examples keeping their shape.

    python tests/test_bevel.py
"""
import math
import os
import sys


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from codeshapes import bevel, csg, export, parse  # noqa: E402

_checks = 0


def check(cond, msg):
    global _checks
    _checks += 1
    if not cond:
        print(f"FAIL: {msg}")
        raise SystemExit(1)
    print(f"  ok: {msg}")


BOX = """part box
  profile
    move 0, 0
    line 0.1, 0
    line 0.1, 0.06
    line 0, 0.06
    close
  extrude 0.04
"""
ELL = """part ell
  profile
    move 0, 0
    line 0.1, 0
    line 0.1, 0.04
    line 0.04, 0.04
    line 0.04, 0.1
    line 0, 0.1
    close
  extrude 0.03
"""
HEX = """part hex
  profile
    repeat k 6
      line 0.05 * cos(k / 6 * tau), 0.05 * sin(k / 6 * tau)
    close
  extrude 0.03
"""


def built(source):
    shape = parse(source)
    return csg.combine(shape.build_parts(), shape.finish_options().get("bevels", []))


def cm3(result):
    return result.volume * 1e6


def test_volumes():
    plain = built(BOX)
    check(abs(cm3(plain) - 240) < 1e-4, "a 100 x 60 x 40 mm box holds 240 cm3")
    # twelve 5 mm chamfers take 12.5 mm2 x 800 mm, less what three share at each of 8 corners
    check(abs(cm3(built(BOX + "finish\n  bevel 0.005 segments 1\n")) - 230.75) < 1e-3,
          "chamfering every edge by 5 mm leaves 230.75 cm3")
    # a round in 3 pieces takes w2 - (3/4) w2 = 6.25 mm2 off each of the four 40 mm uprights
    check(abs(cm3(built(BOX + "finish\n  bevel vertical 0.005 segments 3\n")) - 239.0) < 1e-3,
          "rounding the four uprights in three pieces leaves 239 cm3")
    # four top edges: 8 mm2 x 320 mm, less the pyramid two share at each of 4 corners
    want = 240 - (320 * 8 - 4 * 4 ** 3 / 3) / 1000
    check(abs(cm3(built(BOX + "finish\n  bevel top 0.004 segments 1\n")) - want) < 1e-3,
          f"chamfering the top by 4 mm leaves {want:.4f} cm3")
    # a hexagon's top: the cut narrows as it goes in, so the bars have to meet at mitres
    side, height, w = 50.0, 30.0, 4.0
    area = 3 * math.sqrt(3) / 2 * side ** 2
    ring = 300 * w ** 2 / 2 - 12 * math.tan(math.radians(30)) * w ** 3 / 6
    check(abs(cm3(built(HEX + "finish\n  bevel top 0.004 segments 1\n")) - (area * height - ring) / 1000) < 1e-3,
          "a hexagon's top chamfer meets at mitres: no ridges, nothing cut twice")
    # an inside corner is filled: the same 4-piece section, added
    filled = cm3(built(ELL + "finish\n  bevel concave 0.005 segments 4\n")) - cm3(built(ELL))
    sector = 25 * 4 * math.sin(math.radians(22.5)) / 2          # the arc's 4 triangles, radius 5
    check(abs(filled - (25 - sector) * 30 / 1000) < 1e-3,
          "an L's inside corner is filled by the same section a round would cut")
    both = built(ELL + "finish\n  bevel vertical 0.004 segments 3\n")
    check(abs(cm3(both) - (192 - 5 * 4 * 30 / 1000 + 4 * 30 / 1000)) < 1e-3 and both.genus == 0,
          "five outside corners cut and one inside corner filled, in one bevel")


def test_picking():
    shape = parse(ELL)
    parts = shape.build_parts()
    plain = csg.combine(parts)
    points, tris = bevel.weld(plain.verts.astype(float), plain.tris)
    edges = bevel.find_edges(points, tris, plain.part_of_tri)
    count = lambda *names: int(bevel.pick(edges, list(names), 30.0, parts).sum())
    check(count() == 18 and count("sharp") == 18 and count("all") == 18, "an L has 18 sharp edges; with no name, all are picked")
    check(count("vertical") == 6 and count("horizontal") == 12, "6 are upright and 12 are level")
    check(count("top") == 6 and count("bottom") == 6 and count("top", "horizontal") == 6 and count("top", "vertical") == 0,
          "top and bottom pick the edges round faces that look up or down; names narrow each other")
    check(count("concave") == 1 and count("convex") == 17 and count("concave", "vertical") == 1,
          "one inside corner, seventeen outside")
    holed = parse(BOX + "part hole subtract\n  profile\n    move 0.03, 0.02\n    line 0.05, 0.02\n    line 0.05, 0.04\n"
                  "    line 0.03, 0.04\n    close\n  extrude 0.1\n  translate z -0.03\n")
    parts = holed.build_parts()
    plain = csg.combine(parts)
    points, tris = bevel.weld(plain.verts.astype(float), plain.tris)
    edges = bevel.find_edges(points, tris, plain.part_of_tri)
    count = lambda *names: int(bevel.pick(edges, list(names), 30.0, parts).sum())
    check(count("cut") == 8 and count("join") == 0 and count("hole") == 12 and count("hole", "vertical") == 4,
          "cut picks the 8 rim edges a square hole left; the hole's name also picks its 4 walls' corners")
    for name, word in (("cap", "`cap`"), ("lip", "`as` name")):
        try:
            built(BOX + f"finish\n  bevel {name} 0.002\n") if name == "cap" else \
                built(BOX.replace("line 0.1, 0\n", "line 0.1, 0   as lip\n") + "finish\n  bevel lip 0.002\n")
            check(False, f"bevel {name} is refused")
        except csg.CsgError as exc:
            check("only built in Blender" in str(exc) and "line" in str(exc), f"picking by {word} is refused, naming the line")


def test_examples():
    for name, tail in (("knob", "finish\n  bevel 0.0003 segments 2\n"), ("fitting", "finish\n  bevel 0.001 segments 2\n"),
                       ("housing", "finish\n  bevel 0.0005 segments 2\n"), ("gear", "finish\n  bevel 0.0003 segments 2\n"),
                       ("pot", "finish\n  bevel cut 0.001 segments 2\n")):
        with open(os.path.join(ROOT, "examples", name + ".shape"), encoding="utf-8") as fh:
            source = fh.read()
        plain, bevelled = built(source), built(source + tail)
        check(bevelled.genus == plain.genus and len(bevelled.tris) > len(plain.tris)
              and abs(bevelled.volume - plain.volume) < 0.005 * plain.volume,
              f"{name}: every sharp edge bevelled, the same number of holes through it (genus {plain.genus})")
    with open(os.path.join(ROOT, "examples", "stone.shape"), encoding="utf-8") as fh:
        stone = parse(fh.read())
    parts = stone.build_parts()
    bare = csg.combine([type(p)(p.name, p.mode, p.solid) for p in parts])
    check(csg.combine(parts).volume < bare.volume - 1e-9, "stone: the plinth's own `bevel top` is built before the parts are combined")
    mesh = export.build(stone)
    points, uvs, tris, owner, info = mesh.atlas()
    check(mesh.combined and info["stretch"] < 0.05 and float(uvs.min()) >= 0 and float(uvs.max()) <= 1,
          "a bevelled shape exports with UVs like any other")
    light = export.build(stone, displace="map")
    check(export.bake_normal_map(light, 128).shape == (128, 128, 3), "and bakes")


def main():
    test_volumes()
    test_picking()
    test_examples()
    print(f"\nAll {_checks} checks passed.")


if __name__ == "__main__":
    main()
