"""Bevels built by the package: volumes worked out by hand, which edges the names pick,
and the examples keeping their shape.

    python tests/test_bevel.py
"""
import math
import os
import sys

import numpy as np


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
    # twelve 5 mm chamfers: 12.5 mm2 along each edge between its corners (800 - 24 x 5 mm in all),
    # and at each of the 8 corners a 5 mm cube cut flat through three of its corners, which keeps a sixth of it
    every = built(BOX + "finish\n  bevel 0.005 segments 1\n")
    check(abs(cm3(every) - (240 - 12.5 * 680 / 1000 - 8 * (5 / 6) * 0.125)) < 1e-3 and len(every.tris) == 44,
          f"chamfering every edge by 5 mm leaves {cm3(every):.4f} cm3: each corner is cut flat, in 44 triangles and no more")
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
    # names: `cap`, and names given with `as`. Chamfers of 2 mm: a strip of 0.5 x 2 x 2 mm2 a metre.
    named = BOX.replace("line 0.1, 0.06\n", "line 0.1, 0.06   as back\n")
    slot = ("part slot subtract\n  profile\n    move 0.09, 0.03\n    line 0.2, 0.03\n    line 0.2, 0.2\n    line 0.09, 0.2\n"
            "    close\n  extrude 0.1\n  translate z -0.03\n")
    hole = ("part hole subtract\n  profile\n    move 0.03, 0.02\n    line 0.05, 0.02\n    line 0.05, 0.04\n"
            "    line 0.03, 0.04\n    close\n  extrude 0.1\n  translate z -0.03\n")
    loss = lambda source, tail: cm3(built(source)) - cm3(built(source + tail))
    capped = loss(BOX, "finish\n  bevel cap 0.002 segments 1\n")
    check(abs(capped - (2 * 0.32 * 0.5 * 0.002 ** 2 - 8 * 0.002 ** 3 / 3) * 1e6) < 1e-4,
          f"bevel cap: the outlines of both flat ends, 0.64 m of chamfer less the 8 corners where two overlap ({capped:.4f} cm3)")
    check(abs(loss(named, "finish\n  bevel back 0.002 segments 1\n") - 0.08) < 1e-4,
          "bevel back: the one upright edge the corner named `as back` traces, 4 cm of chamfer (0.08 cm3)")
    check(abs(loss(named + hole, "finish\n  bevel back 0.002 segments 1\n") - 0.08) < 1e-4
          and abs(loss(BOX + hole, "finish\n  bevel cap 0.002 segments 1\n") - capped) < 1e-4,
          "a hole cut elsewhere changes neither: its rims are not the named edge, nor part of a cap's outline")
    check(abs(loss(named + slot, "finish\n  bevel back 0.002 segments 1\n")) < 1e-9 and not built(named + slot + "finish\n  bevel back 0.002\n").notes,
          "a slot that cuts the named edge away leaves nothing to bevel: the slot's own rims are not picked, and nothing is said")
    check(abs(cm3(built(named + hole)) - cm3(built(named + "  bevel back 0.002 segments 1\n" + hole)) - 0.08) < 1e-4,
          "a part's own bevel can pick by name too, before the booleans")
    half = loss(named + slot.replace("move 0.09, 0.03", "move 0.09, 0.03").replace("extrude 0.1\n  translate z -0.03", "extrude 0.02\n  translate z 0.02"),
                "finish\n  bevel back 0.002 segments 1\n")
    check(abs(half - 0.04) < 1e-4, "a slot through the top half of the named edge leaves the bottom half, and that is bevelled (0.04 cm3)")
    ring = ("part ring\n  profile\n    move 0.02, 0\n    line 0.05, 0\n    line 0.05, 0.01   as edge\n    line 0.02, 0.01\n"
            "    close\n  revolve\n")
    gone = loss(ring, "finish\n  bevel edge 0.002 segments 1\n")
    check(abs(gone - 0.5 * 0.002 ** 2 * 2 * math.pi * (0.05 - 0.002 / 3) * 1e6) < 2e-3,
          f"a named loop on a revolve: a 2 mm chamfer all the way round the outer top edge ({gone:.4f} cm3)")


POCKET = ("part pocket subtract\n  profile\n    move 0.02, 0.01\n    line 0.08, 0.01\n    line 0.08, 0.05\n    line 0.02, 0.05\n"
          "    close\n  extrude 0.03\n  translate z 0.02\n")


def test_corners():
    # a box with every edge and corner rounded to radius r, worked out exactly
    a, b, c, r = 0.1, 0.06, 0.04, 0.005
    true = ((a - 2 * r) * (b - 2 * r) * (c - 2 * r) + 2 * r * ((a - 2 * r) * (b - 2 * r) + (b - 2 * r) * (c - 2 * r) + (a - 2 * r) * (c - 2 * r))
            + math.pi * r * r * (a + b + c - 6 * r) + 4 / 3 * math.pi * r ** 3) * 1e6
    got = [cm3(built(BOX + f"finish\n  bevel 0.005 segments {n}\n")) for n in (2, 4, 16)]
    check(got[0] < got[1] < got[2] < true and true - got[2] < 0.03,
          f"rounding every edge: the more segments, the closer to a truly round-cornered box "
          f"({got[0]:.3f}, {got[1]:.3f}, {got[2]:.3f} cm3 against {true:.3f})")
    result = built(BOX + "finish\n  bevel 0.005 segments 8\n")
    v = result.verts.astype(float)
    near = v[(v < 0.005 - 1e-7).all(axis=1)]                       # the corner at the origin
    off = np.abs(np.linalg.norm(near - 0.005, axis=1) - 0.005)
    check(len(near) == 21 and off.max() < 1e-6 and result.genus == 0,
          f"every point inside a corner's patch is on a ball of the bevel's radius, centred that far in (all {len(near)} of them, within {off.max():.0e} m)")
    edge_on = v[(np.abs(v[:, 0] - 0.005) < 1e-7) & (v[:, 1] < 0.005) & (v[:, 2] < 0.005)]
    check(len(edge_on) == 9, "the patch meets each bar along the bar's own arc: the same 9 points, no seam")
    # inside corners: a pocket 2 cm deep; its floor's 4 corners are filled the same way
    w = 0.004
    filled = cm3(built(BOX + POCKET + f"finish\n  bevel pocket concave {w} segments 1\n")) - cm3(built(BOX + POCKET))
    want = ((w * w / 2) * (2 * (0.06 + 0.04) - 8 * w) + (w * w / 2) * 4 * (0.02 - w) + 4 * (5 / 6) * w ** 3) * 1e6
    check(abs(filled - want) < 1e-4, f"a pocket's inside edges filled with a 4 mm chamfer add {filled:.4f} cm3: strips along the edges and a flat-cut cube in each floor corner")
    both = built(BOX + POCKET + "finish\n  bevel 0.003 segments 3\n")
    check(both.genus == 0 and not both.notes, "inside and outside corners together still make one closed solid")
    # a pocket's rim: its corners are filled first, so the rim's bevel goes round each filling
    for n in (1, 5):
        rim = built(BOX + POCKET + f"finish\n  bevel 0.004 segments {n}\n")
        v = rim.verts.astype(float)
        lip = v[(v[:, 2] > 0.04 - 1e-7) & (v[:, 0] > 0.015) & (v[:, 0] < 0.085) & (v[:, 1] > 0.005) & (v[:, 1] < 0.055)]
        # the top face's inner outline is the pocket's, 4 mm further out, with its corners rounded to 8 mm
        inner = np.maximum(np.abs(lip[:, 0] - 0.05) - 0.03 + 0.004, 0) ** 2 + np.maximum(np.abs(lip[:, 1] - 0.03) - 0.02 + 0.004, 0) ** 2
        check(rim.genus == 0 and len(lip) >= 8 and np.abs(np.sqrt(inner) - 0.008).max() < (0.0035 if n == 1 else 2e-4)
              and np.allclose(np.sort(lip[:, 0] - 0.05), np.sort(0.05 - lip[:, 0]), atol=1e-7),
              f"a pocket bevelled all over, {n} segment{'s' if n > 1 else ''}: the top face's inner outline is the pocket's, "
              f"4 mm out, going round each corner ({len(lip)} points, the same on both sides)")
    named = BOX.replace("line 0.1, 0.06\n", "line 0.1, 0.06   as back\n") + "finish\n  bevel back 0.01 segments 6\n"
    check(abs(cm3(built(named + "  bevel cap top 0.003 segments 1\n")) - cm3(built(named + "  bevel top 0.003 segments 1\n"))) < 1e-9,
          "`cap` goes by the flat end's plane: after an upright is rounded, its outline follows the round, as `top` does")
    # bars that follow one another are one mitred tool: a square hole's rim, 2 mm chamfer. What goes
    # is what lies between the hole and a pyramid's stump that is 2 mm wider all round at the top.
    hole = ("part hole subtract\n  profile\n    move 0.03, 0.02\n    line 0.05, 0.02\n    line 0.05, 0.04\n"
            "    line 0.03, 0.04\n    close\n  extrude 0.1\n  translate z -0.03\n")
    w = 0.002
    stump = (w / 3 * ((0.02 + 2 * w) ** 2 + 0.02 ** 2 + (0.02 + 2 * w) * 0.02) - 0.02 ** 2 * w) * 1e6
    rimmed = cm3(built(BOX + hole)) - cm3(built(BOX + hole + "finish\n  bevel cut top 0.002 segments 1\n"))
    check(abs(rimmed - stump) < 1e-5, f"a square hole's top rim chamfered: the four cuts meet at true mitres in its corners ({rimmed:.6f} cm3)")
    pocketed = built(BOX + POCKET + "finish\n  bevel 0.004 segments 1\n")
    check(len(pocketed.tris) == 100, "a box with a pocket, chamfered all over, comes out in 100 triangles: no slivers where tools meet")
    # a straight edge that a boolean has cut into pieces is still one edge to a bevel
    notch = ("part notch subtract\n  profile\n    move 0.04, 0.05\n    line 0.06, 0.05\n    line 0.06, 0.07\n    line 0.04, 0.07\n"
             "    close\n  extrude 0.01\n  translate z -0.005\n")
    whole = cm3(built(BOX)) - cm3(built(BOX + "finish\n  bevel top 0.004 segments 1\n"))
    split = cm3(built(BOX + notch)) - cm3(built(BOX + notch + "finish\n  bevel top 0.004 segments 1\n"))
    check(abs(whole - split) < 1e-6, "a notch low on one side splits the faces above it, and the top's bevel is the same to the last digit shown")
    # where there is no room for a corner piece the three cuts cross, as before
    thin = built(BOX.replace("extrude 0.04", "extrude 0.005") + "finish\n  bevel 0.003 segments 2\n")
    check(thin.genus == 0 and thin.volume > 0, "a plate too thin for corner pieces (5 mm, 3 mm bevels) is still bevelled, with the cuts crossing")
    # a corner where only two picked edges meet is a mitre, not a patch
    top = built(BOX + "finish\n  bevel top 0.004 segments 1\n")
    check(abs(cm3(top) - (240 - (320 * 8 - 4 * 4 ** 3 / 3) / 1000)) < 1e-3,
          "a corner where only two picked edges meet stays a plain mitre: the same volume as two chamfers crossing")
    mesh = export.build(parse(BOX + "finish\n  bevel 0.005 segments 4\n"))
    info = mesh.atlas()[4]
    check(info["stretch"] < 0.02, f"the UV layout takes the corner pieces in its stride ({info['stretch'] * 100:.1f}% stretch)")


def slope(degrees, lift):
    """A big slab, tilted both ways and taken off the top: what is left has a sloping top face."""
    return ("part slope subtract\n  profile\n    move -0.3, -0.3\n    line 0.3, -0.3\n    line 0.3, 0.3\n    line -0.3, 0.3\n    close\n"
            f"  extrude 0.2\n  rotate y {degrees}\n  rotate x {degrees / 2}\n  translate z {lift}\n")


def diamond(mode):
    """A square bar set cornerwise into the box's long side, stopping short of top and bottom:
    taken away it leaves a V groove with two flat ends, added it leaves a ridge with two."""
    return (f"part notch {mode}\n  profile\n    move 0.06, 0\n    line 0.05, 0.01\n    line 0.04, 0\n    line 0.05, -0.01\n    close\n"
            "  extrude 0.015\n  translate z 0.005\n")


def area(result):
    v = result.verts.astype(float)
    return 0.5 * float(np.linalg.norm(np.cross(v[result.tris[:, 1]] - v[result.tris[:, 0]], v[result.tris[:, 2]] - v[result.tris[:, 0]]), axis=1).sum())


def test_ends():
    # an edge that stops at a sloping face: its bevel stops on that face's plane. A chamfer
    # then takes (or adds) a three-sided prism cut off on the slant, whose volume is its
    # cross-section times its height under the middle of the cross-section.
    w = 0.004
    for degrees in (8, -8):
        named = BOX.replace("line 0.1, 0.06\n", "line 0.1, 0.06   as back\n") + slope(degrees, 0.02)
        plain = built(named)
        top = plain.verts.astype(float)
        top = top[top[:, 2] > 1e-6]
        fit = np.linalg.lstsq(np.c_[np.ones(len(top)), top[:, :2]], top[:, 2], rcond=None)[0]
        want = w * w / 2 * float(fit @ [1, 0.1 - w / 3, 0.06 - w / 3]) * 1e6
        got = cm3(plain) - cm3(built(named + f"finish\n  bevel back {w} segments 1\n"))
        check(abs(got - want) < 1e-6, f"an upright that ends at a top sloping {degrees} degrees: its chamfer ends on the slope, "
              f"taking {got:.6f} cm3 (worked out: {want:.6f})")
        ell = ELL + slope(degrees / 2, 0.015)
        plain = built(ell)
        top = plain.verts.astype(float)
        top = top[top[:, 2] > 1e-6]
        fit = np.linalg.lstsq(np.c_[np.ones(len(top)), top[:, :2]], top[:, 2], rcond=None)[0]
        want = w * w / 2 * float(fit @ [1, 0.04 + w / 3, 0.04 + w / 3]) * 1e6
        filled = built(ell + f"finish\n  bevel vertical concave {w} segments 1\n")
        check(abs(cm3(filled) - cm3(plain) - want) < 1e-5 and filled.genus == 0,
              f"an inside upright under the same kind of slope: its filling ends flush in the slope ({cm3(filled) - cm3(plain):.6f} cm3, worked out {want:.6f})")
        every = built(ell + f"finish\n  bevel {w} segments 3\n")
        check(every.genus == 0 and not every.notes and area(every) < area(plain),
              "and with every edge bevelled, the rim goes round the filling's end: one closed solid, with less surface than before")
    # a groove that stops short: the edge between its side and its flat end runs out to a
    # point at the rim, where there is no room for a filling. It fades to nothing there.
    w = 0.002
    tips = np.array([(0.04, 0, 0.02), (0.06, 0, 0.02), (0.04, 0, 0.005), (0.06, 0, 0.005)])
    reach = lambda result: max(float(np.linalg.norm(result.verts.astype(float) - tip, axis=1).min()) for tip in tips)
    plain = built(BOX + diamond("subtract"))
    for n in (1, 3):
        inside = built(BOX + diamond("subtract") + f"finish\n  bevel concave {w} segments {n}\n")
        v = inside.verts.astype(float)
        check(inside.genus == 0 and reach(inside) < 1e-7 and float(v[:, 1].min()) > -1e-9 and 0 < cm3(inside) - cm3(plain) < 0.2,
              f"a groove's inside edges filled, {n} segment{'s' if n > 1 else ''}: at the rim the filling has faded to nothing, "
              f"so the rim's corners are where they were and nothing stands proud of the side ({cm3(inside) - cm3(plain):.4f} cm3 added)")
        outside = built(BOX + diamond("subtract") + f"finish\n  bevel notch convex {w} segments {n}\n")
        v = outside.verts.astype(float)
        near = v[(v[:, 0] > 0.03) & (v[:, 0] < 0.07) & (v[:, 1] < 0.03)]
        check(outside.genus == 0 and near[:, 2].min() > 0.005 - w - 1e-6 and near[:, 2].max() < 0.02 + w + 1e-6,
              f"its rim cut, {n} segment{'s' if n > 1 else ''}: the cut along each side stops at the groove's end, "
              f"and the end's own cut is all there is beyond it")
        every = built(BOX + diamond("subtract") + f"finish\n  bevel {w} segments {n}\n")
        check(every.genus == 0 and not every.notes and area(every) < area(plain) and float(every.verts[:, 1].min()) > -1e-9,
              "inside and out together: one closed solid, less surface than before")
    # the same bar added is a ridge: now it is the cut along its end's edge that has no room
    plain = built(BOX + diamond("add"))
    for n in (1, 3):
        ridge = built(BOX + diamond("add") + f"finish\n  bevel notch convex {w} segments {n}\n")
        v = ridge.verts.astype(float)
        dug = ((v > 1e-7) & (v < np.array([0.1, 0.06, 0.04]) - 1e-7)).all(axis=1)
        check(ridge.genus == 0 and reach(ridge) < 1e-7 and not dug.any() and cm3(ridge) < cm3(plain),
              f"a ridge's outside edges cut, {n} segment{'s' if n > 1 else ''}: where its end meets the side the cut has faded to nothing, "
              "and no cut reaches into the box behind it")
        every = built(BOX + diamond("add") + f"finish\n  bevel {w} segments {n}\n")
        check(every.genus == 0 and not every.notes and area(every) < area(plain), "inside and out together: one closed solid, less surface than before")
    # the knob's grip flutes are 1.2 mm grooves that run out at both ends
    with open(os.path.join(ROOT, "examples", "knob.shape"), encoding="utf-8") as fh:
        knob = fh.read()
    plain = built(knob)
    for pick, sign in (("convex", -1), ("concave", 1), ("", -1)):
        got = built(knob + f"finish\n  bevel {pick} 0.0003 segments 2\n")
        check(got.genus == 0 and not got.notes and area(got) < area(plain) and (got.volume - plain.volume) * sign > 0,
              f"knob, {pick or 'every'} edge{'s' if pick else ''}: 18 flutes bevelled to their ends, one closed solid, less surface "
              f"({area(plain) * 1e4:.2f} to {area(got) * 1e4:.2f} cm2)")


TRI = "part tri\n  profile\n    move 0, 0\n    line 0.08, 0\n    line 0.04, 0.0693\n    close\n  extrude 0.03\n"
KITE = "part kite\n  profile\n    move 0, 0\n    line 0.09, 0.01\n    line 0.07, 0.07\n    line 0.02, 0.05\n    close\n  extrude 0.03\n"
SLOPED = "part block\n  profile\n    move 0, 0\n    line 0.08, 0\n    line 0.08, 0.06\n    line 0, 0.06\n    close\n  extrude 0.04 taper 0.6\n"
WEDGE = "part wedge\n  profile\n    move 0, 0\n    line 0.08, 0\n    line 0.06, 0.05\n    close\n  extrude 0.04 taper 0.7\n"
TRI_POCKET = "part pocket subtract\n  profile\n    move 0.02, 0.01\n    line 0.08, 0.015\n    line 0.045, 0.05\n    close\n  extrude 0.1\n  translate z 0.02\n"


def sharpest(result):
    """The most the surface turns across any one edge, in degrees, leaving out slivers (whose
    direction is no better than the last digit of their corners)."""
    v = result.verts.astype(float)
    t = result.tris
    edges = bevel.find_edges(v, t, result.part_of_tri)
    size = 0.5 * np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1)
    longest = np.max([np.linalg.norm(v[t[:, a]] - v[t[:, (a + 1) % 3]], axis=1) for a in range(3)], axis=0)
    good = size / np.maximum(longest ** 2, 1e-30) > 1e-4
    return float(edges["turn"][good[edges["t1"]] & good[edges["t2"]]].max())


def chamfered_by_hand(plain, w):
    """`plain` (a shape with flat faces, every corner an outside one where three edges meet)
    with every edge chamfered and every corner cut flat, made a different way: a plane sliced
    off along each edge, a `w` from it on both faces, and one off each corner, through the
    three points that are a `w` from both edges of a face."""
    import manifold3d
    points = plain.verts.astype(np.float64)
    edges = bevel.find_edges(points, plain.tris, plain.part_of_tri)
    sharp = np.nonzero(edges["turn"] > 30)[0]
    solid = manifold3d.Manifold(manifold3d.Mesh(vert_properties=np.ascontiguousarray(plain.verts, np.float32),
                                                tri_verts=np.ascontiguousarray(plain.tris, np.uint32)))
    inside = points.mean(axis=0)

    def sliced(solid, on, normal):
        if float(np.dot(inside - on, normal)) < 0:
            normal = -normal
        return solid.trim_by_plane(tuple(float(x) for x in normal), float(np.dot(on, normal)))
    at = {}
    for k in sharp:
        along = edges["along"][k]
        d1 = np.cross(edges["n1"][k], along)
        solid = sliced(solid, points[edges["a"][k]] + w * d1, bevel._unit(edges["n1"][k] + edges["n2"][k]))
        at.setdefault(int(edges["a"][k]), []).append(along)
        at.setdefault(int(edges["b"][k]), []).append(-along)
    for vertex, away in at.items():
        assert len(away) == 3
        on = []
        for i, j in ((0, 1), (0, 2), (1, 2)):
            sine = math.sqrt(1 - float(np.dot(away[i], away[j])) ** 2)
            on.append(points[vertex] + (w / sine) * (away[i] + away[j]))
        solid = sliced(solid, on[0], bevel._unit(np.cross(on[1] - on[0], on[2] - on[0])))
    return solid.volume()


def test_any_corner():
    # corners that are not square: three edges at any angles, as long as each pair shares a face
    w = 0.004
    for name, source in (("a three-sided block (60 degree corners)", TRI), ("a kite (no two corners alike)", KITE),
                         ("a block with sloping sides", SLOPED), ("a wedge with a 40 degree corner", WEDGE)):
        plain = built(source)
        flat = built(source + f"finish\n  bevel {w} segments 1\n")
        want = chamfered_by_hand(plain, w)
        corners = len({tuple(p) for p in np.round(plain.verts.astype(float), 6)})
        check(abs(flat.volume - want) < 2e-7 * want and flat.genus == 0 and len(flat.tris) == 2 * (len(flat.verts) - 2),
              f"{name}, chamfered all over: each of its {corners} corners is cut flat, through the three points a width from "
              f"two edges; the volume is what slicing those planes off by hand leaves ({flat.volume * 1e6:.5f} cm3)")
        volumes = [built(source + f"finish\n  bevel {w} segments {n}\n").volume for n in (1, 2, 4, 8)]
        check(all(a < b for a, b in zip(volumes, volumes[1:])) and volumes[3] - volumes[2] < 0.3 * (volumes[2] - volumes[1]),
              f"{name}, rounded: more segments take less off, and less each time ({', '.join(f'{x * 1e6:.4f}' for x in volumes)} cm3)")
        fine = built(source + f"finish\n  bevel {w} segments 8\n")
        step = max(float(bevel.find_edges(plain.verts.astype(float), plain.tris, plain.part_of_tri)["turn"].max()) / 8, 90 / 8)
        check(fine.genus == 0 and not fine.notes and sharpest(fine) < 2 * step,
              f"{name}, 8 segments: no crease left anywhere; the surface turns at most {sharpest(fine):.1f} degrees across an edge "
              f"(its bars turn {step:.1f} a step)")
    # the patch's borders are the bars' own arcs. The upright at the three-sided block's 60
    # degree corner has a tighter round than the base's edges: its sides touch the faces a
    # width from the edge, so its radius is the width times the tangent of half the corner's angle.
    fine = built(TRI + f"finish\n  bevel {w} segments 6\n")
    v = fine.verts.astype(float)
    half = 0.5 * math.atan2(0.0693, 0.04)                       # half the corner's angle (all but 30 degrees)
    radius = w * math.tan(half)
    from_axis = np.linalg.norm(v[:, :2] - np.array([w, radius]), axis=1)
    near = (np.linalg.norm(v[:, :2], axis=1) < 0.01) & (v[:, 2] < 0.01)
    on_bar = near & (np.abs(v[:, 2] - w) < 1e-7)
    check(int(on_bar.sum()) == 7 and np.abs(from_axis[on_bar] - radius).max() < 1e-8,
          f"where the upright's bar meets its corner's patch, the border's 7 points are on the bar's own round "
          f"({radius * 1000:.2f} mm, against {w * 1000:.0f} mm for the base's edges) and square to the edge")
    # inside corners the same way: a three-sided pocket's floor
    plain = built(BOX + TRI_POCKET)
    filled = built(BOX + TRI_POCKET + "finish\n  bevel pocket concave 0.003 segments 4\n")
    every = built(BOX + TRI_POCKET + "finish\n  bevel 0.003 segments 4\n")
    check(filled.genus == 0 and filled.volume > plain.volume and area(filled) < area(plain) and sharpest(filled) < 91,
          "a three-sided pocket's inside edges filled: a patch in each of the floor's corners")
    check(every.genus == 0 and not every.notes and area(every) < area(filled),
          "and with its rim bevelled too, the rim goes round each filling")
    # an edge too short for the pieces at its two ends gets none, and the cuts cross there
    short = built(TRI.replace("extrude 0.03", "extrude 0.006") + "finish\n  bevel 0.004 segments 2\n")
    check(short.genus == 0 and short.volume > 0, "a plate too thin for corner pieces is still bevelled, with the cuts crossing")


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
    test_corners()
    test_ends()
    test_any_corner()
    test_examples()
    print(f"\nAll {_checks} checks passed.")


if __name__ == "__main__":
    main()
