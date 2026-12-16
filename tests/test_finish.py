"""Finishing a part: displace (with refine), distance to another part, relax.

    python tests/test_finish.py

`displace amount [refine k]` moves every vertex along its normal by maths of x, y and z;
`refine k` first splits each face k times (simple subdivision: the shape doesn't change).
In that maths, `distance(other)` is how far the vertex is from a part written above.
`relax n [strength w]` evens the mesh out: n rounds of moving each vertex toward the middle
of its neighbours. The same code runs in the browser (test_browser).
"""
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from codeshapes import language, solids  # noqa: E402

_checks = 0

BOX = """part box
  profile
    move -0.05, -0.05
    line 0.05, -0.05
    line 0.05, 0.05
    line -0.05, 0.05
    close
  extrude 0.1
  translate 0, 0, -0.05
"""
BALL = """def ball(u, v) = (0.05 * sin(v * pi) * cos(u * tau), 0.05 * sin(v * pi) * sin(u * tau), -0.05 * cos(v * pi))
part ball
  surface ball
"""


def check(cond, msg):
    global _checks
    _checks += 1
    if not cond:
        print(f"FAIL: {msg}")
        raise SystemExit(1)
    print(f"  ok: {msg}")


def raises(fn, text):
    try:
        fn()
    except Exception as exc:
        return text.lower() in str(exc).lower()
    return False


def parts(src, **values):
    return language.parse(src).build_parts(values or None)


def solid(src, **values):
    return parts(src, **values)[-1].solid


def volume(s):
    return solids._signed_volume(s) / 6


def radii(s):
    return np.linalg.norm(np.asarray(s.verts, float), axis=1)


def test_normals():
    box = solid(BOX)
    n = solids.vertex_normals(box)
    corner = n[np.argmax(np.asarray(box.verts)[:, 0] + np.asarray(box.verts)[:, 1] + np.asarray(box.verts)[:, 2])]
    check(np.allclose(corner, np.ones(3) / math.sqrt(3), atol=1e-6),
          "a box corner's normal points out along the diagonal (faces weighted by corner angle, as Blender does)")
    ball = solid(BALL)
    v = np.asarray(ball.verts, float)
    cos = (solids.vertex_normals(ball) * v / np.linalg.norm(v, axis=1, keepdims=True)).sum(axis=1)
    check(cos.min() > 0.99, "a ball's normals point away from its centre")


def test_refine():
    box = solid(BOX)
    fine = solids.subdivide(box, 2)
    check(len(fine.polygons()) == 6 * 16 and len(fine.verts) == 6 * 16 + 2,
          "refine 2 splits each face of a box into 16: 96 quads, 98 vertices")
    check(abs(volume(fine) - volume(box)) < 1e-12 and solids.is_closed(fine), "the shape doesn't change and stays closed")
    tagged = solid(BOX.replace("move -0.05, -0.05", "move -0.05, -0.05 as rim"))
    if tagged.tags:
        name, edges = next(iter(tagged.tags.items()))
        check(len(solids.subdivide(tagged, 1).tags[name]) == 2 * len(edges), "named edges are split in two and keep their name")
    check(len(solids.subdivide(tagged, 1).sharp) == 2 * len(tagged.sharp), "sharp edges stay sharp")


def test_displace():
    flat = solid(BOX + "  displace 0.01\n")
    check(abs(np.asarray(flat.verts)[:, 0].max() - (0.05 + 0.01 / math.sqrt(3))) < 1e-6,
          "a constant amount moves each corner out along its normal")
    ball = solid(BALL + "  displace 0.01\n")
    check(np.allclose(radii(ball), 0.06, atol=2e-4), "a ball pushed out 1 cm becomes a 6 cm ball")
    inward = solid(BALL + "  displace -0.01\n")
    check(np.allclose(radii(inward), 0.04, atol=2e-4), "a negative amount moves inward")
    lumpy = solid(BALL + "  displace 0.004 * noise(x * 40, y * 40, z * 40) refine 1\n")
    r = radii(lumpy)
    check(r.std() > 5e-4 and solids.is_closed(lumpy), "noise makes it lumpy and it stays closed")
    by_height = solid(BALL + "  displace 0.01 * max(z, 0) / 0.05\n")
    v = np.asarray(by_height.verts, float)
    top = radii(by_height)[np.argmax(v[:, 2])]
    bottom = radii(by_height)[np.argmin(v[:, 2])]
    check(abs(top - 0.06) < 1e-6 and abs(bottom - 0.05) < 1e-6, "the amount is maths of x, y and z: only the top half grows")
    src = "param bump 0.0 0 0.01\n" + BALL + "  displace bump refine 1\n"
    sh = language.parse(src)
    a, b = sh.build_parts()[0].solid, sh.build_parts({"bump": 0.01})[0].solid
    check(len(a.verts) == len(b.verts) and radii(b).mean() > radii(a).mean() + 0.009, "a slider drives it")


def test_distance():
    src = BOX + BALL.replace("part ball", "part ball") + "  translate 0.2, 0, 0\n  displace -0.01 * clamp(1 - distance(box) / 0.2, 0, 1)\n"
    near = solid(src)
    v = np.asarray(near.verts, float)
    d = np.linalg.norm(v - [0.2, 0, 0], axis=1)
    check(d[np.argmin(v[:, 0])] < d[np.argmax(v[:, 0])] - 0.004,
          "distance(box): the ball is dented on the side facing the box and untouched on the far side")
    measured = solids.distance_to(np.array([[0.15, 0, 0], [0.0, 0.0, 0.05], [0.05, 0.05, 0.1], [0, 0, 0]]), solid(BOX))
    check(np.allclose(measured, [0.1, 0.0, 0.05, 0.05], atol=1e-7),
          "distances are to the surface: out from a side, on a face, above a corner, and from inside (not signed)")
    check(raises(lambda: parts(BALL + "  displace distance(box)\n" + BOX), "no part called 'box' above"),
          "only parts written above can be measured")
    check(raises(lambda: parts(BOX + "  displace distance(box)\n"), "no part called 'box' above"),
          "a part can't measure itself")
    check(raises(lambda: parts(BOX + BALL + "  displace distance(0.1)\n"), "name of a part"),
          "distance takes a part's name")


def test_distance_tree():
    # the search tree gives the same numbers as measuring every triangle
    fine = solid(BALL.replace("surface ball", "surface ball around 64 along 32"))
    tri = solids.triangles_of(fine)
    rng = np.random.default_rng(7)
    points = rng.uniform(-0.08, 0.08, (4000, 3))                  # inside, outside and on both sides of the skin
    check(len(tri) > 3000 and np.array_equal(solids.distance_to(points, fine), solids._distance_to_few(points, tri)),
          f"distance_to through the tree of boxes equals every-triangle measuring, bit for bit ({len(tri)} triangles, 4,000 points)")
    low, high, left, right, first, count, order = solids.box_tree(tri.min(axis=1), tri.max(axis=1))
    leaves = left < 0
    check(sorted(order.tolist()) == list(range(len(tri))) and int(count[leaves].sum()) == len(tri) and int(count[leaves].max()) <= 8
          and all(np.all(tri[order[first[k]:first[k] + count[k]]] >= low[k] - 1e-12) and np.all(tri[order[first[k]:first[k] + count[k]]] <= high[k] + 1e-12)
                  for k in range(len(low))),
          "box_tree: every triangle is in exactly one leaf of 8 or fewer, and every box holds its triangles")
    centre = solids.distance_to(np.zeros((1, 3)), fine)[0]
    check(abs(centre - 0.05) < 2e-4, "from the very centre of a ball, where every triangle is as near as any other: its radius")


def test_signed_distance():
    # the box is 10 cm across, centred on the origin
    points = np.array([[0, 0, 0], [0, 0, 0.04], [0.04, 0, 0], [0.1, 0, 0], [0, 0, 0.15], [0.06, 0.06, 0.06],
                       [0, 0, 0.05], [0.049, 0.049, -0.049]])
    got = solids.signed_distance_to(points, solid(BOX))
    want = [-0.05, -0.01, -0.01, 0.05, 0.1, 0.01 * math.sqrt(3), 0.0, -0.001]
    check(np.allclose(got, want, atol=1e-7),
          "signed distances: minus inside (centre 5 cm deep, 1 cm under a face), plus outside, zero on the surface")
    check(solids.inside(points[[0, 1, 2, 7]], solid(BOX)).all() and not solids.inside(points[[3, 4, 5]], solid(BOX)).any(),
          "inside(): the four points within the box, and not the three outside it")
    donut = solid("def donut(u, v) = ((0.06 + 0.02 * cos(v * tau)) * cos(u * tau), (0.06 + 0.02 * cos(v * tau)) * sin(u * tau), 0.02 * sin(v * tau))\npart d\n  surface donut around 48 along 24\n")
    ring = solids.signed_distance_to(np.array([[0.06, 0, 0], [0, 0, 0], [0.06, 0, 0.03]]), donut)
    check(abs(ring[0] + 0.02) < 5e-4 and abs(ring[1] - 0.04) < 5e-4 and abs(ring[2] - 0.01) < 5e-4,
          "a donut: its tube's middle is 2 cm inside, its hole's centre 4 cm outside")
    src = BOX + BALL.replace("surface ball", "surface ball around 32 along 16") + "  translate 0.05, 0, 0\n  displace 0.005 * clamp(signed_distance(box) / 0.01, -1, 1)\n"
    v = np.asarray(solid(src).verts, float)
    r = np.linalg.norm(v - [0.05, 0, 0], axis=1)
    check(abs(r[np.argmax(v[:, 0])] - 0.055) < 1e-4 and abs(r[np.argmin(v[:, 0])] - 0.045) < 1e-4,
          "in a displace: the half of a ball outside the box swells 5 mm, the half inside sinks 5 mm")
    check(raises(lambda: parts(BALL + "  displace signed_distance(box)\n" + BOX), "no part called 'box' above"),
          "signed_distance to a part that isn't above says so")
    check(raises(lambda: parts(CLOTH + "part b\n  surface ball\n  displace signed_distance(cloth)\n"), "is open, so it has no inside"),
          "signed_distance to an open sheet says it has no inside, and to use distance()")


def test_relax():
    # counts given: with `detail` they'd follow the finished size, which relax changes
    lumpy = BALL.replace("surface ball", "surface ball around 32 along 16") + "  displace 0.004 * noise(x * 150, y * 150, z * 150)\n"
    rough = solid(lumpy)
    smooth = solid(lumpy + "  relax 5\n")
    # the noise alone: each vertex's radius against the same mesh without noise, relaxed alike
    clean = BALL.replace("surface ball", "surface ball around 32 along 16")
    before = float(np.std(radii(rough) - radii(solid(clean))))
    after = float(np.std(radii(smooth) - radii(solid(clean + "  relax 5\n"))))
    check(len(smooth.verts) == len(rough.verts) and after < 0.4 * before,
          f"relax evens the bumps out (same vertices; noise {before * 1000:.2g} mm -> {after * 1000:.2g} mm)")
    check(solids.is_closed(smooth) and volume(smooth) < volume(rough), "it stays closed, and shrinks a little as it smooths")
    held = solid(lumpy + "  relax 5 strength 0\n")
    check(np.allclose(held.verts, rough.verts), "strength 0 holds every vertex still")
    half = solid(lumpy + "  relax 5 strength z > 0\n")
    v0, v1 = np.asarray(rough.verts, float), np.asarray(half.verts, float)
    below = v0[:, 2] < -1e-9
    check(np.allclose(v0[below], v1[below]) and not np.allclose(v0[~below], v1[~below]),
          "the strength is maths of x, y and z (worked out before the first round): only the top half moves")
    # one round by hand: (p + w * sum of neighbours) / (1 + w * count), as Blur Attribute does
    box = solid(BOX)
    one = solids.relax(box, 1, 0.5)
    v = np.asarray(box.verts, float)
    e = solids.mesh_edges(box)
    i = 0
    nbr = [b for a, b in e if a == i] + [a for a, b in e if b == i]
    want = (v[i] + 0.5 * v[nbr].sum(axis=0)) / (1 + 0.5 * len(nbr))
    check(np.allclose(one.verts[i], want, atol=1e-7), "one round is (p + w x the neighbours' sum) / (1 + w x how many)")
    check(raises(lambda: parts(BOX + "  relax\n"), "relax needs how many rounds"), "relax without a count says what it needs")
    # `detail` measures the size before relaxing: a hundred rounds used to shrink the draft
    # it measures to almost nothing, and the mesh then came out with millions of faces
    auto = len(solid(BALL).verts)
    check(len(solid(BALL + "  relax 100\n").verts) == auto and len(solid(BALL + "  relax 1000 keep size\n").verts) == auto,
          f"with `detail` choosing the counts, relaxing doesn't change them ({auto} vertices either way)")
    # keep size: a step in, then the same step back out
    kept, plain = solid(lumpy + "  relax 20 keep size\n"), solid(lumpy + "  relax 20\n")
    check(abs(volume(kept) / volume(rough) - 1) < 0.01 and volume(plain) < 0.8 * volume(rough),
          f"relax 20 keep size: the volume changes by {100 * (volume(kept) / volume(rough) - 1):+.2f}%, "
          f"where plain relax loses {100 * (1 - volume(plain) / volume(rough)):.0f}%")
    def bumps(s):                                    # how far each vertex is from the middle of its neighbours
        v, e = np.asarray(s.verts, float), solids.mesh_edges(s)
        total = np.zeros_like(v)
        np.add.at(total, e[:, 0], v[e[:, 1]])
        np.add.at(total, e[:, 1], v[e[:, 0]])
        return float(np.linalg.norm(total / np.bincount(e.ravel(), minlength=len(v))[:, None] - v, axis=1).mean())
    even = bumps(solid(clean))                       # a ball's own curve, with no noise
    check(bumps(kept) - even < 0.25 * (bumps(rough) - even),
          f"and most of the noise is gone: {100 * (1 - (bumps(kept) - even) / (bumps(rough) - even)):.0f}% of the unevenness the noise added")
    long = solid(lumpy + "  relax 1000 keep size\n")
    check(np.isfinite(np.asarray(long.verts)).all() and 0.85 < volume(long) / volume(rough) < 1.0,
          f"1000 rounds stay stable and never grow ({100 * (volume(long) / volume(rough) - 1):+.1f}% volume)")
    i = 40
    e = solids.mesh_edges(rough)
    v0 = np.asarray(rough.verts, float)
    def evened(v):
        total = np.zeros_like(v)
        np.add.at(total, e[:, 0], v[e[:, 1]])
        np.add.at(total, e[:, 1], v[e[:, 0]])
        return (v + total) / (1 + np.bincount(e.ravel(), minlength=len(v)))[:, None]
    half = v0 + 0.5 * (evened(v0) - v0)
    check(np.allclose(np.asarray(solid(lumpy + "  relax 1 keep size\n").verts)[i], (half - 0.5 * (evened(half) - half))[i], atol=1e-7),
          "one round is half-way to where a plain round would go, then the same half step back out")
    check(np.allclose(solid(lumpy + "  relax 9 strength 0 keep size\n").verts, rough.verts), "strength 0 still holds every vertex")
    check(raises(lambda: parts(BOX + "  relax 3 keep volume\n"), "the only thing relax can keep is `size`"), "keep takes `size` and nothing else")
    check(raises(lambda: parts("part a\n  relax 3\n"), "relax needs something"), "relax before a solid exists")


CLOTH = """def ball(u, v) = (0.05 * sin(v * pi) * cos(u * tau), 0.05 * sin(v * pi) * sin(u * tau), 0.05 - 0.05 * cos(v * pi))
def sheet(u, v) = (-0.13 + 0.26 * u, -0.13 + 0.26 * v, 0.3)
part ball
  surface ball
part cloth
  surface sheet around 40 along 40
"""


TABLE = """def ball(u, v) = (0.03 * sin(v * pi) * cos(u * tau), 0.03 * sin(v * pi) * sin(u * tau), 0.06 + 0.03 * cos(v * pi))
def sheet(u, v) = (0.3 * (u - 0.5), 0.3 * (v - 0.5), 0.2)
part table
  profile
    move -0.08, -0.08
    line 0.08, -0.08
    line 0.08, 0.08
    line -0.08, 0.08
    close
  extrude 0.03
part ball
  surface ball around 24 along 12
part cloth
  surface sheet around 40 along 40
"""


def test_drape():
    hug = solid(CLOTH + "  drape onto ball rounds 0\n")
    v = np.asarray(hug.verts, float)
    centre = np.argmin(np.hypot(v[:, 0], v[:, 1]))
    check(abs(v[centre, 2] - 0.1) < 1e-3 and abs(v[:, 2].min()) < 1e-9,
          "rounds 0: the cloth lies on what is under it, the ball's top or the floor (the ball's lowest point)")
    check(np.allclose(v[:, :2], np.asarray(solid(CLOTH).verts, float)[:, :2]), "x and y never move: only heights change")
    tent = solid(CLOTH + "  drape onto ball rounds 40\n")
    t = np.asarray(tent.verts, float)
    r = np.hypot(t[:, 0], t[:, 1])
    ring = (r > 0.07) & (r < 0.08)
    check(t[ring, 2].mean() > 0.005 and np.all(t[:, 2] >= v[:, 2] - 1e-9),
          "more rounds: a stiffer cloth tents out from the ball, and nothing sinks below what's under it")
    lifted = solid(CLOTH + "  drape onto ball rounds 0 gap 0.01 floor -0.02\n")
    w = np.asarray(lifted.verts, float)
    check(abs(w[centre, 2] - 0.11) < 1e-3 and abs(w[:, 2].min() + 0.02) < 1e-9, "gap lifts it off the ball; floor sets the ground")
    # nothing pokes through: points all over the ball's faces stay under the cloth, by the gap
    ball = parts(CLOTH)[0].solid
    tri = solids.triangles_of(ball)
    weights = np.random.default_rng(0).dirichlet([1, 1, 1], (len(tri), 6))
    on_ball = np.einsum("tsk,tkd->tsd", weights, tri).reshape(-1, 3)
    for rounds, gap in ((0, 0.002), (0, 0.0), (5, 0.002), (40, 0.0)):
        cloth = solid(CLOTH + f"  drape onto ball rounds {rounds} gap {gap}\n")
        clear = float(np.min(solids.tops(on_ball, cloth) - on_ball[:, 2]))
        check(clear >= gap - 1e-6, f"rounds {rounds}, gap {gap}: the ball never shows through the cloth "
                                   f"(closest {clear * 1000:.3f} mm), not even where the cloth leaves its sides")
    v0 = solids.tops(np.array([[0.0, 0.0, 9.0], [0.2, 0.0, 0.0]]), solid(CLOTH.split("part cloth")[0]))
    check(abs(v0[0] - 0.1) < 1e-3 and v0[1] == -np.inf, "tops(): the highest face over a point, or nothing")
    check(raises(lambda: parts(CLOTH + "  drape rounds 3\n"), "drape needs something to lie on"), "drape without onto")
    # several parts: a table 3 cm high with a 6 cm ball on it
    both = TABLE + "  drape onto table, ball rounds 0 gap 0.001 floor 0\n"
    b = np.asarray(solid(both).verts, float)
    mid = np.argmin(np.hypot(b[:, 0], b[:, 1]))
    flat = (np.abs(b[:, 0] - 0.06) < 0.004) & (np.abs(b[:, 1]) < 0.004)
    off = np.abs(b[:, 0]) > 0.1
    check(abs(b[mid, 2] - 0.091) < 1e-6 and np.allclose(b[flat, 2], 0.031) and np.allclose(b[off, 2], 0.0),
          "drape onto table, ball: on the ball's top (9 cm) in the middle, on the table (3 cm) beside it, on the floor past its edge")
    only = np.asarray(solid(TABLE + "  drape onto table rounds 0 gap 0.001 floor 0\n").verts, float)
    check(abs(only[:, 2].max() - 0.031) < 1e-6 and np.all(b[:, 2] >= only[:, 2] - 1e-12), "with the table alone it goes through the ball; adding a part only lifts")
    same = np.asarray(solid(TABLE + "  drape onto ball, table, ball rounds 0 gap 0.001 floor 0\n").verts, float)
    check(np.array_equal(same, b), "the order of the names doesn't matter, nor naming one twice")
    lowest = np.asarray(solid(TABLE + "  drape onto ball, table rounds 0\n").verts, float)
    check(abs(lowest[:, 2].min()) < 1e-9, "with no floor given, the ground is the lowest point of all of them")
    check(raises(lambda: parts(TABLE + "  drape onto table, shelf\n"), "no part called 'shelf' above"), "each name has to be a part above")
    check(raises(lambda: parts(CLOTH + "  drape onto table\n"), "no part called 'table' above"), "drape onto a part that isn't above")


def test_mistakes():
    check(raises(lambda: parts(BOX + "  displace\n"), "displace needs an amount"), "displace without an amount says what it needs")
    check(raises(lambda: parts("part a\n  displace 0.1\n"), "displace needs something"), "displace before a solid exists")
    check(raises(lambda: parts(BOX + "  displace 1 / (x - x)\n"), "not finite"), "maths that blows up is caught")
    check(raises(lambda: parts(BOX + "  displace 0.01 refine 9\n"), "refine"), "refine is capped (6)")


def main():
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            print(name)
            fn()
    print(f"All {_checks} checks passed.")


if __name__ == "__main__":
    main()
