"""glTF export: UVs carried through booleans, normals, a material per part.

    python tests/test_gltf.py
"""
import json
import os
import re
import struct
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from codeshapes import csg, export, parse, solids  # noqa: E402
from codeshapes.__main__ import main as cli  # noqa: E402

_checks = 0


def check(cond, msg):
    global _checks
    _checks += 1
    if not cond:
        print(f"FAIL: {msg}")
        raise SystemExit(1)
    print(f"  ok: {msg}")


def read(name):
    with open(os.path.join(ROOT, "examples", name + ".shape"), encoding="utf-8") as fh:
        return fh.read()


def volume(points, tris):
    a, b, c = points[tris[:, 0]], points[tris[:, 1]], points[tris[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


def load(data):
    """A .glb back as (document, [per primitive: positions, normals, uvs, indices])."""
    magic, version, total = struct.unpack("<4sII", data[:12])
    assert magic == b"glTF" and version == 2 and total == len(data)
    n, kind = struct.unpack("<I4s", data[12:20])
    assert kind == b"JSON"
    doc = json.loads(data[20:20 + n])
    m, kind = struct.unpack("<I4s", data[20 + n:28 + n])
    assert kind == b"BIN\0" and m == doc["buffers"][0]["byteLength"]
    binary = data[28 + n:28 + n + m]

    def array(i):
        acc = doc["accessors"][i]
        view = doc["bufferViews"][acc["bufferView"]]
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[acc["type"]]
        dtype = {5126: "<f4", 5125: "<u4"}[acc["componentType"]]
        out = np.frombuffer(binary, dtype, acc["count"] * width, view["byteOffset"])
        return out.reshape(-1, width) if width > 1 else out

    prims = [(array(p["attributes"]["POSITION"]), array(p["attributes"]["NORMAL"]),
              array(p["attributes"]["TEXCOORD_0"]), array(p["indices"])) for p in doc["meshes"][0]["primitives"]]
    return doc, prims


def test_uvs_through_booleans():
    for name in ("pot", "gear", "fitting", "knob", "housing", "pebble", "column"):
        parts = parse(read(name)).build_parts()
        want = csg.combine(parts)
        points, uvs, tris, owner = csg.combine_textured(parts)
        check(abs(volume(points, tris) - want.volume) <= 1e-6 * want.volume and np.isfinite(uvs).all()
              and uvs.min() >= -1e-6 and uvs.max() <= 1 + 1e-6 and float(np.ptp(uvs, axis=0).min()) > 0.5
              and set(owner.tolist()) <= set(range(len(parts))),
              f"{name}: with UVs the booleans enclose the same volume, and every vertex has a UV in 0..1")
    # a cut face carries the cutter's UVs, and a vertex keeps the UV it had: the gear's flat
    # top is one face, so its UVs must be the same straight-line function of x and y after the cut
    parts = parse(read("gear")).build_parts()
    points, uvs, tris, owner = csg.combine_textured(parts)
    top = np.unique(tris[(owner == 0)][np.all(np.abs(points[tris[owner == 0]][:, :, 2] - points[:, 2].max()) < 1e-7, axis=1)])
    A = np.column_stack([points[top, 0], points[top, 1], np.ones(len(top))])
    fit, *_ = np.linalg.lstsq(A, uvs[top], rcond=None)
    check(len(top) > 20 and float(np.abs(A @ fit - uvs[top]).max()) < 1e-4,
          "gear: across the top face, UVs after the cut are still one flat mapping (new vertices are interpolated)")


def test_normals():
    mesh = export.build(parse("part ball\n  profile\n    move 0, -0.05\n"
                              "    curve x = 0.05 * sin(t * pi)  y = -0.05 * cos(t * pi)\n  revolve\n"))
    points, _uvs, tris, _owner = mesh.textured()
    normals = export.smooth_normals(points, tris)
    out = points[tris] / np.linalg.norm(points[tris], axis=2, keepdims=True)
    check(float(np.abs(np.linalg.norm(normals, axis=2) - 1).max()) < 1e-6 and float((normals * out).sum(axis=2).min()) > 0.99,
          "a ball's normals are unit length and point straight out, across its UV seam too")
    box = export.build(parse("part box\n  profile\n    move 0, 0\n    line 0.1, 0\n    line 0.1, 0.1\n    line 0, 0.1\n"
                             "    close\n  extrude 0.1\n"))
    points, _uvs, tris, _owner = box.textured()
    normals = export.smooth_normals(points, tris)
    flat = np.cross(points[tris][:, 1] - points[tris][:, 0], points[tris][:, 2] - points[tris][:, 0])
    flat /= np.linalg.norm(flat, axis=1, keepdims=True)
    check(float(np.abs(normals - flat[:, None, :]).max()) < 1e-6, "a box's edges stay crisp: every corner has its face's normal")


def test_files():
    for name, combined in (("fitting", True), ("cloth", False)):
        shape = parse(read(name))
        mesh = export.build(shape)
        doc, prims = load(export.gltf_bytes(mesh, colors={"body": (0.8, 0.1, 0.1)}))
        names = [m["name"] for m in doc["materials"]]
        check(doc["asset"]["version"] == "2.0" and names == [n for n in mesh.part_names] and len(prims) == len(names),
              f"{name}: a valid .glb with a primitive and a material for each part ({', '.join(names)})")
        ok = True
        for pos, nrm, uv, idx in prims:
            ok &= len(pos) == len(nrm) == len(uv) and len(idx) % 3 == 0 and int(idx.max()) < len(pos)
            ok &= bool(np.isfinite(pos).all() and np.isfinite(uv).all()) and float(np.abs(np.linalg.norm(nrm, axis=1) - 1).max()) < 1e-4
        check(ok, f"{name}: positions, unit normals and UVs for every vertex; indices in range")
        every = np.vstack([p[0] for p in prims])
        lo, hi = mesh.verts.min(axis=0), mesh.verts.max(axis=0)
        check(np.allclose(every.min(axis=0), [lo[0], lo[2], -hi[1]], atol=1e-6)
              and np.allclose(every.max(axis=0), [hi[0], hi[2], -lo[1]], atol=1e-6),
              f"{name}: metres, Y up (the shape's Z)")
        if combined:
            total = sum(volume(p[0].astype(np.float64), p[3].reshape(-1, 3)) for p in prims)
            want = csg.combine(shape.build_parts()).volume
            check(abs(total - want) < 1e-5 * want and doc["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"][:3] == [0.8, 0.1, 0.1]
                  and doc["materials"][0]["doubleSided"] is False,
                  f"{name}: the triangles face outward and enclose the shape's volume; the colour asked for is used")
        else:
            check(doc["materials"][0]["doubleSided"] is True, f"{name}: open parts are double sided")
    with tempfile.TemporaryDirectory() as work:
        out = os.path.join(work, "pot.glb")
        check(cli(["build", os.path.join(ROOT, "examples", "pot.shape"), "-o", out]) == 0 and os.path.getsize(out) > 10_000,
              "the command line writes .glb")
        check(cli(["build", os.path.join(ROOT, "examples", "pot.shape"), "-o", out, "--scale", "10"]) == 1,
              "and refuses a scale for it (glTF is metres)")


def overlap(uvs, tris, n=384):
    """(texels covered twice, texels covered) with every triangle drawn onto an n x n grid."""
    grid = np.zeros((n, n), np.int32)
    for t in tris:
        p = uvs[t] * n
        lo = np.floor(p.min(axis=0)).astype(int).clip(0, n - 1)
        hi = np.ceil(p.max(axis=0)).astype(int).clip(0, n)
        ys, xs = np.mgrid[lo[1]:hi[1], lo[0]:hi[0]]
        q = np.stack([xs + 0.5, ys + 0.5], axis=-1)
        side = lambda a, b: (b[0] - a[0]) * (q[..., 1] - a[1]) - (b[1] - a[1]) * (q[..., 0] - a[0])
        e = [side(p[0], p[1]), side(p[1], p[2]), side(p[2], p[0])]
        m = 1e-6
        grid[lo[1]:hi[1], lo[0]:hi[0]] += ((e[0] > m) & (e[1] > m) & (e[2] > m)) | ((e[0] < -m) & (e[1] < -m) & (e[2] < -m))
    return int((grid > 1).sum()), int((grid > 0).sum())


def test_seams():
    solid = parse("part tube\n  profile\n    move 0.05, 0\n    line 0.05, 0.1\n  revolve segments 12\n").build()
    uv = solid.uvs                                          # (quads, 4 corners, 2)
    check(float(np.ptp(uv[:, :, 0], axis=1).max()) < 1 / 12 + 1e-6 and abs(float(uv[:, :, 0].max()) - 1.0) < 1e-6,
          "the last face of a full turn runs on to u = 1, instead of stretching back to 0")
    box = parse("part box\n  profile\n    move 0, 0\n    line 0.2, 0\n    line 0.2, 0.1\n    line 0, 0.1\n    close\n"
                "  extrude 0.05\n").build()
    walls = np.ptp(box.verts[box.faces][:, :, 2], axis=1) > 0          # not the two flat ends
    across = np.sort(np.ptp(box.uvs[walls][:, :, 1], axis=1))
    check(np.allclose(across, [1 / 6, 1 / 6, 1 / 3, 1 / 3], atol=1e-6),
          "around a closed outline, each side gets its share of v by its length, the closing side too")
    # a loft round a closed outline: eight sides up to a point
    ring = [(2 * np.cos(k * np.pi / 4), 2 * np.sin(k * np.pi / 4)) for k in range(8)]

    def outline(scale):
        pts = [f"{x * scale:.5f}, {y * scale:.5f}" for x, y in ring]
        return "  profile\n    move " + pts[0] + "\n" + "".join(f"    line {p}\n" for p in pts[1:]) + "    close\n"

    source = "part spire\n" + outline(1) + outline(0.01) + "  loft\n  scale z 1.5\n"
    spire = parse(source).build()
    sides = np.ptp(spire.verts[spire.faces][:, :, 2], axis=1) > 0
    across = np.ptp(spire.uvs[sides][:, :, 1], axis=1)
    check(len(across) == 8 and np.allclose(across, 1 / 8, atol=1e-6),
          "round a lofted outline every side has its share of v, the side that closes it too")
    check(abs(float(spire.uvs[sides][:, :, 1].max()) - 1.0) < 1e-6 and float(spire.uvs[sides][:, :, 1].min()) == 0.0,
          "and v runs from 0 to 1 once round")
    points, uvs, tris, _part, _info = export.build(parse(source), {}).atlas()
    p, t = points[tris], uvs[tris]
    real = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) / 2
    d1, d2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    laid = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    check(bool(np.all(laid[real > 1e-3] > 1e-9)),
          "so every side has room in the atlas: the closing side used to have none, and came out unpainted")


def test_atlas():
    for name in ("pot", "fitting", "gear", "housing", "stone", "cloth"):
        mesh = export.build(parse(read(name)))
        before, _uv, tris_before, _owner = mesh.textured()
        points, uvs, tris, owner, info = mesh.atlas()
        twice, covered = overlap(uvs, tris)
        check(np.allclose(points[tris], before[tris_before]) and float(uvs.min()) >= 0 and float(uvs.max()) <= 1
              and twice == 0 and covered > 0.35 * 384 * 384 and info["fill"] > 0.45,
              f"{name}: one layout for the whole shape: the same surface, inside the square, nothing overlapping, "
              f"{info['fill'] * 100:.0f}% used ({info['charts']} charts)")
    for name, most in (("fitting", 0.01), ("gear", 0.001), ("housing", 0.02)):
        info = export.build(parse(read(name))).atlas()[4]
        check(info["stretch"] <= most, f"{name}: flat and straight-walled surfaces keep their real proportions "
                                       f"({info['stretch'] * 100:.2f}% stretch)")
    for name in ("vase", "stone", "cloth"):
        info = export.build(parse(read(name))).atlas()[4]
        check(info["stretch"] <= 0.05, f"{name}: round surfaces are laid out in strips, or cut by the way they face, "
                                       f"until they lie nearly flat ({info['stretch'] * 100:.1f}% stretch, {info['charts']} charts)")
    ball = export.build(parse("part ball\n  profile\n    move 0, -0.05\n"
                              "    curve x = 0.05 * sin(t * pi)  y = -0.05 * cos(t * pi)\n  revolve\n"))
    points, uvs, tris, _owner, info = ball.atlas()
    twice, _covered = overlap(uvs, tris)
    check(info["stretch"] <= 0.05 and info["charts"] > 1 and twice == 0,
          f"a ball is cut into gores, like a printed globe ({info['charts']} charts, {info['stretch'] * 100:.1f}% stretch)")
    gear = export.build(parse(read("gear")))
    points, uvs, tris, _owner, info = gear.atlas()
    a, b = tris[:, [0, 1, 2]].reshape(-1), tris[:, [1, 2, 0]].reshape(-1)
    ratio = np.linalg.norm(uvs[b] - uvs[a], axis=1) / np.linalg.norm(points[b] - points[a], axis=1)
    check(float(np.ptp(ratio)) < 1e-3 * float(ratio.mean()) and abs(float(ratio.mean()) - info["texels_per_metre"]) < 1e-6 * ratio.mean(),
          "gear: every edge is drawn at the same scale, the one the layout reports")
    doc, prims = load(export.gltf_bytes(gear, uv="surface"))
    check(len(prims) == 2, "the per-surface UVs can still be asked for")


PLATE = """param depth 0.002 0 0.01
part plate
  profile
    move 0, 0
    line 0.2, 0
    line 0.2, 0.1
    line 0, 0.1
    close
  extrude 0.01
  displace depth * sin(x * 60) refine 4
"""


def test_bake():
    shape = parse(PLATE)
    full, low = export.build(shape), export.build(shape, displace="map")
    part = shape.build_parts(displace="map")[0]
    check(len(low.polys) == 6 and len(full.polys) > 1000 and len(part.detail) == 1 and len(part.base.verts) == len(part.solid.verts)
          and float(np.abs(part.solid.verts - part.base.verts).max()) > 1e-4,
          "displace=\"map\" builds a light mesh: the vertices are displaced, the refine is left out, "
          "and the surface before displacing is remembered")
    kept = shape.build_parts(displace="map", refine=2)[0]
    check(len(kept.solid.polygons()) == 6 * 16 and len(kept.base.verts) == len(kept.solid.verts),
          "refine=2 keeps two levels of the refine in the mesh")
    # a tolerance chooses the refine: the ripple is 2 mm deep, so a flat plate is about 2 mm off
    flat = export.build(shape, displace="map", tolerance=0.01)
    check(flat.kept_refine == 0 and len(flat.polys) == 6 and 0.002 <= flat.off_by <= 0.0026,
          f"tolerance 1 cm: no refine is needed; the six-face plate is {flat.off_by * 1000:.2f} mm off, which is the ripple")
    closer = [export.build(shape, displace="map", tolerance=t) for t in (0.002, 0.001, 0.0005)]
    check([m.kept_refine for m in closer] == [2, 3, 4] and all(m.off_by <= t for m, t in zip(closer, (0.002, 0.001, 0.0005))),
          "tighter tolerances keep more: 2 mm keeps 2 levels, 1 mm keeps 3, half a millimetre keeps all 4, "
          "and each mesh is within what was asked (" + ", ".join(f"{m.off_by * 1000:.2f} mm" for m in closer) + ")")
    check(abs(export.off_by(full, low) - flat.off_by) < 1e-12 and export.off_by(full, full) < 1e-12,
          "off_by(): the farthest any vertex of the full mesh is from the light one's surface; nothing against itself")
    try:
        export.build(shape, displace="map", tolerance=0)
        check(False, "a tolerance of zero is refused")
    except Exception as exc:
        check("above zero" in str(exc), "a tolerance of zero is refused, in words")
    moved = parse(PLATE + "  translate z 0.1\n").build_parts(displace="map")[0]
    check(not moved.detail and moved.base is None and len(moved.solid.polygons()) > 1000,
          "a part that is moved after its displace can't be followed, so it is built in full")
    size = 512
    image = export.bake_normal_map(low, size)
    points, uvs, tris, owner, info = low.atlas()
    normals = export.smooth_normals(points, tris)
    frame = export.tangents(points, uvs, tris, normals)
    check(image.shape == (size, size, 3) and float(np.abs(np.linalg.norm(frame[..., :3], axis=-1) - 1).max()) < 1e-9
          and float(np.abs((frame[..., :3] * normals).sum(axis=-1)).max()) < 1e-9 and set(np.unique(frame[..., 3])) <= {-1.0, 1.0},
          "tangents are unit length, at right angles to the normals, with a handedness of +1 or -1")
    rng = np.random.default_rng(3)
    worst, count = 0.0, 0
    for k, t in enumerate(tris):
        n = normals[k, 0]
        if n[2] < 0.99:                                   # the top face only: its normal is known exactly
            continue
        for w in rng.dirichlet((1, 1, 1), 60):
            if w.min() < 0.08:
                continue                                  # stay clear of the chart's edge
            p, uv = w @ points[t], w @ uvs[t]
            texel = image[min(int((1 - uv[1]) * size), size - 1), min(int(uv[0] * size), size - 1)] / 255.0 * 2 - 1
            tangent = frame[k, 0, :3]
            across = np.cross(n, tangent) * frame[k, 0, 3]
            got = texel[0] * tangent + texel[1] * across + texel[2] * n
            want = np.array([-0.002 * 60 * np.cos(p[0] * 60), 0.0, 1.0])
            worst = max(worst, float(np.linalg.norm(got / np.linalg.norm(got) - want / np.linalg.norm(want))))
            count += 1
    check(count > 50 and worst < 0.03,
          f"the baked normals are the displaced surface's own, worked out by hand at {count} places (worst {worst:.4f})")
    flat = export.bake_normal_map(export.build(shape, {"depth": 0}, displace="map"), 64)
    check(bool((flat == (128, 128, 255)).all()), "no displacement bakes to a flat map")
    doc, prims = load(export.gltf_bytes(low, normal_map=image))
    picture = doc["bufferViews"][doc["images"][0]["bufferView"]]
    check(all("TANGENT" in p["attributes"] for p in doc["meshes"][0]["primitives"]) and doc["materials"][0]["normalTexture"] == {"index": 0}
          and doc["images"][0]["mimeType"] == "image/png" and picture["byteLength"] > 1000,
          "the .glb carries the map, tangents, and a material that uses them")
    try:
        export.bake_normal_map(export.build(shape), 64)
        check(False, "baking a mesh with nothing held back is refused")
    except export.ExprError as exc:
        check("nothing to bake" in str(exc), "baking a mesh with nothing held back is refused, and says how")
    with tempfile.TemporaryDirectory() as work:
        src = os.path.join(work, "plate.shape")
        with open(src, "w", encoding="utf-8") as fh:
            fh.write(PLATE)
        out = os.path.join(work, "plate.glb")
        check(cli(["build", src, "-o", out, "--bake", "256"]) == 0 and os.path.getsize(out) > 2000
              and cli(["build", src, "-o", os.path.join(work, "plate.obj"), "--bake"]) == 1,
              "the command line bakes into a .glb, and refuses for other formats")
        import contextlib
        import io
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            ok = cli(["build", src, "-o", out, "--bake", "256", "--tolerance", "0.001"])
        check(ok == 0 and "keeping 3 levels of refine (asked for 1 mm)" in said.getvalue() and "within 0.767 mm" in said.getvalue(),
              "--tolerance 0.001 keeps three levels and says how close the outline is")
        check(cli(["build", src, "-o", out, "--bake", "256", "--tolerance", "0.001", "--refine", "2"]) == 1,
              "--tolerance and --refine together are refused")


def test_rays():
    # rays through the tree of boxes against rays tested on every triangle
    shape = parse("def ball(u, v) = (0.05 * sin(v * pi) * cos(u * tau), 0.05 * sin(v * pi) * sin(u * tau), -0.05 * cos(v * pi))\n"
                  "part ball\n  surface ball around 48 along 24\n")
    mesh = export.build(shape)
    corners = mesh.verts[mesh.triangles()]
    a, e1, e2 = corners[:, 0], corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    rng = np.random.default_rng(11)
    origin = rng.uniform(-0.09, 0.09, (3000, 3))
    direction = rng.normal(size=(3000, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    direction[:50] = [0.0, 0.0, 1.0]                                  # some straight along an axis
    reach = 0.06
    tree = solids.box_tree(corners.min(axis=1), corners.max(axis=1))
    got = export._any_hit(origin, direction, reach, a, e1, e2, tree)
    O, D = origin.astype(np.float32)[:, None, :], direction.astype(np.float32)[:, None, :]
    A, E1, E2 = a.astype(np.float32)[None], e1.astype(np.float32)[None], e2.astype(np.float32)[None]
    P = np.cross(D, E2)
    det = (E1 * P).sum(axis=-1)
    inv = 1.0 / np.where(np.abs(det) > 1e-12, det, 1.0)
    T = O - A
    u = (T * P).sum(axis=-1) * inv
    Q = np.cross(T, E1)
    v = (D * Q).sum(axis=-1) * inv
    far = (E2 * Q).sum(axis=-1) * inv
    want = ((np.abs(det) > 1e-12) & (u >= 0) & (v >= 0) & (u + v <= 1) & (far > 0) & (far < np.float32(reach))).any(axis=1)
    check(np.array_equal(got, want) and 300 < int(want.sum()) < 2700,
          f"3,000 rays against a ball: the tree of boxes finds the same {int(want.sum())} blocked rays as testing every triangle")


POST = """part floor
  profile
    move -0.1, -0.1
    line 0.1, -0.1
    line 0.1, 0.1
    line -0.1, 0.1
    close
  extrude 0.01
part post
  profile
    move -0.02, -0.02
    line 0.02, -0.02
    line 0.02, 0.02
    line -0.02, 0.02
    close
  extrude 0.08
  translate z 0.01
"""


def test_occlusion():
    mesh = export.build(parse(POST))
    size = 96
    image = export.bake_occlusion(mesh, size, rays=24)
    points, uvs, tris, owner, info = mesh.atlas()

    def shade(x, y, z):
        """The map's value at (x, y) on the level face at height z."""
        for t in tris:
            p = points[t]
            if np.abs(p[:, 2] - z).max() > 1e-6:
                continue
            m = np.array([[p[0, 0] - p[2, 0], p[1, 0] - p[2, 0]], [p[0, 1] - p[2, 1], p[1, 1] - p[2, 1]]])
            w0, w1 = np.linalg.solve(m, [x - p[2, 0], y - p[2, 1]])
            w = np.array([w0, w1, 1 - w0 - w1])
            if w.min() >= 0:
                uv = w @ uvs[t]
                return int(image[min(int((1 - uv[1]) * size), size - 1), min(int(uv[0] * size), size - 1), 0])
        raise AssertionError("no such place")

    top, far, near, under = shade(0.0, 0.0, 0.09), shade(0.085, 0.085, 0.01), shade(0.027, 0.0, 0.01), shade(0.0, 0.0, 0.01)
    check(image.shape == (size, size, 3) and top >= 250 and far >= 235 and 60 < near < far - 40 and under < near - 40,
          f"occlusion: the top of a post is fully open ({top}), the floor far from it nearly so ({far}), "
          f"the floor at its foot is half shaded ({near}), and the floor under it is darker still ({under})")
    doc, prims = load(export.gltf_bytes(mesh, occlusion_map=image))
    check(doc["materials"][0]["occlusionTexture"] == {"index": 0} and [i["name"] for i in doc["images"]] == ["occlusion"]
          and "normalTexture" not in doc["materials"][0],
          "the .glb carries the occlusion map, and every material uses it")
    with tempfile.TemporaryDirectory() as work:
        src = os.path.join(work, "post.shape")
        with open(src, "w", encoding="utf-8") as fh:
            fh.write(POST)
        check(cli(["build", src, "-o", os.path.join(work, "post.glb"), "--occlusion", "32"]) == 0
              and cli(["build", src, "-o", os.path.join(work, "post.stl"), "--occlusion"]) == 1,
              "the command line bakes occlusion into a .glb, and refuses for other formats")


LOOKS = """param warm 0.8 0 1
part block
  profile
    move 0, 0
    line 0.1, 0
    line 0.1, 0.1
    line 0, 0.1
    close
  extrude 0.02
  color warm, 0.25, 0.1
  roughness 0.7
  metal 1
part knob
  profile
    move 0.03, 0.03
    line 0.07, 0.03
    line 0.07, 0.07
    line 0.03, 0.07
    close
  extrude 0.03
  translate z 0.02
"""


def test_looks():
    shape = parse(LOOKS)
    part = shape.build_parts({"warm": 0.4})[0]
    check(part.look["color"] == ["warm", "0.25", "0.1"] and part.look["roughness"] == "0.7" and part.look["scope"]["warm"] == 0.4,
          "color, roughness and metal are kept on the part as written, with the slider values to work them out")
    mesh = export.build(shape)
    check(export.look_varies(mesh) == (False, False) and export.bake_look(mesh, 64) == (None, None),
          "plain numbers need no texture")
    doc, _prims = load(export.gltf_bytes(mesh))
    block, knob = (m["pbrMetallicRoughness"] for m in doc["materials"])
    check(np.allclose(block["baseColorFactor"], [0.8, 0.25, 0.1, 1]) and block["roughnessFactor"] == 0.7 and block["metallicFactor"] == 1.0
          and np.allclose(knob["baseColorFactor"][:3], export.DEFAULT_COLOR) and knob["metallicFactor"] == 0.0 and "images" not in doc,
          "they become the part's glTF material; a part that doesn't say keeps the defaults")
    doc, _prims = load(export.gltf_bytes(mesh, colors={"block": (0, 0, 1)}))
    check(doc["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"][:3] == [0.0, 0.0, 1.0], "a colour given to the exporter wins")
    painted = parse(LOOKS.replace("color warm, 0.25, 0.1", "color x * 10, 0.5, 0").replace("roughness 0.7", "roughness y * 10"))
    mesh = export.build(painted)
    check(export.look_varies(mesh) == (True, True), "maths that uses x, y or z changes from place to place")
    size = 128
    tint, wear = export.bake_look(mesh, size)
    points, uvs, tris, owner, _info = mesh.atlas()
    worst_tint = worst_wear = 0.0
    seen = 0
    for t, who in zip(tris, owner):
        p, uv = points[t].mean(axis=0), uvs[t].mean(axis=0)
        row, col = min(int((1 - uv[1]) * size), size - 1), min(int(uv[0] * size), size - 1)
        if who != 0 or abs(p[2] - 0.02) > 1e-6:
            continue                                  # the block's top face: x and y are known there
        linear = (tint[row, col, 0] / 255.0) ** 2.2
        worst_tint = max(worst_tint, abs(linear - min(max(p[0] * 10, 0), 1)))
        worst_wear = max(worst_wear, abs(wear[row, col, 1] / 255.0 - min(max(p[1] * 10, 0), 1)))
        seen += 1
    check(seen >= 2 and worst_tint < 0.06 and worst_wear < 0.05 and int(wear[..., 2].min()) == 0 and int(wear[..., 2].max()) == 255,
          f"the textures hold the maths: red follows x and roughness follows y on the block's top ({seen} places), "
          "metal is 1 on the block and 0 on the knob")
    doc, _prims = load(export.gltf_bytes(mesh, color_map=tint, metal_rough_map=wear))
    surface = doc["materials"][0]["pbrMetallicRoughness"]
    check([i["name"] for i in doc["images"]] == ["color", "metal and roughness"] and surface["baseColorTexture"] == {"index": 0}
          and surface["metallicRoughnessTexture"] == {"index": 1} and surface["baseColorFactor"] == [1.0, 1.0, 1.0, 1.0],
          "and the .glb's materials use them, untinted")
    with tempfile.TemporaryDirectory() as work:
        out = os.path.join(work, "glazed.glb")
        check(cli(["build", os.path.join(ROOT, "examples", "glazed.shape"), "-o", out, "--paint", "128"]) == 0,
              "the command line paints the textures by itself when a shape's looks call for them")
        with open(out, "rb") as fh:
            doc, _prims = load(fh.read())
        check(len(doc["images"]) == 2 and doc["materials"][2]["name"] == "stand", "the glazed pot gets both textures")
        html = os.path.join(work, "glazed.html")
        check(cli(["page", os.path.join(ROOT, "examples", "glazed.shape"), "-o", html]) == 0, "and its page is written")
        with open(html, encoding="utf-8") as fh:
            data = json.loads(re.search(r'id="shape-data">(.*?)</script>', fh.read(), re.S).group(1).replace("<\\/", "</"))
        check(np.allclose(data["colors"]["stand"], [0.8, 0.62, 0.3]) and "pot" in data["colors"], "starting with the colours the shape asks for")


def main():
    test_looks()
    test_occlusion()
    test_rays()
    test_bake()
    test_uvs_through_booleans()
    test_seams()
    test_atlas()
    test_normals()
    test_files()
    print(f"\nAll {_checks} checks passed.")


if __name__ == "__main__":
    main()
