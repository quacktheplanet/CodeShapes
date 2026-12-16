"""A built shape as one mesh, and as files other programs open.

    from codeshapes import parse, export
    mesh = export.build(parse(source), {"height": 0.4})
    mesh.verts, mesh.polys, mesh.part_of_poly, mesh.part_names
    export.write(mesh, "knob.obj")          # or .stl, or .glb

`build` does what the live page does. When a part cuts another (subtract, intersect), every
part is combined with Manifold into one closed solid. When no part cuts, the parts are kept as
they are, side by side, so open parts such as a draped sheet survive.

Shapes are written in metres. OBJ files keep metres and faces (quads and n-gons); STL files
are triangles, in millimetres by default, because that is what slicers expect. glTF files
(.glb) are triangles in metres with normals, UVs and a material per part: the format game
engines, web viewers and most 3D programs read.
"""

from __future__ import annotations

import json
import math
import os
import struct

import numpy as np

from . import csg, solids
from .expr import ExprError


class Mesh:
    """Vertices, faces, and which part each face came from."""

    def __init__(self, verts, polys, part_of_poly, part_names, combined, notes=(), parts=None):
        self.verts = np.asarray(verts, np.float64).reshape(-1, 3)
        self.polys = [tuple(int(i) for i in p) for p in polys]
        self.part_of_poly = [int(w) for w in part_of_poly]
        self.part_names = list(part_names)
        self.combined = combined            # True when Manifold made one solid of the parts
        self.notes = list(notes)            # [(severity, message)] from the booleans
        self._parts = parts                 # what it was built from, for `textured()`
        self._textured = None

    def triangles(self):
        """(m, 3) vertex indices: every face triangulated."""
        tris = []
        for poly in self.polys:
            tris.extend(solids.triangulate(self.verts, list(poly)))
        return np.asarray(tris, np.int64).reshape(-1, 3)

    def textured(self):
        """The same surface as triangles with a UV on every vertex: (points (n, 3), uvs (n, 2),
        tris (m, 3), part_of_tri (m,)). A point is repeated where its UVs differ (a seam, or an
        edge between two surfaces). UVs go through booleans: a cut face carries the cutter's."""
        if self._textured is None:
            if self._parts is None:
                raise ExprError("this mesh wasn't made by export.build, so its UVs aren't known")
            if self.combined:
                self._textured = csg.combine_textured(self._parts)
            else:
                points, uvs, tris, owner, start = [], [], [], [], 0
                for k, part in enumerate(self._parts):
                    props, t, _from, _to = csg.textured(part)
                    points.append(props[:, :3]); uvs.append(props[:, 3:5])
                    tris.append(t.astype(np.int64) + start); owner += [k] * len(t)
                    start += len(props)
                self._textured = (np.vstack(points).astype(np.float64), np.vstack(uvs).astype(np.float64),
                                  np.vstack(tris), np.asarray(owner, np.int64))
        return self._textured

    def __repr__(self):
        return f"Mesh({len(self.verts)} verts, {len(self.polys)} faces, {len(self.part_names)} parts)"


def build(shape, values=None):
    """The shape at these slider values, as one Mesh. Raises ExprError (CsgError for a boolean
    that can't be done) worded for whoever wrote the shape."""
    parts = [p for p in shape.build_parts(values) if not p.solid.empty]
    names = [p.name for p in parts]
    if any(p.mode != "add" for p in parts):
        result = csg.combine(parts)
        polys, owners = csg.polygons(result)
        return Mesh(result.verts, polys, owners, names, True, result.notes, parts)
    verts, polys, owners, start = [], [], [], 0
    for k, part in enumerate(parts):
        v = np.asarray(part.solid.verts, np.float64)
        verts.append(v)
        for poly in part.solid.polygons():
            polys.append([start + int(i) for i in poly])
            owners.append(k)
        start += len(v)
    return Mesh(np.vstack(verts) if verts else np.zeros((0, 3)), polys, owners, names, False, (), parts)


def obj_text(mesh, y_up=True):
    """Wavefront OBJ: one object per part, faces kept as quads and n-gons, metres. Y up by
    default, which is what OBJ readers expect; shapes themselves are written Z up."""
    v = mesh.verts
    if y_up:
        v = np.stack([v[:, 0], v[:, 2], -v[:, 1]], axis=1)
    lines = ["# Code Shapes, metres" + (", Y up" if y_up else ", Z up")]
    lines += [f"v {x:.6g} {y:.6g} {z:.6g}" for x, y, z in v]
    for who in sorted(set(mesh.part_of_poly)):
        lines.append(f"o {mesh.part_names[who] if 0 <= who < len(mesh.part_names) else 'shape'}")
        lines += ["f " + " ".join(str(i + 1) for i in poly)
                  for poly, w in zip(mesh.polys, mesh.part_of_poly) if w == who]
    return "\n".join(lines) + "\n"


def stl_bytes(mesh, scale=1000.0):
    """Binary STL: triangles, Z up, scaled (millimetres by default)."""
    tris = mesh.triangles()
    p = mesh.verts[tris] * float(scale)                     # (m, 3 corners, 3)
    normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    length = np.linalg.norm(normal, axis=1, keepdims=True)
    normal = np.divide(normal, length, out=np.zeros_like(normal), where=length > 0)
    record = np.zeros(len(tris), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    record["n"], record["v"] = normal, p
    return b"Code Shapes".ljust(80, b" ") + struct.pack("<I", len(tris)) + record.tobytes()


SMOOTH_ANGLE = 30.0        # glTF normals: faces meeting at less than this shade as one surface
DEFAULT_COLOR = (0.72, 0.7, 0.66)


def smooth_normals(points, tris, angle=SMOOTH_ANGLE):
    """A normal for every triangle corner, (m, 3, 3). Around each point, a corner's normal is
    the area-weighted average of the faces there that turn less than `angle` degrees from its
    own, so curved surfaces shade smooth and real edges stay crisp. Points that coincide count
    as one, so a UV seam doesn't show."""
    p = points[tris]
    face = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])               # length = twice the area
    length = np.linalg.norm(face, axis=1, keepdims=True)
    unit = np.divide(face, length, out=np.zeros_like(face), where=length > 0)
    _same, where = np.unique(np.round(points, 7), axis=0, return_inverse=True)
    place = where.reshape(-1)[tris]                                      # (m, 3) welded point ids
    around = {}                                                          # point -> its corners
    for t in range(len(tris)):
        for c in range(3):
            around.setdefault(int(place[t, c]), []).append((t, c))
    limit = math.cos(math.radians(angle))
    out = np.zeros((len(tris), 3, 3))
    for corners in around.values():
        f = np.fromiter((t for t, _c in corners), np.int64, len(corners))
        near = unit[f] @ unit[f].T >= limit                             # which faces count for which
        summed = near.astype(np.float64) @ face[f]
        norm = np.linalg.norm(summed, axis=1, keepdims=True)
        summed = np.divide(summed, norm, out=unit[f].copy(), where=norm > 0)
        for row, (t, c) in enumerate(corners):
            out[t, c] = summed[row]
    return out


def gltf_bytes(mesh, colors=None, color=DEFAULT_COLOR, roughness=0.45, metalness=0.0):
    """Binary glTF 2.0 (.glb): one mesh, a primitive and a material per part, with positions,
    normals and UVs. Metres, Y up (glTF's convention; shapes are written Z up). `colors` is
    {part name: (r, g, b)}, linear 0-1; other parts get `color`."""
    points, uvs, tris, owner = mesh.textured()
    normals = smooth_normals(points, tris)
    y_up = lambda a: np.stack([a[..., 0], a[..., 2], -a[..., 1]], axis=-1)
    chunks, views, accessors, primitives, materials = [], [], [], [], []
    offset = 0

    def add(array, kind, target, bounds=False):
        nonlocal offset
        data = np.ascontiguousarray(array).tobytes()
        pad = (-len(data)) % 4
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(data), "target": target})
        entry = {"bufferView": len(views) - 1, "componentType": 5126 if array.dtype == np.float32 else 5125,
                 "count": len(array), "type": kind}
        if bounds:
            entry["min"], entry["max"] = array.min(axis=0).tolist(), array.max(axis=0).tolist()
        accessors.append(entry)
        chunks.append(data + b"\0" * pad)
        offset += len(data) + pad
        return len(accessors) - 1

    for who in sorted(set(owner.tolist())):
        mine = tris[owner == who]
        n = normals[owner == who]
        # a glTF vertex is a point, a UV and a normal: split where the normal differs
        keys = np.concatenate([mine.reshape(-1, 1).astype(np.float64), np.round(n.reshape(-1, 3), 5)], axis=1)
        _unique, first, index = np.unique(keys, axis=0, return_index=True, return_inverse=True)
        source = mine.reshape(-1)[first]
        name = mesh.part_names[who] if 0 <= who < len(mesh.part_names) else "shape"
        rgb = (colors or {}).get(name, color)
        materials.append({"name": name, "doubleSided": not mesh.combined,
                          "pbrMetallicRoughness": {"baseColorFactor": [float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0],
                                                   "roughnessFactor": float(roughness), "metallicFactor": float(metalness)}})
        texcoord = uvs[source].copy()
        texcoord[:, 1] = 1.0 - texcoord[:, 1]                           # glTF's V runs down the image
        primitives.append({"attributes": {
            "POSITION": add(y_up(points[source]).astype(np.float32), "VEC3", 34962, bounds=True),
            "NORMAL": add(y_up(n.reshape(-1, 3)[first]).astype(np.float32), "VEC3", 34962),
            "TEXCOORD_0": add(texcoord.astype(np.float32), "VEC2", 34962)},
            "indices": add(index.reshape(-1).astype(np.uint32), "SCALAR", 34963),
            "material": len(materials) - 1})
    document = {"asset": {"version": "2.0", "generator": "Code Shapes"}, "scene": 0, "scenes": [{"nodes": [0]}],
                "nodes": [{"mesh": 0, "name": "shape"}], "meshes": [{"name": "shape", "primitives": primitives}],
                "materials": materials, "accessors": accessors, "bufferViews": views,
                "buffers": [{"byteLength": offset}]}
    text = json.dumps(document, separators=(",", ":")).encode("utf-8")
    text += b" " * ((-len(text)) % 4)
    binary = b"".join(chunks)
    return (struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(text) + 8 + len(binary))
            + struct.pack("<I4s", len(text), b"JSON") + text + struct.pack("<I4s", len(binary), b"BIN\0") + binary)


def write(mesh, path, scale=None, colors=None):
    """Write the mesh to `path`; the ending picks the format (.obj, .stl or .glb). `scale`
    multiplies every coordinate: 1 for OBJ and 1000 for STL unless given (glTF is always
    metres). `colors` is {part name: (r, g, b)} for glTF. Returns the unit written."""
    ending = os.path.splitext(str(path))[1].lower()
    if ending == ".obj":
        if scale not in (None, 1, 1.0):
            mesh = Mesh(mesh.verts * float(scale), mesh.polys, mesh.part_of_poly, mesh.part_names, mesh.combined)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(obj_text(mesh))
        return "metres" if scale in (None, 1, 1.0) else f"metres × {scale:g}"
    if ending == ".stl":
        with open(path, "wb") as fh:
            fh.write(stl_bytes(mesh, 1000.0 if scale is None else scale))
        return "millimetres" if scale in (None, 1000, 1000.0) else f"metres × {scale:g}"
    if ending == ".glb":
        if scale not in (None, 1, 1.0):
            raise ExprError("glTF is always in metres: leave --scale out")
        with open(path, "wb") as fh:
            fh.write(gltf_bytes(mesh, colors))
        return "metres"
    raise ExprError(f"don't know how to write '{ending or path}': use .obj, .stl or .glb")
