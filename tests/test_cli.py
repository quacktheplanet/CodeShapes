"""The command line and the exporters: build, page and check on the bundled examples.

    python tests/test_cli.py
"""
import glob
import os
import struct
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from codeshapes import csg, export, parse  # noqa: E402
from codeshapes.__main__ import main as cli  # noqa: E402

_checks = 0


def check(cond, msg):
    global _checks
    _checks += 1
    if not cond:
        print(f"FAIL: {msg}")
        raise SystemExit(1)
    print(f"  ok: {msg}")


def example(name):
    return os.path.join(ROOT, "examples", name + ".shape")


def read(name):
    with open(example(name), encoding="utf-8") as fh:
        return fh.read()


def test_build():
    shape = parse(read("gear"))
    mesh = export.build(shape)
    want = csg.combine(shape.build_parts())
    check(mesh.combined and len(mesh.triangles()) >= len(mesh.polys) and mesh.part_names == ["gear", "hole"],
          "a shape with a cut is combined into one solid, and its parts keep their names")
    tris = mesh.verts[mesh.triangles()]
    volume = float(np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])).sum() / 6)
    check(abs(volume - want.volume) < 1e-6 * want.volume, "the mesh encloses the volume the booleans report")
    cloth = export.build(parse(read("cloth")))
    check(not cloth.combined and len(cloth.part_names) >= 2 and len(cloth.polys) > 1000,
          "a shape with no cuts keeps its parts as they are, open ones included")
    wide = export.build(shape, {"teeth": 30})
    check(len(wide.verts) > len(mesh.verts), "slider values reach the build")


def test_files():
    with tempfile.TemporaryDirectory() as work:
        mesh = export.build(parse(read("knob")))
        obj, stl = os.path.join(work, "knob.obj"), os.path.join(work, "knob.stl")
        check(export.write(mesh, obj) == "metres" and export.write(mesh, stl) == "millimetres",
              "OBJ is written in metres and STL in millimetres")
        with open(obj, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        faces = [ln for ln in lines if ln.startswith("f ")]
        check(sum(ln.startswith("v ") for ln in lines) == len(mesh.verts) and len(faces) == len(mesh.polys)
              and any(len(ln.split()) > 5 for ln in faces), "the OBJ has every vertex and face, n-gons kept")
        with open(stl, "rb") as fh:
            data = fh.read()
        count = struct.unpack("<I", data[80:84])[0]
        check(count == len(mesh.triangles()) and len(data) == 84 + 50 * count, "the STL is well formed")
        first = np.frombuffer(data[84 + 12:84 + 48], "<f4").reshape(3, 3)
        check(np.allclose(first, mesh.verts[mesh.triangles()[0]] * 1000, atol=1e-3), "and a thousand times the size")
        try:
            export.write(mesh, os.path.join(work, "knob.xyz"))
            check(False, "an unknown ending is refused")
        except export.ExprError as exc:
            check(".obj, .stl or .glb" in str(exc), "an unknown ending is refused, naming the ones that work")


def test_commands():
    with tempfile.TemporaryDirectory() as work:
        for path in sorted(glob.glob(os.path.join(ROOT, "examples", "*.shape"))):
            name = os.path.splitext(os.path.basename(path))[0]
            out = os.path.join(work, name + ".obj")
            check(cli(["build", path, "-o", out]) == 0 and os.path.getsize(out) > 1000, f"build: {name}")
        out = os.path.join(work, "wide.stl")
        check(cli(["build", example("knob"), "-o", out, "--set", "dia=0.04"]) == 0 and os.path.exists(out),
              "build takes slider values and writes STL")
        check(cli(["build", example("knob"), "-o", out, "--set", "nope=1"]) == 1, "a slider that isn't there is an error")
        check(cli(["build", os.path.join(work, "missing.shape")]) == 1, "so is a file that isn't there")
        bad = os.path.join(work, "bad.shape")
        with open(bad, "w", encoding="utf-8") as fh:
            fh.write("part a\n  profile\n    move 0, 0\n    lin 1, 0\n")
        check(cli(["build", bad]) == 1 and cli(["check", bad]) == 1, "and so is a shape that doesn't parse")
        check(cli(["check", example("gear")]) == 0, "check passes a sound shape")
        html = os.path.join(work, "two.html")
        check(cli(["page", example("knob"), example("gear"), "-o", html]) == 0, "page writes a file")
        with open(html, encoding="utf-8") as fh:
            text = fh.read()
        check('id="shape-data"' in text and "CodeShapes" in text and "Spur gear" in text and text.count("<style>") == 1,
              "with the shapes, the builder and one stylesheet inside")


def main():
    test_build()
    test_files()
    test_commands()
    print(f"\nAll {_checks} checks passed.")


if __name__ == "__main__":
    main()
