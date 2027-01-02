"""How a part looks, worked out at every pixel of the live page and every texel of a glTF file.

    python tests/test_look.py

The maths of `color`, `roughness` and `metal` as GLSL gives the numbers the Python gives; a pattern
shows on a flat wall of six faces; sliders, the clock and edits reach it. The page tests need Chrome,
the `playwright` package and `npm install --no-save three@0.147.0 manifold-3d@4.0.0` (or they skip).
"""
import io
import json
import os
import struct
import sys
import tempfile

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.modules.setdefault("bpy", None)
from codeshapes import export, page  # noqa: E402
from codeshapes.language import parse  # noqa: E402
from test_motion import _chrome, _local  # noqa: E402

WALL = """
param course 0.075 0.05 0.12
param age 0.4 0 1
def joint(a, z) = max(step(fract(z / course), 0.14), step(fract(a / 0.225 + 0.5 * mod(floor(z / course), 2)), 0.05))
def worn(x, y, z) = age * smoothstep(1, 0, z + noise(x * 3, y * 3, z * 2) * 0.5)
part wall
  rect 3, 0.2
  extrude 2.4
  color mix(0.5, 0.9, joint(x + y, z)), 0.3 * (1 - worn(x, y, z)), 0.1 + 0.2 * voronoi(x * 2, y * 2, z * 2)
  roughness mix(0.4, 0.95, joint(x + y, z))
  metal worn(x, y, z)
"""
ODD = """
param speed 2 0 5
part ball
  circle 0.5
  extrude 1
  color 0.5 + 0.5 * sin(atan2(y, x) * 5 + time * speed), 1 if z > 0.5 and x < 0 else 0.2, (x * 10 // 2) % 3 / 3
  roughness clamp(hypot(x, y) ** 2 * 3 - 0.1, 0.05)
"""
REACH = """(function () {
  const canvas = document.createElement("canvas"), gl = canvas.getContext("webgl2");
  const look = CodeShapes.lookProgram(CodeShapes.parse(SOURCE), PART), scope = CodeShapes.parse(SOURCE).values(VALUES);
  gl.getExtension("EXT_color_buffer_float");
  const n = POINTS.length / 4, make = (kind, text) => { const s = gl.createShader(kind); gl.shaderSource(s, text); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
  const or = (x, d) => x === null ? d : x;
  const p = gl.createProgram();
  gl.attachShader(p, make(gl.VERTEX_SHADER, "#version 300 es\\nvoid main() { gl_Position = vec4(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0, 0.0, 1.0); }"));
  gl.attachShader(p, make(gl.FRAGMENT_SHADER, `#version 300 es
precision highp float; precision highp int;
uniform highp sampler2D tAt; layout(location = 0) out vec4 a; layout(location = 1) out vec4 b;
${look.functions}
void main() { vec3 cs_P = texelFetch(tAt, ivec2(gl_FragCoord.xy), 0).xyz;
${look.body}
  a = vec4(${look.color.join(", ")}, 1.0); b = vec4(${or(look.roughness, "0.0")}, ${or(look.metal, "0.0")}, 0.0, 1.0); }`));
  gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  const tex = (data) => { const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, n, 1, 0, gl.RGBA, gl.FLOAT, data);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST); return t; };
  const A = tex(null), B = tex(null), fb = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, A, 0); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, B, 0);
  gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]); gl.viewport(0, 0, n, 1); gl.useProgram(p); tex(new Float32Array(POINTS));
  for (const u of look.uniforms) gl.uniform1f(gl.getUniformLocation(p, "s_" + u), scope[u]);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  const read = (k) => { const out = new Float32Array(n * 4); gl.readBuffer(gl.COLOR_ATTACHMENT0 + k); gl.readPixels(0, 0, n, 1, gl.RGBA, gl.FLOAT, out); return Array.from(out); };
  return [read(0), read(1)];
})()"""


@pytest.fixture(scope="module")
def chrome():
    sync = pytest.importorskip("playwright.sync_api")
    pytest.importorskip("PIL.Image")
    where = _chrome()
    if where is None or _local("three", "build/three.min.js") is None:
        pytest.skip("needs Chrome and `npm install --no-save three@0.147.0` next to the tests")
    with sync.sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=where, headless=True, args=[
            "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        yield browser
        browser.close()


def _open(browser, source, **told):
    """The live page of a shape, with its libraries from disk: (the page, its errors)."""
    folder = tempfile.mkdtemp()
    path = os.path.join(folder, "shape.html")
    page.shape_page(path, source, **told)
    view, errors = browser.new_page(viewport={"width": 640, "height": 480}), []
    view.on("pageerror", lambda e: errors.append(str(e)))
    view.on("console", lambda m: errors.append(m.text) if m.type == "error" and "ERR_" not in m.text else None)

    def serve(route):
        name = route.request.url.split("/npm/")[-1]
        package, _, rest = name.partition("@")
        inside = rest.partition("/")[2].split("?")[0]
        found = _local(package, inside) if "cdn.jsdelivr.net" in route.request.url else None
        if not found:
            return route.abort()
        return route.fulfill(path=os.path.join(found, inside), headers={"access-control-allow-origin": "*"},
                             content_type="application/wasm" if inside.endswith(".wasm") else "application/javascript")
    view.route("https://**/*", serve)
    view.goto("file://" + path)
    view.wait_for_function("window.shapeStats", timeout=60000)
    view.evaluate("document.querySelector('.panel').style.visibility = 'hidden'")
    return view, errors


def _picture(view):
    from PIL import Image
    view.wait_for_timeout(1200)
    return np.asarray(Image.open(io.BytesIO(view.screenshot())).convert("RGB"), float)


def _wall(picture):
    """The wall's own pixels, (n, 3): it is coloured, the background and the shadow are grey."""
    return picture[np.ptp(picture, axis=2) > 40]


@pytest.mark.parametrize("source, part, values", [
    (WALL, "wall", {}), (WALL, "wall", {"course": 0.11, "age": 0.9}), (ODD, "ball", {"time": 0.7, "speed": 3.5})])
def test_glsl_gives_what_python_gives(chrome, source, part, values):
    at = np.random.default_rng(4).uniform(-1.5, 2.4, (2000, 3)).astype(np.float32)
    view = chrome.new_page()
    with open(os.path.join(ROOT, "codeshapes", "shapes.js"), encoding="utf-8") as fh:
        view.evaluate(fh.read())
    points = np.column_stack([at, np.ones(len(at))]).ravel().tolist()
    text = REACH
    for name, value in (("SOURCE", source), ("PART", part), ("VALUES", values), ("POINTS", points)):
        text = text.replace(name, json.dumps(value))
    color, rest = (np.reshape(x, (-1, 4)) for x in view.evaluate(text))
    view.close()
    built = next(p for p in parse(source).build_parts(values) if p.name == part)
    want = [export._look_at(built, "color", at.astype(float)), export._look_at(built, "roughness", at.astype(float))]
    metal = export._look_at(built, "metal", at.astype(float))
    clip = lambda x: np.clip(x, 0, 1)
    off = np.column_stack([clip(color[:, :3]) - want[0], clip(rest[:, 0]) - want[1], clip(rest[:, 1]) - (0 if metal is None else metal)])
    # a point within float32's reach of a step may fall on its other side: one in a hundred at most
    assert (np.abs(off).max(axis=1) > 2e-3).mean() < 0.01
    assert np.ptp(want[0], axis=0).min() > 0.1, "the test maths does vary"


def test_a_flat_wall_shows_its_pattern(chrome):
    view, errors = _open(chrome, WALL)
    first = _picture(view)
    assert view.evaluate("window.shapeStats.faces") == 6 and len(_wall(first)) > 5000
    edges = (np.abs(np.diff(first, axis=0)).sum(axis=2) > 30) & (np.ptp(first, axis=2)[1:] > 40)
    assert edges.sum() > 3000, "six faces, and the rows of bricks on them"
    view.evaluate("""() => { const s = document.querySelectorAll('#controls input[type=range]')[0]; s.value = s.max; s.dispatchEvent(new Event('input', { bubbles: true })); }""")
    assert np.abs(_picture(view) - first).sum() / len(_wall(first)) > 10, "a slider reaches the look"
    view.evaluate("""() => { const e = document.querySelector('details.src textarea'); e.value = e.value.replace(/color .*/, 'color 0.05, 0.5, 0.05'); e.dispatchEvent(new Event('input')); }""")
    green = _wall(_picture(view)).mean(axis=0)
    assert green[1] > 1.3 * green[0] and green[1] > 1.3 * green[2], "and so does an edit"
    view.evaluate("""() => { const e = document.querySelector('details.src textarea'); e.value = e.value.replace(/color .*/, 'color nothing, 0, 0'); e.dispatchEvent(new Event('input')); }""")
    view.wait_for_timeout(800)
    assert "unknown name 'nothing'" in view.evaluate("window.shapeStats.error || ''"), "a mistake is said, with its line"
    assert errors == []
    view.close()


def test_a_colour_given_to_the_page_wins(chrome):
    view, errors = _open(chrome, WALL, colors={"wall": (0.02, 0.05, 0.6)})
    wall = _wall(_picture(view))
    assert len(wall) > 5000 and wall[:, 2].mean() > 1.5 * wall[:, 0].mean() and errors == []
    view.close()


def _gltf(path):
    with open(path, "rb") as fh:
        data = fh.read()
    size = struct.unpack("<I", data[12:16])[0]
    return json.loads(data[20:20 + size]), data[28 + size:]


def test_writing_a_glb_paints_the_look(tmp_path):
    mesh, path = export.build(parse(WALL), {}), str(tmp_path / "wall.glb")
    export.write(mesh, path, paint=256)
    found = _gltf(path)[0]
    assert len(found["images"]) == 2 and "baseColorTexture" in found["materials"][0]["pbrMetallicRoughness"]
    export.write(mesh, path, paint=0)
    assert "images" not in _gltf(path)[0], "unless it is told not to"
    export.write(export.build(parse(WALL.split("  color")[0] + "  color 0.2, 0.3, 0.4\n"), {}), path)
    assert "images" not in _gltf(path)[0], "a plain colour needs no picture"
    tint, _ = export.bake_look(mesh, 64, colors={"wall": (1.0, 0.0, 0.0)})
    assert (tint[..., 0] == 255).any() and not (tint[..., 1][tint[..., 0] == 255] > 200).any(), "a colour given by hand wins"


def test_a_face_on_the_edge_of_a_brick_is_one_brick(monkeypatch):
    # the top is at exactly 32 courses: the wall ends with its 32nd (number 31), and there is no 33rd
    source = "param course 0.075 0.05 0.12\npart wall\n  rect 3, 0.2\n  extrude 2.4\n  color floor(z / course) / 33, 0, 0\n"
    mesh = export.build(parse(source), {})
    shade = lambda k: round((1.055 * (k / 33) ** (1 / 2.4) - 0.055) * 255)
    reds = lambda: set(export.bake_look(mesh, 512)[0][..., 0].ravel().tolist())
    assert shade(31) in reds() and shade(32) not in reds()
    monkeypatch.setattr(export, "INSET", 0.0)
    assert shade(32) in reds(), "read right on the edge, the top was a course of its own"


CUTS = """
part brick
  rect 3, 0.2
  extrude 2
  color 0.6, 0.1 + 0.1 * step(fract(z / 0.1), 0.2), 0.1
part boards
  rect 0.2, 2
  extrude 2
  translate x 3 y 1
  color 0.1, 0.5 + 0.1 * step(fract(z / 0.1), 0.2), 0.1
  roughness 0.8
part windows subtract
  rect 8, 0.5
  extrude 0.5
  translate x 2 y 1.2 z 1
part hole subtract
  rect 0.5, 0.5
  extrude 0.5
  translate x 0.2 z 1
  metal 1
part door subtract
  rect 0.6, 0.5
  extrude 1.5
  translate x -0.9
  color 0.05, 0.05, 0.7
"""


def _looks(source):
    """{(whose face, whose look): area} of a shape, from Python."""
    mesh = export.build(parse(source), {})
    points, _uvs, tris, owner, _info = mesh.atlas()
    under, corners = mesh.looks_from(points, tris, owner), points[tris]
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2
    name = mesh.part_names
    return mesh, {(name[a], name[b]): round(float(area[(owner == a) & (under == b)].sum()), 4)
                  for a, b in set(zip(owner.tolist(), under.tolist()))}


def test_a_cut_shows_what_was_cut():
    mesh, seen = _looks(CUTS)
    cuts = {k: v for k, v in seen.items() if k[0] not in ("brick", "boards")}
    assert cuts == {("windows", "boards"): 0.4, ("hole", "brick"): 0.4, ("door", "brick"): 0.72}
    # a part cut before it was written is not what a cut shows, and of parts that overlap the last one is
    _mesh, seen = _looks("part a\n  rect 2, 1\n  extrude 1\npart b\n  rect 1, 1\n  extrude 1\npart c subtract\n"
                         "  rect 0.5, 2\n  extrude 0.5\n  translate z 0.7\npart d\n  rect 0.2, 0.2\n  extrude 3\n  translate x 5\n")
    assert [k for k in seen if k[0] == "c"] == [("c", "b")]


def test_a_cut_in_a_gltf_file_looks_like_what_was_cut(tmp_path):
    mesh, path = export.build(parse(CUTS), {}), str(tmp_path / "cuts.glb")
    export.write(mesh, path, paint=0)
    said = {m["name"]: m["pbrMetallicRoughness"] for m in _gltf(path)[0]["materials"]}
    assert said["windows"] == said["boards"], "nothing said: all of it from the boards"
    assert said["hole"]["baseColorFactor"] == said["brick"]["baseColorFactor"] and said["hole"]["metallicFactor"] == 1.0, \
        "what the cutter says itself holds, the rest comes from the brick"
    assert said["door"]["baseColorFactor"][:3] == pytest.approx([0.05, 0.05, 0.7])
    tint, _rest = export.bake_look(mesh, 256)
    plain = round((1.055 * export.DEFAULT_COLOR[0] ** (1 / 2.4) - 0.055) * 255)
    points, uvs, tris, _owner, _info = mesh.atlas()
    rows, cols, _which, _weights = export._texels(uvs, tris, 256)
    assert not (np.abs(tint[rows, cols].astype(int) - plain).max(axis=1) < 3).any(), "no face is left plain"
    export.write(mesh, path, colors={"boards": (1.0, 0.0, 1.0)}, paint=0)
    said = {m["name"]: m["pbrMetallicRoughness"]["baseColorFactor"][:3] for m in _gltf(path)[0]["materials"]}
    assert said["windows"] == [1.0, 0.0, 1.0], "a colour given by hand reaches the cuts in that part"


def test_the_page_gives_a_cut_the_look_python_gives(chrome):
    source = CUTS
    view, errors = _open(chrome, source.replace("roughness 0.8", "roughness 0.8 # the page's own build"))
    view.wait_for_function("window.shapeStats.faces > 20", timeout=60000)
    got = view.evaluate("""async () => {
      const engine = await import("https://cdn.jsdelivr.net/npm/manifold-3d@4.0.0/manifold.js"), wasm = await engine.default();
      wasm.setup();
      const shape = CodeShapes.parse(%s), parts = shape.buildParts(shape.values()), cut = CodeShapes.combine(parts, wasm, []);
      const from = CodeShapes.looksFrom(parts, cut), areas = {}, at = (i) => [0, 1, 2].map((c) => cut.verts[3 * i + c]);
      from.forEach((host, k) => {
        const [a, b, c] = [0, 1, 2].map((i) => at(cut.tris[3 * k + i])), u = b.map((x, i) => x - a[i]), v = c.map((x, i) => x - a[i]);
        const key = parts[cut.partOfTri[k]].name + "," + parts[host].name;
        areas[key] = (areas[key] || 0) + Math.hypot(u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]) / 2;
      });
      return areas; }""" % json.dumps(source))
    want = _looks(source)[1]
    assert {tuple(k.split(",")) for k in got} == set(want)
    assert all(got[",".join(k)] == pytest.approx(v, abs=1e-3) for k, v in want.items())
    assert errors == []
    view.close()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
