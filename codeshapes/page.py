"""A shape as a live web page: sliders, an editor for the source, and an OBJ download.

    from codeshapes import page
    page.shape_page("knob.html", source, title="Knob")

The page carries the shape's text and the JavaScript build of this package (shapes.js), so it
rebuilds the model in the browser as a slider moves or the text is edited. Nothing is baked and
nothing is sent anywhere. three.js and Manifold (for parts that cut other parts) are loaded from
jsdelivr; everything else is in the one HTML file.
"""

from __future__ import annotations

import json
import os

import numpy as np

from .expr import ExprError
from .language import parse

MANIFOLD_JS = "https://cdn.jsdelivr.net/npm/manifold-3d@4.0.0/manifold.js"


class PageError(ExprError):
    """A page that couldn't be written, worded for whoever asked for it."""


def _escape(text):
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def shape_page(path, source, title="Shape", subtitle="", colors=None, color=(0.72, 0.7, 0.66),
               roughness=0.45, metalness=0.0, values=None, manifold_url=MANIFOLD_JS, examples=None):
    """Write a page that rebuilds a shape in the browser as its sliders move.

    values: slider values to start from, by name.
    colors: {part name: [r, g, b]} (linear, 0-1); other parts get `color`. Parts that cut
    another part (subtract, intersect) are cut in the browser by Manifold (the same engine
    `csg` uses), loaded from `manifold_url`, and bevels are built there the same way.
    examples: more models to pick from on the page, as [(title, subtitle, source), ...]; each
    must build. The page starts on `source`.

    Returns a dict describing the page; raises PageError if it can't be written.
    """
    if not str(path).lower().endswith(".html"):
        raise PageError("the page has to be written to a .html file")
    try:
        shape = parse(source)
        parts = shape.build_parts()
    except ExprError as exc:
        raise PageError(f"the shape does not build: {exc}") from None
    given = dict(colors or {})

    def painted(built):                             # each part starts with the colour it asks for
        from . import export
        said = {p.name: export._look_at(p, "color", np.zeros((1, 3))) for p in built}
        return {**{k: [float(c) for c in v[0]] for k, v in said.items() if v is not None},
                **{k: [float(c) for c in v] for k, v in given.items()}}
    colors = painted(parts)
    cutting = any(p.mode != "add" for p in parts) or any(p.bevel for p in parts) \
        or bool(shape.finish_options().get("bevels"))
    notes = []
    data = {"title": title, "subtitle": subtitle, "source": source,
            "params": [{"name": n, "default": min(max(float((values or {}).get(n, d)), lo), hi),
                        "min": lo, "max": hi} for n, d, lo, hi in shape.params],
            "color": [float(c) for c in color],
            "colors": {k: [float(c) for c in v] for k, v in (colors or {}).items()},
            "given": sorted(given),                 # these keep the colour they were given, whatever the source says
            "roughness": float(roughness), "metalness": float(metalness), "notes": notes,
            "csg": cutting, "manifold": manifold_url}
    if examples:
        data["examples"] = [{"title": title, "subtitle": subtitle, "source": source, "colors": colors}]
        for ex_title, ex_sub, ex_source in examples:
            try:
                built = parse(ex_source).build_parts()
            except ExprError as exc:
                raise PageError(f"the example {ex_title!r} does not build: {exc}") from None
            data["examples"].append({"title": ex_title, "subtitle": ex_sub, "source": ex_source, "colors": painted(built)})
    with open(os.path.join(os.path.dirname(__file__), "shapes.js"), encoding="utf-8") as fh:
        engine = fh.read()
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = (TEMPLATE.replace("__TITLE__", _escape(title))
            .replace("__ENGINE__", engine.replace("</", "<\\/")).replace("__DATA__", payload))
    target = os.path.abspath(path)
    if not os.path.isdir(os.path.dirname(target)):
        raise PageError(f"the folder {os.path.dirname(target)} does not exist")
    partial = target + ".part"
    with open(partial, "w", encoding="utf-8") as f:
        f.write(html)
    os.replace(partial, target)
    solid = shape.build()
    return {"ok": True, "path": target, "bytes": len(html), "sliders": [p[0] for p in shape.params],
            "faces": len(solid.faces) + len(solid.tris) + len(solid.ngons), "notes": notes,
            "booleans": cutting}


TEMPLATE = r"""<!DOCTYPE html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Barlow+Semi+Condensed:wght@500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
:root {
  --paper: #F2F4EF; --ink: #1D2822; --muted: #5E6B63; --line: #D5DBD3;
  --accent: #2E6A9E; --track: #C9D1CA; --glass: rgba(242, 244, 239, 0.92);
  --display: "Barlow Semi Condensed", "Arial Narrow", "Segoe UI", sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, "Cascadia Mono", Consolas, monospace;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --paper: #141A17; --ink: #E4EBE6; --muted: #98A69D; --line: #2A332E;
    --accent: #86B6DF; --track: #34403A; --glass: rgba(20, 26, 23, 0.9); color-scheme: dark;
  }
}
:root[data-theme="dark"] {
  --paper: #141A17; --ink: #E4EBE6; --muted: #98A69D; --line: #2A332E;
  --accent: #86B6DF; --track: #34403A; --glass: rgba(20, 26, 23, 0.9); color-scheme: dark;
}
html, body { height: 100%; }
body { background: var(--paper); color: var(--ink); font-family: var(--display); overflow: hidden; }
#stage { position: fixed; inset: 0; }
#stage canvas { display: block; width: 100%; height: 100%; touch-action: none; }
.panel {
  position: fixed; top: calc(16px + env(safe-area-inset-top, 0px)); left: 16px;
  box-sizing: border-box; width: min(368px, calc(100% - 32px)); max-height: calc(100% - 32px); overflow: auto;
  background: var(--glass); backdrop-filter: blur(10px); border: 1px solid var(--line);
  border-radius: 10px; padding: 16px 18px; display: grid; gap: 14px;
}
.panel h1 { margin: 0; font-size: 26px; font-weight: 700; letter-spacing: 0.01em; line-height: 1.05; text-wrap: balance; }
.panel .sub { margin: 4px 0 0; color: var(--muted); font-size: 15px; line-height: 1.35; }
.controls { display: grid; gap: 14px; }
.ctl { display: grid; gap: 6px; }
.ctl .row { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; }
.ctl label { font-size: 13px; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; }
.ctl output { font-family: var(--mono); font-size: 14px; font-variant-numeric: tabular-nums; color: var(--accent); }
.ctl .note { font-size: 13px; color: var(--muted); }
input[type=range] { width: 100%; accent-color: var(--accent); margin: 0; height: 24px; }
input[type=range]:focus-visible { outline: 2px solid var(--accent); outline-offset: 3px; border-radius: 4px; }
.ticks { display: flex; justify-content: space-between; font-family: var(--mono); font-size: 11px; color: var(--muted); padding-inline: 2px; }
.foot { display: flex; justify-content: space-between; gap: 10px; flex-wrap: wrap; font-size: 13px; color: var(--muted); border-top: 1px solid var(--line); padding-top: 10px; }
.foot button { font: inherit; font-weight: 600; color: var(--accent); background: none; border: 1px solid var(--line); border-radius: 6px; padding: 4px 10px; cursor: pointer; }
.foot button:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
#status { position: fixed; right: 16px; bottom: calc(16px + env(safe-area-inset-bottom, 0px)); font-family: var(--mono); font-size: 12px; color: var(--ink); background: var(--glass); border: 1px solid var(--line); border-radius: 6px; padding: 4px 8px; }
@media (max-width: 640px) {
  .panel { top: auto; bottom: calc(12px + env(safe-area-inset-bottom, 0px)); left: 12px; width: calc(100% - 24px); max-height: 46%; padding: 12px 14px; gap: 10px; }
  .panel h1 { font-size: 21px; }
  .panel .sub { display: none; }
  #status { top: calc(12px + env(safe-area-inset-top, 0px)); bottom: auto; right: 12px; }
}
details.src summary { cursor: pointer; font-size: 13px; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); }
details.src pre { margin: 8px 0 0; max-height: 220px; overflow: auto; font-family: var(--mono); font-size: 11.5px; line-height: 1.45; background: var(--paper); border: 1px solid var(--line); border-radius: 6px; padding: 8px 10px; }
.notes { font-size: 13px; color: var(--muted); }
.notes:empty { display: none; }
details.src textarea { display: block; box-sizing: border-box; width: 100%; min-height: 260px; margin: 8px 0 0; resize: vertical; font-family: var(--mono); font-size: 11.5px; line-height: 1.45; color: var(--ink); background: var(--paper); border: 1px solid var(--line); border-radius: 6px; padding: 8px 10px; tab-size: 2; white-space: pre; overflow: auto; }
details.src textarea:focus-visible { outline: 2px solid var(--accent); outline-offset: 1px; }
.err { margin-top: 6px; font-family: var(--mono); font-size: 11.5px; line-height: 1.4; color: #B4442F; }
.err:empty { display: none; }
.foot .buttons { display: flex; gap: 6px; }
.pick select { width: 100%; font: inherit; font-size: 16px; font-weight: 600; color: var(--ink); background: var(--paper); border: 1px solid var(--line); border-radius: 6px; padding: 6px 8px; }
.pick select:focus-visible { outline: 2px solid var(--accent); outline-offset: 1px; }
.pick[hidden] { display: none; }
.clock { display: flex; align-items: center; gap: 10px; }
.clock[hidden] { display: none; }
.clock button { flex: none; width: 34px; height: 30px; font: inherit; font-size: 13px; color: var(--accent); background: none; border: 1px solid var(--line); border-radius: 6px; cursor: pointer; }
.clock button:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.clock output { flex: none; min-width: 58px; text-align: right; font-family: var(--mono); font-size: 14px; font-variant-numeric: tabular-nums; color: var(--accent); }
.ctl.keyed label::after { content: " · keyed"; color: var(--muted); font-weight: 500; letter-spacing: 0; text-transform: none; }
#status { max-width: min(560px, calc(100% - 32px)); }
</style>
<div id="stage"></div>
<section class="panel" aria-label="Shape controls">
  <div>
    <h1 id="title"></h1>
    <p class="sub" id="subtitle"></p>
  </div>
  <label class="pick" id="pick" hidden><select id="example" aria-label="Example model"></select></label>
  <div class="clock" id="clock" hidden><button type="button" id="play" aria-label="Pause">❚❚</button><input type="range" id="scrub" min="0" max="1" step="0.001" value="0" aria-label="Time"><output id="now" for="scrub">0.00 s</output></div>
  <div class="controls" id="controls"></div>
  <div class="notes" id="notes"></div>
  <details class="src" id="src"><summary>Edit the model</summary><textarea id="source" spellcheck="false" autocomplete="off" autocapitalize="off" aria-label="The model's source"></textarea><div class="err" id="err" role="alert"></div></details>
  <div class="foot"><span>Built live in your browser · drag to orbit</span><span class="buttons"><button type="button" id="obj" title="Download the model as an OBJ file, in quads and n-gons">OBJ</button><button type="button" id="reset">Reset</button></span></div>
</section>
<div id="status" role="status">Loading…</div>
<script type="application/json" id="shape-data">__DATA__</script>
<script>
window.addEventListener("error", function (e) { var s = document.getElementById("status"); if (s) { s.hidden = false; s.textContent = "Error: " + (e.message || e); } });
</script>
<script src="https://cdn.jsdelivr.net/npm/three@0.147.0/build/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.147.0/examples/js/controls/OrbitControls.js"></script>
<script>
__ENGINE__
</script>
<script>
(function () {
const status = document.getElementById("status");
if (!window.THREE || !THREE.OrbitControls) { status.textContent = "Could not load three.js from cdn.jsdelivr.net."; return; }
const data = JSON.parse(document.getElementById("shape-data").textContent);
document.getElementById("title").textContent = data.title;
document.getElementById("subtitle").textContent = data.subtitle || "";
const editor = document.getElementById("source"), errBox = document.getElementById("err"), panel = document.querySelector(".panel");
editor.value = data.source.trim();
document.getElementById("notes").textContent = data.notes.join(" ");
let shape = CodeShapes.parse(data.source);

const stage = document.getElementById("stage");
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.outputEncoding = THREE.sRGBEncoding;
renderer.physicallyCorrectLights = true;
stage.appendChild(renderer.domElement);
const theme = document.documentElement.dataset.theme;
const dark = theme === "dark" || (theme !== "light" && matchMedia("(prefers-color-scheme: dark)").matches);
const scene = new THREE.Scene();
scene.background = new THREE.Color(dark ? 0x121815 : 0xe9ede7);
const camera = new THREE.PerspectiveCamera(35, 1, 0.001, 1000);
const controls = new THREE.OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xdfe8ff, 0x3a3228, 1.4));
const SHADOW_TEXELS = 3;
const sun = new THREE.DirectionalLight(0xfff4e6, 3.2);
sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); sun.shadow.bias = -0.0002; sun.shadow.normalBias = 0.02;   // build() raises normalBias for a large model
scene.add(sun, sun.target);
const fill = new THREE.DirectionalLight(0xcfe0ff, 0.8);
scene.add(fill);
const ground = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.ShadowMaterial({ opacity: dark ? 0.45 : 0.22 }));
ground.rotation.x = -Math.PI / 2; ground.receiveShadow = true;
scene.add(ground);
const holder = new THREE.Group();
scene.add(holder);
const lin = (c) => new THREE.Color(c[0], c[1], c[2]);
const materials = {};
// `under` is the part `name` cut into: the faces a cut leaves look like it, in whatever the cutter doesn't say
function material(name, under = name) {
  const key = under === name ? name : name + " in " + under;
  if (!materials[key]) {
    const given = data.given || [], says = given.includes(name) || (shape.parts.find((p) => p[0] === name) || [0, 0, []])[2].some((op) => op[0] === "color");
    const made = materials[key] = new THREE.MeshStandardMaterial({
      color: lin(data.colors[name] || data.colors[under] || data.color), roughness: data.roughness, metalness: data.metalness, side: THREE.DoubleSide });
    if (renderer.capabilities.isWebGL2) dress(made, CodeShapes.lookProgram(shape, name, under), given.includes(says ? name : under));
  }
  return materials[key];
}
// A part's colour, roughness and metal are maths, so they are worked out at every pixel, from the same text the
// textures of a glTF file are painted from: a pattern shows on a flat wall of one face as well as on a round pot.
// Each pixel takes the average of four points inside it, so fine lines don't flicker when they are far away.
// They are read a hair inside the surface (as export.bake_look does): where a face lies exactly on the edge between
// two bricks, rounding would otherwise pick one or the other from pixel to pixel.
const inset = { value: 0 };
function dress(made, look, keepColor) {
  if (!look || (keepColor && look.roughness === null && look.metal === null)) return;
  const color = keepColor ? null : look.color, uniforms = { uInset: inset };
  for (const name of look.uniforms) uniforms["s_" + name] = { value: 0 };
  made.userData.look = { names: look.uniforms, uniforms };
  const text = `${look.functions}
varying vec3 vPlace;
void csLook(vec3 cs_P, inout vec3 c, inout float r, inout float m) {
${look.body}
  ${color ? `c += clamp(vec3(${color.join(", ")}), 0.0, 1.0);` : ""}
  ${look.roughness !== null ? `r += clamp(float(${look.roughness}), 0.0, 1.0);` : ""}
  ${look.metal !== null ? `m += clamp(float(${look.metal}), 0.0, 1.0);` : ""}
}
`;
  if (look.metal !== null) made.envMap = surroundings();
  made.onBeforeCompile = (program) => {
    Object.assign(program.uniforms, uniforms);
    program.vertexShader = program.vertexShader.replace("#include <common>", "#include <common>\nuniform float uInset; varying vec3 vPlace;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvec3 csAt = position - normal * uInset; vPlace = vec3(csAt.x, -csAt.z, csAt.y);");
    program.fragmentShader = program.fragmentShader.replace("#include <common>", "#include <common>\n" + text)
      .replace("#include <color_fragment>", `#include <color_fragment>
  vec3 csC = vec3(0.0); float csR = 0.0, csM = 0.0;
  { vec3 dx = dFdx(vPlace), dy = dFdy(vPlace);
    csLook(vPlace + 0.125 * dx + 0.375 * dy, csC, csR, csM); csLook(vPlace - 0.125 * dx - 0.375 * dy, csC, csR, csM);
    csLook(vPlace + 0.375 * dx - 0.125 * dy, csC, csR, csM); csLook(vPlace - 0.375 * dx + 0.125 * dy, csC, csR, csM); }
  ${color ? "diffuseColor.rgb = csC * 0.25;" : ""}`)
      .replace("#include <roughnessmap_fragment>", look.roughness !== null ? "float roughnessFactor = csR * 0.25;" : "#include <roughnessmap_fragment>")
      .replace("#include <metalnessmap_fragment>", look.metal !== null ? "float metalnessFactor = csM * 0.25;" : "#include <metalnessmap_fragment>")
      .replace("#include <lights_fragment_maps>", "#include <lights_fragment_maps>" + (look.metal !== null ? "\n  radiance *= metalnessFactor; iblIrradiance *= metalnessFactor;" : ""));
  };
  made.customProgramCacheKey = () => text;
}
// the sliders and the clock, handed to the looks: no surface is built again for a colour
function feedLooks() {
  let scope = null;
  for (const made of Object.values(materials)) {
    const look = made.userData.look;
    if (!look || !look.names.length) continue;
    scope = scope || shape.values(at());
    for (const name of look.names) look.uniforms["s_" + name].value = scope[name];
  }
}
// bare metal shows what is round it: a plain room, light above and dark below, with a bright window
let room = null;
function surroundings() {
  if (room) return room;
  const around = new THREE.Scene(), maker = new THREE.PMREMGenerator(renderer);
  around.add(new THREE.Mesh(new THREE.SphereGeometry(5, 32, 16), new THREE.ShaderMaterial({ side: THREE.BackSide,
    vertexShader: "varying vec3 vAt; void main() { vAt = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }",
    fragmentShader: `varying vec3 vAt; void main() { vec3 d = normalize(vAt);
      vec3 c = mix(vec3(0.16, 0.14, 0.12), vec3(0.75, 0.82, 0.92), smoothstep(-0.25, 0.75, d.y));
      gl_FragColor = vec4(c + 5.0 * smoothstep(0.80, 0.93, dot(d, normalize(vec3(0.55, 0.65, 0.5)))), 1.0); }` })));
  room = maker.fromScene(around, 0.02).texture; maker.dispose();
  return room;
}

// Z up to Y up, and normals that stay smooth across curves but break at real corners
const CREASE = Math.cos(25 * Math.PI / 180);
function geometry(solid) {
  const v = solid.verts, polys = solid.polygons(), nv = v.length / 3;
  const P = (i) => [v[3 * i], v[3 * i + 2], -v[3 * i + 1]];
  const fn = polys.map((f) => {
    let x = 0, y = 0, z = 0;
    for (let k = 0; k < f.length; k++) {
      const a = P(f[k]), b = P(f[(k + 1) % f.length]);
      x += (a[1] - b[1]) * (a[2] + b[2]); y += (a[2] - b[2]) * (a[0] + b[0]); z += (a[0] - b[0]) * (a[1] + b[1]);
    }
    const len = Math.hypot(x, y, z) || 1;
    return [x / len, y / len, z / len, len];
  });
  const around = Array.from({ length: nv }, () => []);
  polys.forEach((f, p) => f.forEach((i) => around[i].push(p)));
  const pos = [], nor = [];
  polys.forEach((f, p) => {
    const corner = f.map((i) => {
      let x = 0, y = 0, z = 0;
      for (const q of around[i]) {
        const a = fn[p], b = fn[q];
        if (a[0] * b[0] + a[1] * b[1] + a[2] * b[2] >= CREASE) { x += b[0] * b[3]; y += b[1] * b[3]; z += b[2] * b[3]; }
      }
      const len = Math.hypot(x, y, z) || 1;
      return [x / len, y / len, z / len];
    });
    // ear clipping, so a concave flat end (an L, a letter) is filled correctly
    for (const tri of CodeShapes.triangulate(v, f)) for (const vi of tri) {
      const c = f.indexOf(vi), q = P(vi);
      pos.push(q[0], q[1], q[2]); nor.push(corner[c][0], corner[c][1], corner[c][2]);
    }
  });
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute("normal", new THREE.Float32BufferAttribute(nor, 3));
  return g;
}

const values = {};
data.params.forEach((p) => { values[p.name] = p.default; });
let framed = false, sized = false, pending = false, homeView = null, last = null, fitV = 1, fitH = 1, engineFailed = false;
let extent = 1;                              // the radius of what is on show, in metres: a knob is 0.03, a house on its lot 30

function depthRange() {
  // The depth buffer is finest just past the near plane. With that plane fixed at a millimetre, a building seen from
  // 100 m has about a metre of depth to tell its faces apart, and they flicker through each other. So the range follows
  // the view: near is a hundredth of the way to what the camera looks at, far reaches past the ground.
  const d = camera.position.distanceTo(controls.target);
  const near = Math.max(d / 100, 1e-4), far = d + extent * 20;
  if (Math.abs(near - camera.near) > camera.near * 0.02 || Math.abs(far - camera.far) > camera.far * 0.02) {
    camera.near = near; camera.far = far; camera.updateProjectionMatrix();
  }
}
// time: a clock the page keeps, shown when something in the shape moves or it has particles
const clock = { t: 0, playing: true, shown: false, moving: false, length: null, mode: "loop", keyed: new Set(), last: 0 };
const clockEl = document.getElementById("clock"), playBtn = document.getElementById("play"), scrub = document.getElementById("scrub"), nowOut = document.getElementById("now");
// what the shape is built with: the sliders (not the ones the animation has keys for) and the time
const fixed = () => { const out = {}; for (const k of Object.keys(values)) if (!clock.keyed.has(k)) out[k] = values[k]; return out; };
const at = () => Object.assign(fixed(), { time: clock.t });
function setPlaying(on) { clock.playing = on; playBtn.textContent = on ? "❚❚" : "▶"; playBtn.setAttribute("aria-label", on ? "Pause" : "Play"); }
function showTime() { scrub.value = clock.t; nowOut.textContent = clock.t.toFixed(2) + " s"; }
function setupClock() {
  let c;
  try { c = shape.clock(fixed()); } catch (e) { return; }
  clock.length = c.length; clock.mode = c.mode;
  clock.keyed = new Set(shape.animation ? shape.animation.keys.map((k) => k[0]) : []);
  clock.moving = shape.moving().length > 0;
  clock.shown = clock.moving || shape.particles.length > 0;
  clockEl.hidden = !clock.shown;
  const span = c.length || 10;
  scrub.max = span; scrub.step = span / 1000;
  if (!clock.shown || (c.length && clock.t > c.length)) clock.t = 0;
  showTime();
}
playBtn.addEventListener("click", () => { if (!clock.playing && clock.length && clock.mode === "once" && clock.t >= clock.length) clock.t = 0; setPlaying(!clock.playing); });
scrub.addEventListener("input", () => { clock.t = Number(scrub.value); setPlaying(false); showTime(); if (clock.moving) build(); });
function home(centre, radius) {
  // far enough back that the whole model fits the part of the screen the panel leaves free
  if (centre) homeView = { target: centre.clone(), radius };
  if (!homeView || !sized) return;            // a page opened out of sight has no size yet: it is framed when it gets one
  const t = Math.tan(camera.fov * Math.PI / 360), half = Math.atan(Math.min(t * fitV, t * camera.aspect * fitH));
  const dir = new THREE.Vector3(1.9, 1.1, 2.3).normalize();
  camera.position.copy(homeView.target).addScaledVector(dir, homeView.radius / Math.sin(half));
  controls.target.copy(homeView.target); controls.update();
}
// booleans: parts that cut are cut in the browser by Manifold (WebAssembly), the same engine
// the Python side uses, so the page shows the real model rather than its pieces. Bevels are
// cut and filled by the same engine.
let wasm = null, engine = null;
function loadEngine() {
  if (engine) return;
  status.hidden = false; status.textContent = "Loading the boolean engine…";
  engine = import(data.manifold).then((m) => m.default()).then((w) => { w.setup(); wasm = w; build(); })
    .catch((e) => { engineFailed = true; build(); status.textContent = "Cuts and bevels not shown: the boolean engine didn't load (" + (e.message || e) + ")"; });
}
function showError(message) {
  // a mistake never clears the model: the last good one stays on screen
  status.hidden = false; status.textContent = message; errBox.textContent = message;
  window.shapeStats = { error: message };
}
function build() {
  pending = false;
  const t0 = performance.now();
  let parts, cut = null;
  try {
    parts = shape.buildParts(at());
    const bevels = shape.finishBevels(at());
    if (bevels.length || parts.some((p) => !p.solid.empty && (p.mode !== "add" || (p.bevel && p.bevel.length)))) {
      if (engineFailed) parts = parts.filter((p) => p.mode === "add");   // show what we can
      else if (!wasm) { loadEngine(); return; }  // builds again as soon as the engine is in
      else cut = CodeShapes.combine(parts, wasm, bevels);
    }
  } catch (e) { showError(e.message); return; }
  // the looks are checked before anything is drawn: a mistake in one is said the way any other mistake is
  try { for (const p of parts) material(p.name); } catch (e) { showError(e.message); return; }
  errBox.textContent = "";
  try { syncParticles(parts); } catch (e) { showError(e.message); return; }
  last = { parts, cut };
  // a part that is the same solid as last time keeps its mesh: only what moved is made again
  const had = new Map();
  if (!cut) for (const m of holder.children) if (m.userData.solid) had.set(m.userData.solid, m);
  holder.children.forEach((m) => { if (cut || !parts.some((p) => p.solid === m.userData.solid)) m.geometry.dispose(); });
  holder.clear();
  let faces = 0;
  if (cut) {
    // one mesh per part that still shows, from the cut triangles that part left behind; a part that cuts
    // leaves one for each part it cut into, because they look different
    const byPart = new Map(), from = CodeShapes.looksFrom(parts, cut), first = (parts.find((p) => p.mode === "add") || { name: "shape" }).name;
    for (let k = 0; k < cut.partOfTri.length; k++) {
      const key = cut.partOfTri[k] + "," + from[k];
      if (!byPart.has(key)) byPart.set(key, [cut.partOfTri[k], from[k], []]);
      byPart.get(key)[2].push([cut.tris[3 * k], cut.tris[3 * k + 1], cut.tris[3 * k + 2]]);
    }
    for (const [who, host, tris] of byPart.values()) {
      const name = who >= 0 ? parts[who].name : "shape";
      const mesh = new THREE.Mesh(geometry({ verts: cut.verts, polygons: () => tris }), who >= 0 ? material(name, parts[host].name) : material(first));
      mesh.castShadow = true; mesh.receiveShadow = true; mesh.name = name;
      mesh.visible = !hiddenParts.has(name);
      holder.add(mesh);
    }
    faces = cut.tris.length / 3;
  } else {
    for (const part of parts) {
      const mesh = had.get(part.solid) || new THREE.Mesh(geometry(part.solid), material(part.name));
      mesh.material = material(part.name);
      mesh.castShadow = true; mesh.receiveShadow = true; mesh.name = part.name; mesh.userData.solid = part.solid;
      mesh.visible = !hiddenParts.has(part.name);          // a part only there to be drawn at each particle
      holder.add(mesh);
      faces += part.solid.faceCount;
    }
  }
  feedLooks();
  const box = new THREE.Box3().setFromObject(holder);
  if (!box.isEmpty()) {
    const size = box.getSize(new THREE.Vector3()), centre = box.getCenter(new THREE.Vector3()), radius = size.length() / 2 || 1;
    ground.position.set(centre.x, box.min.y, centre.z); ground.scale.setScalar(radius * 12);
    sun.position.set(centre.x + radius * 2, centre.y + radius * 3.5, centre.z + radius * 1.6); sun.target.position.copy(centre);
    fill.position.set(centre.x - radius * 3, centre.y + radius, centre.z - radius * 2);
    const cam = sun.shadow.camera; cam.left = cam.bottom = -radius * 2; cam.right = cam.top = radius * 2;
    cam.near = radius * 0.1; cam.far = radius * 10; cam.updateProjectionMatrix();
    // The offset that keeps a lit face from shading itself: 2 cm, which suits anything up to a few metres across, and
    // never less than a few texels of the shadow map, which on a house on its lot are each several centimetres wide.
    sun.shadow.normalBias = Math.max(0.02, SHADOW_TEXELS * (radius * 4 / sun.shadow.mapSize.x));
    extent = radius;
    inset.value = 1e-5 * radius;
    if (!framed) { home(centre, radius * (shape.particles.length ? 1.6 : 1)); framed = true; }   // room for what flies
  }
  const ms = performance.now() - t0;
  if (clock.moving && clock.playing && window.shapeStats && !window.shapeStats.error) { window.shapeStats.ms = ms; window.shapeStats.time = clock.t; status.textContent = status.textContent.replace(/built in [\d.]+ ms/, "built in " + ms.toFixed(1) + " ms"); return; }
  window.shapeStats = { time: clock.t, moving: shape.moving(), particles: [...systems.keys()], faces, ms, parts: parts.length, size: box.isEmpty() ? null : box.getSize(new THREE.Vector3()).toArray(),
                        genus: cut ? cut.genus : null, volume: cut ? cut.volume : null, warnings: cut ? cut.notes.map((n) => n[1]) : [] };
  status.hidden = false;
  status.textContent = faces.toLocaleString() + (cut ? " triangles · genus " + cut.genus : " faces") +
    " · built in " + ms.toFixed(1) + " ms" + (cut && cut.notes.length ? " · ⚠ " + cut.notes[0][1] : "");
}
const request = () => { if (!pending) { pending = true; requestAnimationFrame(build); } };

const controlsEl = document.getElementById("controls");
const nice = (x) => { const e = Math.pow(10, Math.floor(Math.log10(x))); return [1, 2, 5, 10].map((m) => m * e).find((s) => s >= x); };
const inputs = [];
function sliders(params) {
controlsEl.textContent = ""; inputs.length = 0;
params.forEach((p, i) => {
  const whole = [p.default, p.min, p.max].every(Number.isInteger) && p.max - p.min >= 2;
  const step = whole ? 1 : nice((p.max - p.min) / 400 || 0.001);
  const digits = whole ? 0 : Math.max(0, -Math.floor(Math.log10(step)));
  const id = "param-" + i, wrap = document.createElement("div");
  wrap.className = "ctl";
  wrap.innerHTML = '<div class="row"><label for="' + id + '"></label><output for="' + id + '"></output></div>' +
    '<input type="range" id="' + id + '" min="' + p.min + '" max="' + p.max + '" step="' + step + '" value="' + p.default + '">' +
    '<div class="ticks"><span></span><span></span></div>';
  wrap.querySelector("label").textContent = p.name.replace(/_/g, " ");
  const out = wrap.querySelector("output"), input = wrap.querySelector("input"), ticks = wrap.querySelectorAll(".ticks span");
  ticks[0].textContent = (+p.min).toFixed(digits); ticks[1].textContent = (+p.max).toFixed(digits);
  const show = () => { out.textContent = (+values[p.name]).toFixed(digits); };
  input.addEventListener("input", () => { values[p.name] = Number(input.value); show(); request(); });
  show();
  if (clock.keyed.has(p.name)) { input.disabled = true; wrap.classList.add("keyed"); }
  inputs.push([input, p, show, out, digits]);
  controlsEl.appendChild(wrap);
});
}
setupClock();
sliders(data.params);

// edit the model: parsed as you type; sliders follow the params, keeping values you've set
function useSource(text, fresh) {
  let next;
  try { next = CodeShapes.parse(text); } catch (e) { showError(e.message); return; }
  shape = next;
  for (const name of Object.keys(materials)) { materials[name].dispose(); delete materials[name]; }   // new text, new looks
  const params = next.params.map((p) => {
    const kept = values[p.name], keep = !fresh && typeof kept === "number" && kept >= p.min && kept <= p.max;
    return { name: p.name, default: p.default, min: p.min, max: p.max, value: keep ? kept : p.default };
  });
  for (const k of Object.keys(values)) delete values[k];
  params.forEach((p) => { values[p.name] = p.value; });
  setupClock();
  sliders(params.map((p) => ({ ...p, default: p.value, home: p.default })));
  if (fresh) framed = false;
  request();
}
let typing = 0;
editor.addEventListener("input", () => { clearTimeout(typing); typing = setTimeout(() => useSource(editor.value, false), 250); });

// a page can carry several models to pick from
const examples = data.examples || [];
if (examples.length > 1) {
  const pick = document.getElementById("pick"), sel = document.getElementById("example");
  examples.forEach((ex, i) => { const o = document.createElement("option"); o.value = i; o.textContent = ex.title; sel.appendChild(o); });
  pick.hidden = false;
  sel.addEventListener("change", () => {
    const ex = examples[+sel.value];
    document.getElementById("title").textContent = ex.title;
    document.getElementById("subtitle").textContent = ex.subtitle || "";
    editor.value = ex.source.trim(); errBox.textContent = "";
    data.colors = ex.colors || {};                // each model's parts in their own colours
    useSource(ex.source, true);
  });
}
editor.addEventListener("keydown", (e) => {
  if (e.key !== "Tab" || e.shiftKey || e.altKey || e.ctrlKey || e.metaKey) return;
  e.preventDefault(); editor.setRangeText("  ", editor.selectionStart, editor.selectionEnd, "end");
  editor.dispatchEvent(new Event("input"));
});

// download what's on screen as OBJ: quads and n-gons, one object per part, Y up
document.getElementById("obj").addEventListener("click", () => {
  if (!last) return;
  const out = ["# " + data.title + " - Code Shapes, metres, Y up"];
  const vert = (v, i) => out.push("v " + [v[3 * i], v[3 * i + 2], -v[3 * i + 1]].map((x) => +x.toPrecision(7)).join(" "));
  if (last.cut) {
    const { polys, owners } = CodeShapes.polygonsOf(last.cut);
    for (let i = 0; i < last.cut.verts.length / 3; i++) vert(last.cut.verts, i);
    [...new Set(owners)].sort((a, b) => a - b).forEach((who) => {
      out.push("o " + (who >= 0 ? last.parts[who].name : "shape"));
      polys.forEach((p, k) => { if (owners[k] === who) out.push("f " + p.map((i) => i + 1).join(" ")); });
    });
  } else {
    let base = 1;
    for (const part of last.parts) {
      const v = part.solid.verts;
      out.push("o " + part.name);
      for (let i = 0; i < v.length / 3; i++) vert(v, i);
      for (const p of part.solid.polygons()) out.push("f " + p.map((i) => i + base).join(" "));
      base += v.length / 3;
    }
  }
  const text = out.join("\n") + "\n", faces = out.filter((l) => l[0] === "f").length;
  const save = () => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([text], { type: "text/plain" }));
    a.download = (document.getElementById("title").textContent || "shape").replace(/[^\w .-]+/g, "").trim().replace(/\s+/g, "_") + ".obj";
    a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
  // inside a frame (an embedded preview) downloads are often blocked: copy the text instead
  if (window.self !== window.top && navigator.clipboard) {
    navigator.clipboard.writeText(text).then(() => { status.hidden = false; status.textContent = "OBJ copied: " + faces.toLocaleString() + " faces. Paste it into a file ending .obj"; }, save);
  } else save();
});
document.getElementById("reset").addEventListener("click", () => {
  inputs.forEach(([input, p, show]) => { const d = p.home !== undefined ? p.home : p.default; input.value = d; values[p.name] = d; show(); });
  clock.t = 0; showTime();
  build(); home();
});

// keep the model in the part of the screen the panel doesn't cover
function resize() {
  const w = stage.clientWidth, h = stage.clientHeight, r = panel.getBoundingClientRect();
  if (!w || !h) return;
  renderer.setSize(w, h, false); camera.aspect = w / h;
  const across = r.width > w * 0.6;                            // across the bottom (phones), or down the left
  const dx = across ? 0 : Math.min(r.right, w * 0.5), dy = across ? Math.min(h - r.top, h * 0.5) : 0;
  camera.setViewOffset(w, h, -dx / 2, dy / 2, w, h);
  camera.updateProjectionMatrix();
  fitH = (w - dx) / w; fitV = (h - dy) / h;
  if (!sized) { sized = true; home(); }
}
window.addEventListener("resize", resize);
if (window.ResizeObserver) { const watch = new ResizeObserver(resize); watch.observe(panel); watch.observe(stage); }

// ---- particles: the shape's `particles` blocks, stepped and drawn on the graphics card -----
// CodeShapes.particleProgram writes each block as GLSL. Where a particle is and how fast it is
// going live in two float textures; one draw of a square steps every particle at once. Blocks
// whose motion is plain maths of age have no textures at all: the vertex shader places them.
const systems = new Map(), hiddenParts = new Set(), sparks = new THREE.Group();
scene.add(sparks);
const quadScene = new THREE.Scene(), quadCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2));
quad.frustumCulled = false; quadScene.add(quad);
const QUAD_VS = "#version 300 es\nin vec3 position;\nvoid main() { gl_Position = vec4(position.xy, 0.0, 1.0); }\n";
const OUT_CHUNK = THREE.ShaderChunk.colorspace_fragment ? "colorspace_fragment" : "encodings_fragment";
const POINT_VS = `
uniform float uPx;
varying vec4 vTint;
void main() {
  csParticle(gl_VertexID);
  vec4 mv = modelViewMatrix * vec4(cs_at.x, cs_at.z, -cs_at.y, 1.0);
  float px = cs_size * uPx / max(-mv.z, 1e-6);
  gl_Position = cs_show && cs_size > 0.0 ? projectionMatrix * mv : vec4(2.0, 2.0, 2.0, 1.0);
  gl_PointSize = max(px, 1.0);
  vTint = vec4(cs_tint, cs_alpha * min(px, 1.0));
}`;
const POINT_FS = `
uniform float uGlow;
varying vec4 vTint;
void main() {
  float r = length(gl_PointCoord - 0.5) * 2.0;
  if (r > 1.0) discard;
  gl_FragColor = vec4(vTint.rgb, vTint.a * (uGlow > 0.5 ? 1.0 - r * r : smoothstep(1.0, 0.8, r)));
  #include <tonemapping_fragment>
  #include <${OUT_CHUNK}>
}`;
const INSTANCE_FN = `
varying vec3 csTint;
uniform float uTumble, uReach, uLie, uLift;
mat3 cs_turn; float cs_scale; vec3 cs_place;
mat3 csAbout(vec3 a, float t) {              // a turn of t about the axis a
  float c = cos(t), s = sin(t), k = 1.0 - c;
  return mat3(a.x * a.x * k + c, a.y * a.x * k + a.z * s, a.z * a.x * k - a.y * s,
              a.x * a.y * k - a.z * s, a.y * a.y * k + c, a.z * a.y * k + a.x * s,
              a.x * a.z * k + a.y * s, a.y * a.z * k - a.x * s, a.z * a.z * k + c);
}
void csInstance() {
  csParticle(gl_InstanceID);
  cs_scale = cs_show ? cs_size : 0.0;
  cs_place = vec3(cs_at.x, cs_at.z, -cs_at.y);
  cs_turn = mat3(1.0);
  if (uTumble > 0.5) {                       // turning over and over about an axis of its own
    vec3 axis = vec3(csRandOf(gl_InstanceID, 201.0), csRandOf(gl_InstanceID, 202.0), csRandOf(gl_InstanceID, 203.0)) * 2.0 - 1.0;
    axis = dot(axis, axis) > 1e-6 ? normalize(axis) : vec3(1.0, 0.0, 0.0);
    cs_turn = csAbout(axis, 6.283185307 * (cs_turns * cs_age + csRandOf(gl_InstanceID, 204.0)));
    if (uLie > 0.5) {                        // it can't stand on edge in the floor: it lies down as it lands
      float lie = 1.0 - smoothstep(0.15, 1.0, (cs_at.z - csFloorAt()) / max(uReach * cs_size, 1e-9));
      if (lie > 0.0) {
        float yaw = 6.283185307 * csRandOf(gl_InstanceID, 205.0);
        vec3 lying = vec3(cos(yaw), 0.0, -sin(yaw));
        vec3 Y = normalize(mix(cs_turn[1], vec3(0.0, cs_turn[1].y < 0.0 ? -1.0 : 1.0, 0.0), lie));
        vec3 X = mix(cs_turn[0], lying, lie);
        X -= Y * dot(X, Y);
        X = dot(X, X) > 1e-8 ? normalize(X) : normalize(lying - Y * dot(lying, Y));
        if (cs_turn[1].y < 0.0) cs_place.y += lie * uLift * cs_scale;      // lying on its other face, it still rests on the floor, not in it
        cs_turn = mat3(X, Y, cross(X, Y));
      }
    }
  } else {
    vec3 d = vec3(cs_going.x, cs_going.z, -cs_going.y);
    float fast = length(d);
    if (fast > 1e-6) {
      d /= fast;                             // the part's own up, along the way it is going
      if (d.y < 0.999) { vec3 X = normalize(cross(abs(d.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), d)); cs_turn = mat3(X, d, cross(X, d)); }
    }
  }
  csTint = cs_tint;
}`;
// ---- water: a `water` block's particles drawn as one surface ------------------------------
// Each particle is drawn as a ball into a texture of how far away the nearest water is (with
// the shape's own parts drawn into its depth first, so they hide what is behind them), and
// again, added up, into one of how much water the eye looks through. The first is smoothed
// (keeping edges where the depth jumps) until the balls run together, and a last pass over
// the screen turns it into a surface: its slope from the depth, a mirror at grazing angles,
// a highlight from the sun, and colour that deepens with thickness.
const WATER_VS = `
uniform float uPx;
varying vec3 vEye;
varying float vR;
varying vec3 vTint;
void main() {
  csParticle(gl_VertexID);
  vec4 mv = modelViewMatrix * vec4(cs_at.x, cs_at.z, -cs_at.y, 1.0);
  vEye = mv.xyz; vR = 0.5 * cs_size; vTint = cs_tint;
  gl_Position = cs_show && cs_size > 0.0 ? projectionMatrix * mv : vec4(2.0, 2.0, 2.0, 1.0);
  gl_PointSize = cs_size * uPx / max(-mv.z, 1e-6);
}`;
const WATER_BALL = `
uniform mat4 uProj;
varying vec3 vEye;
varying float vR;
varying vec3 vTint;
void main() {
  vec2 c = gl_PointCoord * 2.0 - 1.0;
  float rr = dot(c, c);
  if (rr > 1.0) discard;
  float out_ = sqrt(1.0 - rr);
  BODY
}`;
const WATER_DEPTH_FS = WATER_BALL.replace("BODY", `vec3 eye = vEye + vec3(c.x * vR, -c.y * vR, out_ * vR);
  vec4 clip = uProj * vec4(eye, 1.0);
  gl_FragDepth = clip.z / clip.w * 0.5 + 0.5;
  gl_FragColor = vec4(-eye.z, vTint);`);
const WATER_THICK_FS = WATER_BALL.replace("BODY", "gl_FragColor = vec4(2.0 * out_, 0.0, 0.0, 1.0);");
const WATER_BLUR_FS = `#version 300 es
precision highp float; precision highp sampler2D;
uniform sampler2D tIn;
uniform vec2 uDir, uTexel;
uniform float uReach, uPxW;
out vec4 oSmooth;
void main() {
  vec2 uv = gl_FragCoord.xy * uTexel;
  vec4 mid = texture(tIn, uv);
  if (mid.r <= 0.0) { oSmooth = vec4(0.0); return; }
  float reach = clamp(uReach * uPxW / mid.r, 1.0, 32.0), total = 0.0;
  vec4 sum = vec4(0.0);
  for (int k = -16; k <= 16; k++) {
    float t = float(k) / 16.0;
    vec4 s = texture(tIn, uv + uDir * uTexel * (t * reach));
    if (s.r <= 0.0) continue;
    float jump = (s.r - mid.r) / uReach, w = exp(-3.0 * t * t - 0.12 * jump * jump);
    sum += s * w; total += w;
  }
  oSmooth = sum / total;
}`;
const WATER_FINAL_VS = "varying vec2 vUv;\nvoid main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }";
const WATER_FINAL_FS = `
uniform sampler2D tSurf, tThick;
uniform vec2 uTexel;
uniform vec4 uLens;
uniform mat4 uProj;
uniform float uBack;
uniform vec3 uSunView, uUpView, uSky, uHorizon, uGround;
varying vec2 vUv;
vec3 eyeAt(vec2 uv, float d) { vec2 ndc = uv * 2.0 - 1.0; return vec3((ndc.x + uLens.z) / uLens.x * d, (ndc.y + uLens.w) / uLens.y * d, -d); }
void main() {
  vec4 s = texture2D(tSurf, vUv);
  float d = s.r;
  if (d <= 0.0) discard;
  vec3 p = eyeAt(vUv, d);
  vec2 dx = vec2(uTexel.x, 0.0), dy = vec2(0.0, uTexel.y);
  float l = texture2D(tSurf, vUv - dx).r, r = texture2D(tSurf, vUv + dx).r, b = texture2D(tSurf, vUv - dy).r, t = texture2D(tSurf, vUv + dy).r;
  // the slope, from whichever neighbour on each side is nearer in depth (so an edge isn't smeared)
  vec3 across = r > 0.0 && (l <= 0.0 || abs(r - d) < abs(d - l)) ? eyeAt(vUv + dx, r) - p : (l > 0.0 ? p - eyeAt(vUv - dx, l) : vec3(1.0, 0.0, 0.0));
  vec3 upward = t > 0.0 && (b <= 0.0 || abs(t - d) < abs(d - b)) ? eyeAt(vUv + dy, t) - p : (b > 0.0 ? p - eyeAt(vUv - dy, b) : vec3(0.0, 1.0, 0.0));
  vec3 n = normalize(cross(across, upward));
  if (n.z < 0.0) n = -n;
  vec3 V = normalize(-p), R = reflect(-V, n);
  float mirror = 0.02 + 0.98 * pow(1.0 - max(dot(n, V), 0.0), 5.0), up = dot(R, uUpView), sun = max(dot(R, uSunView), 0.0);
  vec3 sky = mix(uGround, mix(uHorizon, uSky, smoothstep(0.0, 0.9, up)), smoothstep(-0.3, 0.05, up));
  float glint = pow(sun, 260.0) * 5.0 + pow(sun, 28.0) * 0.2;
  float body = 1.0 - exp(-0.16 * texture2D(tThick, vUv).r);
  vec3 inner = s.gba * mix(0.95, 0.45, body) * (0.65 + 0.35 * max(dot(n, uSunView), 0.0));
  vec4 clip = uProj * vec4(eyeAt(vUv, d + uBack), 1.0);        // set back a little, so water lying against a wall doesn't show through it
  gl_FragDepth = clip.z / clip.w * 0.5 + 0.5;
  gl_FragColor = vec4(mix(inner, sky, mirror) + glint, clamp(mix(0.5 + 0.45 * body, 1.0, mirror) + glint, 0.0, 1.0));
  #include <tonemapping_fragment>
  #include <${OUT_CHUNK}>
}`;
const water = { depth: null, thick: null, a: null, b: null, solid: new THREE.MeshBasicMaterial({ colorWrite: false, side: THREE.DoubleSide }),
  blur: new THREE.RawShaderMaterial({ vertexShader: QUAD_VS, fragmentShader: WATER_BLUR_FS, uniforms: { tIn: { value: null }, uDir: { value: new THREE.Vector2(1, 0) },
    uTexel: { value: new THREE.Vector2() }, uReach: { value: 0.01 }, uPxW: { value: 1 } } }),
  final: new THREE.ShaderMaterial({ vertexShader: WATER_FINAL_VS, fragmentShader: WATER_FINAL_FS, transparent: true, depthTest: true, depthWrite: true,
    uniforms: { tSurf: { value: null }, tThick: { value: null }, uTexel: { value: new THREE.Vector2() }, uLens: { value: new THREE.Vector4() }, uProj: { value: camera.projectionMatrix }, uBack: { value: 0 },
      uSunView: { value: new THREE.Vector3() }, uUpView: { value: new THREE.Vector3() },
      uSky: { value: new THREE.Color(dark ? 0x25304a : 0x5f8fd8) }, uHorizon: { value: new THREE.Color(dark ? 0x1a2420 : 0xcfe0f2) }, uGround: { value: new THREE.Color(dark ? 0x0c100e : 0x6f6a60) } } }),
  scene: new THREE.Scene() };
water.screen = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), water.final);
water.screen.frustumCulled = false; water.scene.add(water.screen);
function drawWater() {
  const wet = [...systems.values()].filter((sys) => sys.waterScene);
  if (!wet.length) return;
  const size = renderer.getDrawingBufferSize(new THREE.Vector2()), k = Math.min(1, 720 / size.y);
  const w = Math.max(2, Math.round(size.x * k)), h = Math.max(2, Math.round(size.y * k)), px = 1 / (2 * Math.tan(camera.fov * Math.PI / 360));
  if (!water.depth || water.depth.width !== w || water.depth.height !== h) {
    for (const t of [water.depth, water.thick, water.a, water.b]) if (t) t.dispose();
    const make = (tw, th, type, filter, depthBuffer) => new THREE.WebGLRenderTarget(tw, th, { type, format: THREE.RGBAFormat, minFilter: filter, magFilter: filter, depthBuffer, stencilBuffer: false });
    water.depth = make(w, h, THREE.FloatType, THREE.NearestFilter, true);
    water.depth.depthTexture = new THREE.DepthTexture(w, h, THREE.UnsignedIntType);     // a fine depth: water lies millimetres from the walls
    water.a = make(w, h, THREE.FloatType, THREE.NearestFilter, false); water.b = make(w, h, THREE.FloatType, THREE.NearestFilter, false);   // never blended across an edge: that would invent depths
    water.thick = make(Math.max(1, w >> 1), Math.max(1, h >> 1), THREE.HalfFloatType, THREE.LinearFilter, false);
  }
  const f = water.final.uniforms, m = camera.projectionMatrix.elements, bu = water.blur.uniforms;
  f.uLens.value.set(m[0], m[5], m[8], m[9]);
  f.uSunView.value.copy(sun.position).normalize().transformDirection(camera.matrixWorldInverse);
  f.uUpView.value.set(0, 1, 0).transformDirection(camera.matrixWorldInverse);
  f.uTexel.value.set(1 / w, 1 / h); bu.uTexel.value.set(1 / w, 1 / h); bu.uPxW.value = h * px;
  renderer.autoClear = false;
  for (const sys of wet) {
    // how far away the nearest water is. Everything solid goes into this picture's depth first,
    // so water behind a wall never gets into it: smoothing can't then bring hidden water forward
    emptied(water.depth);
    const background = scene.background, shadows = renderer.shadowMap.autoUpdate;
    scene.background = null; scene.overrideMaterial = water.solid; sparks.visible = ground.visible = false; renderer.shadowMap.autoUpdate = false;
    renderer.render(scene, camera);                                        // the parts only: the ground is just a shadow, and hides nothing
    scene.background = background; scene.overrideMaterial = null; sparks.visible = ground.visible = true; renderer.shadowMap.autoUpdate = shadows;
    sys.u.uPx.value = h * px; sys.object.material = sys.depthMat; renderer.render(sys.waterScene, camera);
    emptied(water.thick);                                                  // how much water the eye looks through
    sys.u.uPx.value = (h >> 1) * px; sys.object.material = sys.thickMat; renderer.render(sys.waterScene, camera);
    bu.uReach.value = 2.2 * sys.program.sizeHint;
    let from = water.depth;
    for (let round = 0; round < 2; round++) {                              // smoothed, across then up, twice
      bu.tIn.value = from.texture; bu.uDir.value.set(1, 0); pass(water.blur, water.a);
      bu.tIn.value = water.a.texture; bu.uDir.value.set(0, 1); pass(water.blur, water.b);
      from = water.b;
    }
    f.tSurf.value = water.b.texture; f.tThick.value = water.thick.texture; f.uBack.value = 0.4 * sys.program.sizeHint;
    renderer.setRenderTarget(null); renderer.render(water.scene, quadCam);
  }
  renderer.autoClear = true;
}
function stateTarget(w, h) {
  const opts = { type: THREE.FloatType, format: THREE.RGBAFormat, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, depthBuffer: false, stencilBuffer: false };
  const t = THREE.WebGLMultipleRenderTargets ? new THREE.WebGLMultipleRenderTargets(w, h, 2, opts) : new THREE.WebGLRenderTarget(w, h, Object.assign({ count: 2 }, opts));
  t.maps = Array.isArray(t.texture) ? t.texture : t.textures;
  return t;
}
function cellTarget(w, h, type) {
  return new THREE.WebGLRenderTarget(w, h, { type, format: THREE.RGBAFormat, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, depthBuffer: false, stencilBuffer: false });
}
function dropSystem(sys) {
  sparks.remove(sys.object);
  sys.object.geometry.dispose(); sys.object.material.dispose();
  for (const m of [sys.depthMat, sys.thickMat]) if (m) m.dispose();
  for (const t of [sys.a, sys.b, sys.mid, sys.probeTarget, sys.tally, sys.want, sys.heldA, sys.heldB, sys.give]) if (t) t.dispose();
  for (const t of [sys.emitP, sys.emitN, sys.gridTex, sys.wallTex]) if (t) t.dispose();
  for (const m of [sys.stepMat, sys.kickMat, sys.moveMat, sys.pileMat, sys.pressMat, sys.giveMat]) if (m) m.dispose();
  if (sys.splat) { sys.splat.geometry.dispose(); sys.splat.material.dispose(); }
}
function syncParticles(parts) {
  hiddenParts.clear();
  if (!shape.particles.length) { for (const sys of systems.values()) dropSystem(sys); systems.clear(); return; }
  if (!renderer.capabilities.isWebGL2) throw new Error("particles need WebGL 2, which this browser doesn't have");
  const names = shape.particles.map((b) => b[0]), by = new Map(parts.map((p) => [p.name, p.solid]));
  for (const [name, sys] of systems) if (!names.includes(name)) { dropSystem(sys); systems.delete(name); }
  for (const name of names) {
    const pr = CodeShapes.particleProgram(shape, name, fixed());
    const made = [pr.step, pr.draw, pr.count, pr.glow, pr.shape, pr.water, pr.fluid ? pr.fluid.kick + pr.fluid.move + pr.fluid.pile : ""].join("\n"), set = JSON.stringify(pr.fixed);
    let sys = systems.get(name);
    if (!sys || sys.made !== made) {
      if (sys) dropSystem(sys);
      const u = { uTumble: { value: 0 }, uReach: { value: 0 }, uLie: { value: 0 }, uLift: { value: 0 }, uWhen: { value: 0 }, uStart: { value: pr.start }, uLap: { value: 0 }, tEmitP: { value: null }, tEmitN: { value: null }, uEmitCount: { value: pr.emitCount },
        tPos: { value: null }, tVel: { value: null }, uRow: { value: pr.row }, uDt: { value: pr.dt }, uReset: { value: 0 }, tGrid: { value: null },
        uGridLow: { value: new THREE.Vector3() }, uGridCell: { value: new THREE.Vector3(1, 1, 1) }, uGridReach: { value: 1 }, uAhead: { value: 0 }, uPx: { value: 1 }, uGlow: { value: pr.glow ? 1 : 0 }, uProbeRow: { value: pr.row },
        uBoxLow: { value: new THREE.Vector3() }, tWall: { value: null }, tTally: { value: null }, tWant: { value: null }, tHeld: { value: null }, tGive: { value: null } };
      for (const n of pr.uniforms) u["s_" + n] = { value: 0 };
      sys = { name, made, u, done: 0, fresh: true };
      if (!pr.pure) {
        sys.a = stateTarget(pr.row, pr.row); sys.b = stateTarget(pr.row, pr.row);
        sys.stepMat = new THREE.RawShaderMaterial({ vertexShader: QUAD_VS, fragmentShader: pr.fluid ? pr.fluid.kick : pr.step, uniforms: u });
      }
      if (pr.fluid) {                        // a liquid: the particles are shared out over a box of cells between two half steps
        const f = pr.fluid, pass = (code) => new THREE.RawShaderMaterial({ vertexShader: QUAD_VS, fragmentShader: code, uniforms: u });
        sys.mid = stateTarget(pr.row, pr.row);
        // sums are added up by blending, which every device can do into half floats; full floats need an extension
        sys.tally = cellTarget(f.atlas[0], f.atlas[1], renderer.extensions.has("EXT_float_blend") ? THREE.FloatType : THREE.HalfFloatType);
        for (const k of ["want", "heldA", "heldB", "give"]) sys[k] = cellTarget(f.atlas[0], f.atlas[1], THREE.FloatType);
        sys.kickMat = sys.stepMat; sys.moveMat = pass(f.move); sys.pileMat = pass(f.pile); sys.pressMat = pass(f.press); sys.giveMat = pass(f.give);
        const eight = new THREE.BufferGeometry();
        eight.setAttribute("position", new THREE.BufferAttribute(new Uint8Array(8 * Math.max(pr.count, 1)), 1));
        eight.setDrawRange(0, 8 * pr.count);
        sys.splat = new THREE.Points(eight, new THREE.RawShaderMaterial({ vertexShader: f.splatVertex, fragmentShader: f.splatFragment, uniforms: u, transparent: true,
          depthTest: false, depthWrite: false, blending: THREE.CustomBlending, blendEquation: THREE.AddEquation, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor,
          blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneFactor }));
        sys.splat.frustumCulled = false;
        sys.splatScene = new THREE.Scene(); sys.splatScene.add(sys.splat);
        u.uBoxLow.value.fromArray(f.low);
      }
      if (pr.shape) {
        const mat = new THREE.MeshStandardMaterial({ color: lin(data.colors[pr.shape] || data.color), roughness: data.roughness, metalness: data.metalness, side: THREE.DoubleSide });
        mat.onBeforeCompile = (shader) => {
          Object.assign(shader.uniforms, u);
          shader.vertexShader = shader.vertexShader.replace("#include <common>", "#include <common>\n" + pr.draw + INSTANCE_FN)
            .replace("#include <beginnormal_vertex>", "#include <beginnormal_vertex>\ncsInstance();\nobjectNormal = cs_turn * objectNormal;")
            .replace("#include <begin_vertex>", "#include <begin_vertex>\ntransformed = cs_turn * (transformed * cs_scale) + cs_place;");
          shader.fragmentShader = shader.fragmentShader.replace("#include <common>", "#include <common>\nvarying vec3 csTint;")
            .replace("#include <color_fragment>", "#include <color_fragment>\ndiffuseColor.rgb *= csTint;");
        };
        mat.customProgramCacheKey = () => made;
        sys.object = new THREE.InstancedMesh(new THREE.BufferGeometry(), mat, Math.max(pr.count, 1));
        const same = new THREE.Matrix4();
        for (let k = 0; k < Math.max(pr.count, 1); k++) sys.object.setMatrixAt(k, same);
        sys.object.count = pr.count; sys.object.receiveShadow = true;
      } else {
        const g = new THREE.BufferGeometry();
        g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3 * Math.max(pr.count, 1)), 3));
        g.setDrawRange(0, pr.count);
        if (pr.water) {                      // drawn as one surface, after everything else: see drawWater
          u.uProj = { value: camera.projectionMatrix };
          sys.depthMat = new THREE.ShaderMaterial({ uniforms: u, vertexShader: pr.draw + WATER_VS, fragmentShader: WATER_DEPTH_FS, blending: THREE.NoBlending });
          sys.thickMat = new THREE.ShaderMaterial({ uniforms: u, vertexShader: pr.draw + WATER_VS, fragmentShader: WATER_THICK_FS, transparent: true, depthTest: false, depthWrite: false,
            blending: THREE.CustomBlending, blendEquation: THREE.AddEquation, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor, blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneFactor });
          sys.object = new THREE.Points(g, sys.depthMat);
          sys.waterScene = new THREE.Scene(); sys.waterScene.add(sys.object);
        } else sys.object = new THREE.Points(g, new THREE.ShaderMaterial({ uniforms: u, vertexShader: pr.draw + POINT_VS, fragmentShader: POINT_FS,
          transparent: true, depthWrite: !pr.glow, blending: pr.glow ? THREE.AdditiveBlending : THREE.NormalBlending }));
      }
      sys.object.frustumCulled = false; sys.object.name = "particles " + name;
      if (!sys.waterScene) sparks.add(sys.object);
      systems.set(name, sys);
    }
    if (sys.set !== set) { sys.set = set; sys.fresh = true; }          // a slider moved: run them in again
    sys.program = pr;
    sys.u.uStart.value = pr.start; sys.u.uDt.value = pr.dt;
    // where they are born, and what they bounce off: laid out again only when that part changed
    const from = pr.source.map((n) => by.get(n));
    if (!sys.from || from.length !== sys.from.length || from.some((f, k) => f !== sys.from[k]) || sys.emitCount !== pr.emitCount) {
      const table = CodeShapes.emitTable(pr, parts);
      for (const t of [sys.emitP, sys.emitN]) if (t) t.dispose();
      const tex = (d) => { const t = new THREE.DataTexture(d, table.width, table.height, THREE.RGBAFormat, THREE.FloatType); t.minFilter = t.magFilter = THREE.NearestFilter; t.needsUpdate = true; return t; };
      sys.emitP = tex(table.points); sys.emitN = tex(table.normals);
      sys.u.tEmitP.value = sys.emitP; sys.u.tEmitN.value = sys.emitN; sys.u.uEmitCount.value = pr.emitCount;
      if (sys.from && !pr.sourceMoves) sys.fresh = true;
      sys.from = from; sys.emitCount = pr.emitCount;
    }
    if (pr.collide && sys.wall !== by.get(pr.collide)) {
      const grid = CodeShapes.distanceGrid(by.get(pr.collide));
      sys.gridData = grid;
      if (sys.gridTex) sys.gridTex.dispose();
      sys.gridTex = new THREE.Data3DTexture(grid.data, grid.across, grid.across, grid.across);
      sys.gridTex.format = THREE.RGBAFormat; sys.gridTex.type = THREE.FloatType; sys.gridTex.minFilter = sys.gridTex.magFilter = THREE.NearestFilter;
      sys.gridTex.unpackAlignment = 1; sys.gridTex.needsUpdate = true;
      sys.u.tGrid.value = sys.gridTex; sys.u.uGridLow.value.fromArray(grid.low); sys.u.uGridCell.value.fromArray(grid.cell);
      sys.u.uGridReach.value = Math.min(grid.cell[0], grid.cell[1], grid.cell[2]) / 3;
      if (sys.wall && !pr.collideMoves) sys.fresh = true;
      sys.wall = by.get(pr.collide);
    }
    if (pr.fluid && (!sys.wallTex || sys.wallOf !== sys.wall || sys.wallFloor !== pr.floor)) {       // the cells that are inside something solid
      if (sys.wallTex) sys.wallTex.dispose();
      sys.wallTex = new THREE.DataTexture(CodeShapes.fluidWalls(pr, pr.collide ? sys.gridData : null), pr.fluid.atlas[0], pr.fluid.atlas[1], THREE.RedFormat, THREE.FloatType);
      sys.wallTex.minFilter = sys.wallTex.magFilter = THREE.NearestFilter; sys.wallTex.needsUpdate = true;
      sys.u.tWall.value = sys.wallTex; sys.wallOf = sys.wall; sys.wallFloor = pr.floor;
    }
    if (pr.shape) {
      hiddenParts.add(pr.shape);
      if (sys.drawn !== by.get(pr.shape)) {
        sys.object.geometry.dispose(); sys.object.geometry = geometry(by.get(pr.shape)); sys.drawn = by.get(pr.shape);
        const at = sys.object.geometry.getAttribute("position"); let far = 0, low = Infinity, high = -Infinity;
        for (let k = 0; k < at.count; k++) {       // how far the part reaches from its own middle, and how far below and above it
          far = Math.max(far, Math.hypot(at.getX(k), at.getY(k), at.getZ(k))); low = Math.min(low, at.getY(k)); high = Math.max(high, at.getY(k));
        }
        sys.reach = far; sys.lift = at.count ? low + high : 0;
      }
      sys.u.uReach.value = sys.reach || 0; sys.u.uLift.value = sys.lift || 0; sys.u.uTumble.value = pr.tumble ? 1 : 0; sys.u.uLie.value = pr.tumble && pr.floor !== null ? 1 : 0;
    }
  }
}
function setClockUniforms(sys, when) {
  const c = CodeShapes.particleClock(shape, sys.program, when);
  sys.u.uWhen.value = c.when; sys.u.uLap.value = c.lap;
  for (const n of sys.program.uniforms) sys.u["s_" + n].value = c.s[n];
}
function pass(material, into) { quad.material = material; renderer.setRenderTarget(into); renderer.render(quadScene, quadCam); }
const wasColor = new THREE.Color();
function emptied(target) {                   // to all zeros, whatever the page's own clear colour is
  const alpha = renderer.getClearAlpha();
  renderer.getClearColor(wasColor);
  renderer.setRenderTarget(target); renderer.setClearColor(0x000000, 0); renderer.clear(); renderer.setClearColor(wasColor, alpha);
}
function stepSystem(sys, reset) {
  const pr = sys.program, u = sys.u;
  if (!reset) setClockUniforms(sys, pr.start + (sys.done + 1) * pr.dt);
  u.uReset.value = reset ? 1 : 0;
  u.tPos.value = sys.a.maps[0]; u.tVel.value = sys.a.maps[1];
  if (pr.fluid && !reset) {
    pass(sys.kickMat, sys.mid);                                            // push every particle
    u.tPos.value = sys.mid.maps[0]; u.tVel.value = sys.mid.maps[1];
    emptied(sys.tally);                                                    // share them out over the box, adding up
    renderer.autoClear = false; renderer.render(sys.splatScene, quadCam); renderer.autoClear = true;
    u.tTally.value = sys.tally.texture;
    pass(sys.pileMat, sys.want);                                           // how fast each cell is piling up
    u.tWant.value = sys.want.texture;
    for (let k = 0; k < pr.fluid.rounds; k++) {                            // the pressure that cancels it
      u.tHeld.value = sys.heldA.texture;
      pass(sys.pressMat, sys.heldB);
      const h = sys.heldA; sys.heldA = sys.heldB; sys.heldB = h;
    }
    u.tHeld.value = sys.heldA.texture;
    pass(sys.giveMat, sys.give);                                           // the flow gives way
    u.tGive.value = sys.give.texture;
    pass(sys.moveMat, sys.b);                                              // and every particle takes that on and moves
  } else {
    pass(sys.stepMat, sys.b);
    if (pr.fluid) for (const t of [sys.heldA, sys.heldB]) emptied(t);
  }
  renderer.setRenderTarget(null);
  const was = sys.a; sys.a = sys.b; sys.b = was;
  u.tPos.value = sys.a.maps[0]; u.tVel.value = sys.a.maps[1];
  if (!reset) sys.done++;
}
const MOST_STEPS = 1500, MOST_FLUID_STEPS = 48;      // in one frame; a long run-in is spread over a few
function runParticles() {
  const size = renderer.getDrawingBufferSize(new THREE.Vector2());
  for (const sys of systems.values()) {
    const pr = sys.program;
    sys.u.uPx.value = size.y / (2 * Math.tan(camera.fov * Math.PI / 360));
    if (pr.pure) { setClockUniforms(sys, pr.length ? shape.clock(at()).time : clock.t); continue; }
    if (sys.fresh) { stepSystem(sys, true); sys.done = 0; sys.fresh = false; }
    const now = pr.start + sys.done * pr.dt;
    let want = pr.length ? shape.clock(at()).time : clock.t;
    if (pr.loop) want += pr.loop * Math.max(0, Math.ceil((now - pr.dt - want) / pr.loop));   // round the loop, never back
    else if (want < now - pr.dt) { stepSystem(sys, true); sys.done = 0; }
    const goal = Math.floor((want - pr.start) * pr.rate + 1e-6);
    for (let k = 0; k < (pr.fluid ? MOST_FLUID_STEPS : MOST_STEPS) && sys.done < goal; k++) stepSystem(sys, false);
    if (sys.done === 0) setClockUniforms(sys, pr.start);
    const ahead = want - (pr.start + sys.done * pr.dt);
    sys.u.uAhead.value = ahead > 0 && ahead < 2 * pr.dt ? ahead : 0;       // drawn a little on from the last step, so motion is smooth
    sys.behind = goal - sys.done;
  }
}
// for checking against the reference: every particle as drawn, read back from the graphics card
window.particleProbe = function (name) {
  const sys = systems.get(name || [...systems.keys()][0]);
  if (!sys) return null;
  const pr = sys.program, gl = renderer.getContext(), n = pr.row * pr.row;
  if (!sys.probeTarget) { sys.probeTarget = stateTarget(pr.row, pr.row); sys.probeMat = new THREE.RawShaderMaterial({ vertexShader: QUAD_VS, fragmentShader: pr.probe, uniforms: sys.u }); }
  const a = new Float32Array(4 * n), b = new Float32Array(4 * n), was = sys.u.uAhead.value;
  sys.u.uAhead.value = 0;
  quad.material = sys.probeMat;
  renderer.setRenderTarget(sys.probeTarget); renderer.render(quadScene, quadCam);
  gl.readBuffer(gl.COLOR_ATTACHMENT0); gl.readPixels(0, 0, pr.row, pr.row, gl.RGBA, gl.FLOAT, a);
  gl.readBuffer(gl.COLOR_ATTACHMENT1); gl.readPixels(0, 0, pr.row, pr.row, gl.RGBA, gl.FLOAT, b);
  gl.readBuffer(gl.COLOR_ATTACHMENT0);
  renderer.setRenderTarget(null);
  sys.u.uAhead.value = was;
  return { name: sys.name, count: pr.count, pure: pr.pure, done: sys.done, behind: sys.behind || 0, when: sys.u.uWhen.value, where: Array.from(a.subarray(0, 4 * pr.count)), look: Array.from(b.subarray(0, 4 * pr.count)) };
};

// for checking a liquid: one of its cell textures ("tally", "want", "heldA", "give"), read back
window.particleCells = function (which, name) {
  const sys = systems.get(name || [...systems.keys()][0]);
  if (!sys || !sys[which]) return null;
  const t = sys[which], gl = renderer.getContext(), out = new Float32Array(4 * t.width * t.height);
  renderer.setRenderTarget(t); gl.readPixels(0, 0, t.width, t.height, gl.RGBA, gl.FLOAT, out); renderer.setRenderTarget(null);
  return { width: t.width, height: t.height, data: Array.from(out) };
};

function frame(now) {
  const dt = Math.min(Math.max((now - clock.last) / 1000, 0), 0.1);
  clock.last = now;
  if (clock.shown && clock.playing) {
    clock.t += dt;
    if (clock.length && clock.mode === "loop") clock.t %= clock.length;
    else if (clock.length && clock.t >= clock.length) { clock.t = clock.length; setPlaying(false); }
    showTime();
    if (clock.moving) build();
  }
  if (clock.keyed.size) {                    // a keyed slider shows where the animation has it
    let scope = null;
    try { scope = shape.values(at()); } catch (e) { scope = null; }
    if (scope) for (const [input, p, , out, digits] of inputs) if (clock.keyed.has(p.name)) { input.value = scope[p.name]; out.textContent = (+scope[p.name]).toFixed(digits); }
  }
  try { runParticles(); } catch (e) { showError(e.message); }
  controls.update(); depthRange(); renderer.render(scene, camera);
  drawWater();
}
// for checking: put the clock at a time, paused, and draw
window.shapeTime = function (t) { setPlaying(false); clock.t = t; showTime(); if (clock.moving) build(); frame(performance.now()); return clock.t; };
resize();
build();
clock.last = performance.now();
renderer.setAnimationLoop(frame);
})();
</script>
"""
