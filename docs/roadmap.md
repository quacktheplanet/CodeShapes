# Roadmap

What works today, what is planned next, and the known limits. The reasoning behind the plan is
in [design.md](design.md).

## What works today

- **The language**: sliders, maths anywhere a number goes, profiles and paths, `revolve`,
  `extrude`, `sweep`, `loft`, `surface`, transforms, arrays and mirrors, rounds and chamfers,
  `displace`, `relax`, `drape`, and parts that add, subtract and intersect. See
  [language.md](language.md).
- **Two builds that agree**: Python (`codeshapes/`) and JavaScript (`codeshapes/shapes.js`).
  `tests/test_browser.py` builds the same shapes with both and compares every vertex and face.
- **Booleans** by Manifold, in Python and in the browser, with the same result.
- **A live page**: one HTML file with sliders, an editor for the source and an OBJ download.
- **A command line**: `codeshapes build`, `page` and `check`.
- **Export**: STL for printing, OBJ with quads and n-gons, and glTF with normals and a
  material per part.
- **Baked maps**: a `displace` can go into a normal map instead of into geometry, and ambient
  occlusion can be baked for any shape.
- **Time**: `time`, `frame` and `loop` in any maths, and an `animate` block with a length,
  looping or playing once, and keys on sliders. The topology holds from frame to frame, and
  only the parts that use the clock are rebuilt. An animation exports as one glTF file (morph
  targets) or a file for each frame.
- **Scatter**: copies of a part spread over other parts, thinned, masked, scaled and turned by
  maths, the same in both builds.
- **Particles**: a `particles` block (births on a part, forces, drag, a floor, collisions with a
  part, bursts, glow, a part drawn at each one). numpy is the reference; the page runs the same
  steps on the graphics card, checked against it in headless Chrome. Loops close exactly.
- **UVs without unwrapping**: UVs are carried through booleans, and glTF files get one layout
  for the whole shape, with every surface at the same scale and none overlapping.

## Next

These are the steps proposed in [design.md](design.md), in order.

1. **Provenance as data.** Every face, edge and vertex carries which part and command made it
   and where it sits on that command's surface, through every operation including booleans.
   Bevels by name, materials and UVs all read from this one layer.
2. **UVs by construction and glTF export.** *Mostly done:* glTF export with normals and a
   colour per part; UVs carried through booleans; one layout per shape with each surface scaled
   to its real size, packed without overlap, and its stretch measured. Round surfaces are cut into strips or by the way they face until
   they lie nearly flat. *Still to do:* let a shape state its texture resolution.
3. **Baking from code.** *Started:* `codeshapes build --bake` makes a light mesh and a normal
   map from the shape's own maths, with no high-poly mesh and no cage, for any shape, booleans
   included. The mesh keeps each `displace` on its vertices, so the outline is right, and the
   map carries the rest. Ambient occlusion can be baked too, and `--tolerance` chooses how much
   of each `refine` the mesh keeps. *Still to do:* height maps; rounds and bevels as map detail; parts
   that are moved or copied after their displace (they are built in full today).
4. **Materials as code.** *Done:* `color`, `roughness` and `metal` as maths of position, exported
   as glTF materials, painted into textures where they vary, and worked out at every pixel in the
   live page. *Still to do:* faces left by a cut take the look of the part they were cut from (a
   file gives them the cutter's look, the page the first part's); bumps and pictures as looks.
5. **Hand-made meshes as parts.** Import a mesh, then cut, drape and displace against it.
6. **One compiled core.** A single implementation that runs natively and in the browser,
   once a conformance suite exists to make the move safe.

## Known limits

### Bevels

- **Bevels.** The Python package and the browser build both build `bevel`, picking edges by
  every name in the language. Names given with `as`, and `cap`, are found by where the named
  edge is after the booleans, which is enough for bevels; step 1 above would carry them as
  data instead. Corners where three bevelled edges meet get a round patch at any angle,
  rims are mitred round bends, and a bevel ends on the face its edge stops at or fades out
  where there is no room for it. Still to do: corners where more than three bevelled edges
  meet, or whose edges lie on curved faces (the cuts cross there); a smoother patch for
  corners far from square (its facets now turn up to twice as far as the edges'); and one UV
  chart per bevelled run instead of one per edge.

### Cloth and growth

- **Drape is a height field.** Each vertex keeps its x and y and only moves up and down, so the
  cloth can't hang over an edge or fold. A real hanging cloth needs vertices that move in 3D,
  edge-length constraints and collision against the part. It can stay deterministic and
  slider-driven: n rounds, no timeline.
- **Drape only straight down.** An `along x|y|z` option would cover wraps and side drapes.
- **Many rounds lift the whole cloth.** With nothing pulling down, a lot of rounds raise
  everything toward the top. A weak pull toward the starting height would give a natural
  stopping point.
- **The hem of a drape at low stiffness** is a staircase where the cloth meets the floor (a
  square grid tracing a circle). More rounds or a finer sheet hide it; a real hanging cloth
  would fix it.
- **Growing isn't built.** Candidates, best first: differential growth on a curve or surface
  (coral, lettuce); branching by space colonisation or an L-system; patterns that spread over a
  surface by distance.
- **`relax keep size` has no way to hold a border.** An option to hold an open sheet's edge
  still would help.

### Time, scatter and particles

- **A moving shape is rebuilt on the processor.** A part that uses the clock is built again
  every frame (the pulse example, 4,700 vertices, takes about 40 ms a frame in a browser on two
  slow cores). The next step is to send such a part's mesh once and run its `surface` or
  `displace` maths in the vertex shader, as particles already do.
- **A moving glTF has no UVs or textures,** and is as big as its frames: the pulse example's 96
  frames are 12 MB.
- **A moving shape with booleans** is cut again every frame, and can't be one glTF file if the
  cut changes its faces (it can still be a file for each frame).
- **Particles are drawn by the live page only.** glTF has no particles; they export as PLY point
  clouds. There is no Blender side yet: CodeNodes carries its own copy of this language and has
  its own particle engine, and the two are not joined.
- **The page uses WebGL 2** (three.js 0.147). WebGPU compute would need the particle shaders
  written a second time in three.js's own shading language.
- **Collisions** are with one part, through a 32-point grid: fine features are rounded over.
- **A fluid is coarse.** Its box is two particles to a cell and 64 cells a side at most, the
  flow is settled on cell middles (not the staggered grid a careful solver uses), and the
  pressure is 30 rounds of averaging a step. It fills and levels; it doesn't make fine
  splashes, thin sheets or surface tension, and its pool stands about a sixth higher than
  it should. A fluid can't loop, and its particles are not checked one for one against the
  reference past the first quarter second (the motion is chaotic), only as a whole.
- **Water doesn't bend light.** The surface mirrors a made-up sky and takes a highlight from
  the sun, and what is behind shows through by plain see-through. Spray is drawn as separate
  balls. The surface is drawn at 720 lines at most and can show faint streaks.
- **A part drawn at each particle** (`shape`) casts no shadow, and is not hidden when the shape
  has booleans that join it to others.
- **Glow adds light,** so on the page's light background it washes out to white; it reads best
  on the dark theme.
- **Scatter** copies are real geometry, so 20,000 blades are 20,000 meshes joined. They are not
  yet kept as instances for a page or a glTF file to draw from one copy.

### Distance

- `distance()` and `signed_distance()` only work inside `displace`. It would be useful in `relax` strength, surface
  defs and profile maths.
- `distance()` measures to the part before its booleans, not to the final result.
- `nearest(part)` (the closest point, or its normal) would allow snapping and "grow toward"
  effects.

### Displacement

- Only along normals. Vector displacement (`displace x = …, y = …, z = …`) is not there.
- `refine` splits every face. Refining only where the amount changes fast would be lighter.
- No image-driven displacement. It needs UVs first (step 2).

### Counts and speed

- **Counts are planned at the sliders' defaults.** A slider that bends a surface or curve much
  more than its default leaves it coarse, which is why the column example sets `along 24` by
  hand. The planner could also try each slider's ends and take the most.
- **`detail` follows the finished size.** The tolerance is measured on the parts after
  `displace` and `drape` (not `relax`), so a finishing step that changes the size also
  changes the counts upstream.
- **Drape and `signed_distance` check every triangle.** `distance` uses a search tree; the
  cloth's ray-down lookup and the inside test still go through every triangle with a simple
  prune, which is fine to roughly 200,000 points against 1,000 triangles (under a second).

### Packaging

- Not on PyPI or npm yet. Install from a checkout (see the README).
