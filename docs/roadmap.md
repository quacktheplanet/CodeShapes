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
   map carries the rest. Ambient occlusion can be baked too. *Still to do:* height maps; a faster occlusion bake; choosing the mesh's detail
   from a tolerance instead of a `--refine` number; rounds and bevels as map detail; parts
   that are moved or copied after their displace (they are built in full today).
4. **Materials as code.** *Done in Python:* `color`, `roughness` and `metal` as maths of
   position, exported as glTF materials and painted into textures where they vary. *Still to
   do:* the same in the live page.
5. **Hand-made meshes as parts.** Import a mesh, then cut, drape and displace against it.
6. **One compiled core.** A single implementation that runs natively and in the browser,
   once a conformance suite exists to make the move safe.

## Known limits

### Bevels

- **Bevels are partial.** The Python package builds `bevel` on export, picking edges by angle,
  direction, part, `cut` and `join`. Still to do: picking by `cap` and by `as` names (they need
  step 1 above); the browser build, so the live page shows bevels; a rounded patch where three
  bevelled edges meet; and one UV chart per bevelled run instead of one per edge.

### Cloth and growth

- **Drape is a height field.** Each vertex keeps its x and y and only moves up and down, so the
  cloth can't hang over an edge or fold. A real hanging cloth needs vertices that move in 3D,
  edge-length constraints and collision against the part. It can stay deterministic and
  slider-driven: n rounds, no timeline.
- **Drape onto one part only.** It should take a list (`drape onto table, vase`).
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
- **`relax` shrinks things.** A volume-keeping variant (alternating outward and inward rounds)
  and an option to hold an open sheet's border still would help.
- **No animation over time.** Everything is a function of the sliders; there is no frame or
  time input yet.

### Distance

- `distance()` isn't signed: inside reads the same as outside. A signed version would allow
  blends and fillets where parts meet.
- `distance()` only works inside `displace`. It would be useful in `relax` strength, surface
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
  `displace`, `relax` and `drape`, so a finishing step that changes the size also changes the
  counts upstream.
- **Distance and drape are slow on big meshes.** They check every triangle with a simple
  prune, which is fine to roughly 10,000 vertices against 5,000 triangles (0.1 to 0.3 s). A
  proper search tree would make both scale.

### Packaging

- Not on PyPI or npm yet. Install from a checkout (see the README).
