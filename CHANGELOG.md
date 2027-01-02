# Changelog

## Unreleased

- **A cut looks like what was cut.** The inside of a window in a brick wall is brick, in files and on the live page.
  In a file those faces used to be plain grey, and the page gave them the look of the first part in the shape,
  whichever part they were in. What the cutter says itself still holds, so a doorway can have painted sides.
- **The live page shows `color`, `roughness` and `metal` as they are written.** Each part used to get one plain
  colour, so a brick wall was grey and the glazed pot had no glaze, and roughness and metal were left out. Now the
  page works them out at every pixel, from the same maths a glTF file's textures are painted from, and a wall of a
  single flat face shows its bricks. Sliders, the clock and edits to the source reach them. Needs WebGL 2; without
  it a part keeps one colour, as before.
- **`export.write(mesh, "x.glb")` paints those looks into textures by itself,** as the command line already did. From
  Python a look that changed from place to place came out as one plain colour unless you called `bake_look` first.
  `paint=2048` sets the size, `paint=0` leaves the textures out. `--frames` with .glb files does the same.
- **A look is read a hair inside the surface,** so a face that lies exactly on the edge between two bricks is one
  brick, not a speckle of both.
- **Fixed: one side of a loft took no texture.** Round a closed outline a loft numbered its points from 0
  to 1, so the side that closes the outline, from the last point back to the first, had no width in UV.
  In the atlas that side had no room, and a baked colour or roughness map left it the plain default
  colour: a bare facet on a cone, or a bare face on a roof lofted up to a point. The points now stop
  short of 1, as an extrude's already did, and the closing side gets its share. A loft's own UVs (`uv:
  "surface"`) change with this: n sides now take 1/n of v each, where they took 1/(n - 1) and 0.
- **Fixed: large models flickered and striped in the live page.** A model tens of metres across, such as
  a house standing on its lot, showed bands across flat ground and faces showing through one another.
  The camera's depth range was fixed at a millimetre to a kilometre, which at 100 m leaves about a metre
  of depth to tell faces apart. The range now follows the view: near is a hundredth of the distance to
  what the camera looks at. The shadow offset, a fixed 2 cm, is now never less than three texels of the
  shadow map. Models up to a few metres across render as they did.

## 0.15.0 (December 2026)

Wind, pieces that tumble, and exact CAD: a shape as a true solid, in a STEP file.

- **`scatter … bend … toward …`.** Each copy can curve over from its foot, by its own amount
  and in its own direction, keeping its length. With maths of the place and the clock that is
  wind: every blade bends downwind, further where a gust is passing.
- **`tumble`** in a particles block turns the part drawn at each particle over and over at a
  rate of its own, and lays it flat as it lands on the `floor`.
- **The meadow has wind.** It used to swing every blade on the same beat, each in its own
  random direction. Now gusts cross the field: three waves of different sizes, speeds and
  headings, and a tremble at each blade's own rate, over an 8 second loop.
- **The confetti works.** It flew out of view, the pieces stood on edge and slid about once
  down, and they vanished at the end. It now goes up in a cone over a table, flutters down
  tumbling, lies flat where it lands and stays.
- **Fixed: a page with several models ignored their `color` lines.** Each model's parts now have the
  colours its own `color` lines ask for.
- **STEP files.** `codeshapes build knob.shape -o knob.step` writes an exact solid in millimetres:
  holes are cylinders, turned walls are cones and tori, rounds are true fillets, splines are kept
  exactly and gear teeth are smooth involutes. It uses OpenCascade through CadQuery, an optional
  extra (`pip install "codeshapes[cad]"`). From Python, `step.solid(source)` gives a CadQuery object.
- **It checks itself.** Each solid is measured against the mesh of the same shape, and a note says
  so if their volumes are more than 0.3% apart. (It allows 2% with a gear, whose mesh teeth are
  straight-sided, and 0.9% where a round beside a curve only fits a coarse mesh.)
- **What converts.** Of the 11 examples from before shapes could move, 9 come out as one valid
  solid within 0.3% of the mesh. `cloth` and `stone` can't: `drape` and `displace` move the skin of
  a mesh. Of the five newer ones, `pulse` and `sparkler` convert; `meadow` (`scatter`), `confetti`
  (`shell`) and `fountain` (an open bowl) don't yet. Surfaces that close to a point, sweeps of any
  outline, and moves after copies work here, though not in the Partdown export.
- The reading that both CAD exports share moved out of `partdown.py` into `cad.py`. What the
  Partdown export writes didn't change by a letter. `PartdownError` is now also called `CadError`.
- Fixed: `--time` and `--frame` were ignored when writing a `.part`.

## 0.14.0 (December 2026)

Shapes move. Time, scatter and particles, in the package and the browser build alike.

- **Time.** `time` (seconds), `frame` and `loop` (0 to 1 through the animation) can be used in
  any maths. A new `animate` block sets a `length`, `fps`, `loop` or `once`, and `key` lines
  that move sliders over time (`key height 0: 0.2, 2: 0.3 smooth, 4: 0.2`; a key can arrive
  `linear`, `smooth`, `in`, `out` or `hold`). Counts are still worked out once, so every frame
  has the same vertices and faces. The package and the browser build agree on every vertex at
  every time tried.
- **Only what changed is rebuilt.** Each part is read for the names it uses. Moving a slider,
  or the clock, builds again only the parts that read it (or that measure against one that
  does); the rest are kept.
- **Scatter.** `scatter 500 on hill apart 0.004 where nz scale 0.5 + rand spin 360 * rand`
  puts a copy of a part at each of n places spread evenly over other parts. The places come
  from the language's integer hash, so both builds put them in the same spots, and more
  copies keep the first ones where they were.
- **Particles.** A `particles` block: born on a part (`from`), with `life`, `velocity` or
  `speed`, `force`, `drag`, a `floor`, `collide` with a part, `burst`, `size`, `color`,
  `alpha`, `glow`, and `shape` to draw a part at each one. `codeshapes/particles.py` is the
  reference, in numpy. Particles moved only by a steady pull are worked out directly from
  their age, with nothing stepped. In a looping animation the lives are trimmed to fit, and
  the state after one more loop is the state at the start (to under a nanometre in the
  test, collisions included).
- **Particles on the graphics card.** The browser build writes a block's lines as GLSL
  (WebGL 2). The page keeps position and velocity in two float textures and steps every
  particle in one draw. Run in headless Chrome against the reference, plain-maths particles
  agree to under a micrometre, and 99 in 100 stepped ones to under 0.2 mm on clouds half a
  metre to a metre across (a bounce magnifies float rounding; the worst seen was 5 mm).
- **The live page plays.** A shape that moves or has particles gets a play button and a time
  bar. Keyed sliders are shown moving. Meshes of parts that didn't change are kept.
- **Export.** `--time` and `--frame` build one moment. `--frames` writes the animation: one
  `.glb` that plays (every frame a morph target; it passes the Khronos validator), or a file
  for each frame with `#` in the name. A `.ply` output writes the particles as a point cloud.
  `codeshapes check` reports what moves and how each particles block is worked out.
- **Liquids.** `fluid 0.006` makes a block's particles keep that far apart: each step they
  are shared out over a box of cells and the flow there is made one a liquid could have, so
  water poured into a bowl collects, levels, fills it and spills over. In the test, 1,900
  drops that lay in one 5 mm layer without it make a pool 3 cm deep with it. The page runs
  the same steps on the graphics card and agrees with the reference to under a micrometre
  over the first 24 steps; after that the two are compared as a whole.
- **Water.** `water` draws a block's particles as one smooth surface, lit from its slope,
  instead of dots.
- **Fixed: water showed through the part holding it.** Along a bowl's edges, water lying
  inside was drawn on the outside. Smoothing the water's depth was bringing hidden water
  forward. The shape's parts now go into that picture's depth first, so what they hide never
  enters it. Seen from underneath, about a thousand stray pixels became none.
- **Fixed: a page opened out of sight came up empty.** A page loaded in a frame that was
  hidden or had no size yet (a panel that opens later) worked out its view from that empty
  size, so the model was never in the picture. It is now framed when the page first gets a
  size, and the page follows its drawing area's size as well as the window's.
- **Fixed: fast particles went through thin walls.** A drop moving more than a wall's
  thickness in one step stepped over it: in the fountain, 839 of about 2,000 landed drops
  ended up under the bowl. Each step now looks along the particle's path, on a finer grid
  (32 points across, not 24), and none do.
- **Five examples**: `pulse`, `meadow`, `fountain`, `sparkler`, `confetti`.
- Not done: moving shapes are rebuilt on the processor, not in a shader; a moving glTF has no
  UVs; particles are drawn by the page only; water doesn't bend light; the page still uses
  three.js 0.147 and WebGL 2; there is no Blender side. See the roadmap.

Also in this version, from the `partdown-export` branch:

- **CAD export.** `codeshapes build knob.shape -o knob.part` writes the shape as a true solid,
  in Partdown (a text CAD format), with sliders kept live. A shape that moves is written as it stands at
  one moment; `scatter` stops with a message and particles stay behind.
- **`rect`, `circle` and `gear`**: a whole outline in one line; `gear` has involute teeth.
- **Fixed: sweeps were pinched at corners** and twisted between them. A pipe now keeps its full
  width round a bend. Every swept shape changes a little (a spring's wire by 0.03 mm).
- The gear example uses `gear`, so it is a different gear from before.

## 0.13.0 (December 2026)

- **Round corners at any angle.** A corner where three bevelled edges meet used to get a
  round patch only if it was square (a box, a pocket). Everywhere else the three cuts
  crossed and left a peak, or at a sharp corner a mess. Now any such corner gets a patch:
  the corners of a three-sided block, of a block with sloping sides, of a three-sided
  pocket's floor. With one segment the corner is cut flat, and its volume matches slicing
  the same planes off by hand to seven figures on four test shapes. With more, the patch
  meets each of the three edges' rounds exactly along that round's own arc; those rounds
  have different radii when the corner is not square, so the patch is not part of a ball
  there. The package and the browser build make the same corners, vertex for vertex.
- Still plain: where more than three bevelled edges meet, where two are closer than 30
  degrees, where the edges lie on a curved surface, or where an edge is too short for the
  corners at its ends, the cuts cross as before. A corner far from square is a little less
  smooth than its edges: with 8 segments its facets turn up to 28 degrees where the edges'
  turn 16.

## 0.12.2 (December 2026)

Bevels end cleanly. Before, a bevel stopped square at the end of its edge, which cut a nick
into whatever was there or left a step. The package and the browser build do all of this the
same way.

- **A bevel ends on the face its edge stops at.** An upright under a sloping top is bevelled
  right up to the slope, and an inside corner's filling ends flush in it, so a bevel on the
  top's rim goes round the filling as it does on a flat top.
- **A bevel fades out where there is no room for it.** The edge between a groove's side and
  its flat end runs into a corner at the rim that is narrower than the bevel. The bevel now
  narrows to nothing there. The knob's 18 grip flutes are the case this was done for: every
  edge of the knob can be bevelled at 0.3 mm and the flutes' ends come out clean.
- **Two different edges meeting at a corner.** A groove's rim and the rim of its flat end
  meet at an angle, with different faces. Each bevel stops at the other's face, and the
  corner gets only what both would cut, so neither runs on into the other's side.
- **Fixed: bevels on faces a boolean had left slivers in** could come out a little off (a
  tenth of a micrometre on a 4 mm bevel), and differently in the package and the browser.
  A triangle now takes the direction of the flat face it belongs to, not its own.
- **Fixed: a rim's bevel going round a bend on a sloping face** left thin fins where two
  pieces met. The pieces now meet on the plane through the lines their faces meet on.

## 0.12.1 (December 2026)

- **Fixed: a closed outline revolved part of the way round was left open.** A washer's
  outline turned 270 degrees had no faces at its two ends, so it was not a solid: it could not
  be cut, bevelled or exported properly. It now gets a flat end at each side, as an open
  outline on the axis always did, and `cap` picks their outlines. A full turn is unchanged.

## 0.12.0 (December 2026)

Bevels come out the way a person would expect at corners and round rims. The package and the
browser build do all of this the same way.

- **Round corners.** Where three bevelled edges meet square to each other (the corner of a
  box, the floor corner of a pocket), a corner piece joins the three bars into one tool, and
  the corner is a patch of a ball whose borders are the bars' own arcs. With one segment it
  is cut flat. Before, the three cuts crossed and left a peak. A box chamfered all over is now
  44 triangles.
- **Rims are mitred.** Bars that follow one another are one tool, sharing a cross-section on
  the plane that halves each bend. A square hole's rim used to be left uncut in its corners;
  now the four cuts meet at true mitres. Edges that a boolean has cut into pieces are treated
  as one edge, so the result no longer depends on how the engine split them.
- **Inside corners first.** Inside corners are filled, then the outside edges are found again
  on the filled shape. A pocket's rim now goes round its filled corners instead of cutting
  into them.
- **`cap` goes by the flat end's plane**, so after another bevel has rounded an end's corners
  its outline is still found, round the new corners too.
- Far fewer triangles: the bevelled housing went from 15,942 to 3,222, the fitting from
  18,944 to 5,864.
- For code that calls `bevel` directly: `bevel.bars` returns each tool as a dict, and
  `bevel.plan` also returns what a second pass needs.

## 0.11.0 (December 2026)

- **Bevels can pick by `cap` and by names given with `as`**, in the package and on the live
  page. These were built only by the Blender host before; elsewhere such a bevel was left off
  with a note. A named edge is found by where it is: the pieces of it still there after the
  booleans, with both faces from the part that named it. A rim that a cut leaves across a
  named edge is not picked, and a named edge that is cut away entirely picks nothing.
- The browser build now carries named edges through every operation, as the package does.
  The two are compared edge for edge in 50 test builds.
- The playground is live at https://quacktheplanet.github.io/CodeShapes/ and the README links to it.
- A workflow builds the playground (every example on one live page) whenever the package or
  the examples change, and publishes it with GitHub Pages once Pages is turned on for the
  repository (Settings, Pages, Source: GitHub Actions). Until then it builds the page and says
  that publishing was skipped.
- `tools/build_playground.py` titles the page "Code Shapes playground" and creates the folder
  it writes to.

## 0.10.0 (December 2026)

Faster lookups, with the same results to the last digit, and one new option.

- **`distance()` uses a search tree.** The triangles are kept in a tree of boxes; a point only
  measures against the few near it. 10,000 points against 7,568 triangles: 2.1 s before, 0.26 s
  now. In the browser build, 12,642 points against 9,216 triangles: 6.4 s before, 0.3 s now.
  Parts with 32 triangles or fewer are still measured directly, which is quicker for them.
- **Occlusion baking uses the same tree for its rays.** A 256-texel map of the stone
  (7,252 triangles): 78 s before, 13 s now. Fitting: 32 s to 8 s. Knob: 14 s to 5 s. The maps
  are identical texel for texel.
- **`codeshapes build --bake --tolerance 0.0005`** chooses how much of each `refine` the light
  mesh keeps: the least that holds its outline within that distance of the full mesh. It
  prints what it kept and how close the outline is. In Python: `export.build(shape,
  displace="map", tolerance=0.0005)`, then `mesh.kept_refine` and `mesh.off_by`;
  `export.off_by(full, light)` measures any two meshes.
- New in `solids`: `box_tree`, `distance_to_triangles`.

Timings are from a two-core machine with no GPU.

## 0.9.0 (December 2026)

Three additions to the language, each built the same way by the package and the browser build.

- **`relax n keep size`.** Plain `relax` shrinks what it smooths: a 10 cm ball loses 27% of its
  volume in 20 rounds. With `keep size` each round is a half step in and the same half step
  back out, so small bumps go and the shape stays put: the same ball changes by 0.04% in 20
  rounds and 0.2% in 100. It never grows. `stone.shape` now uses it.
- **`signed_distance(name)`** in `displace` maths: the distance to a part, negative inside it.
  The inside test adds up the solid angles of the part's faces (a winding number), so thin
  walls and sharp corners don't fool it. The part has to be closed.
- **`drape onto table, vase`.** A cloth can lie on several parts at once.
- **Fixed: `relax` with many rounds could run out of memory.** `detail` sizes the mesh from the
  shape's size, which it measured after relaxing a coarse draft. Many rounds shrank that draft
  to almost nothing, and the mesh came out with millions of faces. The size is now measured
  before any `relax`. Shapes that relax may get slightly different counts than before.
- For code that reads the language module: `displace_maths` now returns what it needs as
  `(kind, name)` pairs, `measured()` works them out, and `drape_targets` replaces
  `drape_target`.

## 0.8.0 (December 2026)

- **Bevels on the live page.** The browser build now builds `bevel`, on a part and under
  `finish`, the same way the package does: `CodeShapes.combine(parts, wasm,
  shape.finishBevels(values))`. A page made by `codeshapes page` shows bevels and rebuilds them
  as sliders move; the note saying bevels were left off is gone.
- The two builds are compared on thirteen bevelled shapes. Where every bar cuts, the result
  matches corner for corner. Where bars fill inside corners the triangles can differ, and the
  test compares genus, bounds, and volume and area to seven figures.
- A bevel that picks by `cap` or an `as` name no longer stops the build. It is left off and a
  note names the line.
- Fixed: `shape_page` looked for finish bevels under the wrong key, so its note never showed.

## 0.7.0 (December 2026)

- **Materials as code.** Three new part commands: `color r, g, b`, `roughness x` and `metal x`.
  Each number is maths. Plain numbers become the part's glTF material. Maths that uses `x`, `y`
  or `z` changes from place to place, and `codeshapes build -o x.glb` paints it into base-colour
  and metal-roughness textures in the shape's UV layout (`export.bake_look`; `--paint SIZE` sets
  the size).
- The browser build accepts the new commands (they change no geometry). A single-shape page
  starts with the colours the shape asks for.
- A new example, `glazed.shape`.

## 0.6.0 (December 2026)

- **Bevels are built by the package.** `bevel` on a part and under `finish` is applied when a
  shape is exported (`export.build`, `csg.combine(parts, finish)`, `codeshapes build`). Edges are
  picked by `sharp`, `vertical`, `horizontal`, `top`, `bottom`, `convex`, `concave`, `cut`,
  `join` or a part's name, with `width`, `segments` and `angle` as written. Picking by `cap` or
  an `as` name raises an error naming the line.
- How: along each picked edge a bar is built whose cross-section is the corner to remove (the
  edge, a point `width` along each face, and an arc between them). Outside corners have their
  bars subtracted, inside corners have theirs added, and bars meet at mitres round gentle bends.
- The live page still leaves bevels off.

## 0.5.0 (December 2026)

- **The licence is now MIT.** Earlier versions were GPL-3.0-or-later.
- **Round surfaces lie flat in the UV layout.** A chart that still stretches after scaling is laid
  out row by row at its real width and cut into strips, like a globe's gores; then its edges are
  eased toward their real lengths; and if it still won't lie flat it is cut by the way it faces.
  Stretch on the examples: cloth 27.5% to 0.6%, stone 11.6% to 3.8%, vase 11.3% to 2.1%.
- **Ambient occlusion maps.** `codeshapes build x.shape -o x.glb --occlusion` (or
  `export.bake_occlusion(mesh, size)`) casts rays from every texel and stores the result as the
  glTF occlusion texture.

## 0.4.0 (December 2026)

- **Normal maps baked from the code.** `codeshapes build stone.shape -o stone.glb --bake 2048`
  builds a light mesh and a tangent-space normal map, both stored in the `.glb`. Each `displace`
  still moves the mesh's vertices, so the outline is right, but its `refine` is left out
  (`--refine K` keeps K levels). For each texel the baker finds its point on the surface as it
  was before displacing and measures how the displacement changes there, straight from the
  shape's maths: no high-poly mesh, no rays, no cage. The map holds the difference between
  that and the light mesh's own shading. It works on any shape, through booleans.
- In Python: `export.build(shape, displace="map", refine=0)`, `export.bake_normal_map(mesh,
  size)`, `export.gltf_bytes(mesh, normal_map=image)`. `Shape.build_parts(displace="map")`
  notes each part's displacements (`Part.detail`) and its surface before them (`Part.base`).
- glTF files with a normal map carry tangents (`export.tangents`).

## 0.3.0 (December 2026)

- **One UV layout for the whole shape.** `Mesh.atlas()` scales every surface to its real
  proportions, all at one scale, and packs them into the UV square without overlap. Nothing is
  unwrapped: the surfaces are the ones the commands made. Long strips are cut into lengths so
  the square is well used. It reports how full the square is and how much stretch is left.
- glTF files use that layout by default. `--uv surface` (or `uv="surface"`) keeps every surface
  filling the whole square, as before.
- **Fixed: UVs at a seam.** The last face of a full turn, or of a closed outline, had UVs that
  ran back across the whole surface to 0. It now runs on to 1. A closed outline's sides also
  share v by their real lengths, the closing side included.

## 0.2.0 (December 2026)

- **glTF export.** `codeshapes build shape.shape -o shape.glb`, or `export.write(mesh, "x.glb")`.
  The file has positions, normals, UVs and a material per part (`colors={"part": (r, g, b)}`),
  in metres with Y up.
- **UVs go through booleans.** `csg.combine_textured(parts)` and `Mesh.textured()` give
  triangles with a UV on every vertex. A vertex made by a cut gets an interpolated UV, and a
  cut face carries the cutter's UVs.
- **Normals for export.** `export.smooth_normals` shades curved surfaces smooth and keeps edges
  sharper than 30° crisp, across UV seams.

## 0.1.0 (December 2026)

Code Shapes becomes its own project. Until now it lived inside
[CodeNodes](https://github.com/quacktheplanet/CodeNodes); the history of its files came with it.

- The Python package is `codeshapes` and needs only numpy and Manifold.
- A command line: `codeshapes build`, `codeshapes page` and `codeshapes check`.
- `export`: a built shape as one mesh, written as OBJ or STL.
- `page`: the live web page, with no dependency on anything outside this package.
- A tenth example, `pot.shape`.

The language itself is unchanged from CodeNodes 0.6: sliders, profiles and paths, `revolve`,
`extrude`, `sweep`, `loft`, `surface`, rounds and chamfers, `displace`, `relax`, `drape`, and
booleans between parts.
