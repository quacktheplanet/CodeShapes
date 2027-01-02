# Code Shapes

**3D models written as text.** Describe a part in a few lines, with sliders for the sizes that
should change, and Code Shapes builds a clean mesh from it: in Python, on the command line, or
live in a web page.

**[Try it in your browser](https://quacktheplanet.github.io/CodeShapes/)**: eleven models to pick
from, each with sliders and its source to edit. Nothing to install.

[![A plant pot on a live page: sliders and the model's source on the left, the model on the right](docs/images/playground.jpg)](https://quacktheplanet.github.io/CodeShapes/)

This is the whole plant pot in the picture:

```
# Plant pot: a turned wall with a rounded rim and a drain hole
param height 0.09 0.05 0.16     # Height
param rim    0.05 0.03 0.08     # Rim radius
param wall   0.004 0.002 0.008  # Wall thickness

part pot
  profile
    move 0, 0
    line rim * 0.7, 0                round 0.004
    line rim, height                 round wall * 0.45
    line rim - wall, height          round wall * 0.45
    line rim * 0.7 - wall, wall      round 0.003
    line 0, wall
    close
  revolve

part drain subtract
  profile
    move 0, -0.01
    line 0.006, -0.01
    line 0.006, wall + 0.01
    line 0, wall + 0.01
    close
  revolve
```

Each `param` is a slider (default, minimum, maximum). A `profile` is a 2D outline; `revolve`
spins it into a solid. The second part is subtracted from the first, which drills the hole.
Every number can be maths, so `rim * 0.7` follows the slider.

## Who it is for

- **People who want a 3D model without learning a 3D program.** A shape is a short text file.
  You can read it, change a number, and see what happens.
- **People who make families of parts**: knobs, gears, brackets, housings, pots. One file covers
  every size, because the sizes are sliders.
- **Tools and assistants that generate models.** The language is small and can't run code, so
  a shape from anywhere is safe to build.

## Try it

Code Shapes needs Python 3.10 or newer. It isn't on PyPI yet, so install it from GitHub, and
get the examples by cloning the repository:

```
pip install git+https://github.com/quacktheplanet/CodeShapes
git clone https://github.com/quacktheplanet/CodeShapes
cd CodeShapes
```

Then, from that folder:

```
codeshapes page examples/pot.shape -o pot.html     # a live page: open it in a browser
codeshapes build examples/pot.shape -o pot.stl     # a file for a 3D printer
codeshapes build examples/pot.shape -o pot.glb     # glTF, for game engines, web viewers and 3D programs
codeshapes build examples/stone.shape -o stone.glb --bake   # surface detail as a normal map
codeshapes build examples/knob.shape -o knob.step  # an exact solid for CAD: pip install "codeshapes[cad] @ git+https://github.com/quacktheplanet/CodeShapes"
codeshapes build examples/pot.shape -o tall.obj --set height=0.14
codeshapes check examples/pot.shape                # measure it and report problems
```

- **`--bake`** builds a lighter mesh and a normal map to go with it, both inside the `.glb`.
  Each `displace` still moves the mesh's vertices, so the outline is right, but its `refine`
  is left out. The map carries the detail the lighter mesh can't show. It is worked out from
  the shape's own maths: there is no high-poly mesh and no cage. `--refine K` keeps K levels
  of the refine in the mesh, for a closer outline; `--tolerance 0.0005` picks the least refine
  that holds the outline within that distance (here half a millimetre) and reports it.
- **`--occlusion`** bakes an ambient occlusion map into the `.glb`: soft shading in corners,
  holes and where parts meet, so a model has depth before any lights are set up.
- **`page`** writes one HTML file with the sliders, an editor for the source, and an OBJ
  download. It rebuilds the model in the browser as you drag or type. The page loads three.js
  and Manifold from the jsdelivr CDN, so the browser needs an internet connection to load them.
- **`build`** writes one of three formats:
  - `.stl`: triangles, in millimetres, which is what slicers expect.
  - `.step`: an exact solid in millimetres, with true cylinders, cones and fillets instead of
    facets. It needs CadQuery, and mesh-only words (`displace`, `relax`, `drape`, `scatter`) can't
    go in one. See [CAD export](docs/language.md#cad-export).
  - `.obj`: metres, with faces kept as quads and n-gons.
  - `.glb` (glTF): metres, with normals, a material per part, and UVs laid out for the whole
    shape: every surface at the same scale, none overlapping.
- **`check`** prints each part's size, face counts and whether it is closed, and warns about
  parts that float free or cuts that remove nothing.

## Examples

![Ten example models: a knob, a pot, a twisted column, a stone on a plinth, a draped cloth, a gear, a vase, a flanged fitting, an electronics housing and a dish](docs/images/examples.jpg)

The ten models above are in [`examples/`](examples/), with one more, `glazed.shape`, shown further
down, and five that move (the last five rows). Each is 15 to 40 lines.

| file | what it shows |
|---|---|
| `pot.shape` | a profile, `revolve`, and a part that cuts another |
| `glazed.shape` | `color`, `roughness` and `metal` as maths: a glaze that runs down by `noise` |
| `knob.shape` | chamfers and rounds, grip flutes cut with `array` |
| `gear.shape` | real involute teeth from one line, `gear teeth, module` |
| `vase.shape` | a `spline` through points, hollowed out |
| `column.shape` | `surface`: one function of (u, v) that morphs and twists |
| `fitting.shape` | bolt holes and a bore; a model with seven holes through it |
| `housing.shape` | rounded box, vents and screw holes |
| `pebble.shape` | an outline shaped by `noise` |
| `stone.shape` | `displace` by noise, fading by `distance` to another part, then `relax … keep size` |
| `cloth.shape` | `drape`: a sheet laid over a ball |
| `pulse.shape` | time: a vessel that breathes on `loop`, with one slider moved by `key`s |
| `meadow.shape` | `scatter`: grass over a hill, bending in gusts that cross the field; the hill is built once |
| `fountain.shape` | `particles` as a liquid: water that pools in a bowl, fills it, and is drawn as a surface |
| `sparkler.shape` | particles that are plain maths of their age: no stepping, a perfect loop |
| `confetti.shape` | a `burst`, with a small part drawn at every particle, tumbling, that lands and stays |

`python tools/build_playground.py` puts them all on one page.

Edges can be rounded or cut afterwards with `bevel`, picked by direction, by part, or by where
one part cut another:

```
finish
  bevel vertical 0.002 segments 3     # round the upright edges
  bevel cut 0.0005 segments 1         # a small chamfer on the rims the holes left
```

![Five models with every edge bevelled: an L-shaped block, a wedge with sloping sides, the housing, the knob and the flanged fitting](docs/images/bevels.jpg)

## Shapes that move

`time`, `frame` and `loop` can go anywhere a number goes, an `animate` block sets the length
and moves sliders by keys, `scatter` spreads copies of a part over others, and a `particles`
block gives a shape sparks, water or confetti:

```
part tip
  circle 0.004
  extrude 0.03
particles sparks
  count 6000
  from tip                                  # born on this part's surface
  life 0.35 + 0.5 * rand
  velocity 0.35 * nx, 0.35 * ny, 0.2 * rand(1)
  force 0, 0, -0.6
  size 0.004 * (1 - age / life)
  glow
animate
  length 3
  loop
```

- Every frame has the same vertices and faces, and only the parts that use the clock are
  rebuilt. `codeshapes build pulse.shape -o pulse.glb --frames` writes the whole animation as
  one file that plays in Blender, three.js, Unreal or Godot.
- The live page runs particles on the graphics card, from a shader written out of the block's
  own lines. Python has the same particles as numpy arrays, and writes them as PLY point clouds.
- A looping animation closes exactly: particle lives are trimmed to fit the loop.

[The language](docs/language.md#time-shapes-that-move) has the details.

## Export for games and the web

A `.glb` file from Code Shapes is ready to texture. Nobody has to unwrap it.

![Five example models with a checker texture: the squares are the same size on every surface](docs/images/uv-checker.jpg)

**UVs come from the code.** A shape's surfaces are the ones its commands made: a revolve's wall,
a cap, an extrude's sides. Each is laid out at its real proportions, all at one scale, and they
are packed into the UV square without overlapping. Cuts keep their UVs. A round surface, which
can't lie flat in one piece, is cut into strips the way a globe's skin is printed.

![The UV layouts of four examples, coloured by part](docs/images/uv-layouts.png)

**Normal maps come from the code too.** With `--bake`, surface detail written as `displace`
goes into a normal map instead of into millions of triangles. There is no high-poly model to
make and no cage to set up: the map is worked out from the same maths that would have moved
the vertices.

![A stone four ways: a light mesh, the light mesh with its baked map, a slightly denser mesh with its map, and the full geometry](docs/images/baked-normal-map.jpg)

*From left: the light mesh alone (1,860 triangles); with its baked normal map; with one level
of refinement kept (7,580 triangles); the full geometry (121,100 triangles).*

**Materials are code as well.** `color`, `roughness` and `metal` are maths like everything else.
Use `x`, `y` and `z` in them and the look changes across the surface; the export paints it
into textures for you.

![A pot with a blue glaze running down over bare clay, on a brass stand](docs/images/materials-from-code.jpg)

*`examples/glazed.shape`, exported with `codeshapes build` and opened in Blender. The glaze's
edge, its gloss and the brass stand are all written in the shape file.*

**So does ambient occlusion.** `--occlusion` bakes the soft shading of corners, holes and the
places where parts meet.

![Two models, each shown plain white and then with only its baked occlusion: the bore, bolt holes and the stone's contact with its plinth are shaded](docs/images/baked-occlusion.jpg)

*Each model is shown unlit: first plain, then with nothing but its baked occlusion map.*

## Use it from Python

```python
from codeshapes import parse, export, page

source = open("examples/pot.shape").read()
shape = parse(source)

mesh = export.build(shape, {"height": 0.12})    # slider values by name
mesh.verts, mesh.polys, mesh.part_of_poly       # numpy points, faces, which part made each face
export.write(mesh, "pot.stl")
export.write(mesh, "pot.glb", colors={"pot": (0.8, 0.35, 0.2)})   # a colour per part

stone = parse(open("examples/stone.shape").read())   # a shape that uses `displace`
light = export.build(stone, displace="map")           # a lighter mesh...
image = export.bake_normal_map(light, 2048)           # ...and a normal map for it
export.write(light, "stone.glb", normal_map=image)      # looks that vary are painted in too

page.shape_page("pot.html", source, title="Plant pot")
```

A mistake in a shape raises `ExprError` with the line number and a suggestion, for example
`line 4: 'lin' is not a shape command. Try: ...`.

## How it works

- **The mesh is constructed, not sampled.** Each command places vertices where its maths says.
  Corners stay sharp, round parts get as many segments as their size needs, and flat ends are
  single faces. There is no voxel grid and nothing to clean up afterwards.
- **Sliders never change a part's layout.** How finely each curve is cut is worked out once, at
  the sliders' default values. Moving a slider moves the vertices but keeps the same faces.
- **Parts combine with real booleans.** Add, subtract and intersect are done by
  [Manifold](https://github.com/elalish/manifold), which always returns a closed solid.
- **Two builds that agree.** The language is implemented in Python (`codeshapes/`) and in
  JavaScript (`codeshapes/shapes.js`, which the live page uses). The tests build the same shapes
  with both and compare every vertex and face.

## Status

This is early software (version 0.1.0). The language and both builds are covered by automated
tests, but few people have used it yet, so expect rough edges.

What it does not do yet:

- **Bevels are new.** `bevel` is built when you export and on the live page, picked by every
  name the language has. Corners where three bevelled edges meet come out round, a rim's
  bevel follows it round bends, and a bevel ends on the face its edge stops at or fades out
  where there is no room for it (the end of a groove). Two things are still plain: where
  more than three bevelled edges meet, or three that are closer than 30 degrees, or an edge
  is shorter than the corners at its two ends need, the cuts simply cross; and a corner far
  from square is a little less smooth than its edges (its facets turn up to twice as far).
- **The live page shows plain colours only.** It doesn't draw looks that change from place to
  place, or roughness and metal; export a `.glb` to see those.
- **Baking occlusion takes a while**: 9 to 15 seconds for a 256-texel map of the examples,
  on a two-core machine.
- **Motion is new.** Time, scatter and particles are covered by tests in both builds, but a
  moving shape is rebuilt on the processor each frame, a moving `.glb` has no UVs, particles
  are drawn only by the live page (they export as point clouds), and Blender doesn't have any
  of it yet.

The [roadmap](docs/roadmap.md) has the full list and the plan.

## Documentation

- [The language](docs/language.md): every command, with examples.
- [Roadmap](docs/roadmap.md): what works, what is next, known limits.
- [Design foundations](docs/design.md): where the project is heading and why (provenance,
  automatic UVs, normal maps baked from code, one kernel with many hosts).

## Use it in Blender

[CodeNodes](https://github.com/quacktheplanet/CodeNodes) is a Blender add-on that includes Code
Shapes. There, a shape is an object with live sliders, bevels are built, and a shape can be
converted to native Geometry Nodes.

## Development

```
pip install -e ".[test]"
python -m pytest
```

`tests/test_browser.py` compares the JavaScript build with the Python one. It needs
[Node.js](https://nodejs.org) on the PATH and is skipped without it. Its boolean checks also
need the `manifold-3d` npm package: run `npm install manifold-3d` in this folder, or set
`CODESHAPES_MANIFOLD_JS` to the path of its `manifold.js`.

A change to the language goes into both `codeshapes/*.py` and `codeshapes/shapes.js`, with a
case in `tests/test_browser.py` that holds them equal.

## Licence

MIT. See [LICENSE](LICENSE). You can use Code Shapes in your own tools, open or closed, as long as
the copyright notice stays with it.

Code Shapes uses [Manifold](https://github.com/elalish/manifold) for booleans, which is under
the Apache-2.0 licence.

Support this project: [ko-fi.com/madebynodev](https://ko-fi.com/madebynodev)
