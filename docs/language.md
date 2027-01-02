# The Code Shapes language

Every word of the language, with examples. A shape is maths turned into a model that is
*constructed* rather than sampled. Declare sliders, describe a 2D profile, then spin or push it:

```
param height  0.34  0.10 0.80
param radius  0.14  0.03 0.40

part shade
  profile
    move  radius * 0.38, height
    curve x = radius * (0.38 + 0.62 * t)  y = height - height * 0.22 * t
  revolve
```

Every number can be maths, so the whole object is one formula. Because the mesh is built rather
than marched, **edges land exactly where the maths puts them, corners stay sharp, the quads follow
the form, and the UVs mean something**: good for lamps, bottles, columns, walls, brackets, housings
and anything turned or extruded.

Lengths are metres and Z is up. A `#` starts a comment; the comment after a `param` is that
slider's label.

| command | what it does |
|---|---|
| `param name default min max` | a slider |
| `let name = maths` | a worked-out value (not a slider), usable anywhere after it |
| `def name(a, b) = maths` | your own function; a body written as a point `(x, y)` is a curve (see below) |
| `detail draft\|normal\|fine\|classic\|<metres>` | how finely curves are cut when no count is given (default `normal`) |
| `part name [add\|subtract\|intersect]` | a piece, and how it combines with the others |
| `profile [keep]` › `move` `line` `arc` `curve` `follow` `spline` `repeat` `close` `shell` | a 2D outline; `shell` gives an open one thickness |
| … `as name` after a profile point | names the edge loop that corner traces, so a bevel can pick it |
| … `round r` / `chamfer d` after a profile point | rounds or cuts that corner in the outline itself (see below) |
| `path` › `move` `line` `curve` `follow` `spline` `repeat` `helix` | a 3D route to carry a profile along |
| `revolve` `extrude` `sweep` `loft` | turn the profile(s) into a solid; `extrude depth round r` also rounds both end outlines |
| `translate` `rotate` `scale` `array` | place and repeat it: `translate 0, 0, 1` or just `translate z 1`, `rotate x 90`, `scale 2` (even) or `scale z 2` |
| `at (x, y, z), (x, y, z) …` | a copy at each position (bolt holes, feet, vents) |
| `scatter n on part` | a copy at each of n places spread over other parts (studs, grass, pebbles: see below) |
| `mirror x` / `mirror x y` | add the mirror image across those axes |
| `bevel [names…] width [segments n] [angle a]` | round edges: all sharp ones, or only those the names pick |
| `color r, g, b` / `roughness x` / `metal x` | how the part looks; each number is maths, and may use `x`, `y`, `z` (see below) |
| `finish` | a last block: `bevel` (as many as you like), `smooth`, `normals weighted\|smooth` |
| `animate` | a block: `length`, `fps`, `loop` or `once`, and `key` lines that move sliders over time |
| `particles name` | a block: points born on a part that move by maths (see below) |

Functions: `sin cos tan asin acos atan atan2 sqrt abs sign floor ceil round exp log pow min max mod
hypot clamp mix smoothstep radians degrees fract step noise voronoi`, plus `pi`, `tau`, `e`, `t`
inside a `curve`, and the clock: `time` (seconds), `frame` and `loop` (see *Time*).

`noise(x[, y[, z]])` is smooth value noise in 0..1 and `voronoi(x[, y[, z]])` the distance to the
nearest cell point; both are defined exactly (one integer hash, no library calls), so a `curve` with
`0.05 + 0.004 * noise(t * 12)` gives the same knurl, wear or rock face in every build of the
language, number for number.

## A whole outline in one line

`rect`, `circle` and `gear` are closed profiles by themselves, centred on `at` (or on 0, 0), so they
need no `profile` line above them:

```
part plate
  rect 0.12, 0.08 round 0.008
  extrude 0.01
part holes subtract
  circle 0.002 at 0.052, 0.032
  extrude 0.03
  translate z -0.01
  mirror x y
```

`rect w, d [at x, y] [round r | chamfer c]`, `circle r [at x, y]`. They are written out as the
profile lines they stand for, so they build exactly the same mesh, in fewer words.

`gear teeth, module [at x, y] [backlash b]` has real involute teeth (20 degrees). `module` is
the tooth size: the gear is `teeth * module` across, halfway up its teeth, and two gears of the
same module run together with their centres half the sum of those apart. `backlash` thins each
tooth, so a pair has room to turn. Under about 17 teeth a real gear has undercut roots, which
aren't drawn.

## Curves as code

`def` names some maths so you can use it anywhere; a def whose body is a point is a curve.
`follow` walks one, `spline` draws a smooth curve through points, and `repeat` runs the lines
indented under it once per round:

```
param teeth 18 8 40
let r = 0.002 * teeth / 2
def polar(rad, turn) = (rad * cos(turn * tau), rad * sin(turn * tau))
def lip(t) = (0.03 + 0.008 * sin(t * pi / 2), 0.25 + 0.012 * t)

part gear
  profile
    repeat k teeth                                  # k = 0, 1, ... teeth - 1
      line polar(r - 0.0025, k / teeth)[0], polar(r - 0.0025, k / teeth)[1]
      line polar(r + 0.002, (k + 0.3) / teeth)[0], polar(r + 0.002, (k + 0.3) / teeth)[1]  round 0.0005
    close
  extrude 0.008

part vase
  profile
    move 0, 0
    line 0.045, 0
    spline (0.07, 0.09), (0.03, 0.2), (0.03, 0.25)  # through these points, smoothly
    follow lip                                      # along the def, t from 0 to 1
    line 0, 0.262
  revolve
```

- A def sees the sliders and lets; pick a coordinate of a point with `[0]`, `[1]` or `[2]`
  (`polar(r, 0.25)[1]`). A def that calls itself is refused (it would never finish).
- `follow lip` walks t from 0 to 1 (`from 0.2 to 0.8` for part of it, `steps n` for a count;
  otherwise the count comes from `detail`). Write the call out to pass more inputs:
  `follow ring(0.02, t)`. In a path the def gives `(x, y, z)`.
- `spline (x, y), (x, y), ...` starts where the profile is (or at its first point) and passes
  through every point: a centripetal Catmull-Rom curve, so bunched points don't make loops.
- `repeat k n` runs the lines indented under it with k = 0, 1, ... n − 1; repeats nest, and a
  slider can set the count. A `line` with nothing before it starts the outline, so a repeat
  can draw the whole thing.
- A slider that lines points up (a curve made straight) keeps them: the topology holds.

## Surfaces: dynamic lofts

A def of `u` (around, 0 to 1) and `v` (along, 0 to 1) that gives a point `(x, y, z)` is a whole
skin; `surface` meshes it. The section can morph, twist and swell as it goes, which a loft
between fixed profiles can't:

```
param twist 90 0 360
param flutes 0.04 0 0.1
def rim(a, p) = (abs(cos(a)) ** p + abs(sin(a)) ** p) ** (-1 / p)
def radius(u, v) = rim(u * tau, 4 - 2 * v) * 0.04 * (1 + flutes * cos(u * tau * 12))
def column(u, v) = (radius(u, v) * cos(u * tau + radians(twist) * v), radius(u, v) * sin(u * tau + radians(twist) * v), 0.3 * v)

part column
  surface column                  # or: surface column around 64 along 24 / cap no
```

- An even grid of quads; the UVs are u and v.
- Whether it closes around u (a tube) or along v (a donut) is worked out at the sliders'
  defaults and kept. The open ends of a tube get one face each (`cap no` leaves them open).
- An end that shrinks to a point (a ball's poles, a cone's tip) is welded to one vertex while it
  is one; if a slider opens it, it gets a cap.
- Counts: from `detail` (enough that no facet strays more than the tolerance at the tightest
  bend, worked out at the defaults), or `around n` / `along m`, which may follow a slider. Give
  `along` by hand when a slider (a twist, say) can bend it much more than the default does.
- Pass more than u and v by writing the call out: `surface hull(0.3, u, v)`.
- A surface is a part like any other: transforms, arrays, booleans and bevels all apply.

## Time: shapes that move

Three names are always there for the maths to use: `time` in seconds, `frame` (time times the
frames a second), and `loop`, which runs from 0 to 1 over the animation. A shape that uses
them is a different shape at every moment:

```
param height 0.22 0.1 0.4
def r(u, v) = 0.05 * (1 + 0.2 * sin(v * tau * 2 - loop * tau))
def skin(u, v) = (r(u, v) * cos(u * tau), r(u, v) * sin(u * tau), height * v)
part vessel
  surface skin

animate
  length 4                                  # seconds
  fps 24                                    # frames a second (24 if you don't say)
  loop                                      # or: once
  key height 0: 0.22, 2: 0.3 smooth, 4: 0.22 smooth
```

- **`loop`** (the default) starts again at the end: `time` wraps round, so anything written
  with `loop` (`sin(loop * tau)`) meets itself exactly. **`once`** plays through and holds its
  last frame; before 0 it holds its first.
- With no `animate` block, or no `length`, time just runs on, and `loop` turns over once a second.
- **`key slider time: value, time: value …`** moves a slider over time. It holds the first
  value before the first key and the last value after the last. A word after a value says how
  to arrive there: `linear` (if you say nothing), `smooth` (eased at both ends), `in` (slow
  start), `out` (slow finish) or `hold` (stay, then jump). In a loop, make the last key's value
  the first's. A slider you set yourself (`--set`, or `values` in Python) stays where you put
  it.
- **The topology holds.** Counts are worked out once, at time 0, so every frame has the same
  vertices and faces in the same order; only where they are changes. (A boolean can still cut
  differently from frame to frame.)
- **Only what moves is rebuilt.** Each part is read for the names it uses. A part that uses
  none of the clock, no keyed slider, and measures against no part that does, is built once
  and kept. The same goes for sliders: moving one rebuilds only the parts that read it.
- `codeshapes build wave.shape -o wave.obj --time 1.5` (or `--frame 36`) builds one moment.
  `--frames` writes the animation: to a `.glb` it is one file that plays (every frame a morph
  target, a loop coming back to its start), and with `#` in the name (`-o out/wave_###.obj`)
  it is a file for each frame. In Python: `export.build(shape, {"time": 1.5})`,
  `export.animation(shape)`.
- On the live page a moving shape gets a play button and a time bar.

## Scatter: copies spread over a surface

```
part hill
  surface hump
part grass
  rect 0.002, 0.0004
  extrude 0.05
  scatter 500 on hill apart 0.004 align up spin 360 * rand scale 0.5 + rand where nz
```

`scatter n on name[, name…]` replaces the part with copies of itself at n places on the parts
named, which must be written above (as built: before their bevels and booleans). Places are
spread evenly by area. They come from the language's own hash, so every build of the language
puts them in the same places, and raising n keeps the ones already there.

| word | what it does |
|---|---|
| `seed s` | a different spread |
| `apart d` | drop any place closer than d to one already taken, so nothing overlaps (n is then the most you can get) |
| `where maths` | the chance, from 0 to 1, that a place is used: `where z > 0.02`, `where nz` (more on flat ground), `where noise(x * 20, y * 20)` |
| `scale maths` | each copy's size (1 if you don't say) |
| `spin maths` | degrees each copy is turned about its own up |
| `sink maths` | how far each copy is pushed into the surface |
| `align normal` / `align up` | each copy's own z stands along the surface (the default), or stays upright |
| `bend maths` | each copy curves over from its foot until its top has tipped that many degrees. It keeps its length, so give it points along its height to curve at (a straight-sided extrude has only two ends, and just leans) |
| `toward maths` | the way it bends: degrees round its up, from x (the world's x with `align up`). 0 if you don't say |

The maths after `where`, `scale`, `spin`, `sink`, `bend` and `toward` can use the place itself: `x y z`, the
surface's direction there `nx ny nz`, the place's number `i`, and `rand`, a number from 0 to 1
of its own. Copies are real geometry, like `array` and `at`: they can cut, be cut and be
bevelled. A scatter that uses `time` moves; one that doesn't is built once.

**Wind.** `bend` and `toward` are what make a field move like one. Every blade bends the same
way, further where a gust is passing, and a gust is a wave that depends on where the blade is
and on the clock, so it crosses the field:

```
def down(x, y) = x * cos(heading * pi / 180) + y * sin(heading * pi / 180)     # how far downwind a place is
def gust(x, y) = 0.5 + 0.5 * sin(tau * (3 * loop - down(x, y) / 0.45))          # crests 0.45 apart, 3 passing each loop
  scatter 700 on ground align up bend 10 + 50 * gust(x, y) * (0.7 + 0.6 * rand) toward heading
```

A whole number of crests has to pass in a loop for the loop to close. `examples/meadow.shape`
adds two more waves of other sizes and headings, so the gusts come unevenly, and a small
tremble at each blade's own rate.

## Particles

```
particles water
  count 12000
  from spout                              # born on this part's surface
  life 1.6 + 0.8 * rand                   # seconds
  velocity 0.1 * (rand(1) - 0.5), 0.1 * (rand(2) - 0.5), 0.9
  force 0, 0, -2.2                        # metres a second, each second; as many force lines as you like
  drag 0.25
  collide basin bounce 0.25               # a part they can't pass through
  floor 0 bounce 0.2
  fluid 0.006                             # they keep this far apart: they pile up and fill the bowl
  water                                   # drawn as one surface, not dots
  size 0.01                               # metres across
  color 0.25, 0.55, 0.85
```

A `particles` block goes at the top level, like `finish`. Particles are not geometry: they
don't join the mesh. The live page draws them, `codeshapes build … -o water.ply --time 2`
writes them as a point cloud, and `particles.simulate(shape, values={"time": 2})` gives them
to Python as arrays.

| line | what it says |
|---|---|
| `count n` | how many (the only line that has to be there) |
| `from part[, part…]` | where they are born: spread over those parts' surfaces. Without it, at 0, 0, 0 |
| `life maths` | how long each lives, in seconds (1 if you don't say) |
| `burst` / `burst at maths` | all born at once (at that time) and gone after one life. Without it they are a steady stream: each is born again when its life is over |
| `velocity x, y, z` or `speed s` | how fast it sets off; `speed` is along the surface it was born on |
| `force x, y, z` | a push, in metres a second each second |
| `drag d` | how quickly it loses speed |
| `floor z [bounce b]` | a level it can't go below |
| `collide part [bounce b]` | a part it can't pass through |
| `fluid d [sticky s]` | a liquid: particles sit about d apart when at rest, so they pile up, level out and fill what holds them. `sticky` (0 to 1, 0.1 if you don't say) is how much each goes along with those around it: higher is thicker |
| `size maths` · `color r, g, b` · `alpha maths` | how it is drawn |
| `glow` | drawn as light that adds up (sparks, fire) rather than as dots |
| `water` | drawn as one smooth surface that mirrors the sky and catches the sun, tinted by `color`; give it a `size` near twice the `fluid` spacing so neighbours run together |
| `shape part` | draw that part at every particle, its up along the way the particle is going; `size` is then how many times the part's own size (1 if you don't say). The part itself isn't drawn |
| `tumble maths` | with `shape`: each piece turns over and over, that many turns a second, about an axis of its own, instead of pointing the way it goes. Where there is a `floor` it lies down flat as it lands. The turn is the rate times the piece's age, so keep the rate to `rand`, `i` and the sliders |
| `seed s` · `substeps n` | a different set of random numbers · steps to each frame (2) |

**The maths** can use the sliders, the clock, and the particle's own numbers: where it is
`x y z`, how fast `vx vy vz` and `speed`, the surface it was born on `nx ny nz`, its `age` and
`life` in seconds, its number `i`, and `rand`. `rand` is a number from 0 to 1 that is the
particle's own for good; `rand(1)`, `rand(2)`… are more of them, all different. `life` and
`burst at` are worked out before a particle exists, so they can use only `rand`, `i` and the
sliders.

**How they move.** A particle's life is a timetable: it is born every `life` seconds, a
fixed part of a life out of step with the others, so its age at any time is known without
having watched it. That gives two ways to work them out, chosen for you:

- **Plain maths of age.** If nothing pushes a particle but a steady pull (no `drag`, `floor`
  or `collide`; forces that don't use where it is, how fast, or the clock), where it is at any
  age is one formula. Nothing is stepped or remembered: any time, in any order, exactly.
- **Stepped.** Otherwise each is moved on `fps × substeps` times a second from where it was. A
  stream is run in first, so it is already flowing at time 0 (except a `fluid`, which starts
  dry).

**Loops.** In a looping animation every life is trimmed a little so a whole number of them
fits the loop. The last frame then runs into the first with nothing jumping, stepped or not.

**On the graphics card.** The page writes the block's lines as a shader. Where each particle
is and how fast it goes are kept in two textures, and one draw steps all of them, so a
million cost about what a thousand cost in Python. Plain-maths particles have no textures at
all. `tests/test_motion.py` runs the page's shaders in headless Chrome against the numpy
reference: plain-maths particles agree to under a micrometre, and 99 in 100 stepped ones to
under 0.2 mm (a bounce magnifies float rounding for the rest).

**`collide`** feels the part through a grid of distances 32 points across, so particles stay
out to within one cell of that grid (about a thirtieth of the part's size), and features finer
than that are rounded over. An open part (a bowl made with `cap no`) stops particles from both
sides, and is felt as a wall one cell thick. Each step looks along the way the particle came,
in hops a third of a cell long (twelve at most), so a fast drop can't step over a thin wall
unless it covers more than four cells in one step; `substeps` shortens the steps. A part that
moves has its grid made again each time it changes, which is slow.

**`fluid`** makes the particles a liquid. Plain particles pass through each other, so a
thousand of them in a bowl lie in one layer on the bottom. A fluid's particles are shared out
over a box of cells (two particles wide, 64 cells a side at most) each step. Where a cell is
at least half full, the flow through it is made one a liquid could have: nothing piling up,
nothing going into a wall or under the `floor`, and a squeeze beyond `d` apart let back out.
Each particle then takes on how the flow at its own spot changed. Thinner than half full is
spray, which just falls. So water poured into a bowl collects, rises with a level top and
spills over the rim when there is too much.

- A fluid starts dry and fills: it has no run-in, and a loop doesn't close.
- Each particle is born again when its `life` is over, so `count / life` is how much pours in
  each second, and the pool stops rising after one `life`.
- It takes 4 steps a frame unless `substeps` says otherwise, and about 35 passes over the box
  a step. A page still keeps up, because the box is small; in Python it is a few steps a second
  for a few thousand particles.
- The pool stands a little higher than that much water should (about a sixth, in the tests
  here), and the box is only as fine as two particles, so thin films and small ripples aren't
  there.

**`water`** changes only how the page draws them. Every particle is drawn as a ball into a
picture of how far away the nearest water is; that picture is smoothed until the balls run
together; and the surface is lit from its slope. There is no bending of what is behind it yet.

## Finishing a part: displace, distance, relax, drape

```
part stone
  surface pebble
  displace rough * noise(x * grain, y * grain, z * grain) * clamp(distance(plinth) / fade, 0, 1) refine 1
  relax soften strength 0.5 keep size
```

- `displace amount [refine k]`: each vertex moves along its normal (the faces around it, weighted
  by their corner angle) by maths of `x, y, z`. Positive is outward. `refine k` (0 to 6) splits every
  face k times first (simple subdivision: the shape doesn't change), so there is something to move.
  When exporting glTF, `--bake` skips the `refine` and puts the detail the mesh then can't
  show into a normal map (`--tolerance` keeps as much of the refine as the outline needs).
- `distance(name)` in that maths: how far the vertex is from the part called `name`, which must be
  written above (the part as built: before its bevels, before booleans). Not signed: inside
  counts as distance to the surface.
- `signed_distance(name)`: the same distance, but negative inside `name`, so one line of maths
  can treat the two sides differently (swell outside a part and sink inside it, or blend
  across where two parts meet). `name` has to be closed; an open sheet has no inside, and
  asking is an error that says to use `distance`.
- `relax n [strength w] [keep size]`: n rounds (up to 1000) of each vertex moving to
  (itself + w x its neighbours' sum) / (1 + w x how many), all at once. `w` defaults to 1, can be maths of `x, y, z` (worked out before the first round), 0 holds
  a vertex still. Shrinks as it smooths: a 10 cm ball loses about a quarter of its volume in
  20 rounds.
  With `keep size`, each round is two steps: half-way to where that move would put the
  vertex, then the same half step back out. Small bumps go and the shape stays the size it
  was: the same ball changes by under half a percent in 100 rounds. Over many hundreds of
  rounds it still loses a little, more on a coarse mesh; it never grows.
- `drape onto name[, name…] [rounds n] [gap g] [floor f]`: a sheet laid over one or more parts
  written above (`drape onto table, vase`). Each
  vertex keeps x and y and is held up high enough that none of the cloth faces around it dips
  into any of them (`gap` clear; they are checked under the corners, edge middles and centre
  of each face), or on the floor (their lowest point unless `floor` says) where nothing is
  under it. Then `n`
  rounds (default 20) of evening heights with neighbours, each followed by lifting back onto that
  support. 0 hugs the shape; more is a stiffer cloth tenting out from the high points (a lot of
  rounds lifts it all toward the top). An open sheet's faces look along u x v (up, for
  `x = u, y = v`).
- With `detail`, counts follow the shape's size, measured after `displace` and `drape` but
  before any `relax`. A displace that changes the size changes the counts a surface gets;
  give `around` / `along` to pin them.

## How a part looks: color, roughness, metal

```
part pot
  ...
  color 0.72, 0.36, 0.2          # red, green and blue, each from 0 to 1
  roughness 0.8                  # 0 is a mirror finish, 1 is chalk
  metal 0                        # 1 for bare metal, 0 for everything else
```

- Each number is maths, so a slider can set it.
- Maths that uses `x`, `y` or `z` is worked out at every point of the surface, so a look can
  change from place to place: a glaze that runs down by `noise`, rust near the ground, a stripe.

  ```
  def glaze(x, y, z) = smoothstep(0, 1, (z / height - 0.4) * 6 + 2 * noise(atan2(y, x) * 2.5, z * 30) - 1)
  color mix(0.55, 0.05, glaze(x, y, z)), mix(0.27, 0.22, glaze(x, y, z)), mix(0.16, 0.32, glaze(x, y, z))
  roughness mix(0.9, 0.15, glaze(x, y, z))
  ```

- These lines change no geometry. A glTF export carries them: plain numbers become the part's
  material, and looks that change from place to place are painted into textures in the shape's
  own UV layout. The live page works them out at every pixel, so a pattern shows on a flat wall
  of one face too, and follows the sliders. OBJ and STL files have no materials, so they ignore them.
- The faces a `subtract` or `intersect` part leaves look like the part that was cut, so the inside
  of a window in a brick wall is brick. Whatever the cutting part says itself holds instead: give a
  doorway its own `color` and its sides are painted. Where parts overlap, the last one written
  counts, and a flat face has one look: of the part that most of it is in.
- Colours are linear (not sRGB). A part that doesn't say gets a neutral grey.

## Rounds and chamfers

Put `round r` or `chamfer d` after a profile point to round or cut that corner:

```
part plate
  profile
    move -0.05, -0.03   round 0.008
    line  0.05, -0.03   round 0.008
    line  0.05,  0.03   chamfer 0.006
    line -0.05,  0.03   round 0.008
    close
  extrude 0.012 round 0.003
```

The corner is rounded in the 2D outline before it is spun, pushed or swept, so the fillet is an
exact arc tangent to both sides, made of clean quads, and identical in every build of the
language. A round's count comes from
`detail` and stays put as sliders move. A round too big for its sides is an error naming the
line; two rounds that use up a whole side between them make a full round (a slot's ends).
`extrude … round r` rounds the outline of both ends (`r` at most half the depth; not with
`taper`).

## Leave the counts out

Write `revolve`, `arc … radius r` and `curve …` **without** `segments`/`steps` and the builder
works the count out from `detail`: the most a facet may stray from the true curve (`normal` is
0.1% of the shape's size; `fine` 0.03%, `draft` 0.3%; or give metres, `detail 0.0001`). Small
holes get few segments and big rims get many, curves get points only where they bend, and
straight runs get none. Counts are worked out once at the sliders' defaults and kept, so moving a
slider never changes a part's topology (booleans between parts can still cut differently). A count you do write is kept exactly (`detail classic` brings
back the old fixed 48 / 12 / 24). Points lying on a straight line between their neighbours are
dropped (they would only add rings); `profile keep` keeps them.

## Picking edges to bevel

> **Status:** `bevel` is built when a shape is exported and on the live page, for every name
> in the table. `round` and `chamfer` in profiles are built everywhere.
>
> A name given with `as`, and `cap`, pick an edge by where it is: the pieces of the named edge
> that are still there after the booleans, with both faces from the part that named it. A rim
> that a cut leaves across a named edge is not part of it (`cut` picks those).
>
> The package cuts a bevel with the boolean engine: a bar is removed along each outside edge,
> or added along each inside one. Bars that follow one another (round a rim, along an edge a
> boolean has cut into pieces) are one tool with true mitres at the bends. Where three
> bevelled edges meet (a box's corner, a pocket's, the corner of a three-sided block), a
> corner piece joins them and the corner comes out round, or cut flat with one segment. In a
> square corner the round is a patch of a ball. In any other, the three edges' rounds have
> different radii, so no ball fits: the patch is shaped to run on from each of the three and
> to meet each exactly along its own arc. Inside corners are filled first, and the outside
> edges are then found again, so a rim's bevel goes round a filled corner.
>
> A bevel ends where its edge does. If the edge stops at a face, the bevel stops on that face,
> whatever its slope. If two different edges of a kind meet (a groove's rim and the rim of the
> groove's flat end), each bevel stops at the other's face and the corner between them gets
> only what both would take. If the edge runs out into a corner too narrow for a bevel of full
> width (the edge between a groove's side and its flat end, where it reaches the rim), the
> bevel narrows to nothing there instead of cutting into the next face.
>
> A corner gets no piece, and the cuts cross there, where more than three bevelled edges
> meet, where two of the three are closer than 30 degrees (or further apart than 150), where
> two of them do not lie in one flat face (edges on a curved surface), or where an edge is
> too short for the pieces at its two ends.

`bevel` under `finish` runs after the parts are combined. With no names it rounds every sharp
edge, as it always has. Names narrow it down (several names must all match):

| name | edges |
|---|---|
| a name given with `as` | the loop that profile corner traces (`line 0.08, 0.016  as lip`) |
| a part's name | every sharp edge touching that part: `bolts` = the bolt holes, `body top` = the body's top edges |
| `cut` | the rims a subtract or intersect left behind |
| `join` | the seams where adding parts meet |
| `cap` | the outline of flat ends of adding parts (extrude, sweep, loft, part turn) |
| `vertical` `horizontal` | sharp edges along / across Z |
| `top` `bottom` | sharp edges around faces looking up / down |
| `convex` `concave` | outside / inside corners |

```
finish
  bevel lip 0.002 segments 3
  bevel cut 0.0008
  bevel body top 0.001
```

A misspelt name is an error that lists the names that exist. A part's own `bevel` (before the
booleans) can use everything except `cut` and `join`.

## What comes out

Flat ends are one face each (a quad or an n-gon, never a fan of triangles). Faces a boolean
splits but leaves flat are merged back. Every face remembers which part it came from.

Every build can report a one-line readout (`codeshapes check file.shape`), e.g.

```
V=1,752 F=1,360 (quads 1,300 · ngons 60) closed · genus 7 · 1 piece · 0.00063 m³ · 0.16×0.16×0.136 m
```

**Genus is the number of holes right through**: a flange with a bore and six bolt holes reads 7;
if it doesn't, a cut went wrong. Warnings name parts that float free, cuts that remove nothing
and parts hidden inside others (they only cost time and geometry).

`subtract` lets one part cut another (a hole drilled through a block), `sweep` along a `helix`
makes springs and screw threads (a path that ends where it starts, such as a full turn with no
pitch, joins into a ring with no end caps), and `loft` blends one profile into another, keeping
corners and lining the profiles up so it doesn't twist.

## Booleans

`subtract` and `intersect` are done by [Manifold](https://github.com/elalish/manifold). In
Python, `export.build(parse(source))` gives the combined mesh (`csg.combine(parts)` is the
lower-level call: it reports genus, volume and area, and `.polygons()` joins the triangles back
into the faces they were cut from). The live page cuts parts in the browser with the same engine
as WebAssembly (`manifold-3d`), so the page shows the real model: same genus, triangle count,
volume and area as Python.

## CAD export

### STEP: an exact solid

`codeshapes build knob.shape -o knob.step` writes the shape as an exact solid, in millimetres,
for any CAD program. Holes are cylinders, turned walls are cones and tori, and rounds are true
fillets. It needs CadQuery: `pip install "codeshapes[cad]"`. From Python,
`solid, notes = step.solid(source, {"dia": 0.04})` gives a CadQuery object and
`step.write(source, "knob.step")` a file.

- A STEP file has no sliders: it is the shape at the values given, at one moment.
- Each solid is measured against the mesh of the same shape, and a note says so if the two
  disagree. Where they do, the mesh is often the rougher one: its gear teeth have straight sides,
  and a count set by hand (`along 24`) flattens a twist.
- `displace`, `relax`, `drape`, `scatter`, `shell` in a profile, `cap no`, a sweep with `twist` or
  `scale`, a `repeat` in a path, and `segments` under 12 stop with a message.
- A bevel becomes a fillet (or a chamfer with `segments 1`); its `shape` is not used. Edges picked
  by `as` name, by part, or as `cut`, `join` or `cap` are left out with a note.
- A loft joins its outlines in OpenCascade's own way, so between a square and a circle it can
  differ slightly from the mesh.
- Colours, roughness and metal stay with the mesh.

### Partdown: text with live sliders

`codeshapes build knob.shape -o knob.part` writes the shape as a CAD part, in
Partdown (a text CAD format), in millimetres. There, arcs, holes and rounds are real curves
instead of facets, the sliders still work, and the part can be stress tested or exported as STEP.
From Python: `text, notes = partdown.convert(source)`.

- `displace`, `relax`, `drape` and surfaces that close to a point only make sense for a mesh.
  They stop with a message. So does a sweep whose profile isn't a circle round 0, 0.
- Noise, conditions, and a `repeat` beside other profile lines are written with today's
  numbers. The notes list each slider that stopped working.
- A shape that moves is written as it stands at one moment (time 0, or `--time`): the clock
  and the sliders with keys become numbers. `scatter` stops with a message, and particles
  stay behind.
- Colours that change from place to place, roughness and metal stay behind.

## The live page

`codeshapes page file.shape` (or `page.shape_page(path, source)` in Python) writes one HTML file
that rebuilds the model as its sliders move. A shape that moves, or has particles, gets a play
button and a time bar; a slider with keys is shown moving and can't be dragged. **Edit the model** opens the source: it rebuilds as
you type, sliders follow the `param` lines (keeping values you have set), and a mistake shows its
line while the last good model stays on screen. **OBJ** downloads what is on screen as quads and
n-gons, one object per part, Y up.

## Safe to build

The language is parsed by this package itself, not run as Python: there is no `eval`, no
imports and no file access, only the words above and a small maths evaluator. A description
from anywhere is safe to build. Builds are also capped in size, so a mistake can't ask for a
billion faces.
