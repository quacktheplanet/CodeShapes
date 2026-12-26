"""Particles: points that are born on a shape, move by maths, and die.

    particles sparks
      count 5000
      from rim                        # born on this part's surface
      life 1 + rand
      velocity nx * 0.3, ny * 0.3, 0.6
      force 0, 0, -2
      collide body bounce 0.3
      fluid 0.006                       # a liquid: they keep this far apart, so they pile up and fill
      size 0.003 * (1 - age / life)     # how wide, in metres (with `shape`: how many times the part's size)
      color 1, 0.5 * (1 - age / life), 0.1

    from codeshapes import parse, particles
    state = particles.simulate(parse(source), values={"time": 1.5})
    state["position"]                 # (count, 3), with velocity, age, life, alive, size, color, alpha

This is the reference: plain numpy, one array per property, worked out the same way every
time. The live page runs the same steps on the graphics card (shapes.js writes the shader from
the same lines), where a million particles cost about what a thousand cost here.

How a particle lives is a timetable, not something remembered: particle i is born every `life`
seconds, a fixed part of a life out of step with the others, so its age at any time is known
without having watched it. Only where it is and how fast it is going are carried from step to
step. Particles whose motion is plain maths of their age (a start, a push, a steady pull) are
not stepped at all: where they are is worked out directly, at any time, in any order.

In a looping animation every life is trimmed to fit the loop a whole number of times, so the
last frame runs into the first with nothing jumping.
"""

from __future__ import annotations

import math

import numpy as np

from . import solids
from .expr import ExprError, _hash_u32, evaluate
from .language import WORD, ShapeError, _fail, _top_level_split, integer, number, split_args

MAX_COUNT = 2_000_000
EMIT_MIN, EMIT_MAX = 1024, 65536      # how many birth places are laid out over the `from` parts
GRID = 32                             # a `collide` part is felt through a grid this many points across
HOPS = 12                             # at most this many looks along one step's path, so a wall isn't jumped
NEVER = -1.0e9                        # "not born yet", where a life's number is kept
FLUID_MAX = 64                        # a `fluid` is felt through a grid at most this many cells a side
WET = 0.5                             # a cell at least this full (of its particles at rest) is liquid; thinner is spray
ROUNDS = 30                           # times round, finding the pressure, each step
EASE = 0.3                            # the share of any squeeze let out each step
DEFAULTS = {"life": "1", "size": "0.004", "alpha": "1", "seed": "0", "substeps": "2", "drag": "0"}
# what a particle's own maths can use besides the sliders: where it is, how it moves, how old
OWN = ("x", "y", "z", "vx", "vy", "vz", "nx", "ny", "nz", "age", "life", "speed", "rand", "i")
MOVING = ("x", "y", "z", "vx", "vy", "vz", "age", "speed")


def rand(i, k, seed):
    """Particle i's k-th random number, 0 to 1 (24 bits, so the graphics card gets the same)."""
    k = np.broadcast_to(np.floor(np.asarray(k, np.float64)), i.shape).astype(np.int64)
    fill = np.zeros(i.shape, np.int64)
    return (_hash_u32(i, k, fill + int(seed), fill + 9) >> np.uint32(8)).astype(np.float64) / 16777216.0


def describe(shape, name=None):
    """One `particles` block, read into its pieces (maths still as text): a dict."""
    if not shape.particles:
        raise ShapeError("this shape has no `particles` block")
    if name is None:
        block = shape.particles[0]
    else:
        found = [b for b in shape.particles if b[0] == name]
        if not found:
            raise ShapeError(f"no particles called '{name}' (there are: {', '.join(b[0] for b in shape.particles)})")
        block = found[0]
    title, lines, top = block
    said = {word: (rest, line_no) for word, rest, line_no in lines if word != "force"}
    parts = [p[0] for p in shape.parts]

    defaults = {**DEFAULTS, **({"size": "1"} if "shape" in said and "size" not in said else {}),
                **({"substeps": "4"} if "fluid" in said else {})}

    def one(word):
        rest, line_no = said.get(word, (defaults.get(word, ""), top))
        if not rest.strip() or len(_top_level_split(rest)) != 1:
            _fail(line_no, f"{word} takes one number")
        return rest.strip(), line_no

    def three(rest, line_no, word, example):
        bits = [b.strip() for b in _top_level_split(rest)]
        if len(bits) != 3:
            _fail(line_no, f"{word} takes three numbers, {example}")
        return bits

    def named_parts(rest, line_no, word):
        names = [n.strip() for n in _top_level_split(rest)]
        for n in names:
            if n not in parts:
                _fail(line_no, f"{word} '{n}': no part is called that (there {'is' if len(parts) == 1 else 'are'}: {', '.join(parts)})")
        return names

    if "count" not in said:
        _fail(top, f"particles '{title}' need a `count`: how many there are")
    out = {"name": title, "line": top, "count": one("count"), "seed": one("seed"), "life": one("life"),
           "size": one("size"), "alpha": one("alpha"), "substeps": one("substeps"), "drag": one("drag"),
           "glow": "glow" in said, "source": [], "burst": None, "velocity": None, "floor": None,
           "collide": None, "shape": None, "tumble": None, "has_drag": "drag" in said, "fluid": None,
           "water": "water" in said}
    if "water" in said and said["water"][0].strip():
        _fail(said["water"][1], "`water` takes nothing after it")
    if "fluid" in said:
        rest, line_no = said["fluid"]
        positional, named = split_args(rest, ("sticky",))
        if len(positional) != 1:
            _fail(line_no, "fluid takes how far apart the particles sit when at rest: `fluid 0.006`")
        out["fluid"] = (positional[0], named.get("sticky", "0.1"), line_no)
    if "glow" in said and said["glow"][0].strip():
        _fail(said["glow"][1], "`glow` takes nothing after it")
    if "from" in said:
        out["source"] = named_parts(*said["from"], "from")
        if not out["source"]:
            _fail(said["from"][1], "from takes the part (or parts) the particles are born on: `from rim`")
    if "burst" in said:
        rest, line_no = said["burst"]
        positional, named = split_args(rest, ("at",))
        if positional:
            _fail(line_no, "burst takes nothing, or when: `burst at 0.5`")
        out["burst"] = (named.get("at", "0"), line_no)
    if "velocity" in said and "speed" in said:
        _fail(said["speed"][1], "say `velocity` (three numbers) or `speed` (along the surface's normal), not both")
    if "velocity" in said:
        rest, line_no = said["velocity"]
        out["velocity"] = (three(rest, line_no, "velocity", "metres a second: `velocity 0, 0, 0.5`"), line_no)
    elif "speed" in said:
        rest, line_no = one("speed")
        out["velocity"] = ([f"nx * ({rest})", f"ny * ({rest})", f"nz * ({rest})"], line_no)
    out["forces"] = [(three(rest, line_no, "force", "metres a second, each second: `force 0, 0, -9.8`"), line_no)
                     for word, rest, line_no in lines if word == "force"]
    rest, line_no = said.get("color", ("1, 1, 1", top))
    out["color"] = (three(rest, line_no, "color", "red, green and blue from 0 to 1: `color 1, 0.5, 0.1`"), line_no)
    for word in ("floor", "collide"):
        if word not in said:
            continue
        rest, line_no = said[word]
        positional, named = split_args(rest, ("bounce",))
        if word == "floor":
            if len(positional) > 1:
                _fail(line_no, "floor takes a height: `floor 0 bounce 0.4`")
            out["floor"] = (positional[0] if positional else "0", named.get("bounce", "0"), line_no)
        else:
            if len(positional) != 1:
                _fail(line_no, "collide takes the part to bounce off: `collide body bounce 0.3`")
            out["collide"] = (named_parts(positional[0], line_no, "collide")[0], named.get("bounce", "0"), line_no)
    if "shape" in said:
        rest, line_no = said["shape"]
        names = named_parts(rest, line_no, "shape")
        if len(names) != 1:
            _fail(line_no, "shape takes the part to draw at each particle: `shape ember`")
        out["shape"] = names[0]
    if "tumble" in said:
        if "shape" not in said:
            _fail(said["tumble"][1], "tumble turns the part drawn at each particle, so it needs a `shape` line too")
        out["tumble"] = one("tumble")
    return out


def is_pure(shape, spec):
    """Whether these particles can be worked out directly from their age: nothing pushes them
    but a steady pull, and nothing about them leans on where they are or on the clock."""
    if spec["has_drag"] or spec["floor"] or spec["collide"] or spec["fluid"]:
        return False
    if set(spec["source"]) & set(shape.moving()):
        return False
    timed = shape.timed()

    def uses(texts, banned):
        return bool(shape._reach(set(w for t in texts for w in WORD.findall(t))) & banned)
    for force, _line in spec["forces"]:
        if uses(force, timed | set(MOVING)):
            return False
    return not (spec["velocity"] and uses(spec["velocity"][0], timed))


def distance_grid(solid, across=GRID):
    """A part as a grid of distances, for particles to feel their way round it: (corner, the
    size of a cell on each axis, the grid as (across, across, across, 4): which way is out
    (x, y, z) and how far, below zero inside). An open part has no inside, so its distance is
    never below zero, and it is given half a cell of thickness instead."""
    v = np.asarray(solid.verts, np.float64)
    low, high = v.min(axis=0), v.max(axis=0)
    pad = np.maximum((high - low) * 0.15, float((high - low).max()) * 0.05) + 1e-9
    low, high = low - pad, high + pad
    cell = (high - low) / (across - 1)
    axes = [low[k] + cell[k] * np.arange(across) for k in range(3)]
    gz, gy, gx = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    points = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    if solids.is_closed(solid):
        d = solids.signed_distance_to(points, solid)
    else:
        d = solids.distance_to(points, solid) - 0.5 * float(cell.max())
    d = d.reshape(across, across, across)                      # [z, y, x]
    grid = np.zeros((across, across, across, 4), np.float32)
    for axis, k in ((2, 0), (1, 1), (0, 2)):                   # the array's axis, the direction it is
        ahead, behind = np.roll(d, -1, axis=axis), np.roll(d, 1, axis=axis)
        slope = (ahead - behind) / (2.0 * cell[k])
        first, last = [slice(None)] * 3, [slice(None)] * 3
        first[axis], last[axis] = 0, across - 1
        second, before = list(first), list(last)
        second[axis], before[axis] = 1, across - 2
        slope[tuple(first)] = (d[tuple(second)] - d[tuple(first)]) / cell[k]
        slope[tuple(last)] = (d[tuple(last)] - d[tuple(before)]) / cell[k]
        grid[..., k] = slope
    grid[..., 3] = d
    return low, cell, grid


def fluid_box(parts, spacing):
    """The box a fluid is worked out in: (corner, the size of a cell, how many cells along x, y
    and z). It holds every part with room to spare, in cells two particles wide."""
    v = np.concatenate([np.asarray(s.verts, np.float64) for s in parts if not s.empty])
    low, high = v.min(axis=0), v.max(axis=0)
    pad = 0.25 * float((high - low).max()) + 4.0 * spacing
    low, high = low - pad, high + pad
    cell = max(2.0 * spacing, float((high - low).max()) / FLUID_MAX)
    cells = np.minimum(np.maximum(np.ceil((high - low) / cell), 2.0), FLUID_MAX).astype(np.int64)
    return low, cell, cells


def spread(box, where, going, live):
    """The particles shared out over the cells of the box: an array (z, y, x, 4) of (the sum
    of their velocities, how many), each particle split between the eight cells round it by
    how near their middles are."""
    low, cell, cells = box
    local = (where - low) / cell - 0.5
    base = np.floor(local)
    f = local - base
    base = base.astype(np.int64)
    tally = np.zeros((cells[2], cells[1], cells[0], 4))
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                at = base + (dx, dy, dz)
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                ok = live & ((at >= 0) & (at < cells)).all(axis=1)
                np.add.at(tally, (at[ok, 2], at[ok, 1], at[ok, 0]), np.concatenate([going[ok] * w[ok, None], w[ok, None]], axis=1))
    return tally


def _beside(field, axis, step, fill):
    """`field` one cell along: what each cell's neighbour holds, `fill` beyond the box."""
    out = np.full_like(field, fill)
    here, there = [slice(None)] * field.ndim, [slice(None)] * field.ndim
    here[axis], there[axis] = (slice(None, -1), slice(1, None)) if step > 0 else (slice(1, None), slice(None, -1))
    out[tuple(here)] = field[tuple(there)]
    return out


def settle(box, tally, wall, rest, dt, held, rounds=ROUNDS, ease=EASE):
    """Make the flow in the box one a liquid could have: nothing piling up, nothing going
    into a wall. `tally` is from spread(); `wall` marks the cells inside something solid.
    Returns (the flow before (z, y, x, 3), the flow after, which cells are wet, the pressure
    to start from next time). A cell is wet when it is at least WET full; thinner than that is
    spray, which just falls.

    The flow in a wet cell is its particles' average. How fast it is piling up there is taken
    from the flow at its six faces (nothing through a wall, itself at open air), less a share
    `ease` of any crowding beyond `rest` particles to a cell, so a squeezed pool swells back.
    Then the pressure that cancels that is found by going round `rounds` times, each cell
    taking the average of its neighbours (a wall counts as itself, air as nothing), and the
    flow gives way down the slope of that pressure."""
    cell = box[1]
    count = tally[..., 3]
    wet = ~wall & (count >= WET * rest)
    before = np.where(wet[..., None], tally[..., :3] / np.maximum(count, 1e-9)[..., None], 0.0)
    piling = np.zeros(count.shape)
    for axis, k in ((2, 0), (1, 1), (0, 2)):              # the array's axis, the direction it is
        mine = before[..., k]
        for step in (1, -1):
            wall_there, wet_there = _beside(wall, axis, step, False), _beside(wet, axis, step, False)
            theirs = _beside(mine, axis, step, 0.0)
            through = np.where(wall_there, 0.0, np.where(wet_there, 0.5 * (mine + theirs), mine))
            piling += step * through
    want = piling / cell - ease * np.maximum(count / rest - 1.0, 0.0) / dt
    q = np.where(wet, held, 0.0)
    for _ in range(rounds):
        total, open_sides = np.zeros(count.shape), np.zeros(count.shape)
        for axis in (0, 1, 2):
            for step in (1, -1):
                wall_there = _beside(wall, axis, step, False)
                total += np.where(wall_there, 0.0, _beside(q, axis, step, 0.0))
                open_sides += ~wall_there
        q = np.where(wet & (open_sides > 0), (total - cell * cell * want) / np.maximum(open_sides, 1.0), 0.0)
    after = before.copy()
    for axis, k in ((2, 0), (1, 1), (0, 2)):
        ahead = np.where(_beside(wall, axis, 1, False), q, _beside(q, axis, 1, 0.0))
        behind = np.where(_beside(wall, axis, -1, False), q, _beside(q, axis, -1, 0.0))
        after[..., k] -= (ahead - behind) / (2.0 * cell)
    after = np.where(wet[..., None], after, 0.0)
    return before, after, wet, q


def blend(box, field, wet, points):
    """A field of the box (z, y, x, n) at each point, blended from the wet cells among the
    eight round it: (values, how much of the point's surroundings is wet, 0 to 1)."""
    low, cell, cells = box
    local = (points - low) / cell - 0.5
    base = np.floor(local)
    f = local - base
    base = base.astype(np.int64)
    out, share = np.zeros((len(points), field.shape[-1])), np.zeros(len(points))
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                at = base + (dx, dy, dz)
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                ok = ((at >= 0) & (at < cells)).all(axis=1)
                at = np.clip(at, 0, cells - 1)
                w = np.where(ok & wet[at[:, 2], at[:, 1], at[:, 0]], w, 0.0)
                out += w[:, None] * field[at[:, 2], at[:, 1], at[:, 0]]
                share += w
    return out / np.maximum(share, 1e-9)[:, None], share


def cell_middles(box):
    """The middle of every cell of the box, (z, y, x, 3)."""
    low, cell, cells = box
    z, y, x = np.meshgrid(*(low[k] + cell * (np.arange(cells[k]) + 0.5) for k in (2, 1, 0)), indexing="ij")
    return np.stack([x, y, z], axis=-1)


def feel(grid, points):
    """The grid at each point, blended from the eight grid points round it: (out (n, 3), how
    far (n,), whether the point is inside the grid at all)."""
    low, cell, data = grid
    across = data.shape[0]
    local = (points - low) / cell
    inside = ((local >= 0) & (local <= across - 1)).all(axis=1)
    local = np.clip(local, 0, across - 1)
    base = np.minimum(np.floor(local), across - 2).astype(np.int64)
    f = local - base
    out = np.zeros((len(points), 4))
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                out += w[:, None] * data[base[:, 2] + dz, base[:, 1] + dy, base[:, 0] + dx]
    return out[:, :3], out[:, 3], inside


class System:
    """One `particles` block at one setting of the sliders. `at(time)` gives the particles then."""

    def __init__(self, shape, name=None, values=None):
        self.shape, self.spec = shape, describe(shape, name)
        self.values = {k: float(v) for k, v in (values or {}).items() if k not in ("time", "frame")}
        spec, scope = self.spec, shape.values(self.values)
        self.length, self.fps, self.mode = scope["_length"], scope["_fps"], scope["_mode"]
        self.loop = self.length if (self.length and self.mode == "loop") else None
        self.count = self._whole(spec["count"], scope, "count", 0, MAX_COUNT)
        self.seed = self._whole(spec["seed"], scope, "seed")
        self.i = np.arange(self.count, dtype=np.int64)
        self._rand0 = rand(self.i, 0, self.seed)
        self.life = np.maximum(self._each(spec["life"], self._names(scope)), 1e-3)
        self.cycles = None
        if self.loop:                                   # a whole number of lives to the loop
            self.cycles = np.maximum(1.0, np.floor(self.loop / self.life + 0.5))
            self.life = self.loop / self.cycles
        self.rate = self.fps * self._whole(spec["substeps"], scope, "substeps", 1, 16)
        self.dt = 1.0 / self.rate
        self.burst = spec["burst"] is not None
        self.offset = rand(self.i, 101, self.seed) * self.life
        self.pure = is_pure(shape, spec)
        self.source_moves = bool(set(spec["source"]) & set(shape.moving()))
        self.collide_moves = bool(spec["collide"] and spec["collide"][0] in shape.moving())
        self.fluid = None
        if spec["fluid"]:                               # (how far apart at rest, the box, particles to a cell at rest, how stiff)
            try:
                apart = number(spec["fluid"][0], scope, "fluid")
            except ExprError as exc:
                _fail(spec["fluid"][2], str(exc))
            if not apart > 0:
                _fail(spec["fluid"][2], "fluid takes how far apart the particles sit when at rest, above 0: `fluid 0.006`")
            box = fluid_box(list(self._parts(self.values).values()), apart)
            self.fluid = (apart, box, (box[1] / apart) ** 3)
        if self.burst or self.pure or self.fluid:       # a fluid starts dry and fills
            warm = 0.0
        else:                                            # run in, so the stream is already flowing at time 0
            warm = self.loop or min(float(self.life[:1024].max()) if self.count else 0.0, 60.0)
        self.lead = int(math.ceil(warm * self.rate - 1e-9))
        self.start = -self.lead * self.dt
        self._emit = self._grid = self._walls = None
        self._reset()

    # -- pieces -------------------------------------------------------------------------
    def _whole(self, said, scope, what, low=None, high=None):
        try:
            return integer(said[0], scope, what, low, high)
        except ExprError as exc:
            _fail(said[1], str(exc))

    def _each(self, said, names):
        """Maths worked out for every particle at once: (count,) numbers."""
        text, line_no = said
        try:
            value = evaluate(text, names)
        except ExprError as exc:
            _fail(line_no, str(exc))
        if isinstance(value, tuple):
            _fail(line_no, "a point can't be used here: pick one coordinate with [0], [1] or [2]")
        return np.array(np.broadcast_to(np.asarray(value, np.float64), (self.count,)))

    def _names(self, scope, **more):
        i, seed = self.i, self.seed
        return {**scope, "i": i.astype(np.float64), "rand": self._rand0,
                "_fns": {"rand": lambda k=0.0: rand(i, k, seed)}, **more}

    def _parts(self, scope_values):
        return {p.name: p.solid for p in self.shape.build_parts(scope_values)}

    def _emitter(self, values):
        """(points, normals) the particles are born at; laid out again only if the part moves."""
        if self._emit is not None and not self.source_moves:
            return self._emit
        if not self.spec["source"]:
            self._emit = (np.zeros((1, 3)), np.array([[0.0, 0.0, 1.0]]))
            return self._emit
        built = self._parts(values)
        many = int(min(EMIT_MAX, max(EMIT_MIN, self.count)))
        self._emit = solids.scatter_points([built[n] for n in self.spec["source"]], many, self.seed)
        return self._emit

    def _collider(self, values):
        if self._grid is None or self.collide_moves:
            self._grid = distance_grid(self._parts(values)[self.spec["collide"][0]])
        return self._grid

    def _wall(self, values, scope):
        """Which cells of the liquid's box are inside something solid: the part it collides
        with, and anything under the floor."""
        if self._walls is not None and not self.collide_moves:
            return self._walls
        middles = cell_middles(self.fluid[1])
        wall = np.zeros(middles.shape[:3], bool)
        if self.spec["collide"]:
            _way, far, inside = feel(self._collider(values), middles.reshape(-1, 3))
            wall |= (inside & (far < 0)).reshape(wall.shape)
        if self.spec["floor"]:
            wall |= middles[..., 2] < number(self.spec["floor"][0], scope, "floor")
        self._walls = wall
        return wall

    def _reset(self):
        n = self.count
        self._p, self._v = np.zeros((n, 3)), np.zeros((n, 3))
        self._stamp = np.full(n, NEVER)
        self._live = np.zeros(n, bool)
        self._held = np.zeros(tuple(self.fluid[1][2][::-1])) if self.fluid else None
        self._done = 0

    def clock(self, time):
        """The time the particles go by: wrapped in a loop, held at the ends of a play-once."""
        return self.shape.values({**self.values, "time": time})["time"] if self.length else float(time)

    def _timetable(self, when, scope):
        """(age, which life this is, whether it is alive) for every particle at `when`."""
        if self.burst:
            age = scope["time"] - self._each(self.spec["burst"], self._names(scope))
            lap = math.floor(when / self.loop + 1e-9) if self.loop else 0.0
            return age, np.full(self.count, float(lap)), (age >= 0) & (age <= self.life)
        run = when + self.offset
        lap = np.floor(run / self.life)
        age = run - lap * self.life
        alive = np.ones(self.count, bool) if self.pure else (when - age >= self.start - 1e-9)
        return age, (np.mod(lap, self.cycles) if self.loop else lap), alive

    def _birth(self, lap, scope, values):
        """Where each particle's current life began, the surface normal there, and how fast it set off."""
        points, normals = self._emitter(values)
        fill = np.zeros(self.count, np.int64)
        pick = (_hash_u32(self.i, lap.astype(np.int64), fill + self.seed, fill + 7) % np.uint32(len(points))).astype(np.int64)
        x0, n0 = points[pick], normals[pick]
        names = self._names(scope, x=x0[:, 0], y=x0[:, 1], z=x0[:, 2], nx=n0[:, 0], ny=n0[:, 1], nz=n0[:, 2],
                            life=self.life, age=np.zeros(self.count), vx=fill * 0.0, vy=fill * 0.0, vz=fill * 0.0,
                            speed=fill * 0.0)
        v0 = np.zeros((self.count, 3))
        if self.spec["velocity"]:
            texts, line_no = self.spec["velocity"]
            v0 = np.stack([self._each((t, line_no), names) for t in texts], axis=1)
        return x0, n0, v0

    def _own(self, scope, p, v, n0, age):
        return self._names(scope, x=p[:, 0], y=p[:, 1], z=p[:, 2], vx=v[:, 0], vy=v[:, 1], vz=v[:, 2],
                           nx=n0[:, 0], ny=n0[:, 1], nz=n0[:, 2], age=age, life=self.life,
                           speed=np.sqrt((v * v).sum(axis=1)))

    def _pull(self, names):
        pull = np.zeros((self.count, 3))
        for texts, line_no in self.spec["forces"]:
            pull += np.stack([self._each((t, line_no), names) for t in texts], axis=1)
        return pull

    def _step(self):
        """One step of the clock: births, pushes, then whatever is in the way."""
        when = self.start + (self._done + 1) * self.dt
        values = {**self.values, "time": when}
        scope = self.shape.values(values)
        age, lap, alive = self._timetable(when, scope)
        x0, n0, v0 = self._birth(lap, scope, values)
        born = alive & (lap != self._stamp)
        self._p[born], self._v[born] = x0[born], v0[born]
        self._stamp[born] = lap[born]
        h = np.where(born, np.clip(age, 0.0, self.dt), self.dt)
        p, v = self._p, self._v
        before = p
        names = self._own(scope, p, v, n0, age - h)
        pull = self._pull(names)
        if self.fluid:
            # a liquid: push each particle, share them out over the box, settle the flow there,
            # and let each take on how its own spot's flow changed (and a little of the flow itself)
            _apart, box, rest = self.fluid
            v = v + pull * h[:, None]
            if self.spec["has_drag"]:
                v = v * np.exp(-self._each(self.spec["drag"], names) * h)[:, None]
            tally = spread(box, p, v, alive)
            flow, settled, wet, self._held = settle(box, tally, self._wall(values, scope), rest, self.dt, self._held, ROUNDS, EASE)
            change, share = blend(box, settled - flow, wet, p)
            along, _share = blend(box, settled, wet, p)
            names = self._own(scope, p, v, n0, age - h)         # what `sticky`, `bounce` and `floor` see
            sticky = np.clip(self._each((self.spec["fluid"][1], self.spec["fluid"][2]), names), 0.0, 1.0)
            moved = (v + change) + (along - (v + change)) * sticky[:, None]
            v = np.where((share > 1e-6)[:, None], moved, v)
            p = p + v * h[:, None]
        else:
            p = p + v * h[:, None] + 0.5 * pull * (h * h)[:, None]     # exact while the pull is steady
            v = v + pull * h[:, None]
            if self.spec["has_drag"]:
                v = v * np.exp(-self._each(self.spec["drag"], names) * h)[:, None]
        if self.spec["collide"]:
            _name, bounce, line_no = self.spec["collide"]
            grid = self._collider(values)
            # look along the way it came, in hops no longer than a third of a cell, and stop
            # at the first one inside: a fast particle can't step over a thin wall
            move = p - before
            hops = np.clip(np.ceil(np.sqrt((move * move).sum(axis=1)) / (float(grid[1].min()) / 3.0)), 1.0, HOPS)
            hit = np.zeros(self.count, bool)
            out, landed = np.zeros((self.count, 3)), p.copy()
            for j in range(1, HOPS + 1):
                look = before + move * (j / hops)[:, None]
                way, far, inside = feel(grid, look)
                size = np.sqrt((way * way).sum(axis=1))
                now = ~hit & (j <= hops) & inside & (far < 0) & (size > 1e-9)
                way = way / np.maximum(size, 1e-9)[:, None]
                out = np.where(now[:, None], way, out)
                landed = np.where(now[:, None], look - way * far[:, None], landed)
                hit |= now
            p = landed
            into = (v * out).sum(axis=1)
            back = hit & (into < 0)
            spring = 1.0 + self._each((bounce, line_no), names)
            v = np.where(back[:, None], v - out * (spring * into)[:, None], v)
        if self.spec["floor"]:
            height, bounce, line_no = self.spec["floor"]
            level = self._each((height, line_no), names)
            under = p[:, 2] < level
            p[:, 2] = np.where(under, level, p[:, 2])
            v[:, 2] = np.where(under & (v[:, 2] < 0), -v[:, 2] * self._each((bounce, line_no), names), v[:, 2])
        self._p = np.where(alive[:, None], p, self._p)
        self._v = np.where(alive[:, None], v, self._v)
        self._live = alive
        self._done += 1

    # -- the particles at a time ----------------------------------------------------------
    def at(self, time=0.0):
        """The particles at `time` seconds: {"position", "velocity" (count, 3), "age", "life",
        "alive", "size", "alpha" (count,), "color" (count, 3), "i", "time"}. Stepped particles
        are given at the step nearest `time` (`fps` times `substeps` a second)."""
        when = self.clock(time)
        if self.pure:
            values = {**self.values, "time": when}
            scope = self.shape.values(values)
            age, lap, alive = self._timetable(when, scope)
            x0, n0, v0 = self._birth(lap, scope, values)
            pull = self._pull(self._own(scope, x0, v0, n0, np.zeros(self.count)))
            p = x0 + v0 * age[:, None] + 0.5 * pull * (age * age)[:, None]
            v = v0 + pull * age[:, None]
        else:
            steps = int(round((when - self.start) * self.rate))
            if steps < self._done:
                self._reset()
            while self._done < steps:
                self._step()
            when = self.start + steps * self.dt
            values = {**self.values, "time": when}
            scope = self.shape.values(values)
            age, lap, alive = self._timetable(when, scope)
            alive = alive & (lap == self._stamp)
            _x0, n0, _v0 = self._birth(lap, scope, values)
            p, v = self._p.copy(), self._v.copy()
        names = self._own(scope, p, v, n0, age)
        color = np.stack([self._each((t, self.spec["color"][1]), names) for t in self.spec["color"][0]], axis=1)
        return {"position": p, "velocity": v, "age": age, "life": self.life.copy(), "alive": alive,
                "size": self._each(self.spec["size"], names), "alpha": self._each(self.spec["alpha"], names),
                "color": color, "i": self.i.copy(), "time": when, "name": self.spec["name"],
                "glow": self.spec["glow"], "shape": self.spec["shape"], "water": self.spec["water"],
                "tumble": self._each(self.spec["tumble"], names) if self.spec["tumble"] else None}


def simulate(shape, name=None, values=None):
    """The particles called `name` (or the first) at these slider values; `values` may carry
    `time` in seconds. For many times in a row, make one `System` and call `at(time)`: going
    forward it only takes the steps in between."""
    values = dict(values or {})
    system = System(shape, name, values)
    time = values.get("time")
    if time is None:
        time = float(values.get("frame", 0.0)) / system.fps
    return system.at(float(time))


def ply_bytes(state):
    """The living particles as a binary PLY point cloud: x y z, velocity as nx ny nz, colour,
    and `radius` (half the size). Blender, MeshLab and Houdini all read it."""
    keep = state["alive"] & np.isfinite(state["position"]).all(axis=1)
    n = int(keep.sum())
    header = ("ply\nformat binary_little_endian 1.0\ncomment Code Shapes particles '%s' at %.6g s, metres, Z up\n"
              "element vertex %d\nproperty float x\nproperty float y\nproperty float z\n"
              "property float nx\nproperty float ny\nproperty float nz\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty uchar alpha\n"
              "property float radius\nproperty float age\nend_header\n" % (state["name"], state["time"], n))
    rows = np.zeros(n, dtype=[("p", "<f4", 3), ("v", "<f4", 3), ("c", "u1", 4), ("r", "<f4"), ("a", "<f4")])
    rows["p"], rows["v"] = state["position"][keep], state["velocity"][keep]
    srgb = np.clip(state["color"][keep], 0.0, 1.0) ** (1 / 2.2)
    rows["c"][:, :3] = np.round(srgb * 255)
    rows["c"][:, 3] = np.round(np.clip(state["alpha"][keep], 0.0, 1.0) * 255)
    rows["r"], rows["a"] = state["size"][keep] * 0.5, state["age"][keep]
    return header.encode("ascii") + rows.tobytes()


__all__ = ["System", "simulate", "describe", "is_pure", "distance_grid", "feel", "ply_bytes", "rand",
           "MAX_COUNT", "GRID", "OWN"]
