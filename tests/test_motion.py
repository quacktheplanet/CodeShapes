"""Time, scatter and particles.

    python -m pytest tests/test_motion.py

Time: `time`, `frame` and `loop` in any maths, and an `animate` block (length, fps, loop or
once, keys on sliders). Scatter: copies of a part spread over others. Particles: a `particles`
block, with numpy as the reference (codeshapes/particles.py).

The browser build is checked three ways: the same meshes vertex for vertex (test_browser.py),
the same particle programs, birth places and distance grids (here, with node), and the same
particles on the graphics card as numpy gives (here, in headless Chrome, when Chrome, the
`playwright` package and a local copy of three.js are there; otherwise that test skips).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from codeshapes import ShapeError, export, page, parse, particles, solids  # noqa: E402

WAVE = """
param height 0.3 0.1 0.8
param wave 0.25 0 0.5
let lift = 0.01 * sin(loop * tau)
def r(u, v) = 0.05 * (1 + wave * sin(v * tau * 2 - loop * tau) * (0.5 + 0.5 * cos(u * tau * 5)))
def skin(u, v) = (r(u, v) * cos(u * tau), r(u, v) * sin(u * tau), height * v)
part body
  surface skin around 24 along 16
part base
  circle 0.08
  extrude 0.01
  translate z -0.01
part knob
  circle 0.01
  extrude 0.02
  translate z height + lift
animate
  length 4
  fps 30
  loop
  key height 0: 0.3, 2: 0.5 smooth, 3: 0.4 out, 4: 0.3 in
"""


# ---- time ---------------------------------------------------------------------------------

def test_the_clock_wraps_holds_and_runs_on():
    loop = parse(WAVE)
    assert loop.clock({"time": 5})[:3] == (1.0, 30.0, 0.25)
    assert loop.clock({"time": -1})[0] == 3.0
    assert loop.clock({"frame": 60})[0] == 2.0
    once = parse(WAVE.replace("  loop\n", "  once\n"))
    assert once.clock({"time": 9})[:3] == (4.0, 120.0, 1.0) and once.clock({"time": -2})[0] == 0.0
    free = parse("part a\n  rect 0.1 + 0.01 * time, 0.1\n  extrude 0.1\n")
    time, frame, phase, length, fps, _mode = free.clock({"time": 7.25})
    assert (time, frame, phase, length, fps) == (7.25, 174.0, 0.25, None, 24.0)


def test_keys_move_a_slider_the_way_each_key_says():
    shape = parse(WAVE)
    at = lambda t: shape.values({"time": t})["height"]
    assert at(0) == 0.3 and at(2) == 0.5 and abs(at(3) - 0.4) < 1e-12
    assert abs(at(1) - 0.4) < 1e-12                        # smooth is halfway at its middle
    assert abs(at(0.5) - (0.3 + 0.2 * (0.25 ** 2 * (3 - 0.5)))) < 1e-12
    assert abs(at(2.5) - (0.5 - 0.1 * 0.75)) < 1e-12       # out: quick at first
    assert abs(at(3.5) - (0.4 - 0.1 * 0.25)) < 1e-12       # in: slow at first
    assert shape.values({"time": 1, "height": 0.7})["height"] == 0.7      # a slider that is given stays put
    held = parse("param h 1 0 5\npart a\n  circle h\n  extrude 1\nanimate\n  key h 0: 1, 2: 3 hold, 4: 5\n")
    assert [held.values({"time": t})["h"] for t in (0, 1.99, 2, 3)] == [1, 1, 3, 4]


def test_a_loop_ends_where_it_starts_and_keeps_its_topology():
    shape = parse(WAVE)
    first = shape.build_parts()
    for t in (0.7, 1.3, 2.9):
        now = shape.build_parts({"time": t})
        assert [len(p.solid.verts) for p in now] == [len(p.solid.verts) for p in first]
        assert [p.solid.polygons() for p in now] == [p.solid.polygons() for p in first]
        assert np.abs(now[0].solid.verts - first[0].solid.verts).max() > 1e-4
    again = shape.build_parts({"time": 4})
    assert all(np.array_equal(a.solid.verts, b.solid.verts) for a, b in zip(first, again))


def test_only_the_parts_that_use_time_are_moving():
    shape = parse(WAVE)
    assert shape.moving() == ["body", "knob"]              # body through a def and a key, knob through a let
    assert parse(WAVE.split("animate")[0].replace("loop", "0")).moving() == []
    measured = parse("part a\n  circle 0.1 + 0.01 * time\n  extrude 0.1\npart b\n  circle 0.3\n  extrude 0.02\n"
                     "  displace 0.01 * distance(a) refine 1\npart c\n  circle 0.01\n  extrude 0.3\n")
    assert measured.moving() == ["a", "b"]                 # b measures against a part that moves


def test_parts_kept_from_last_time_are_the_same_as_parts_built_fresh():
    shape, fresh = parse(WAVE), parse(WAVE)
    rng = np.random.default_rng(3)
    for _ in range(12):
        values = {"time": float(rng.uniform(0, 4))}
        if rng.random() < 0.5:
            values["wave"] = float(rng.uniform(0, 0.5))
        kept = shape.build_parts(values)
        fresh._built.clear()
        new = fresh.build_parts(values)
        assert all(np.array_equal(a.solid.verts, b.solid.verts) for a, b in zip(kept, new))
    stamp = shape._built[1][0]
    shape.build_parts({"time": 1.234})
    assert shape._built[1][0] == stamp                     # the base read nothing that changed


@pytest.mark.parametrize("source, line", [
    ("part a\n  circle 1\n  extrude 1\nanimate\n  key nope 0: 1\n", 5),
    ("param time 1\npart a\n  circle 1\n  extrude 1\n", 1),
    ("param h 1\npart a\n  circle h\n  extrude 1\nanimate\n  key h 2: 1, 1: 2\n", 6),
    ("param h 1\npart a\n  circle h\n  extrude 1\nanimate\n  wobble 3\n", 6),
    ("part a\n  circle 1\n  extrude 1\nanimate\n  length 0\n", 4),
])
def test_mistakes_about_time_name_their_line(source, line):
    with pytest.raises(ShapeError, match=f"^line {line}:"):
        parse(source).build_parts({"time": 1.5})


# ---- scatter ------------------------------------------------------------------------------

STUDS = """
param count 300 0 2000
def ball(u, v) = (0.05 * sin(v * pi) * cos(u * tau), 0.05 * sin(v * pi) * sin(u * tau), 0.05 - 0.05 * cos(v * pi))
part body
  surface ball
part studs
  profile
    move 0, 0
    line 0.002, 0
    line 0.0005, 0.006
    line 0, 0.006
  revolve segments 6
  scatter count on body apart 0.006 where z > 0.02 scale 0.6 + 0.8 * rand spin 360 * rand
"""


def test_scatter_points_are_even_on_the_surface_and_stay_put():
    ball = parse(STUDS).build_parts()[0].solid
    points, normals = solids.scatter_points([ball], 20000)
    centre = np.array([0, 0, 0.05])
    assert np.abs(np.linalg.norm(points - centre, axis=1) - 0.05).max() < 4e-4          # on the ball (its facets, so a hair inside)
    assert ((points - centre) / 0.05 * normals).sum(axis=1).min() > 0.99               # normals point out
    octants = np.unique((points[:, 0] > 0) * 4 + (points[:, 1] > 0) * 2 + (points[:, 2] > 0.05), return_counts=True)[1]
    assert octants.min() > 2300 and octants.max() < 2700                               # 2500 each, give or take
    more = solids.scatter_points([ball], 30000)[0]
    assert np.array_equal(more[:20000], points)                                        # more points, same first ones
    assert not np.array_equal(solids.scatter_points([ball], 100, seed=1)[0], points[:100])


def test_scatter_copies_stand_on_the_surface_apart_from_each_other():
    shape = parse(STUDS)
    studs = shape.build_parts()[1].solid
    one = parse(STUDS.split("  scatter")[0]).build_parts()[1].solid.verts
    foot, tip = (int(np.flatnonzero((np.abs(one - at) < 1e-9).all(axis=1))[0]) for at in ([0, 0, 0], [0, 0, 0.006]))
    copies = studs.verts.reshape(-1, len(one), 3)
    feet = copies[:, foot]                                                             # the middle of each copy's foot
    assert 100 < len(copies) < 300
    assert np.abs(np.linalg.norm(feet - [0, 0, 0.05], axis=1) - 0.05).max() < 4e-4
    assert feet[:, 2].min() > 0.02 - 1e-9
    gaps = np.linalg.norm(feet[:, None] - feet[None], axis=2) + np.eye(len(feet))
    assert gaps.min() >= 0.006 - 1e-9
    tips = copies[:, tip]
    out = (tips - feet) / np.linalg.norm(tips - feet, axis=1)[:, None]
    assert ((feet - [0, 0, 0.05]) / 0.05 * out).sum(axis=1).min() > 0.99               # tips point along the normal
    bigger = shape.build_parts({"count": 600})[1].solid.verts
    assert len(bigger) > len(studs.verts)


def test_scatter_upright_and_onto_several_parts():
    shape = parse("part floor\n  rect 0.2, 0.1\n  extrude 0.01\npart ball\n  circle 0.03\n  extrude 0.03\n  translate 0.2, 0, 0\n"
                  "part posts\n  rect 0.002, 0.002\n  extrude 0.01\n  scatter 400 on floor, ball align up\n")
    posts = shape.build_parts()[2].solid.verts.reshape(-1, 8, 3)
    assert len(posts) == 400
    assert np.allclose(np.ptp(posts[:, :, 2], axis=1), 0.01, atol=1e-6)                 # all still upright
    assert (posts[:, :, 0].mean(axis=1) > 0.15).sum() > 20                             # some landed on the second part
    assert shape.needs()[2][1] == (0, 1)


@pytest.mark.parametrize("source, line", [
    ("part a\n  circle 1\n  extrude 1\n  scatter 5 on b\n", 4),
    ("part b\n  circle 1\n  extrude 1\npart a\n  circle 1\n  extrude 1\n  scatter 5\n", 7),
    ("part b\n  circle 1\n  extrude 1\npart a\n  circle 1\n  extrude 1\n  scatter 5 on b align sideways\n", 7),
    ("part b\n  circle 1\n  extrude 1\npart a\n  scatter 5 on b\n", 5),
])
def test_mistakes_about_scatter_name_their_line(source, line):
    with pytest.raises(ShapeError, match=f"^line {line}:"):
        parse(source).build_parts()


# ---- particles ----------------------------------------------------------------------------

FOUNTAIN = """
param push 0.4 0 1
part body
  circle 0.03
  extrude 0.05
part rim
  circle 0.012
  extrude 0.002
  translate z 0.05
particles water
  count 3000
  from rim
  seed 2
  life 1.2 + 0.6 * rand
  velocity nx * 0.05 + 0.08 * (rand(1) - 0.5), ny * 0.05 + 0.08 * (rand(2) - 0.5), push
  force 0, 0, -1.2
  size 0.002 * (1 - age / life)
  color 0.4, 0.7, 1 - 0.5 * age / life
"""
STEPPED = FOUNTAIN + "  drag 0.3\n  collide body bounce 0.4\n  floor 0 bounce 0.5\n"


def test_particles_that_are_plain_maths_of_age_need_no_stepping():
    shape = parse(FOUNTAIN)
    system = particles.System(shape)
    assert system.pure and system.lead == 0
    now, later = system.at(1.0), system.at(0.25)           # any time, in any order
    assert now["alive"].all() and later["alive"].all()
    spread = np.histogram(now["age"] / now["life"], bins=5, range=(0, 1))[0] / system.count
    assert np.abs(spread - 0.2).max() < 0.03               # all ages at once: a steady stream
    # one particle by hand: born on the rim, thrown, pulled down
    k, age = 7, now["age"][7]
    born = now["position"][k] - now["velocity"][k] * age - 0.5 * np.array([0, 0, 1.2]) * age * age
    assert abs(born[2] - 0.05) < 2.1e-3 and np.hypot(born[0], born[1]) <= 0.012 + 1e-9
    assert np.allclose(now["velocity"][:, 2], 0.4 - 1.2 * now["age"])
    assert np.allclose(now["size"], 0.002 * (1 - now["age"] / now["life"]))


def test_stepping_a_steady_pull_lands_where_the_maths_says():
    exact = particles.System(parse(FOUNTAIN)).at(1.0)
    stepped = particles.System(parse(FOUNTAIN + "  drag 0\n"))
    assert not stepped.pure and stepped.lead > 0
    got = stepped.at(1.0)
    assert got["alive"].all()
    assert np.abs(got["position"] - exact["position"]).max() < 1e-9


def test_stepped_particles_stay_out_of_what_they_collide_with():
    system = particles.System(parse(STEPPED))
    now = system.at(1.5)
    alive = now["position"][now["alive"]]
    assert now["alive"].all() and alive[:, 2].min() >= 0
    low, cell, _data = system._grid
    deep = solids.signed_distance_to(alive, system._parts({})["body"])
    assert deep.min() > -float(cell.max())                 # the part is felt through a grid: never deeper than one cell of it
    assert (deep < -0.3 * float(cell.max())).mean() < 0.01
    again = system.at(0.5)                                  # going back starts over and gets the same answer
    fresh = particles.System(parse(STEPPED)).at(0.5)
    assert np.array_equal(again["position"], fresh["position"])


BOWL = """
def bowl(u, v) = (0.16 * sin(v * 1.25) * cos(u * tau), 0.16 * sin(v * 1.25) * sin(u * tau), 0.19 - 0.16 * cos(v * 1.25))
part basin
  surface bowl cap no
part nozzle
  circle 0.008
  extrude 0.002
  translate z 0.16
particles water
  count 2400
  from nozzle
  life 3
  velocity 0.07 * (rand(1) - 0.5), 0.07 * (rand(2) - 0.5), 0.6
  force 0, 0, -2.2
  collide basin bounce 0.1
  floor 0
  fluid 0.006
  water
"""


def _in_the_bowl(state):
    """(the particles lying in the bowl, how many went through it): the bowl is part of a ball
    0.16 across its radius, centred at 0, 0, 0.19, open above z = 0.14."""
    p = state["position"][state["alive"]]
    r = np.linalg.norm(p - [0, 0, 0.19], axis=1)
    rim = 0.19 - 0.16 * np.cos(1.25)
    through = (r > 0.168) & (p[:, 2] < rim) & (np.hypot(p[:, 0], p[:, 1]) < 0.15)
    return p[(r < 0.166) & (p[:, 2] < rim)], int(through.sum())


def test_fast_particles_do_not_step_over_a_thin_wall():
    # falling at over a metre a second, a drop moves 2 to 3 cm a step: far more than the bowl is thick
    fast = BOWL.replace("  fluid 0.006\n", "").replace("velocity 0.07", "velocity 0.3").replace("0.6\n  force", "1.1\n  force")
    state = particles.System(parse(fast)).at(3.0)
    pool, through = _in_the_bowl(state)
    assert through == 0 and len(pool) > 1000
    assert np.linalg.norm(state["velocity"], axis=1).max() * (1 / 48) > 0.02       # it really was that fast


def test_a_fluid_piles_up_and_fills_where_plain_particles_lie_flat():
    wet = particles.System(parse(BOWL))
    assert not wet.pure and wet.lead == 0 and wet.rate == 96           # starts dry; four steps a frame
    filled, through = _in_the_bowl(wet.at(3.0))
    flat, _through = _in_the_bowl(particles.System(parse(BOWL.replace("  fluid 0.006\n", ""))).at(3.0))
    assert through == 0 and len(filled) > 1700 and len(flat) > 1700
    low, top = np.percentile(filled[:, 2], [5, 95])
    assert np.ptp(np.percentile(flat[:, 2], [5, 95])) < 0.01           # one layer on the bottom
    # this much water, at the spacing it asks for, is a pool about 3 cm deep in this bowl
    depth = np.linspace(0, 0.11, 2000)
    ideal = depth[np.searchsorted(np.pi * depth ** 2 * (3 * 0.16 - depth) / 3, len(filled) * 0.006 ** 3)]
    assert 0.02 < ideal < 0.04 and 0.6 * ideal < top - 0.03 < 1.6 * ideal and top - low > 0.02
    # and its top is level: the middle and the edge of the pool reach the same height
    far = np.hypot(filled[:, 0], filled[:, 1])
    middle, edge = np.percentile(filled[far < 0.04, 2], 90), np.percentile(filled[far > 0.06, 2], 90)
    assert abs(middle - edge) < 0.012


def test_settling_a_flow_stops_it_piling_up():
    box = (np.zeros(3), 0.1, np.array([8, 8, 8]))
    rng = np.random.default_rng(1)
    where = rng.uniform(0.2, 0.6, (4000, 3))                             # a block of liquid in the middle of the box
    going = np.stack([-(where[:, 0] - 0.4), -(where[:, 1] - 0.4), -(where[:, 2] - 0.4)], axis=1)      # all heading inward
    tally = particles.spread(box, where, going, np.ones(4000, bool))
    assert abs(tally[..., 3].sum() - 4000) < 1e-9                        # every particle is counted once
    wall = np.zeros((8, 8, 8), bool)
    flow, settled, wet, _held = particles.settle(box, tally, wall, 4000 / 64, 0.01, np.zeros((8, 8, 8)), rounds=400, ease=0.0)

    def piling(f):
        inner = (slice(1, -1),) * 3
        return ((f[1:-1, 1:-1, 2:, 0] - f[1:-1, 1:-1, :-2, 0]) + (f[1:-1, 2:, 1:-1, 1] - f[1:-1, :-2, 1:-1, 1])
                + (f[2:, 1:-1, 1:-1, 2] - f[:-2, 1:-1, 1:-1, 2]))[wet[inner]] / 0.2
    deep = np.zeros_like(wet)
    deep[3:5, 3:5, 3:5] = True                                           # cells with liquid on every side
    assert wet[deep].all()
    before = np.abs(flow[deep]).max()
    assert before > 0.01 and np.abs(settled[deep]).max() < 0.2 * before  # squeezed from all sides, it stops


def test_in_a_loop_the_last_frame_runs_into_the_first():
    looped = parse(STEPPED + "animate\n  length 3\n  loop\n")
    system = particles.System(looped)
    assert np.allclose(system.loop / system.life, np.round(system.loop / system.life))   # whole lives to the loop
    start = system.at(0.0)
    for _ in range(int(round(3 * system.rate))):            # once more round the loop
        system._step()
    assert start["alive"].all()
    assert np.abs(system._p - start["position"]).max() < 1e-9
    pure = particles.System(parse(FOUNTAIN + "animate\n  length 3\n  loop\n"))
    assert pure.pure and np.abs(pure.at(0.0)["position"] - pure.at(3.0)["position"]).max() < 1e-12


def test_a_burst_is_born_once_and_dies():
    pop = parse("part a\n  circle 0.01\n  extrude 0.01\nparticles pop\n  count 200\n  from a\n  burst at 0.5\n  life 1\n"
                "  velocity 0, 0, 1\n  drag 0.1\nanimate\n  length 4\n  once\n")
    system = particles.System(pop)
    assert not system.at(0.25)["alive"].any()
    flying = system.at(1.0)
    assert flying["alive"].all() and np.allclose(flying["age"], 0.5)
    assert flying["position"][:, 2].min() > 0.4
    assert not system.at(2.0)["alive"].any()


def test_particles_follow_sliders_keys_and_the_part_they_are_born_on():
    moving = parse("param lift 0 0 1\npart pad\n  circle 0.02\n  extrude 0.002\n  translate z lift\nparticles dust\n  count 500\n"
                   "  from pad\n  life 0.5\n  speed 0.1\nanimate\n  length 2\n  once\n  key lift 0: 0, 2: 1\n")
    system = particles.System(moving)
    assert not system.pure and system.source_moves
    late = system.at(1.5)
    assert late["alive"].all() and late["position"][:, 2].min() > 0.45       # born where the pad is by then
    high = particles.simulate(moving, values={"lift": 0.8, "time": 1.0})
    assert high["position"][:, 2].min() > 0.75                               # a slider that is given stays put


def test_ply_export_holds_the_living_particles():
    state = particles.simulate(parse(STEPPED), values={"time": 0.5})
    data = particles.ply_bytes(state)
    head, body = data.split(b"end_header\n")
    assert b"element vertex %d\n" % state["alive"].sum() in head
    assert len(body) == int(state["alive"].sum()) * (6 * 4 + 4 + 2 * 4)


@pytest.mark.parametrize("source, line", [
    ("part a\n  circle 1\n  extrude 1\nparticles p\n  from a\n", 4),
    ("part a\n  circle 1\n  extrude 1\nparticles p\n  count 5\n  from b\n", 6),
    ("part a\n  circle 1\n  extrude 1\nparticles p\n  count 5\n  velocity 1, 2\n", 6),
    ("part a\n  circle 1\n  extrude 1\nparticles p\n  count 5\n  size nope\n", 6),
    ("part a\n  circle 1\n  extrude 1\nparticles a\n  count 5\n", 4),
    ("part a\n  circle 1\n  extrude 1\nparticles p\n  count 5\n  wiggle 3\n", 6),
    ("part a\n  circle 1\n  extrude 1\nparticles p\n  count 5\n  count 6\n", 6),
    ("part a\n  circle 1\n  extrude 1\nparticles p\n  count 5\n  life 1 + x\n", 6),
    ("part a\n  circle 1\n  extrude 1\nparticles p\n  count 5\n  speed 1\n  velocity 0, 0, 1\n", 6),
    ("part a\n  circle 1\n  extrude 1\nparticles p\n  count 5\n  collide a, a\n", 6),
])
def test_mistakes_about_particles_name_their_line(source, line):
    with pytest.raises(ShapeError, match=f"^line {line}:"):
        particles.simulate(parse(source), values={"time": 0.5})


# ---- the browser build, with node -----------------------------------------------------------

NODE = r"""
const fs = require("fs");
const CS = require(process.argv[2]);
const cases = JSON.parse(fs.readFileSync(process.argv[3], "utf8")), out = {};
for (const [key, c] of Object.entries(cases)) {
  try {
    const shape = CS.parse(c.source), pr = CS.particleProgram(shape, null, c.values);
    const parts = shape.buildParts(c.values), table = CS.emitTable(pr, parts);
    const one = { count: pr.count, seed: pr.seed, pure: pr.pure, burst: pr.burst, loop: pr.loop, rate: pr.rate, lead: pr.lead, start: pr.start,
      uniforms: pr.uniforms, emitCount: pr.emitCount, sourceMoves: pr.sourceMoves, moving: shape.moving(),
      points: Array.from(table.points), normals: Array.from(table.normals), lines: pr.step.split("\n").length,
      clock: CS.particleClock(shape, pr, c.when) };
    let g = null;
    if (pr.collide) { g = CS.distanceGrid(parts.find((p) => p.name === pr.collide).solid); one.grid = { low: g.low, cell: g.cell, data: Array.from(g.data) }; }
    if (pr.fluid) one.fluid = { low: pr.fluid.low, cell: pr.fluid.cell, cells: pr.fluid.cells, tiles: pr.fluid.tiles, atlas: pr.fluid.atlas, rest: pr.fluid.rest,
      walls: Array.from(CS.fluidWalls(pr, g)), water: pr.water, sizeHint: pr.sizeHint };
    out[key] = one;
  } catch (e) { out[key] = { error: String(e.message), kind: e.constructor.name }; }
}
fs.writeFileSync(process.argv[4], JSON.stringify(out));
"""


def _node(cases):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    work = tempfile.mkdtemp(prefix="codeshapes_motion_")
    try:
        with open(os.path.join(work, "run.js"), "w", encoding="utf-8") as fh:
            fh.write(NODE)
        with open(os.path.join(work, "cases.json"), "w", encoding="utf-8") as fh:
            json.dump(cases, fh)
        subprocess.run([node, os.path.join(work, "run.js"), os.path.join(ROOT, "codeshapes", "shapes.js"),
                        os.path.join(work, "cases.json"), os.path.join(work, "out.json")], check=True)
        with open(os.path.join(work, "out.json"), encoding="utf-8") as fh:
            return json.load(fh)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def test_the_browser_build_reads_particles_the_same_way():
    looped = STEPPED + "animate\n  length 3\n  loop\n  key push 0: 0.4, 1.5: 0.8, 3: 0.4\n"
    cases = {"fluid": {"source": BOWL, "values": {}, "when": 0.5},
             "pure": {"source": FOUNTAIN, "values": {}, "when": 0.7},
             "stepped": {"source": STEPPED, "values": {"push": 0.7}, "when": 0.7},
             "looped": {"source": looped, "values": {}, "when": -1.25}}
    got = _node(cases)
    for key, case in cases.items():
        mine = got[key]
        assert "error" not in mine, mine
        shape = parse(case["source"])
        system = particles.System(shape, values=case["values"])
        assert (mine["count"], mine["seed"], mine["pure"], mine["burst"], mine["lead"]) == \
            (system.count, system.seed, system.pure, system.burst, system.lead)
        assert mine["loop"] == system.loop and mine["rate"] == system.rate and abs(mine["start"] - system.start) < 1e-12
        assert mine["moving"] == shape.moving()
        points, normals = system._emitter(case["values"])
        js_points = np.array(mine["points"]).reshape(-1, 4)[:len(points), :3]
        assert mine["emitCount"] == len(points) and np.array_equal(js_points, points.astype(np.float32))
        assert np.array_equal(np.array(mine["normals"]).reshape(-1, 4)[:len(points), :3], normals.astype(np.float32))
        scope = shape.values({**case["values"], "time": case["when"]})
        assert mine["clock"]["time"] == scope["time"]
        assert all(mine["clock"]["s"][n] == scope[n] for n in mine["uniforms"])
        if "fluid" in mine:
            _apart, (low, cell, cells), rest = system.fluid
            there = mine["fluid"]
            assert np.allclose(there["low"], low, atol=1e-12) and there["cell"] == cell and there["cells"] == cells.tolist()
            assert there["rest"] == rest and there["water"] is True and there["sizeHint"] == 0.004
            wall = system._wall(case["values"], scope)
            atlas = np.array(there["walls"]).reshape(there["atlas"][1], there["atlas"][0])
            for z in range(cells[2]):                                   # the atlas is the box's layers side by side
                tile = atlas[cells[1] * (z // there["tiles"][0]):, cells[0] * (z % there["tiles"][0]):][:cells[1], :cells[0]]
                assert np.array_equal(tile > 0.5, wall[z]), z
        if "grid" in mine:
            low, cell, data = particles.distance_grid(system._parts(case["values"])[system.spec["collide"][0]])
            assert np.allclose(mine["grid"]["low"], low, atol=1e-12) and np.allclose(mine["grid"]["cell"], cell, atol=1e-12)
            js = np.array(mine["grid"]["data"]).reshape(data.shape)
            assert np.abs(js[..., 3] - data[..., 3]).max() < 1e-6          # distances
            assert np.abs(js[..., :3] - data[..., :3]).max() < 2e-3        # which way is out
    assert got["looped"]["uniforms"] == ["push"] and got["stepped"]["uniforms"] == ["push"]


def test_the_browser_build_names_the_same_line_for_a_mistake():
    bad = {
        "no count": "part a\n  circle 1\n  extrude 1\nparticles p\n  from a\n",
        "no such part": "part a\n  circle 1\n  extrude 1\nparticles p\n  count 5\n  from b\n",
        "two numbers": "part a\n  circle 1\n  extrude 1\nparticles p\n  count 5\n  velocity 1, 2\n",
        "unknown name": "part a\n  circle 1\n  extrude 1\nparticles p\n  count 5\n  size nope\n",
        "where it is, before it is born": "part a\n  circle 1\n  extrude 1\nparticles p\n  count 5\n  life 1 + x\n",
        "both": "part a\n  circle 1\n  extrude 1\nparticles p\n  count 5\n  speed 1\n  velocity 0, 0, 1\n",
        "a point": "def at(t) = (t, t)\npart a\n  circle 1\n  extrude 1\nparticles p\n  count 5\n  size at(1)\n",
        "unknown function": "part a\n  circle 1\n  extrude 1\nparticles p\n  count 5\n  size wobble(2)\n",
        "a fluid with no spacing": "part a\n  circle 1\n  extrude 1\nparticles p\n  count 5\n  fluid\n",
        "a fluid 0 apart": "part a\n  circle 1\n  extrude 1\nparticles p\n  count 5\n  fluid 0\n",
        "water with something after it": "part a\n  circle 1\n  extrude 1\nparticles p\n  count 5\n  water blue\n",
    }
    got = _node({key: {"source": source, "values": {}, "when": 0} for key, source in bad.items()})
    for key, source in bad.items():
        with pytest.raises(ShapeError) as told:
            particles.simulate(parse(source), values={"time": 0.5})
        assert "error" in got[key], key
        assert got[key]["error"].split(":")[0] == str(told.value).split(":")[0], (key, got[key]["error"], str(told.value))


# ---- the live page, on a graphics card (headless Chrome) --------------------------------------

def _chrome():
    for name in (os.environ.get("CODESHAPES_CHROME"), "google-chrome", "chromium", "chromium-browser", "chrome"):
        found = name and (name if os.path.isfile(name) else shutil.which(name))
        if found:
            return found
    return None


def _local(package, path):
    for base in (os.path.join(ROOT, "node_modules"), os.path.join(os.getcwd(), "node_modules")):
        if os.path.isfile(os.path.join(base, package, path)):
            return os.path.join(base, package)
    return None


@pytest.mark.parametrize("name, source, when, close", [
    ("plain maths of age", FOUNTAIN, 1.0, 5e-6),
    ("stepped, with drag, a part in the way and a floor", STEPPED, 1.0, 2e-4),
    ("a loop with a keyed slider", STEPPED + "animate\n  length 3\n  loop\n  key push 0: 0.4, 1.5: 0.8, 3: 0.4\n", 2.0, 2e-4),
    ("a liquid, drawn as water, over its first quarter of a second", BOWL, 0.25, 1e-5),
])
def test_the_page_moves_particles_where_numpy_does(name, source, when, close):
    """The page's shaders against the reference. `close` is how far 99 in 100 particles may be
    off, in metres: stepped ones drift by float rounding, and a bounce can magnify that for a few."""
    sync = pytest.importorskip("playwright.sync_api")
    chrome, three = _chrome(), _local("three", "build/three.min.js")
    if chrome is None or three is None:
        pytest.skip("needs Chrome and `npm install --no-save three@0.147.0` next to the tests")
    work = tempfile.mkdtemp(prefix="codeshapes_page_")
    try:
        html = os.path.join(work, "page.html")
        page.shape_page(html, source, title=name)

        def serve(route):
            rest = route.request.url.split("/npm/", 1)[-1].split("?")[0]
            package, _, path = rest.partition("/")
            local = os.path.join(os.path.dirname(three), package.rsplit("@", 1)[0], path)
            if "cdn.jsdelivr.net" in route.request.url and os.path.isfile(local):
                return route.fulfill(path=local, content_type="application/wasm" if local.endswith(".wasm") else "application/javascript",
                                     headers={"access-control-allow-origin": "*"})
            return route.abort()
        with sync.sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=chrome, headless=True, args=[
                "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist", "--no-sandbox"])
            tab = browser.new_page(viewport={"width": 640, "height": 480})
            problems = []
            tab.on("pageerror", lambda e: problems.append(str(e)))
            tab.on("console", lambda m: problems.append(m.text) if m.type == "error" and "ERR_FAILED" not in m.text else None)
            tab.route("https://**/*", serve)
            tab.goto("file://" + html)
            tab.wait_for_function("window.shapeStats !== undefined", timeout=60000)
            for _ in range(8):
                tab.evaluate("(t) => window.shapeTime(t)", when)
                got = tab.evaluate("() => window.particleProbe()")
                if not got["behind"]:
                    break
            stats = tab.evaluate("() => window.shapeStats")
            browser.close()
        assert not problems, problems[:2]
        assert "error" not in stats, stats
    finally:
        shutil.rmtree(work, ignore_errors=True)
    want = particles.System(parse(source)).at(when)
    where = np.array(got["where"]).reshape(-1, 4)
    look = np.array(got["look"]).reshape(-1, 4)
    shown = where[:, 3] > 0.5
    assert got["count"] == len(want["alive"]) and got["behind"] == 0
    assert np.array_equal(shown, want["alive"])
    off = np.abs(where[shown, :3] - want["position"][shown]).max(axis=1)
    assert np.percentile(off, 99) < close, (float(np.median(off)), float(np.percentile(off, 99)), float(off.max()))
    assert np.abs(look[shown, 3] - want["size"][shown]).max() < 1e-6
    assert np.abs(look[shown, :3] - want["color"][shown]).max() < 1e-4


def test_water_behind_a_wall_is_not_drawn_through_it():
    """Seen from underneath, the bowl hides the water lying in it. (Smoothing the water's depth
    used to bring hidden water forward, so it showed along the bowl's edges.)"""
    sync = pytest.importorskip("playwright.sync_api")
    image = pytest.importorskip("PIL.Image")
    chrome, three = _chrome(), _local("three", "build/three.min.js")
    if chrome is None or three is None:
        pytest.skip("needs Chrome and `npm install --no-save three@0.147.0` next to the tests")
    work = tempfile.mkdtemp(prefix="codeshapes_page_")
    try:
        html, shot = os.path.join(work, "page.html"), os.path.join(work, "below.png")
        page.shape_page(html, BOWL.replace("part basin\n  surface bowl cap no\n", "part basin\n  surface bowl cap no\n  color 0.3, 0.3, 0.3\n")
                        .replace("  water\n", "  water\n  size 0.01\n  color 0.1, 0.4, 1\n"), title="from below")

        def serve(route):
            rest = route.request.url.split("/npm/", 1)[-1].split("?")[0]
            package, _, path = rest.partition("/")
            local = os.path.join(os.path.dirname(three), package.rsplit("@", 1)[0], path)
            if "cdn.jsdelivr.net" in route.request.url and os.path.isfile(local):
                return route.fulfill(path=local, content_type="application/javascript", headers={"access-control-allow-origin": "*"})
            return route.abort()
        with sync.sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=chrome, headless=True, args=[
                "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist", "--no-sandbox"])
            tab = browser.new_page(viewport={"width": 1000, "height": 700})
            problems = []
            tab.on("pageerror", lambda e: problems.append(str(e)))
            tab.route("https://**/*", serve)
            tab.goto("file://" + html)
            tab.wait_for_function("window.shapeStats !== undefined", timeout=60000)
            for _ in range(40):
                tab.evaluate("(t) => window.shapeTime(t)", 3.0)
                if not tab.evaluate("() => window.particleProbe().behind"):
                    break
            tab.mouse.move(650, 350)                         # drag the view round to look up at the bowl
            tab.mouse.down()
            tab.mouse.move(650, 200, steps=8)
            tab.mouse.up()
            tab.wait_for_timeout(300)
            tab.evaluate("(t) => window.shapeTime(t)", 3.0)
            tab.screenshot(path=shot, clip={"x": 340, "y": 0, "width": 660, "height": 700})
            browser.close()
        assert not problems, problems[:2]
        seen = np.asarray(image.open(shot).convert("RGB")).astype(int)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    dark = seen.sum(axis=2) < 420                                           # the bowl: much darker than the page
    rows = np.flatnonzero(dark.sum(axis=1) > 40)
    assert len(rows) > 100, "the bowl isn't in the picture"
    blue = seen[..., 2] - seen[..., 0] > 30
    lower = rows.min() + (rows.max() - rows.min()) // 4                     # clear of the jet above the rim
    assert blue[:rows.min()].sum() > 30, "the jet above the bowl should still be drawn"
    assert blue[lower:].sum() == 0


def test_a_page_opened_out_of_sight_frames_its_model_when_shown():
    """A page can be loaded in a frame that is hidden or has no size yet, as in a panel that opens
    later. (The view used to be worked out from that empty size, and the model was never seen.)"""
    sync = pytest.importorskip("playwright.sync_api")
    image = pytest.importorskip("PIL.Image")
    chrome, three = _chrome(), _local("three", "build/three.min.js")
    if chrome is None or three is None:
        pytest.skip("needs Chrome and `npm install --no-save three@0.147.0` next to the tests")
    work = tempfile.mkdtemp(prefix="codeshapes_page_")
    seen = {}
    try:
        html, host = os.path.join(work, "page.html"), os.path.join(work, "host.html")
        page.shape_page(html, BOWL.replace("part basin\n  surface bowl cap no\n", "part basin\n  surface bowl cap no\n  color 0.1, 0.1, 0.1\n"), title="late")

        def serve(route):
            rest = route.request.url.split("/npm/", 1)[-1].split("?")[0]
            package, _, path = rest.partition("/")
            local = os.path.join(os.path.dirname(three), package.rsplit("@", 1)[0], path)
            if "cdn.jsdelivr.net" in route.request.url and os.path.isfile(local):
                return route.fulfill(path=local, content_type="application/javascript", headers={"access-control-allow-origin": "*"})
            return route.abort()
        with sync.sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=chrome, headless=True, args=[
                "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist", "--no-sandbox"])
            for name, start, show in (("hidden", "display:none", "f.style.display = 'block'"),
                                      ("no size", "width:0;height:0", "f.style.width = '700px'; f.style.height = '500px'")):
                with open(host, "w") as out:
                    out.write(f"<body style='margin:0'><iframe id='f' src='file://{html}' style='border:0;width:700px;height:500px;{start}'></iframe>")
                tab = browser.new_page(viewport={"width": 700, "height": 500})
                tab.route("https://**/*", serve)
                tab.goto("file://" + host)
                tab.frames[1].wait_for_function("window.shapeStats !== undefined", timeout=60000)
                tab.wait_for_timeout(300)
                tab.evaluate("() => { const f = document.getElementById('f'); %s; }" % show)
                tab.wait_for_timeout(600)
                shot = os.path.join(work, "shot.png")
                tab.screenshot(path=shot)
                seen[name] = int((np.asarray(image.open(shot).convert("RGB")).astype(int).sum(axis=2) < 150).sum())
                tab.close()
            browser.close()
    finally:
        shutil.rmtree(work, ignore_errors=True)
    for name, dark in seen.items():
        assert dark > 2000, f"opened {name}, the bowl isn't in the picture ({dark} dark pixels)"


BLADE = """
part floor
  rect 0.4, 0.4
  extrude 0.002
part blade
  profile
    move -0.002, 0
    line 0.002, 0
    line 0.0018, 0.0125
    line 0.0014, 0.025
    line 0.0008, 0.0375
    line 0, 0.05
    line -0.0008, 0.0375
    line -0.0014, 0.025
    line -0.0018, 0.0125
    close
  extrude 0.0004 axis y
  scatter 1 on floor align up%s
"""


def test_a_scattered_copy_bends_over_from_its_foot_and_keeps_its_length():
    def blade(words):
        return next(p for p in parse(BLADE % words).build_parts() if p.name == "blade").solid.verts.astype(float)
    straight = blade("")
    foot = straight[straight[:, 2] < straight[:, 2].min() + 1e-7].mean(axis=0)
    assert np.array_equal(blade(" bend 0 toward 70"), straight.astype(np.float32))
    over = blade(" bend 90") - foot                                  # a quarter circle, toward x
    tip = over[np.argmax(over[:, 0] + over[:, 2])]
    assert np.allclose(tip, [0.05 * 2 / np.pi, 0.0002, 0.05 * 2 / np.pi], atol=3e-4)
    assert np.allclose(over[over[:, 2] < 1e-6], (straight - foot)[(straight - foot)[:, 2] < 1e-6], atol=1e-7)   # the foot stays put
    north = blade(" bend 90 toward 90") - foot                        # the same bend, turned a quarter round
    assert np.allclose(north[np.argmax(north[:, 1] + north[:, 2])], [0.0, 0.05 * 2 / np.pi, 0.05 * 2 / np.pi], atol=5e-4)
    back = blade(" bend -90") - foot
    assert np.allclose(back[:, 0].min(), -over[:, 0].max(), atol=2.5e-3)
    barely = blade(" bend 0.002") - foot                              # a bend too small for the arc's maths: a straight lean
    assert np.allclose(barely, straight - foot, atol=2e-6) and abs(barely[np.argmax(barely[:, 2]), 0] - 0.05 * np.radians(0.002) / 2) < 1e-7
    # sunk into the ground, the buried part stays straight and the rest still ends up tipped a quarter turn
    sunk = blade(" bend 90 sink 0.0125") - foot
    under = sunk[sunk[:, 2] < -1e-6]
    assert len(under) == 4 and np.abs(under[:, 0]).max() < 0.0021
    assert abs(sunk[:, 2].max() - 0.0375 * 2 / np.pi) < 3e-4


def test_wind_is_a_bend_that_depends_on_the_place_and_the_clock():
    with open(os.path.join(ROOT, "examples", "meadow.shape"), encoding="utf-8") as fh:
        shape = parse(fh.read())
    assert shape.moving() == ["grass"] and shape.clock()[3] == 8.0

    def grass(**values):
        return next(p for p in shape.build_parts(values) if p.name == "grass").solid.verts.astype(float).reshape(-1, 22, 3)
    start, end, mid = grass(time=0.0), grass(time=8.0), grass(time=2.9)
    assert np.array_equal(start, end)                                      # the loop closes
    calm = grass(wind=0.0, time=2.9)

    def lean(blades):                                                      # how far each tip has gone from over its foot
        tips, feet = blades[np.arange(len(blades)), blades[:, :, 2].argmax(axis=1)], blades[:, :2].mean(axis=1)
        return (tips - feet)[:, :2]
    blown = lean(mid) - lean(calm)
    heading = np.radians(20.0)
    downwind = blown @ np.array([np.cos(heading), np.sin(heading)])
    assert (downwind > 0).mean() > 0.97                                    # every blade bends downwind, none swings back
    assert downwind.max() > 3 * np.median(downwind) > 0                    # and some are in a gust
    # the gust moves: where the grass is bent hardest is further downwind a moment later
    feet = mid[:, :2].mean(axis=1)[:, :2] @ np.array([np.cos(heading), np.sin(heading)])

    def crest(time):
        d = (lean(grass(time=time)) - lean(calm)) @ np.array([np.cos(heading), np.sin(heading)])
        hard = d > np.percentile(d, 85)
        return feet[hard].mean()
    assert crest(0.5) > crest(0.2) + 0.01


def test_tumble_turns_the_part_at_each_particle_and_needs_one():
    with open(os.path.join(ROOT, "examples", "confetti.shape"), encoding="utf-8") as fh:
        source = fh.read()
    shape = parse(source)
    spec = particles.describe(shape, "confetti")
    assert spec["shape"] == "flake" and spec["tumble"][0].startswith("0.6 + 2.4 * rand(5)")
    end = particles.simulate(shape, values={"time": 5.0})
    assert end["alive"].all() and end["position"][:, 2].max() < 1e-3        # all of it has landed, and is still there
    assert np.hypot(end["position"][:, 0], end["position"][:, 1]).max() < 0.24   # on the table
    assert np.linalg.norm(end["velocity"], axis=1).max() < 0.02             # and lying still
    assert 0.6 <= end["tumble"].min() < end["tumble"].max() <= 3.0
    high = particles.simulate(shape, values={"time": 1.0})["position"][:, 2]
    assert 0.2 < high.max() < 0.6
    bare = source.replace("  shape flake\n", "")
    with pytest.raises(ShapeError, match="tumble turns the part drawn at each particle"):
        particles.describe(parse(bare), "confetti")
    got = _node({"bare": {"source": bare, "values": {}, "when": 0.5}, "whole": {"source": source, "values": {}, "when": 0.5}})
    assert "tumble turns the part drawn at each particle" in got["bare"].get("error", "") and "error" not in got["whole"]


def test_tumbling_pieces_lie_flat_once_they_land():
    """Pieces that tumble as they fall cover as much of the picture, once landed, as pieces that
    never turned: none is left standing on edge in the floor."""
    sync = pytest.importorskip("playwright.sync_api")
    image = pytest.importorskip("PIL.Image")
    chrome, three = _chrome(), _local("three", "build/three.min.js")
    if chrome is None or three is None:
        pytest.skip("needs Chrome and `npm install --no-save three@0.147.0` next to the tests")
    source = """
part table
  circle 0.4
  extrude 0.004
  translate z -0.004
  color 0.9, 0.9, 0.9
part flake
  rect 0.012, 0.006
  extrude 0.0004
particles bits
  count 40
  burst
  life 30
  velocity 1.4 * (rand(1) - 0.5), 1.4 * (rand(2) - 0.5), 1.2
  force 0, 0, -3
  drag 2 + 30 * (z < 0.003)
  floor 0
  shape flake
  size 3
%s  color 1, 0, 0
animate
  length 3
  once
"""
    work = tempfile.mkdtemp(prefix="codeshapes_page_")
    red, problems = {}, []
    try:
        def serve(route):
            rest = route.request.url.split("/npm/", 1)[-1].split("?")[0]
            package, _, path = rest.partition("/")
            local = os.path.join(os.path.dirname(three), package.rsplit("@", 1)[0], path)
            if "cdn.jsdelivr.net" in route.request.url and os.path.isfile(local):
                return route.fulfill(path=local, content_type="application/javascript", headers={"access-control-allow-origin": "*"})
            return route.abort()
        with sync.sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=chrome, headless=True, args=[
                "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist", "--no-sandbox"])
            for name, line in (("still", ""), ("tumbling", "  tumble 1 + 2 * rand(3)\n")):
                html, shot = os.path.join(work, name + ".html"), os.path.join(work, name + ".png")
                page.shape_page(html, source % line, title=name)
                tab = browser.new_page(viewport={"width": 1000, "height": 700})
                tab.on("pageerror", lambda e: problems.append(str(e)))
                tab.on("console", lambda m: m.type == "error" and "ERR_FAILED" not in m.text and problems.append(m.text))
                tab.route("https://**/*", serve)
                tab.goto("file://" + html)
                tab.wait_for_function("window.shapeStats !== undefined", timeout=60000)
                tab.mouse.move(650, 300)                         # drag the view round to look straight down
                tab.mouse.down()
                tab.mouse.move(650, 690, steps=8)
                tab.mouse.up()
                for when in (0.3, 3.0):                          # in the air, then landed
                    for _ in range(60):
                        tab.evaluate("(t) => window.shapeTime(t)", when)
                        if not tab.evaluate("() => window.particleProbe().behind"):
                            break
                    tab.wait_for_timeout(200)
                    tab.screenshot(path=shot, clip={"x": 340, "y": 0, "width": 660, "height": 700})
                    seen = np.asarray(image.open(shot).convert("RGB")).astype(int)
                    red[name, when] = int(((seen[..., 0] > seen[..., 1] + 60) & (seen[..., 0] > seen[..., 2] + 60)).sum())
                tab.close()
            browser.close()
    finally:
        shutil.rmtree(work, ignore_errors=True)
    assert not problems, problems[:2]
    assert red["still", 3.0] > 1400, red
    assert red["tumbling", 0.3] < 0.75 * red["still", 3.0], red         # in the air they are turned every way
    assert red["tumbling", 3.0] > 0.92 * red["still", 3.0], red         # landed, they lie as flat as the ones that never turned


def test_export_takes_a_time():
    shape = parse(WAVE)
    still, later = export.build(shape), export.build(shape, {"time": 1.0})
    assert len(still.verts) == len(later.verts) and np.abs(still.verts - later.verts).max() > 1e-3


def _glb(data):
    import struct
    size = struct.unpack("<I", data[12:16])[0]
    doc, binary = json.loads(data[20:20 + size]), data[20 + size + 8:]

    def read(k):
        a = doc["accessors"][k]
        view = doc["bufferViews"][a["bufferView"]]
        width = {"VEC3": 3, "VEC2": 2, "SCALAR": 1}[a["type"]]
        kind = np.float32 if a["componentType"] == 5126 else np.uint32
        return np.frombuffer(binary, kind, a["count"] * width, view["byteOffset"]).reshape(-1, width)
    return doc, read


def test_an_animation_is_one_gltf_file_that_plays_every_frame():
    shape = parse(WAVE.replace("fps 30", "fps 6"))
    data, count, fps = export.animation(shape)
    assert (count, fps) == (24, 6.0)                       # 4 s at 6 a second; the 25th frame is the first again
    doc, read = _glb(data)
    prims = doc["meshes"][0]["primitives"]
    assert all(len(p["targets"]) == 23 for p in prims) and len(doc["meshes"][0]["weights"]) == 23
    sampler = doc["animations"][0]["samplers"][0]
    when, weights = read(sampler["input"]).ravel(), read(sampler["output"]).reshape(-1, 23)
    assert np.allclose(when, np.arange(25) / 6) and doc["animations"][0]["channels"][0]["target"]["path"] == "weights"
    assert not weights[0].any() and not weights[24].any() and all(weights[k, k - 1] == 1 and weights[k].sum() == 1 for k in range(1, 24))
    # a frame from the file is that frame built fresh
    body = prims[0]
    moved = read(body["attributes"]["POSITION"]) + read(body["targets"][9]["POSITION"])
    fresh = export.build(shape, {"frame": 10}).verts
    want = {tuple(r) for r in np.round(np.stack([fresh[:, 0], fresh[:, 2], -fresh[:, 1]], 1).astype(np.float32), 5).tolist()}
    assert {tuple(r) for r in np.round(moved, 5).tolist()} <= want
    with pytest.raises(Exception, match="no `length`"):
        export.animation(parse("part a\n  rect 0.1 + 0.01 * time, 0.1\n  extrude 0.1\n"))
    data, count, _fps = export.animation(parse("part a\n  rect 0.1 + 0.01 * time, 0.1\n  extrude 0.1\n"), frames=(0, 5))
    assert count == 6


def test_the_command_line_writes_moments_frames_and_particles(tmp_path, capsys):
    from codeshapes.__main__ import main
    wave = tmp_path / "wave.shape"
    wave.write_text(WAVE.replace("fps 30", "fps 6"))
    assert main(["build", str(wave), "-o", str(tmp_path / "still.obj"), "--time", "1.5"]) == 0
    assert main(["build", str(wave), "-o", str(tmp_path / "at_frame.obj"), "--frame", "9"]) == 0
    assert (tmp_path / "still.obj").read_text() == (tmp_path / "at_frame.obj").read_text()
    assert main(["build", str(wave), "-o", str(tmp_path / "wave.glb"), "--frames"]) == 0
    assert main(["build", str(wave), "-o", str(tmp_path / "w_##.stl"), "--frames", "3", "5"]) == 0
    assert sorted(p.name for p in tmp_path.glob("w_*.stl")) == ["w_03.stl", "w_04.stl", "w_05.stl"]
    water = tmp_path / "water.shape"
    water.write_text(STEPPED)
    assert main(["build", str(water), "-o", str(tmp_path / "water.ply"), "--time", "0.5"]) == 0
    assert (tmp_path / "water.ply").read_bytes().startswith(b"ply\nformat binary_little_endian")
    assert main(["check", str(wave)]) == 0 and main(["check", str(water)]) == 0
    said = capsys.readouterr().out
    assert "moving parts: body, knob" in said and "keyed sliders: height" in said and "particles water: 3,000, stepped" in said
    assert main(["build", str(wave), "-o", str(tmp_path / "x.obj"), "--frames"]) == 1          # one file has to be a .glb
    assert main(["build", str(wave), "-o", str(tmp_path / "x.obj"), "--time", "1", "--frame", "2"]) == 1
