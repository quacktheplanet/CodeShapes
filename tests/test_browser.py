"""The JavaScript shape language builds exactly what the Python one does.

    python tests/test_browser.py          (needs node on the PATH)

Every command, at the defaults and at other slider values: same vertices (to float32
precision), same faces in the same order. And a mistake is reported on the same line.
"""
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.modules.setdefault("bpy", None)          # the shapes package never needs it
from codeshapes import language  # noqa: E402

SOURCES = {
    "lamp (the template)": (language.TEMPLATE, [{}, {"height": 0.6, "shade_r": 0.25}, {"base_r": 0.2}]),
    "a closed outline turned part of the way round, capped at both ends": ("""
param turn 270 30 350
param inner 0.02 0.005 0.04
part ring
  profile
    move inner, 0
    line 0.05, 0
    line 0.05, 0.01   as edge
    line inner, 0.01
    close
  revolve degrees turn
""", [{}, {"turn": 45, "inner": 0.005}, {"turn": 350}]),
    "a rect and a circle, each a whole outline in one line": ("""
param w 0.1 0.06 0.2
param r 0.004 0.002 0.008
part plate
  rect w, 0.06 round 0.008
  extrude 0.01 round 0.002
part slot subtract
  rect w * 0.4, 0.01 at 0.01, -0.012 chamfer r / 4
  extrude 0.03
  translate z -0.01
part hole subtract
  circle r at (w / 2 - 0.012, 0.015)
  extrude 0.03
  translate z -0.01
""", [{}, {"w": 0.15, "r": 0.007}]),
    "gears, one off to the side": ("""
param teeth 18 6 40
param module 0.002 0.001 0.004
part a
  gear teeth, module backlash module * 0.05
  extrude 0.008
part b
  gear 12, module at (teeth + 12) * module / 2, 0.001
  extrude 0.008
""", [{}, {"teeth": 8}, {"teeth": 40, "module": 0.0015}]),
    "bottle, touching the axis": ("""
param h 0.3 0.1 1
param neck 0.02 0.01 0.05
part body
  profile
    move 0, 0
    line 0.05, 0
    arc 0.06, 0.01 radius 0.012
    curve x = 0.06 - (0.06 - neck) * smoothstep(0.5, 0.9, t)  y = 0.01 + (h - 0.01) * t  steps 30
    line 0, h
  revolve segments 40
""", [{}, {"h": 0.8, "neck": 0.045}]),
    "shell and part turn": ("""
param open 270 30 359
part cup
  profile
    move 0.02, 0
    curve x = 0.02 + 0.03 * t ** 0.5  y = 0.06 * t  steps 16
  shell 0.003
  revolve segments 36 degrees open
""", [{}, {"open": 90}]),
    "extrude with taper, on x": ("""
param w 1 0.2 3
part plate
  profile
    move 0, 0
    line w, 0
    line w, 0.5
    arc 0, 0.5 radius w * 0.6
    close
  extrude 0.2 steps 3 taper 0.8 axis x
""", [{}, {"w": 2.2}]),
    "sweep along a helix, twisted": ("""
param turns 4 1 10
part spring
  profile
    move 0.004, 0
    arc -0.004, 0 radius 0.004 steps 8
    arc 0.004, 0 radius 0.004 steps 8
    close
  path
    helix radius 0.03 pitch 0.012 turns turns steps 120
  sweep twist 90 scale 0.5
""", [{}, {"turns": 7}]),
    "sweep along a maths path": ("""
part handle
  profile
    move -0.01, -0.01
    line 0.01, -0.01
    line 0.01, 0.01
    line -0.01, 0.01
    close
  path
    move 0, 0, 0
    curve x = 0.1 * sin(t * pi)  y = 0  z = 0.2 * t  steps 24
    line 0, 0, 0.3 steps 4
  sweep
""", [{}]),
    "loft, closed profiles": ("""
param top 0.5 0.1 2
part vase
  profile
    move 1, 0
    line 0, 1
    line -1, 0
    line 0, -1
    close
  profile
    move top, top
    line -top, top
    line -top, -top
    line top, -top
    close
  loft steps 4 axis y
""", [{}, {"top": 1.5}]),
    "arrays, turns and a mirror": ("""
param n 6 1 12
part spokes
  profile
    move 0, 0
    line 0.5, 0
    line 0.5, 0.05
    line 0, 0.05
    close
  extrude 0.02
  translate 0.1, 0, 0
  array n around z
part row subtract
  profile
    move 0, 0
    line 0.1, 0
    line 0.1, 0.1
    close
  revolve segments 12
  rotate 30, 0, 45
  scale -1, 1, 1
  array 3 x 0.3
""", [{}, {"n": 11}]),
    "named components (rotate x, translate z, scale z)": ("""
param size 1 0.5 3
part rod
  profile
    move 0, 0
    line 0.1, 0
    line 0.1, size
    line 0, size
    close
  revolve segments 16
  rotate x 90
  translate z 1
part cap
  profile
    move 0, 0
    line 0.2, 0
    line 0.2, 0.1
    line 0, 0.1
    close
  revolve segments 12
  scale z 2
  translate y 1 z 2
  array 3 x 0.5
part knob
  profile
    move 0, 0
    line 0.05, 0
    line 0.05, 0.05
    line 0, 0.05
    close
  revolve segments 8
  scale 2
""", [{}, {"size": 2}]),
    "ring on a closed helix, and a twisted ring": ("""
param r 0.5 0.2 1
part ring
  profile
    move -0.05, -0.05
    line 0.05, -0.05
    line 0.05, 0.05
    line -0.05, 0.05
    close
  path
    helix radius r pitch 0 turns 1
  sweep
part band
  profile
    move -0.02, -0.08
    line 0.02, -0.08
    line 0.02, 0.08
    line -0.02, 0.08
    close
  path
    helix radius r * 1.5 pitch 0 turns 1 steps 48
  sweep twist 360
""", [{}, {"r": 0.8}]),
    "if-else and ranges": ("""
param bumps 3 1 8
part wavy
  profile
    move 0, 0
    curve x = 0.5 + (0.1 if t > 0.5 else 0.05) * sin(t * tau * bumps)  y = t  steps 64
    line 0, 1
  revolve segments 24 axis y cap no
""", [{}, {"bumps": 7}]),
    # --- v2: worked-out detail, named edges, at / mirror / let, flat ends, lofts that line up
    "v2 bottle, every count worked out": ("""
param h 0.3 0.1 1
param neck 0.016 0.01 0.05
part body
  profile
    move 0, 0
    line 0.042, 0
    arc 0.05, 0.008 radius 0.008
    line 0.05, 0.16
    curve x = 0.05 - (0.05 - neck) * smoothstep(0, 1, t)  y = 0.16 + (h - 0.06 - 0.16) * t
    line neck, h
    line neck * 1.25, h
    line neck * 1.25, h + 0.008   as lip
    line 0, h + 0.008
  revolve
""", [{}, {"h": 0.8, "neck": 0.04}]),
    "v2 detail presets and a tolerance": ("""
detail fine
param r 0.05 0.01 0.2
part disc
  profile
    move 0, 0
    line r, 0
    arc r + 0.01, 0.01 radius 0.01
    line r + 0.01, 0.03
    line 0, 0.03
  revolve
part knob
  profile
    move 0, 0.03
    curve x = 0.02 * (1 - t * t)  y = 0.03 + 0.02 * t
  revolve degrees 300
""", [{}, {"r": 0.15}]),
    "v2 absolute detail, a swept maths path": ("""
detail 0.0005
part handle
  profile
    move -0.01, -0.01
    line 0.01, -0.01
    line 0.01, 0.01
    line -0.01, 0.01
    close
  path
    move 0, 0, 0
    curve x = 0.1 * sin(t * pi)  y = 0.02 * t  z = 0.2 * t
  sweep
""", [{}]),
    "v2 concave L, at, mirror, let": ("""
param th 0.006 0.003 0.012
let reach = 0.08 - th
part body
  profile
    move 0, 0
    line 0.08, 0
    line 0.08, th
    line th + 0.006, th
    arc th, th + 0.006 radius 0.006 clockwise yes
    line th, 0.05
    line 0, 0.05
    close
  extrude 0.04 axis y
part pegs
  profile
    move 0, 0
    line 0.003, 0
    line 0.003, 0.01
    line 0, 0.01
  revolve segments 12
  at (reach * 0.7, -0.01, th), (reach * 0.7, -0.03, th), (reach * 0.4, -0.02, th)
part fins
  profile
    move 0, 0
    line 0.01, 0
    line 0.01, 0.02
    line 0, 0.02
    close
  extrude 0.002
  translate 0.02, 0.01, 0
  mirror x y
""", [{}, {"th": 0.01}]),
    "v2 part turn on the axis, taper to a point, profile keep": ("""
part cam
  profile
    move 0, 0
    line 0.05, 0
    line 0.05, 0.1
    line 0, 0.1
  revolve segments 16 degrees 270
part spike
  profile
    move -0.01, -0.01
    line 0.01, -0.01
    line 0.01, 0.01
    line -0.01, 0.01
    close
  extrude 0.05 taper 0
part cone
  profile keep
    move 0, 0
    curve x = 0.1 * t  y = 0.2 * t  steps 10
    line 0, 0.2
  revolve segments 12
""", [{}]),
    "v2 loft lines up and keeps corners": ("""
param w 0.2 0.1 0.4
part hull
  profile
    move -w, -0.1
    line w, -0.1
    line w, 0.1
    line -w, 0.1
    close
  profile
    curve x = 0.16 * cos(t * tau)  y = 0.09 * sin(t * tau)
    close
  profile
    move 0.05, 0
    line 0, 0.04
    line -0.05, 0
    line 0, -0.04
    close
  loft steps 4 axis x
""", [{}, {"w": 0.35}]),
    "v3 rounded and chamfered corners, rounded extrude ends": ("""
param w 0.1 0.05 0.2
part plate
  profile
    move -w / 2, -0.03      round 0.008
    line w / 2, -0.03       round 0.008
    line w / 2, 0.03        chamfer 0.006
    line -w / 2, 0.03       round 0.008
    close
  extrude 0.012 round 0.003
part knob
  profile
    move 0, 0.012
    line 0.012, 0.012
    line 0.012, 0.03       round 0.004
    line 0, 0.03
  revolve
part rail
  profile
    move -0.004, 0         chamfer 0.001
    line 0.004, 0          chamfer 0.001
    line 0.004, 0.006      round 0.002
    line -0.004, 0.006     round 0.002
    close
  extrude 0.05 axis y
""", [{}, {"w": 0.18}]),
    "v3 noise and voronoi in curves and paths": ("""
param rough 0.004 0 0.01
part rock
  profile
    move 0, 0
    curve x = 0.05 + rough * noise(t * 12, 3.5) - 0.002 * voronoi(t * 9, 1.5)  y = 0.12 * t
    line 0, 0.12
  revolve
part vine
  profile
    move 0.003, 0
    line 0, 0.003
    line -0.003, 0
    line 0, -0.003
    close
  path
    move 0, 0, 0
    curve x = 0.06 * cos(t * tau) * (0.7 + 0.3 * noise(t * 4))  y = 0.06 * sin(t * tau)  z = 0.1 * t + 0.01 * fract(t * 3) * step(0.5, t)
  sweep
""", [{}, {"rough": 0.009}]),
    "v3 function calls with commas inside points": ("""
param s 0.07 0.04 0.11
part pebble
  profile
    move s * (1 + 0.2 * (noise(1.4, 0) - 0.5)), 0
    curve x = s * (1 + 0.2 * (noise(1.4 * cos(t * tau), 1.4 * sin(t * tau)) - 0.5)) * cos(t * tau)  y = s * 0.7 * sin(t * tau)
    close
  extrude 0.02 round 0.006
part notch
  profile
    move atan2(1, 50), max(0.001, 0.002)
    line 0.01, 0.002
    line 0.01, min(0.02, 0.03)    round 0.003
    line 0, 0.02
  revolve
""", [{}, {"s": 0.1}]),
    "curves: def, follow, spline, repeat in profiles": ("""
param teeth 12 6 30
param belly 0.07 0.04 0.1
let r = 0.002 * teeth / 2
def at_angle(rad, a) = (rad * cos(a), rad * sin(a))
def lip(t) = (0.03 + 0.006 * sin(t * pi), 0.25 + 0.01 * t)
def bump(x, w) = exp(-(x / w) ** 2)
part gear
  profile
    repeat k teeth
      line at_angle(r - 0.0025, k / teeth * tau)[0], at_angle(r - 0.0025, k / teeth * tau)[1]
      line at_angle(r + 0.002, (k + 0.25) / teeth * tau)[0], at_angle(r + 0.002, (k + 0.25) / teeth * tau)[1]  round 0.0004
      line at_angle(r + 0.002, (k + 0.45) / teeth * tau)[0], at_angle(r + 0.002, (k + 0.45) / teeth * tau)[1]  round 0.0004
      line at_angle(r - 0.0025, (k + 0.7) / teeth * tau)[0], at_angle(r - 0.0025, (k + 0.7) / teeth * tau)[1]
    close
  extrude 0.008
part vase
  profile
    move 0, 0
    line 0.045, 0
    spline (belly, 0.08), (0.03, 0.2), (0.031, 0.25)
    follow lip
    line 0, 0.26
  revolve
  translate 0.2, 0, 0
part bead
  profile
    move 0, 0
    follow ring(0.02, t) steps 30
    line 0, 0.04
  revolve segments 16
  translate -0.2, 0, 0
def ring(rad, t) = (rad * (1 + 0.3 * bump(t - 0.5, 0.2)), 0.04 * t)
""", [{}, {"teeth": 20, "belly": 0.09}]),
    "curves: follow, spline and repeat in paths": ("""
param turns 3 1 6
def coil(t) = (0.03 * cos(t * tau * turns), 0.03 * sin(t * tau * turns), 0.08 * t)
part spring
  profile
    move 0.003, 0
    line 0, 0.003
    line -0.003, 0
    line 0, -0.003
    close
  path
    move 0.03, 0, 0
    follow coil from 0 to 1
  sweep
part cable
  profile
    move 0.002, 0
    arc -0.002, 0 radius 0.002
    arc 0.002, 0 radius 0.002
  path
    spline (0.1, 0, 0.02), (0.15, 0.05, 0.05), (0.2, 0, 0.08)
    repeat k 3
      line 0.2 + 0.01 * (k + 1), 0, 0.08
  sweep
""", [{}, {"turns": 5}]),
    "lofts: surfaces of u and v (a twisting column, a ball, a donut, an open sheet)": ("""param height 0.3 0.1 0.5
param twist 90 0 360
param bulge 0.01 0 0.03
def rim(a, p) = (abs(cos(a)) ** p + abs(sin(a)) ** p) ** (-1 / p)
def width(v) = 0.04 + bulge * sin(v * pi)
def column(u, v) = (rim(u * tau, 4 - 2 * v) * width(v) * cos(u * tau + radians(twist) * v), rim(u * tau, 4 - 2 * v) * width(v) * sin(u * tau + radians(twist) * v), height * v)
part column
  surface column
param r 0.05 0.02 0.1
def ball(u, v) = (r * sin(v * pi) * cos(u * tau), r * sin(v * pi) * sin(u * tau), -r * cos(v * pi))
def donut(u, v) = ((0.06 + 0.02 * cos(v * tau)) * cos(u * tau), (0.06 + 0.02 * cos(v * tau)) * sin(u * tau), 0.02 * sin(v * tau))
def sheet(u, v) = (u * 0.1, v * 0.1, 0.01 * sin(u * tau) * sin(v * pi))
part ball
  surface ball around 20 along 10
part ball2
  surface ball
part donut
  surface donut
  translate 0.2, 0, 0
part sheet
  surface sheet
  translate -0.2, 0, 0
""", [{}, {"twist": 300, "bulge": 0.025, "r": 0.08}]),
    "lofts: a cone whose tip opens, a count on a slider, a call written out": ("""
param a 0.0 0 0.02
param n 16 6 40
def cone(u, v) = ((0.05 - 0.05 * v + a * v) * cos(u * tau), (0.05 - 0.05 * v + a * v) * sin(u * tau), 0.1 * v)
def tube(s, u, v) = (s * cos(u * tau), s * sin(u * tau), 0.1 * v + 0.01 * sin(u * tau * 3))
part cone
  surface cone
part tube
  surface tube(0.02 + a, u, v) around n cap no
  translate 0.2, 0, 0
""", [{}, {"a": 0.02, "n": 7}, {"a": 0.01, "n": 33}]),
    "finishing: displace (noise, refine), distance to an earlier part": ("""
param bump 0.002 0 0.005
param reach 0.01 0.004 0.02
def ball(u, v) = (0.02 * sin(v * pi) * cos(u * tau), 0.02 * sin(v * pi) * sin(u * tau), -0.02 * cos(v * pi))
def donut(u, v) = ((0.045 + 0.006 * cos(v * tau)) * cos(u * tau), (0.045 + 0.006 * cos(v * tau)) * sin(u * tau), 0.02 + 0.006 * sin(v * tau))
part knob
  profile
    move 0, 0
    line 0.03, 0
    line 0.03, 0.04
    line 0, 0.04
  revolve
  displace bump * noise(x * 60, y * 60, z * 60) refine 2
part cap
  surface ball
  translate 0, 0, 0.06
  displace 0.001 * sin(z * 400)
part ring
  surface donut
  displace -0.004 * clamp(1 - distance(knob) / reach, 0, 1)
part block
  profile
    move -0.01, -0.01
    line 0.01, -0.01
    line 0.01, 0.01
    line -0.01, 0.01
    close
  extrude 0.02
  translate 0.08, 0, 0
  displace 0.002 * (1 - smoothstep(0, 0.03, distance(cap))) refine 1
""", [{}, {"bump": 0.005, "reach": 0.02}, {"bump": 0.0, "reach": 0.004}]),
    "finishing: relax with a strength of x, y, z": ("""
param rounds 6 0 20
param soft 0.6 0 1
def ball(u, v) = (0.05 * sin(v * pi) * cos(u * tau), 0.05 * sin(v * pi) * sin(u * tau), -0.05 * cos(v * pi))
part rock
  surface ball around 24 along 12
  displace 0.012 * noise(x * 30, y * 30, z * 30) - 0.004
  relax rounds strength soft * clamp(z / 0.05 + 0.5, 0, 1)
part block
  profile
    move -0.03, -0.03
    line 0.03, -0.03
    line 0.03, 0.03
    line -0.03, 0.03
    close
  extrude 0.06
  translate 0.12, 0, 0
  displace 0 refine 2
  relax rounds
""", [{}, {"rounds": 20, "soft": 1}, {"rounds": 0}]),
    "simulation: a cloth draped over a ball": ("""
param stiff 25 0 80
param gap 0.002 0 0.01
def ball(u, v) = (0.05 * sin(v * pi) * cos(u * tau), 0.05 * sin(v * pi) * sin(u * tau), 0.05 - 0.05 * cos(v * pi))
def sheet(u, v) = (-0.13 + 0.26 * u, -0.13 + 0.26 * v, 0)
part ball
  surface ball
part cloth
  surface sheet around 48 along 48
  drape onto ball rounds stiff gap gap
""", [{}, {"stiff": 0, "gap": 0.0}, {"stiff": 80, "gap": 0.01}]),
    "finishing: signed distance, swelling outside a block and sinking inside it": ("""
param bump 0.004 0 0.01
param reach 0.02 0.004 0.05
def ball(u, v) = (0.05 * sin(v * pi) * cos(u * tau), 0.05 * sin(v * pi) * sin(u * tau), 0.05 - 0.05 * cos(v * pi))
part block
  profile
    move -0.07, -0.02
    line 0.02, -0.02
    line 0.02, 0.03
    line -0.07, 0.03
    close
  extrude 0.06
part rock
  surface ball around 32 along 16
  displace bump * clamp(signed_distance(block) / reach, -1, 1) + 0.0005 * distance(block) / reach
""", [{}, {"bump": 0.01, "reach": 0.004}, {"bump": 0.0}]),
    "finishing: relax that keeps the size": ("""
param rounds 12 0 60
param soft 1 0 1
def ball(u, v) = (0.05 * sin(v * pi) * cos(u * tau), 0.05 * sin(v * pi) * sin(u * tau), -0.05 * cos(v * pi))
def sheet(u, v) = (0.1 + u * 0.1, v * 0.1, 0.01 * sin(u * tau * 3) * sin(v * pi))
part rock
  surface ball around 32 along 16
  displace 0.006 * noise(x * 200, y * 200, z * 200) - 0.003
  relax rounds keep size
part rag
  surface sheet around 16 along 16
  relax rounds strength soft * clamp(y / 0.1, 0, 1) keep size
""", [{}, {"rounds": 60, "soft": 0.3}, {"rounds": 0}]),
    "simulation: a cloth draped over a table and a ball on it": ("""
param stiff 6 0 60
param gap 0.001 0 0.01
def ball(u, v) = (0.03 * sin(v * pi) * cos(u * tau), 0.03 * sin(v * pi) * sin(u * tau), 0.06 + 0.03 * cos(v * pi))
def sheet(u, v) = (0.3 * (u - 0.5), 0.3 * (v - 0.5), 0.2)
part table
  profile
    move -0.08, -0.08
    line 0.08, -0.08
    line 0.08, 0.08
    line -0.08, 0.08
    close
  extrude 0.03
part ball
  surface ball around 24 along 12
part cloth
  surface sheet around 40 along 40
  drape onto table, ball rounds stiff gap gap floor 0
""", [{}, {"stiff": 0, "gap": 0.0}, {"stiff": 60, "gap": 0.01}]),
    "v3 classic detail rounds": ("""
detail classic
part tile
  profile
    move 0, 0            round 0.01
    line 0.05, 0         round 0.01
    line 0.05, 0.05      round 0.01
    line 0, 0.05         round 0.01
    close
  extrude 0.01 round 0.002 steps 2
""", [{}]),
    "v2 classic detail, a part's own named bevel": ("""
detail classic
part ring
  profile
    move 0.02, 0
    line 0.05, 0
    line 0.05, 0.01   as edge
    line 0.02, 0.01
    close
  revolve
  bevel edge 0.001
  bevel cap vertical 0.0005
""", [{}]),
}

# time: `time`, `frame` and `loop` in the maths, a looping animate block with keys on a slider,
# a let worked out from the clock, and a part that never moves next to ones that do
SOURCES["time, loop, frame and keyed sliders"] = ("""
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
  rotate z frame * 3
animate
  length 4
  fps 30
  loop
  key height 0: 0.3, 2: 0.5 smooth, 3: 0.4 out, 4: 0.3 in
  key wave 0: 0.25, 1: 0.1 hold, 4: 0.25
""", [{}, {"time": 1.25}, {"time": 2.5, "wave": 0.4}, {"frame": 100}, {"time": 9.75}, {"time": -0.5}])
SOURCES["time that plays once, and time with no animate block"] = ("""
param size 0.05 0.01 0.1
part a
  rect size * (1 + loop), size
  extrude 0.01 + 0.002 * time
animate
  length 2
  once
  key size 0.5: 0.05, 1.5: 0.08
""", [{}, {"time": 1}, {"time": 5}, {"time": -3}])
SOURCES["time running on"] = ("""
part a
  rect 0.05 + 0.01 * sin(time), 0.05 + 0.02 * loop
  extrude 0.01 + frame * 0.0001
""", [{}, {"time": 7.3}, {"frame": 36}])

# scatter: copies of a part spread over others, by area, from the language's own hash
SOURCES["scatter: studs over a ball, thinned, masked, scaled, turned and sunk"] = ("""
param count 300 0 2000
param seed 3 0 50
param gap 0.006 0 0.02
def ball(u, v) = (0.05 * sin(v * pi) * cos(u * tau), 0.05 * sin(v * pi) * sin(u * tau), 0.05 - 0.05 * cos(v * pi))
part body
  surface ball around 24 along 12
part studs
  profile
    move 0, 0
    line 0.002, 0
    line 0.0005, 0.006
    line 0, 0.006
  revolve segments 6
  scatter count on body seed seed apart gap where z > 0.02 scale 0.6 + 0.8 * rand spin 360 * rand sink 0.0005
""", [{}, {"count": 500, "seed": 11}, {"gap": 0, "count": 40}, {"count": 0}])
SOURCES["scatter: upright posts over two parts, moving with time"] = ("""
param n 60 0 400
part floor
  rect 0.2, 0.1
  extrude 0.01
part ramp
  profile
    move 0, 0
    line 0.1, 0
    line 0.1, 0.05
    close
  extrude 0.1 axis y
  translate 0.1, -0.05, 0
part posts
  rect 0.004, 0.002
  extrude 0.01 + 0.004 * sin(loop * tau)
  scatter n on floor, ramp align up spin i * 10 + frame scale 1 + 0.5 * nz where 0.5 + 0.5 * sin(x * 40 + time)
""", [{}, {"n": 200}, {"time": 0.4}])
SOURCES["scatter: blades that bend in a wind crossing the field"] = ("""
param n 80 0 400
param wind 0.7 0 1.5
param heading 20 -180 180
def down(x, y) = x * cos(heading * pi / 180) + y * sin(heading * pi / 180)
def gust(x, y) = 0.5 + 0.5 * sin(tau * (3 * loop - down(x, y) / 0.2))
part floor
  rect 0.3, 0.2
  extrude 0.004
part ramp
  profile
    move 0, 0
    line 0.1, 0
    line 0.1, 0.05
    close
  extrude 0.1 axis y
  translate 0.15, -0.05, 0
part blades
  profile
    move -0.002, 0
    line 0.002, 0
    line 0.0017, 0.01
    line 0.0012, 0.02
    line 0.0005, 0.03
    line 0, 0.04
    line -0.0005, 0.03
    line -0.0012, 0.02
    line -0.0017, 0.01
    close
  extrude 0.0004 axis y
  scatter n on floor, ramp seed 3 spin 360 * rand scale 0.5 + rand sink 0.004 * rand bend wind * (80 * gust(x, y) - 20) * rand toward heading + 60 * (rand - 0.5)
animate
  length 4
  loop
""", [{}, {"n": 300, "time": 1.3}, {"wind": 1.5, "heading": -140, "time": 3.1}, {"wind": 0}])

ERRORS = {
    "a gear with no tooth size": "part a\n  gear 18\n  extrude 0.1",
    "rect under an empty profile": "part a\n  profile\n  rect 0.1, 0.1\n  extrude 0.1",
    "a rect with one number": "part a\n  rect 0.1\n  extrude 0.1",
    "a circle placed in 3D": "part a\n  circle 0.1 at 0, 0, 0\n  extrude 0.1",
    "looks: color with two numbers": "part a\n  profile\n    move 0, 0\n    line 0.1, 0\n    line 0.1, 0.1\n    close\n  extrude 0.1\n  color 1, 0.5",
    "looks: roughness with nothing": "part a\n  profile\n    move 0, 0\n    line 0.1, 0\n    line 0.1, 0.1\n    close\n  extrude 0.1\n  roughness",
    "finishing: displace with no amount": "part a\n  profile\n    move 0, 0\n    line 0.1, 0\n    line 0.1, 0.1\n    close\n  extrude 0.1\n  displace",
    "finishing: distance to a part that isn't above": "part a\n  profile\n    move 0, 0\n    line 0.1, 0\n    line 0.1, 0.1\n    close\n  extrude 0.1\n  displace distance(b)",
    "finishing: signed distance to an open sheet": "def sheet(u, v) = (u, v, 0)\npart a\n  surface sheet\npart b\n  profile\n    move 0, 0\n    line 0.1, 0\n    line 0.1, 0.1\n    close\n  extrude 0.1\n  displace signed_distance(a)",
    "finishing: relax keeping something else": "part a\n  profile\n    move 0, 0\n    line 0.1, 0\n    line 0.1, 0.1\n    close\n  extrude 0.1\n  relax 3 keep volume",
    "simulation: drape onto a name that isn't above": "def sheet(u, v) = (u, v, 0)\npart a\n  surface sheet\npart b\n  surface sheet\n  drape onto a, c",
    "simulation: drape onto nothing": "def sheet(u, v) = (u, v, 0)\npart a\n  surface sheet\npart b\n  surface sheet\n  drape rounds 3",
    "lofts: a surface def that isn't a 3D point": "def flat(u, v) = (u, v)\npart a\n  surface flat",
    "lofts: surface without a def": "part a\n  surface",
    "curves: a point used as a number": "def p(t) = (t, 2 * t)\npart a\n  profile\n    move 0, 0\n    line p(1), 1\n    line 1, 0\n    close\n  extrude 1",
    "curves: a def given the wrong inputs": "def w(x, y) = x * y\npart a\n  profile\n    move 0, 0\n    line w(1), 1\n    line 1, 0\n    close\n  extrude 1",
    "curves: a def that calls itself": "def f(x) = f(x) + 1\npart a\n  profile\n    move 0, 0\n    line f(1), 1\n    line 1, 0\n    close\n  extrude 1",
    "curves: follow a number": "def n(t) = t\npart a\n  profile\n    move 0, 0\n    follow n\n    line 1, 0\n    close\n  extrude 1",
    "curves: spline without points": "part a\n  profile\n    move 0, 0\n    spline 1, 2\n    close\n  extrude 1",
    "curves: a solid word inside a repeat": "part a\n  profile\n    repeat k 3\n      line k, 0\n      extrude 1",
    "unknown name": "part a\n  profile\n    move 0, 0\n    line wide, 1\n  revolve",
    "bad command": "part a\n  wobble 3",
    "radius too small": "part a\n  profile\n    move 0, 0\n    arc 1, 0 radius 0.1\n  revolve",
    "no solid": "part a\n  profile\n    move 0, 0\n    line 1, 1",
    "v2 unknown edge name": "part a\n  profile\n    move 0, 0\n    line 1, 0\n    line 1, 1\n    line 0, 1\n    close\n  extrude 1\n  bevel lipp 0.1",
    "v2 cut before the booleans": "part a\n  profile\n    move 0, 0\n    line 1, 0\n    line 1, 1\n    close\n  extrude 1\n  bevel cut 0.1",
    "v2 bad detail": "detail -2\npart a\n  profile\n    move 0, 0\n    line 1, 0\n    line 1, 1\n    close\n  extrude 1",
    "v2 let with an unknown name": "let a = nope * 2\npart b\n  profile\n    move 0, 0\n    line a, 0\n    line 1, 1\n    close\n  extrude 1",
    "v2 at missing a number": "part a\n  profile\n    move 0, 0\n    line 1, 0\n    line 1, 1\n    close\n  extrude 1\n  at (1, 2), (3, 4, 5)",
    "v2 a name that is a selector": "part a\n  profile\n    move 0, 0\n    line 1, 0  as top\n    line 1, 1\n    close\n  extrude 1",
    "v3 a round that doesn't fit": "part a\n  profile\n    move 0, 0\n    line 1, 0  round 0.8\n    line 1, 1  round 0.8\n    line 0, 1\n    close\n  extrude 1",
    "v3 a round on an open end": "part a\n  profile\n    move 0, 0  round 0.1\n    line 1, 0\n    line 1, 1\n  revolve",
    "v3 an end round too big": "part a\n  profile\n    move 0, 0\n    line 1, 0\n    line 1, 1\n    line 0, 1\n    close\n  extrude 0.1 round 0.2",
    "a key for something that isn't a slider": "part a\n  circle 1\n  extrude 1\nanimate\n  key nope 0: 1\n",
    "a slider called time": "param time 1\npart a\n  circle 1\n  extrude 1\n",
    "a word that doesn't belong under animate": "param h 1\npart a\n  circle h\n  extrude 1\nanimate\n  wobble 3\n",
    "a key without a colon": "param h 1\npart a\n  circle h\n  extrude 1\nanimate\n  key h 0 1\n",
    "two animate blocks": "part a\n  circle 1\n  extrude 1\nanimate\n  length 2\nanimate\n  length 3\n",
    "scatter on a part that isn't there": "part a\n  circle 1\n  extrude 1\n  scatter 5 on b\n",
    "scatter with nothing to scatter on": "part b\n  circle 1\n  extrude 1\npart a\n  circle 1\n  extrude 1\n  scatter 5\n",
    "scatter with a strange align": "part b\n  circle 1\n  extrude 1\npart a\n  circle 1\n  extrude 1\n  scatter 5 on b align sideways\n",
}

_checks = 0
_failed = False
_tagged = 0


def check(cond, msg):
    global _checks, _failed
    _checks += 1
    print(("  ok: " if cond else "FAIL: ") + msg, flush=True)
    if not cond:
        _failed = True


NODE_SCRIPT = r"""
const fs = require("fs");
const CodeShapes = require(process.argv[2]);
const cases = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const out = {};
for (const [key, c] of Object.entries(cases)) {
  try {
    const t0 = process.hrtime.bigint();
    const s = CodeShapes.parse(c.source).build(c.values);
    const tags = {};
    for (const [name, pairs] of s.tags) tags[name] = pairs;
    out[key] = { verts: Array.from(s.verts), polys: s.polygons(), tags, ms: Number(process.hrtime.bigint() - t0) / 1e6 };
  } catch (e) { out[key] = { error: String(e.message), kind: e.constructor.name }; }
}
fs.writeFileSync(process.argv[4], JSON.stringify(out));
"""


def main():
    node = shutil.which("node")
    check(node is not None, f"node is available ({node})")
    if node is None:
        print("\nFAIL")
        return
    cases, expected = {}, {}
    for name, (source, values_list) in SOURCES.items():
        shape = language.parse(source)
        for values in values_list:
            key = f"{name} {json.dumps(values)}"
            solid = shape.build(values)
            cases[key] = {"source": source, "values": values}
            expected[key] = solid
    for name, source in ERRORS.items():
        cases[f"error: {name}"] = {"source": source, "values": {}}
        try:
            language.parse(source).build()
            expected[f"error: {name}"] = "no error"
        except language.ShapeError as exc:
            expected[f"error: {name}"] = str(exc)

    work = tempfile.mkdtemp(prefix="codeshapes_js_")
    try:
        script = os.path.join(work, "run.js")
        with open(script, "w", encoding="utf-8") as fh:
            fh.write(NODE_SCRIPT)
        with open(os.path.join(work, "cases.json"), "w", encoding="utf-8") as fh:
            json.dump(cases, fh)
        subprocess.run([node, script, os.path.join(ROOT, "codeshapes", "shapes.js"),
                        os.path.join(work, "cases.json"), os.path.join(work, "out.json")], check=True)
        with open(os.path.join(work, "out.json"), encoding="utf-8") as fh:
            got = json.load(fh)
    finally:
        shutil.rmtree(work, ignore_errors=True)

    for key, want in expected.items():
        mine = got[key]
        if isinstance(want, str):
            line = want.split(":")[0]
            check("error" in mine and mine["error"].split(":")[0] == line and mine["kind"] == "ShapeError",
                  f"{key}: reported on the same line ({line!r}; js said {mine.get('error', 'nothing')[:60]!r})")
            continue
        if "error" in mine:
            check(False, f"{key}: js failed: {mine['error']}")
            continue
        verts = np.asarray(mine["verts"], np.float64).reshape(-1, 3)
        py_polys = want.polygons()
        same_faces = [tuple(p) for p in mine["polys"]] == py_polys
        scale = max(float(np.abs(want.verts).max()), 1e-6)
        err = float(np.abs(verts - want.verts.astype(np.float64)).max()) if len(verts) == len(want.verts) else float("inf")
        check(len(verts) == len(want.verts) and same_faces and err <= 2e-6 * scale,
              f"{key}: {len(verts)} verts, {len(py_polys)} faces, same order; largest difference "
              f"{err:.1e} ({mine['ms']:.1f} ms in js)")
        # the named edges a bevel can pick by: the same names, each with the same edges
        mine_tags = {name: sorted({(min(a, b), max(a, b)) for a, b in pairs}) for name, pairs in mine["tags"].items()}
        want_tags = {name: sorted((int(a), int(b)) for a, b in pairs) for name, pairs in want.tags.items()}
        named = sum(len(v) for v in want_tags.values())
        if named or mine_tags:
            global _tagged
            _tagged += 1
            if mine_tags != want_tags:
                check(False, f"{key}: named edges differ: python {({k: len(v) for k, v in want_tags.items()})}, "
                             f"js {({k: len(v) for k, v in mine_tags.items()})}")
    check(_tagged >= 20, f"named edges (`as` names and `cap`) are the same edge for edge in python and js, in all {_tagged} builds that have any")
    csg_parity(node)
    print(("\nFAIL" if _failed else f"\nALL {_checks} CHECKS PASSED"), flush=True)


_BOX = "part box\n  profile\n    move 0, 0\n    line 0.1, 0\n    line 0.1, 0.06\n    line 0, 0.06\n    close\n  extrude 0.04\n"
_ELL = ("part ell\n  profile\n    move 0, 0\n    line 0.1, 0\n    line 0.1, 0.04\n    line 0.04, 0.04\n    line 0.04, 0.1\n"
        "    line 0, 0.1\n    close\n  extrude 0.03\n")
_HOLE = ("part hole subtract\n  profile\n    move 0.03, 0.02\n    line 0.05, 0.02\n    line 0.05, 0.04\n    line 0.03, 0.04\n"
         "    close\n  extrude 0.1\n  translate z -0.03\n")
_POCKET = ("part pocket subtract\n  profile\n    move 0.02, 0.01\n    line 0.08, 0.01\n    line 0.08, 0.05\n    line 0.02, 0.05\n"
           "    close\n  extrude 0.03\n  translate z 0.02\n")
CSG_SOURCES = {
    "bevel: every edge of a box chamfered": _BOX + "finish\n  bevel 0.005 segments 1\n",
    "bevel: a box's uprights rounded, then its top chamfered": _BOX + "finish\n  bevel vertical 0.005 segments 3\n  bevel top 0.002 segments 1\n",
    "bevel: an L, outside corners cut and the inside one filled": _ELL + "finish\n  bevel vertical 0.004 segments 4\n",
    "bevel: a hexagon's top, meeting at mitres": "part hex\n  profile\n    repeat k 6\n      line 0.05 * cos(k / 6 * tau), 0.05 * sin(k / 6 * tau)\n    close\n  extrude 0.03\nfinish\n  bevel top 0.004 segments 2\n",
    "bevel: the rims a hole left, and the part's own bevel": _BOX + "  bevel bottom 0.003 segments 2\n" + _HOLE + "finish\n  bevel cut 0.001 segments 2\n",
    "bevel: picked by a part's name, with an angle": _BOX + _HOLE + "finish\n  bevel hole vertical 0.002 segments 3 angle 45\n",
    "bevel: every edge of the hole, inside corners and rims": _BOX + _HOLE + "finish\n  bevel hole 0.002 segments 3\n",
    "bevel: every edge of a box rounded, with a round patch at each corner": _BOX + "finish\n  bevel 0.005 segments 3\n",
    "bevel: a pocket's inside edges filled, its floor corners with a patch": _BOX + _POCKET + "finish\n  bevel pocket concave 0.004 segments 4\n",
    "bevel: a box with a pocket, every edge inside and out": _BOX + _POCKET + "finish\n  bevel 0.003 segments 3\n",
    "bevel: an upright rounded by name, then the top's outline by cap, which now goes round it": _BOX.replace("line 0.1, 0.06\n", "line 0.1, 0.06  as back\n") + "finish\n  bevel back 0.01 segments 6\n  bevel cap top 0.003 segments 1\n",
    "bevel: a part turn of a ring, its two flat ends' outlines by cap and its named loop": "part ring\n  profile\n    move 0.02, 0\n    line 0.05, 0\n    line 0.05, 0.01   as edge\n    line 0.02, 0.01\n    close\n  revolve degrees 270\nfinish\n  bevel edge 0.002 segments 2\n  bevel cap 0.001 segments 1\n",
    "bevel: the outlines of the flat ends (cap), then every outside corner": _BOX + "finish\n  bevel cap 0.002\n  bevel convex 0.001 segments 1\n",
    "bevel: a named corner's edge (as), with a hole elsewhere": _BOX.replace("line 0.1, 0.06\n", "line 0.1, 0.06  as back\n") + _HOLE + "finish\n  bevel back 0.004 segments 3\n",
    "bevel: a named loop on a revolve, bevelled by the part itself": "part ring\n  profile\n    move 0.02, 0\n    line 0.05, 0\n    line 0.05, 0.01   as edge\n    line 0.02, 0.01\n    close\n  revolve\n  bevel edge 0.002 segments 2\n",
    "bevel: a part's own cap bevel, before a hole is cut": _BOX + "  bevel cap top 0.002 segments 2\n" + _HOLE,
    "bevel: a name cut away by a slot picks nothing": _BOX.replace("line 0.1, 0.06\n", "line 0.1, 0.06  as back\n") + "part slot subtract\n  profile\n    move 0.09, 0.03\n    line 0.2, 0.03\n    line 0.2, 0.2\n    line 0.09, 0.2\n    close\n  extrude 0.1\n  translate z -0.03\nfinish\n  bevel back 0.002\n",
    "flanged fitting": """
param flange_r 0.08 0.04 0.15
param neck_r   0.035 0.02 0.06
let bolt_r = flange_r * 0.75
part body
  profile
    move 0, 0
    line flange_r, 0
    line flange_r, 0.016   round 0.003
    line neck_r, 0.016     round 0.004
    line neck_r, 0.12
    line neck_r * 1.7, 0.12
    line neck_r * 1.7, 0.136  round 0.002
    line 0, 0.136
    close
  revolve
part bore subtract
  profile
    move 0, -0.01
    line neck_r * 0.7, -0.01
    line neck_r * 0.7, 0.15
    line 0, 0.15
    close
  revolve
part bolts subtract
  profile
    move 0, -0.01
    line 0.0065, -0.01
    line 0.0065, 0.03
    line 0, 0.03
    close
  revolve
  at (bolt_r, 0, 0), (-bolt_r, 0, 0), (0, bolt_r, 0), (0, -bolt_r, 0)
""",
    "L bracket with holes (concave ends)": """
part body
  profile
    move 0, 0
    line 0.08, 0
    line 0.08, 0.006
    line 0.012, 0.006
    arc 0.006, 0.012 radius 0.006 clockwise yes
    line 0.006, 0.05
    line 0, 0.05
    close
  extrude 0.04 axis y
part holes subtract
  profile
    move 0, -0.01
    line 0.003, -0.01
    line 0.003, 0.02
    line 0, 0.02
    close
  revolve
  at (0.055, -0.01, 0), (0.055, -0.03, 0)
part block intersect
  profile
    move -0.01, -0.05
    line 0.07, -0.05
    line 0.07, 0.01
    line -0.01, 0.01
    close
  extrude 0.1 axis z
  translate 0, 0, -0.02
""",
}

with open(os.path.join(ROOT, "examples", "column.shape"), encoding="utf-8") as _fh:
    CSG_SOURCES["twisted column (a surface with a bore cut)"] = _fh.read()
for _name, _tail in (("fitting", "finish\n  bevel 0.001 segments 2\n"), ("gear", "finish\n  bevel vertical 0.0003 segments 2\n"),
                     ("knob", "finish\n  bevel 0.0003 segments 2\n"), ("knob, outside edges", "finish\n  bevel convex 0.0003 segments 2\n"),
                     ("knob, inside edges", "finish\n  bevel concave 0.0003 segments 3\n"),
                     ("housing", "finish\n  bevel 0.0005 segments 2\n"), ("stone", "")):
    with open(os.path.join(ROOT, "examples", _name.split(",")[0] + ".shape"), encoding="utf-8") as _fh:
        CSG_SOURCES[f"bevel: example {_name}"] = _fh.read() + _tail
# bevels that end at a sloping face, and ones that run out where there is no room for them
_SLOPE = ("part slope subtract\n  profile\n    move -0.3, -0.3\n    line 0.3, -0.3\n    line 0.3, 0.3\n    line -0.3, 0.3\n    close\n"
          "  extrude 0.2\n  rotate y {0}\n  rotate x {1}\n  translate z {2}\n")
_BAR = ("part notch {0}\n  profile\n    move 0.06, 0\n    line 0.05, 0.01\n    line 0.04, 0\n    line 0.05, -0.01\n    close\n"
        "  extrude 0.015\n  translate z 0.005\n")
_TRI = "part tri\n  profile\n    move 0, 0\n    line 0.08, 0\n    line 0.04, 0.0693\n    close\n  extrude 0.03\n"
_KITE = "part kite\n  profile\n    move 0, 0\n    line 0.09, 0.01\n    line 0.07, 0.07\n    line 0.02, 0.05\n    close\n  extrude 0.03\n"
_WEDGE = "part wedge\n  profile\n    move 0, 0\n    line 0.08, 0\n    line 0.06, 0.05\n    close\n  extrude 0.04 taper 0.7\n"
_TRI_POCKET = ("part pocket subtract\n  profile\n    move 0.02, 0.01\n    line 0.08, 0.015\n    line 0.045, 0.05\n    close\n"
               "  extrude 0.1\n  translate z 0.02\n")
CSG_SOURCES.update({
    "bevel: a three-sided block chamfered all over, its corners cut flat": _TRI + "finish\n  bevel 0.004 segments 1\n",
    "bevel: a three-sided block rounded all over, a patch at each 60 degree corner": _TRI + "finish\n  bevel 0.004 segments 4\n",
    "bevel: a kite, no two corners alike": _KITE + "finish\n  bevel 0.004 segments 3\n",
    "bevel: a tapered wedge with a 40 degree corner": _WEDGE + "finish\n  bevel 0.004 segments 3\n",
    "bevel: a three-sided pocket, its floor's corners filled with patches": _BOX + _TRI_POCKET + "finish\n  bevel pocket concave 0.003 segments 3\n",
    "bevel: a box with a three-sided pocket, every edge": _BOX + _TRI_POCKET + "finish\n  bevel 0.003 segments 2\n",
})
CSG_SOURCES.update({
    "bevel: an upright's chamfer ending on a sloping top": _BOX.replace("line 0.1, 0.06\n", "line 0.1, 0.06  as back\n") + _SLOPE.format(8, 4, 0.02) + "finish\n  bevel back 0.004 segments 1\n",
    "bevel: an inside upright's filling ending flush in a sloping top": _ELL + _SLOPE.format(-4, -2, 0.015) + "finish\n  bevel vertical concave 0.004 segments 3\n",
    "bevel: an L under a sloping top, every edge, the rim going round the filling's end": _ELL + _SLOPE.format(4, 2, 0.015) + "finish\n  bevel 0.004 segments 3\n",
    "bevel: a groove that stops short, its inside edges fading out at the rim": _BOX + _BAR.format("subtract") + "finish\n  bevel concave 0.002 segments 3\n",
    "bevel: a groove that stops short, its rim, the cuts meeting at its ends": _BOX + _BAR.format("subtract") + "finish\n  bevel notch convex 0.002 segments 2\n",
    "bevel: a groove that stops short, every edge": _BOX + _BAR.format("subtract") + "finish\n  bevel 0.002 segments 3\n",
    "bevel: a ridge that stops short, its end's edges fading out at the side": _BOX + _BAR.format("add") + "finish\n  bevel notch convex 0.002 segments 1\n",
    "bevel: a ridge that stops short, every edge": _BOX + _BAR.format("add") + "finish\n  bevel 0.002 segments 3\n",
})
with open(os.path.join(ROOT, "examples", "glazed.shape"), encoding="utf-8") as _fh:
    SOURCES["glazed pot (color, roughness and metal change no geometry)"] = (_fh.read(), [{}, {"drip": 0.2, "height": 0.12}])
with open(os.path.join(ROOT, "examples", "stone.shape"), encoding="utf-8") as _fh:
    SOURCES["example: stone (displace by distance, relax)"] = (_fh.read(), [{}, {"rough": 0.012, "grain": 60, "soften": 12, "fade": 0.04}])

CSG_NODE = r"""
import fs from "node:fs";
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const CodeShapes = require(process.argv[2]);
const Module = (await import(process.argv[3])).default;
const wasm = await Module(); wasm.setup();
const cases = JSON.parse(fs.readFileSync(process.argv[4], "utf8")), out = {};
for (const [key, src] of Object.entries(cases)) {
  try {
    const shape = CodeShapes.parse(src);
    const r = CodeShapes.combine(shape.buildParts(), wasm, shape.finishBevels());
    const faces = CodeShapes.polygonsOf(r);
    out[key] = { verts: Array.from(r.verts), tris: Array.from(r.tris), parts: Array.from(r.partOfTri), genus: r.genus, volume: r.volume, ms: r.ms,
                 polys: faces.polys, owners: faces.owners };
  } catch (e) { out[key] = { error: String(e.message) }; }
}
fs.writeFileSync(process.argv[5], JSON.stringify(out));
"""


def _area_by_part(verts, tris, parts):
    v = np.asarray(verts, np.float64).reshape(-1, 3)
    t = np.asarray(tris, np.int64).reshape(-1, 3)
    a = 0.5 * np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1)
    parts = np.asarray(parts)
    return {int(k): float(a[parts == k].sum()) for k in sorted(set(parts.tolist()))}


def csg_parity(node):
    """The same booleans in Python (manifold3d) and in the browser's engine (manifold-3d,
    WebAssembly): the same solid — genus, triangle count, volume, each part's area and the
    bounds. (The two builds can keep different points along a straight edge, or split a
    flat region along different diagonals; the surface is the same.)"""
    from codeshapes import csg
    module = os.environ.get("CODESHAPES_MANIFOLD_JS") or os.path.join(ROOT, "node_modules", "manifold-3d", "manifold.js")
    if not csg.available() or not os.path.exists(module):
        print("  skipped: boolean parity (needs `pip install manifold3d` and manifold-3d from npm; "
              "set CODESHAPES_MANIFOLD_JS to its manifold.js)")
        return
    work = tempfile.mkdtemp(prefix="codeshapes_csgjs_")
    try:
        with open(os.path.join(work, "run.mjs"), "w", encoding="utf-8") as fh:
            fh.write(CSG_NODE)
        with open(os.path.join(work, "cases.json"), "w", encoding="utf-8") as fh:
            json.dump(CSG_SOURCES, fh)
        subprocess.run([node, os.path.join(work, "run.mjs"), os.path.join(ROOT, "codeshapes", "shapes.js"),
                        pathlib.Path(module).resolve().as_uri(), os.path.join(work, "cases.json"),
                        os.path.join(work, "out.json")], check=True)
        with open(os.path.join(work, "out.json"), encoding="utf-8") as fh:
            got = json.load(fh)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    for key, src in CSG_SOURCES.items():
        shape = language.parse(src)
        mine, want = got[key], csg.combine(shape.build_parts(), shape.finish_options().get("bevels", []))
        if "error" in mine:
            check(False, f"booleans, {key}: js failed: {mine['error']}")
            continue
        verts = np.asarray(mine["verts"], np.float32).reshape(-1, 3)
        exact = verts.shape == want.verts.shape and np.array_equal(verts, want.verts)
        areas_js = _area_by_part(verts, mine["tris"], mine["parts"])
        areas_py = _area_by_part(want.verts, want.tris, want.part_of_tri)
        same_areas = areas_js.keys() == areas_py.keys() and all(
            abs(areas_js[k] - areas_py[k]) <= 1e-9 * max(areas_py[k], 1e-12) for k in areas_py)
        same_box = np.allclose(verts.min(axis=0), want.verts.min(axis=0), atol=1e-9) and \
            np.allclose(verts.max(axis=0), want.verts.max(axis=0), atol=1e-9)
        if key.startswith("bevel:") and not exact:
            # A filled inside corner's bar ends flat against a face of the solid. Which part
            # owns that hair-thin shared strip, and how the flat faces round it are cut into
            # triangles, can come out differently in the two engines; the solid is the same
            # (volume to seven figures and area to five: the corners are stored as 32-bit numbers,
            # and the outside edges are found again on the filled shape).
            total = sum(areas_py.values())
            check(mine["genus"] == want.genus and abs(mine["volume"] - want.volume) <= 1e-7 * max(want.volume, 1e-12)
                  and abs(sum(areas_js.values()) - total) <= 1e-5 * total and same_box
                  and all(abs(areas_js.get(k, 0.0) - areas_py[k]) <= 1e-4 * total for k in areas_py),
                  f"booleans, {key}: the same solid in python and js — genus {want.genus}, volume to seven figures, area to five, bounds "
                  f"({len(want.tris)} and {len(mine['tris']) // 3} triangles)")
            continue
        check(len(mine["tris"]) // 3 == len(want.tris) and mine["genus"] == want.genus
              and abs(mine["volume"] - want.volume) <= 1e-9 * max(want.volume, 1e-12) and same_areas and same_box,
              f"booleans, {key}: the same solid in python and js — genus {want.genus}, {len(want.tris)} "
              f"triangles, volume, each part's area, bounds"
              f"{' and every vertex bit for bit' if exact else ''} ({mine['ms']:.1f} ms in js, {want.ms:.1f} ms in python)")
        # faces rebuilt from the triangles: the same faces wherever the triangles are the same
        polys, owners = want.polygons()
        sizes = lambda ps, os_: sorted((o, len(p)) for p, o in zip(ps, os_))
        if exact and mine["tris"] == want.tris.reshape(-1).tolist():
            check(mine["polys"] == [list(map(int, p)) for p in polys] and mine["owners"] == owners,
                  f"booleans, {key}: python and js join the triangles into the same {len(polys)} faces")
        else:
            # the triangles differ (another diagonal across a flat face), so a face with a hole
            # in it can be split into different convex pieces; both must still be watertight
            def tight(ps):
                e = {(p[i], p[(i + 1) % len(p)]) for p in ps for i in range(len(p))}
                return all((y, x) in e for x, y in e)
            check(tight(mine["polys"]) and tight(polys) and abs(len(mine["polys"]) - len(polys)) <= 0.1 * len(polys),
                  f"booleans, {key}: python and js both join the triangles into watertight faces "
                  f"({len(polys)} and {len(mine['polys'])}; the triangles differ, so holed faces may split differently)")


def test_browser_matches_python():
    if shutil.which("node") is None:
        import pytest
        pytest.skip("node is not installed")
    main()
    assert not _failed


if __name__ == "__main__":
    main()
    sys.exit(1 if _failed else 0)
