"""Exact CAD: a shape as a true solid, and STEP files, with OpenCascade through CadQuery.

    from codeshapes import step
    solid, notes = step.solid(open("knob.shape").read())        # a CadQuery object, in mm
    notes = step.write(source, "knob.step", {"dia": 0.04})

Holes are cylinders, turned walls are cones and tori, rounds are true fillets: nothing is made
of facets. CadQuery is an optional extra (`pip install "codeshapes[cad]"`); only this file needs it.

A STEP file has no sliders, so only today's numbers matter here, and moves and copies are simply
carried out one after another. `displace`, `relax`, `drape` and `scatter` move or follow the skin
of a mesh and raise CadError. The finished solid is measured against the mesh of the same shape,
and `notes` says so if the two disagree.
"""

from __future__ import annotations

import math
import os
import re

import numpy as np

from . import csg, solids
from .cad import MM, CadError, _Reader
from .expr import ExprError, number
from .language import (KEYWORDS, Outline, Repeat, _bevel_options, _build_path, _groups, _vector, parse, split_args,
                       surface_setup)

NEAR = 1e-7                 # mm: closer than this is the same point
FLAT_SIDES = 12             # `segments` below this are flat sides meant to be seen, not a round shape
AGREE = 0.003               # how far the volume may be from the mesh's before `notes` says so


def _kernel():
    try:
        import cadquery
    except ImportError:
        raise CadError('exact CAD needs CadQuery: pip install "codeshapes[cad]" (or pip install cadquery)') from None
    return cadquery


# ---- curves ------------------------------------------------------------------------------

def _pnt(p):
    from OCP.gp import gp_Pnt
    return gp_Pnt(*(float(c) for c in p), *([0.0] * (3 - len(p))))


def _segment(a, b):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    return BRepBuilderAPI_MakeEdge(_pnt(a), _pnt(b)).Edge()


def _arc_through(a, m, b):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.GC import GC_MakeArcOfCircle
    return BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(_pnt(a), _pnt(m), _pnt(b)).Value()).Edge()


def _circle(r, x, y):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.gp import gp_Ax2, gp_Circ, gp_Dir
    return BRepBuilderAPI_MakeEdge(gp_Circ(gp_Ax2(_pnt((x, y)), gp_Dir(0, 0, 1)), r)).Edge()


def _smooth(points, whole=False):
    """One smooth curve through all the points (`whole`: and back round to the first)."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.GeomAPI import GeomAPI_Interpolate
    from OCP.TColgp import TColgp_HArray1OfPnt
    if len(points) == 2:
        return _segment(*points)
    array = TColgp_HArray1OfPnt(1, len(points))
    for k, p in enumerate(points):
        array.SetValue(k + 1, _pnt(p))
    fit = GeomAPI_Interpolate(array, bool(whole), NEAR)
    fit.Perform()
    if not fit.IsDone():
        raise CadError("a curve in the shape can't be drawn smoothly through its points")
    return BRepBuilderAPI_MakeEdge(fit.Curve()).Edge()


def _spline(given):
    """Code Shapes' own spline, exactly: each run between two points is a cubic, so it can be
    written as one without sampling. The runs meet smoothly when each takes its share of the
    parameter (the root of its length), which is how the spline is defined."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.Geom import Geom_BSplineCurve
    from OCP.TColgp import TColgp_Array1OfPnt
    from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
    given = np.asarray(given, float)
    # the spacing is worked out in metres, like the mesh's: its floor on tiny gaps is an amount
    ctrl, n = solids.spline_controls(given / MM), len(given) - 1
    poles, knots = [given[0]], [0.0]
    for k in range(n):
        p = [ctrl[j][None] for j in range(k, k + 4)]
        a, b = (solids.spline_span(*p, np.array([u]))[0] * MM for u in (1 / 3, 2 / 3))
        q0, q3 = given[k], given[k + 1]
        r1, r2 = 27 * a - 8 * q0 - q3, 27 * b - q0 - 8 * q3
        poles += [(2 * r1 - r2) / 18, (2 * r2 - r1) / 18, q3]
        knots.append(knots[-1] + math.sqrt(max(math.dist(q0, q3), 1e-9)))
    P = TColgp_Array1OfPnt(1, len(poles))
    for k, p in enumerate(poles):
        P.SetValue(k + 1, _pnt(p))
    K, M = TColStd_Array1OfReal(1, n + 1), TColStd_Array1OfInteger(1, n + 1)
    for k, t in enumerate(knots):
        K.SetValue(k + 1, t)
        M.SetValue(k + 1, 4 if k in (0, n) else 3)
    curve = Geom_BSplineCurve(P, K, M, 3)
    for k in range(2, n + 1):
        curve.RemoveKnot(k, 2, 1e-6)
    return BRepBuilderAPI_MakeEdge(curve).Edge()


def _bent(a, b, radius, clockwise):
    """The arc `arc x, y radius r` draws, by its middle point."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    chord = math.hypot(dx, dy)
    radius = max(abs(radius), chord / 2)
    rise = radius - math.sqrt(max(radius * radius - chord * chord / 4, 0.0))
    side = -1.0 if clockwise else 1.0               # anticlockwise bulges to the right of a -> b
    return (a[0] + b[0]) / 2 + side * dy / chord * rise, (a[1] + b[1]) / 2 - side * dx / chord * rise


# ---- reading ------------------------------------------------------------------------------

class _Exact(_Reader):
    live = False

    def __init__(self, source, values=None):
        super().__init__(source, values)
        self.scope = self.m.now
        self.copies = {}

    def mm(self, v):
        return self.now(v) * MM

    def through(self, out, pts, val, bind):
        """A spline is kept as the points it was given: `_spline` draws it exactly."""
        given = [tuple(val(c) for c in p) for p in pts]
        if not out["pieces"]:
            out["pieces"].append(("line", *given.pop(0), None))
        out["pieces"].append(("spline", given))

    # -- outlines
    def wire(self, o, spin=False):
        """An outline as one closed wire, in mm, flat on xy. `spin`: it will be revolved."""
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeWire
        if o["shell"] is not None:
            raise CadError("`shell` in a profile isn't translated yet: draw both sides of the wall")
        if o.get("circle"):
            edges = [_circle(*(self.mm(v) for v in o["circle"]))]
        elif o.get("gear"):
            edges = self.gear(o["gear"])
        else:
            edges = self.edges(o, spin)
        make = BRepBuilderAPI_MakeWire()
        for e in edges:
            make.Add(e)
            if not make.IsDone():
                raise CadError("the outline doesn't join up into one loop")
        return make.Wire()

    def edges(self, o, spin):
        """The outline's runs, with its rounded and chamfered corners put in."""
        xy = lambda p: tuple(0.0 if abs(self.mm(v)) < NEAR else self.mm(v) for v in p)
        ps = o["pieces"]
        if len(ps) == 2 and ps[1][0] == "fixed" and ps[1][2]:
            return [_smooth(np.asarray(ps[1][1]) * MM, whole=True)]
        at = first = xy(ps[0][1:3])
        runs, corners = [], [self.corner(ps[0])]    # corners[k] is where run k starts
        for p in ps[1:]:
            if p[0] == "line":
                end, run = xy(p[1:3]), None
            elif p[0] == "arc":
                end = xy(p[1:3])
                run = ("arc", _bent(at, end, self.mm(p[3]), p[4])) if math.dist(at, end) > NEAR else None
            elif p[0] == "through":
                end, run = xy(p[1:3]), ("arc", xy(p[3:5]))
            elif p[0] == "spline":
                pts = [at] + [xy(q) for q in p[1]]
                end, run = pts[-1], ("spline", pts)
            else:
                pts = [at] + [tuple(q) for q in np.asarray(p[1]) * MM]
                end, run = pts[-1], ("smooth", pts)
            size = self.corner(p) if p[0] == "line" else None
            if run is None and math.dist(at, end) <= NEAR:      # the same corner said twice
                corners[-1] = corners[-1] or size
                continue
            runs.append([run or ("line",), at, end])
            corners.append(size)
            at = end
        last = corners.pop()
        if math.dist(at, first) > NEAR:
            if not o["closed"] and not (spin and abs(at[0]) <= NEAR and abs(first[0]) <= NEAR):
                raise CadError("an outline that isn't closed makes a skin, not a solid: end it with `close`")
            runs.append([("line",), at, first])
            corners.append(last)
        else:
            corners[0] = corners[0] or last
            runs[-1][2] = first
        return self.cornered_edges(runs, corners)

    def corner(self, p):
        return (p[3][0], self.mm(p[3][1])) if p[3] else None

    def cornered_edges(self, runs, corners):
        n, between = len(runs), {}
        ends = [[list(r[1]), list(r[2])] for r in runs]
        beside = []
        for k, c in enumerate(corners):             # corner k is between run k - 1 and run k
            if not c:
                continue
            a, b = runs[k - 1], runs[k]
            if a[0][0] != "line" or b[0][0] != "line":
                beside.append(k)
                continue
            into, out = (np.subtract(r[2], r[1]) / math.dist(r[1], r[2]) for r in (a, b))
            turn = math.acos(min(1.0, max(-1.0, float(into @ out))))
            back = c[1] * math.tan(turn / 2) if c[0] == "round" else c[1]
            p, q = np.array(b[1]) - into * back, np.array(b[1]) + out * back
            ends[k - 1][1], ends[k][0] = list(p), list(q)
            if c[0] == "chamfer":
                between[k] = _segment(p, q)
            else:
                half = (out - into) / np.linalg.norm(out - into)
                between[k] = _arc_through(p, np.array(b[1]) + half * c[1] * (1 / math.cos(turn / 2) - 1), q)
        made = []
        for (kind, *_), (a, b) in zip(runs, ends):
            if kind[0] == "line":
                room = math.dist(a, b)
                made.append(_segment(a, b) if room > NEAR else None)     # two rounds that just meet
            elif kind[0] == "arc":
                made.append(_arc_through(a, kind[1], b))
            else:
                made.append((_spline if kind[0] == "spline" else _smooth)(kind[1]))
        for k in beside:
            made[k - 1], between[k], made[k] = _soften(made[k - 1], made[k], runs[k][1], *corners[k])
        return [e for k in range(n) for e in (between.get(k), made[k]) if e is not None]

    def gear(self, spec):
        """Involute teeth: smooth flanks, and true arcs at the tips and between the teeth."""
        from .language import GEAR_COS, GEAR_INV
        teeth, module, x, y = self.now(spec[0]), *(self.mm(v) for v in spec[1:4])
        n = math.floor(teeth + 0.5)
        half = math.pi / (2 * n) + GEAR_INV - (self.mm(spec[4]) / (module * n) if spec[4] else 0.0)
        foot = math.sqrt(max((1 - 2.5 / n) / GEAR_COS, 1) ** 2 - 1)
        tip = math.sqrt(((1 + 2 / n) / GEAR_COS) ** 2 - 1)
        s = np.linspace(foot, tip, 13)
        out, off = module * n / 2 * GEAR_COS * np.sqrt(1 + s * s), half - s + np.arctan(s)
        root = module * (n / 2 - 1.25)
        spot = lambda r, a: (x + r * math.cos(a), y + r * math.sin(a))
        edges = []
        for k in range(n):
            mid = k * math.tau / n
            up = [spot(r, mid - a) for r, a in zip(out, off)]
            down = [spot(r, mid + a) for r, a in zip(out, off)][::-1]
            low, high, then = spot(root, mid - off[0]), spot(root, mid + off[0]), spot(root, mid + math.tau / n - off[0])
            if math.dist(low, up[0]) > NEAR:
                edges.append(_segment(low, up[0]))
            edges += [_smooth(up), _arc_through(up[-1], spot(out[-1], mid), down[0]), _smooth(down)]
            if math.dist(high, down[-1]) > NEAR:
                edges.append(_segment(down[-1], high))
            edges.append(_arc_through(high, spot(root, mid + math.pi / n), then))
        return edges

    # -- solids
    def base(self, part):
        word, rest, line, profiles, path = part["base"]
        pos, named = split_args(rest, KEYWORDS[word])
        get = lambda k, default=None, unit=1.0: number(named[k], self.scope, k) * unit if named.get(k) is not None else default
        if str(named.get("cap", "yes")).lower() in ("0", "no", "false"):
            raise CadError(f"line {line}: `cap no` leaves the ends open, which makes a skin, not a solid")
        if word == "surface":
            return self.surface(pos, named, line)
        if not profiles:
            raise CadError(f"line {line}: {word} needs a profile above it")
        outlines = [self.outline(p) for p in profiles]
        if word == "revolve":
            if number(named.get("segments", FLAT_SIDES), self.scope, "segments") < FLAT_SIDES:
                raise CadError(f"line {line}: `segments {named['segments']}` makes flat sides, but this would come out round: "
                               "draw the outline seen from above and extrude it")
            made = _revolved(self.wire(outlines[-1], spin=True), get("degrees", get("angle", 360.0)))
        elif word == "extrude":
            depth = number(pos[0] if pos else named.get("depth", "1"), self.scope, "depth") * MM
            made = self.extruded(self.wire(outlines[-1]), depth, get("taper", 1.0), get("round", 0.0, MM), line)
        elif word == "loft":
            tall = [k / (len(outlines) - 1) * MM for k in range(len(outlines))]
            made = _lofted([_moved(self.wire(o), up=z) for o, z in zip(outlines, tall)])
        else:
            if named.get("twist") or named.get("scale"):
                raise CadError(f"line {line}: a sweep that twists or grows isn't translated yet")
            if path is None:
                raise CadError(f"line {line}: sweep needs a `path` block saying where to carry the profile")
            made = self.swept(self.wire(outlines[-1]), path)
        return _laid(made, str(named.get("axis", "z")).lower().lstrip("+"))

    def extruded(self, wire, depth, taper, soft, line):
        from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
        from OCP.gp import gp_Vec
        if abs(taper - 1) > 1e-12:
            far = None if abs(taper) < 1e-12 else _moved(wire, grow=taper, up=depth)
            return _lofted([wire] + ([far] if far else []), tip=None if far else (0, 0, depth))
        made = BRepPrimAPI_MakePrism(_face(wire), gp_Vec(0, 0, depth)).Shape()
        if soft > 0:
            rims = [e for e in _edges(made) if _flat_at(e, (0.0, depth))]
            soft = min(soft, abs(depth) / 2 * (1 - 1e-4))       # two rounds that meet need a sliver between
            made = _filleted(made, rims, soft, f"line {line}: these ends can't be rounded by {soft:g} mm")
        return made

    def swept(self, wire, path):
        """The outline carried along the path, starting turned the way the mesh starts it."""
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeWire, BRepBuilderAPI_RightCorner
        from OCP.BRepOffsetAPI import BRepOffsetAPI_MakePipeShell
        along, at = BRepBuilderAPI_MakeWire(), None
        fine = lambda w, rest: rest if w in ("move", "line") else f"{rest.split(' steps ')[0]} steps {96 if w != 'helix' else self.helix_steps(rest)}"
        for k, (w, _rest, line) in enumerate(path):
            if w == "repeat":
                raise CadError(f"line {line}: a `repeat` inside a path isn't translated yet")
            pts = np.asarray(_build_path([(v, fine(v, r), n) for v, r, n in path[:k + 1]], self.scope).points, float) * MM
            if w == "move":
                at, done = pts[-1], len(pts)
                continue
            new = pts[done:] if at is not None else pts
            new = new if at is None or np.linalg.norm(new[0] - at) < NEAR else np.vstack([at, new])
            ring = len(path) == 1 and w != "line" and np.linalg.norm(new[0] - new[-1]) < NEAR
            along.Add(_segment(new[0], new[-1]) if w == "line" else _smooth(new[:-1] if ring else new, whole=ring))
            at, done = pts[-1], len(pts)
        spine = _wire_start(along.Wire())           # the mesh's way of facing, on the curve's true direction
        _tan, normal, binormal = solids._frames(spine)
        tan = (spine[1] - spine[0]) / np.linalg.norm(spine[1] - spine[0])
        pipe = BRepOffsetAPI_MakePipeShell(along.Wire())
        pipe.SetMode(False)                         # carried along without twisting, as the mesh is
        pipe.SetTransitionMode(BRepBuilderAPI_RightCorner)
        pipe.Add(_placed(wire, np.stack([normal[0], binormal[0], tan], axis=1), spine[0]))
        pipe.Build()
        if not pipe.IsDone():
            raise CadError("this sweep can't be made as a solid: its path may turn too tightly for its profile")
        pipe.MakeSolid()
        return pipe.Shape()

    def helix_steps(self, rest):
        _p, named = split_args(rest, KEYWORDS["helix"])
        return max(24, math.ceil(24 * abs(number(named["turns"], self.scope, "turns"))))

    def surface(self, pos, named, line):
        """A def of (u, v) as one smooth skin through a fine grid of its points."""
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
        _call, at, _shape, _cap = surface_setup(pos, named, self.scope, None, line)
        grid = lambda nu, nv: at(*np.meshgrid(np.arange(nu + 1) / nu, np.arange(nv + 1) / nv)) * MM
        look = grid(24, 12)
        size = float(np.ptp(look.reshape(-1, 3), axis=0).max()) or 1.0
        round_, looped = (np.abs(d).max() < 1e-6 * size for d in (look[:, 0] - look[:, -1], look[0] - look[-1]))
        poles = [not looped and np.ptp(row, axis=0).max() < 1e-6 * size for row in (look[0], look[-1])]
        if not round_:
            raise CadError(f"line {line}: only a surface that closes around u is a solid here")
        nu, nv = 48, 24
        while True:                                 # finer until it follows the maths between its points
            points = grid(nu, nv)
            for end, row in zip(poles, (0, -1)):
                if end:
                    points[row] = points[row].mean(axis=0)
            skin = _skin(points, looped)
            u, v = (np.arange(nu) + 0.5) / nu, (np.arange(nv) + 0.5) / nv
            along_u, along_v = _astray(skin, at, u, np.arange(nv + 1) / nv), _astray(skin, at, np.arange(nu) / nu, v)
            if max(along_u, along_v) < size / 20000 or nu * nv >= 384 * 96:
                break
            if along_u >= along_v and nu < 384 or nv >= 96:
                nu *= 2
            else:
                nv *= 2
        faces = [BRepBuilderAPI_MakeFace(skin, 1e-6).Face()]
        if not looped:
            for z, pole, row in zip((0.0, 1.0), poles, (points[0], points[-1])):
                if not pole:
                    middle = row.mean(axis=0)
                    if np.linalg.svd(row - middle, compute_uv=False)[-1] > 1e-6 * size:
                        raise CadError(f"line {line}: this surface has an open end that isn't flat, so it can't be closed off")
                    faces.append(_face(_rim(skin, z)))
        return _sewn(faces)

    # -- moves and copies, one after another
    def carried(self, part, made):
        """The part as a list of solids: itself, and its copies."""
        out = [made]
        for word, rest, line in part["moves"]:
            if word in ("translate", "rotate", "scale"):
                pos, named = split_args(rest, KEYWORDS[word])
                v = _vector(pos, named, self.scope, (1.0, 1.0, 1.0) if word == "scale" else (0.0, 0.0, 0.0), line)
                if word == "translate":
                    out = [_placed(s, np.eye(3), np.multiply(v, MM)) for s in out]
                elif word == "rotate":
                    out = [_placed(s, _turn(v)) for s in out]
                else:
                    out = [_placed(s, np.diag(v)) for s in out]
            elif word == "array":
                pos, named = split_args(rest, KEYWORDS["array"])
                n = int(round(number(pos[0] if pos else named.get("count", "2"), self.scope, "count")))
                if named.get("around"):
                    k = "xyz".index(named["around"].lower())
                    out = [_placed(s, _turn([360.0 * i / n if a == k else 0.0 for a in range(3)])) for i in range(n) for s in out]
                else:
                    by = np.array([number(named.get(a) or "0", self.scope) for a in "xyz"]) * MM
                    out = [_placed(s, np.eye(3), by * i) for i in range(n) for s in out]
            elif word == "at":
                spots = [[number(c, self.scope, "position") * MM for c in g] for g in _groups(rest)]
                out = [_placed(s, np.eye(3), p) for p in spots for s in out]
            else:
                for a in "".join(rest.replace(",", " ").split()).lower():
                    out += [_placed(s, np.diag([-1.0 if a == b else 1.0 for b in "xyz"])) for s in out]
        return out

    def bevelled(self, made, rest, line):
        b = _bevel_options(rest, self.scope, line)
        edges = []
        for s in b["select"] or ["all"]:
            if s not in ("all", "sharp", "vertical", "horizontal", "top", "bottom", "convex", "concave"):
                self.notes.append(f"line {line}: bevel on '{s}' edges left out: the exact solid doesn't know them by name")
                continue
            edges += [e for e in _sharp_edges(made, s, b["angle"]) if not any(e.IsSame(f) for f in edges)]
        if not edges:
            return made
        wide = b["width"] * MM
        return _filleted(made, edges, wide, f"line {line}: a bevel of {wide:g} mm doesn't fit here",
                         flat=b["segments"] < 2)

    # -- all of it
    def whole(self):
        parts = [self.read_part(*p) for p in self.shape.parts]
        order = [p for p in parts if p["mode"] == "add"] + [p for p in parts if p["mode"] != "add"]
        if not order or order[0]["mode"] != "add":
            raise CadError("there is nothing to subtract from: give the shape a part that adds")
        result = None
        for p in order:
            try:
                pieces = self.carried(p, _outward(self.base(p)))
                if p["bevels"]:
                    joined = _joined("add", pieces[:1], pieces[1:]) if len(pieces) > 1 else pieces[0]
                    for rest, line in p["bevels"]:
                        joined = self.bevelled(joined, rest, line)
                    pieces = [joined]
            except CadError as why:
                text = str(why)
                raise CadError(text if "line " in text or "part '" in text else f"part '{p['name']}': {text}") from None
            self.copies[p["name"]] = pieces
            if result is None:
                result, pieces = pieces[0], pieces[1:]
                if not pieces:
                    continue
            result = _joined(p["mode"], [result], pieces)
        result = _tidied(result)
        for word, rest, line in self.shape.finish:
            if word == "bevel":
                result = self.bevelled(result, rest, line)
        return result


    def overlapping(self):
        """The first part whose copies run into each other, if there is one."""
        for name, pieces in self.copies.items():
            if len(pieces) > 1:
                apart = sum(_volume(s) for s in pieces)
                if _volume(_joined("add", pieces[:1], pieces[1:])) < apart * (1 - AGREE):
                    return name
        return None


# ---- OpenCascade, a word at a time ---------------------------------------------------------

def _face(wire):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    face = BRepBuilderAPI_MakeFace(wire, True)
    if not face.IsDone():
        raise CadError("the outline doesn't close up into a flat face")
    return face.Face()


def _edges(shape):
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS
    from OCP.TopTools import TopTools_IndexedMapOfShape
    found = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_EDGE, found)
    return [TopoDS.Edge_s(found.FindKey(k)) for k in range(1, found.Extent() + 1)]


def _flat_at(edge, heights):
    """Does the edge lie flat at one of these heights?"""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    c = BRepAdaptor_Curve(edge)
    a, b = c.FirstParameter(), c.LastParameter()
    z = [c.Value(a + (b - a) * f).Z() for f in (0, 0.3, 0.5, 0.8, 1)]
    return any(max(abs(q - h) for q in z) < 1e-6 for h in heights)


def _soften(before, after, at, kind, size):
    """A round or chamfer where one of the two runs is a curve: (before, the corner, after)."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCP.BRep import BRep_Tool
    from OCP.ChFi2d import ChFi2d_FilletAPI
    from OCP.GCPnts import GCPnts_AbscissaPoint
    from OCP.gp import gp_Dir, gp_Pln
    if kind == "round":
        tool = ChFi2d_FilletAPI(before, after, gp_Pln(_pnt(at), gp_Dir(0, 0, 1)))
        if not tool.Perform(size) or not tool.NbResults(_pnt(at)):
            raise CadError(f"a round of {size:g} mm beside a curve doesn't fit")
        soft = tool.Result(_pnt(at), before, after)
        return before, soft, after

    def trimmed(edge, from_end):
        c = BRepAdaptor_Curve(edge)
        a, b = c.FirstParameter(), c.LastParameter()
        t = GCPnts_AbscissaPoint(c, -size if from_end else size, b if from_end else a).Parameter()
        if not a < t < b:
            raise CadError(f"a chamfer of {size:g} mm beside a curve doesn't fit")
        curve = BRep_Tool.Curve_s(edge, 0.0, 1.0)
        p = c.Value(t)
        return BRepBuilderAPI_MakeEdge(curve, *((a, t) if from_end else (t, b))).Edge(), (p.X(), p.Y())
    one, p = trimmed(before, True)
    two, q = trimmed(after, False)
    return one, _segment(p, q), two


def _placed(shape, turn, by=(0.0, 0.0, 0.0)):
    """The shape turned (or scaled, or mirrored) by a 3 x 3 matrix, then moved."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_GTransform, BRepBuilderAPI_Transform
    from OCP.gp import gp_GTrsf, gp_Trsf
    m = np.asarray(turn, float)
    size = abs(np.linalg.det(m)) ** (1 / 3)
    if size < 1e-12:
        raise CadError("a scale of 0 leaves nothing")
    if np.abs(m @ m.T - np.eye(3) * size * size).max() < 1e-12 * size * size:
        t = gp_Trsf()
        t.SetValues(*(float(c) for r, d in zip(m, by) for c in (*r, d)))
        return BRepBuilderAPI_Transform(shape, t, True).Shape()
    g = gp_GTrsf()                                  # stretched more one way than another
    for r in range(3):
        for c in range(3):
            g.SetValue(r + 1, c + 1, float(m[r, c]))
        g.SetValue(r + 1, 4, float(by[r]))
    return BRepBuilderAPI_GTransform(shape, g, True).Shape()


def _wire_start(wire):
    """Where a path starts, and a point a step along the way it sets off."""
    from OCP.BRepAdaptor import BRepAdaptor_CompCurve
    from OCP.gp import gp_Pnt, gp_Vec
    c, p, way = BRepAdaptor_CompCurve(wire), gp_Pnt(), gp_Vec()
    c.D1(c.FirstParameter(), p, way)
    p = np.array([p.X(), p.Y(), p.Z()])
    return np.stack([p, p + np.array([way.X(), way.Y(), way.Z()]) / way.Magnitude()])


def _moved(wire, grow=1.0, up=0.0):
    from OCP.TopoDS import TopoDS
    return TopoDS.Wire_s(_placed(wire, np.eye(3) * grow, (0, 0, up)))


def _turn(degrees):
    """Turns about x, then y, then z, as `rotate` does them."""
    out = np.eye(3)
    for k, deg in enumerate(degrees):
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        i, j = ((1, 2), (2, 0), (0, 1))[k]
        one = np.eye(3)
        one[i, i], one[i, j], one[j, i], one[j, j] = c, -s, s, c
        out = one @ out
    return out


def _laid(shape, axis):
    if axis == "z":
        return shape
    if axis not in ("x", "y"):
        raise CadError(f"axis must be x, y or z (got {axis!r})")
    return _placed(shape, [[0, 0, 1], [0, 1, 0], [-1, 0, 0]] if axis == "x" else [[1, 0, 0], [0, 0, -1], [0, 1, 0]])


def _revolved(wire, degrees):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol
    from OCP.gp import gp_Ax1, gp_Dir
    from OCP.TopoDS import TopoDS
    face = _face(TopoDS.Wire_s(_placed(wire, [[1, 0, 0], [0, 0, -1], [0, 1, 0]])))
    axis = gp_Ax1(_pnt((0, 0, 0)), gp_Dir(0, 0, 1))
    if abs(degrees) < 359.999:
        return BRepPrimAPI_MakeRevol(face, axis, math.radians(degrees), True).Shape()
    return BRepPrimAPI_MakeRevol(face, axis, True).Shape()


def _lofted(wires, tip=None):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
    make = BRepOffsetAPI_ThruSections(True, True)
    for w in wires:
        make.AddWire(w)
    if tip:
        make.AddVertex(BRepBuilderAPI_MakeVertex(_pnt(tip)).Vertex())
    make.Build()
    if not make.IsDone():
        raise CadError("these outlines can't be joined into a solid")
    return make.Shape()


def _filleted(shape, edges, size, sorry, flat=False):
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
    from OCP.Standard import Standard_Failure
    make = BRepFilletAPI_MakeChamfer(shape) if flat else BRepFilletAPI_MakeFillet(shape)
    try:
        for e in edges:
            make.Add(size, e)
        make.Build()
        if make.IsDone():
            return make.Shape()
    except Standard_Failure:
        pass
    raise CadError(sorry)


def _sharp_edges(shape, which, angle):
    """The edges a bevel picks: where two faces meet at more than `angle` degrees."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepGProp import BRepGProp_Face
    from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCP.gp import gp_Pnt, gp_Vec
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_FORWARD
    from OCP.TopExp import TopExp, TopExp_Explorer
    from OCP.TopoDS import TopoDS
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
    sides = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, sides)
    out = []
    for k in range(1, sides.Extent() + 1):
        edge, faces = TopoDS.Edge_s(sides.FindKey(k)), [TopoDS.Face_s(f) for f in sides.FindFromIndex(k)]
        if len(faces) != 2 or faces[0].IsSame(faces[1]) or BRep_Tool.Degenerated_s(edge):
            continue
        c = BRepAdaptor_Curve(edge)
        a, b = c.FirstParameter(), c.LastParameter()
        p, along = gp_Pnt(), gp_Vec()
        c.D1((a + b) / 2, p, along)
        normals = []
        for f in faces:
            u, v = GeomAPI_ProjectPointOnSurf(p, BRep_Tool.Surface_s(f)).LowerDistanceParameters()
            n = gp_Vec()
            BRepGProp_Face(f).Normal(u, v, gp_Pnt(), n)
            normals.append(np.array([n.X(), n.Y(), n.Z()]) / (n.Magnitude() or 1.0))
        turn = math.degrees(math.acos(min(1.0, max(-1.0, float(normals[0] @ normals[1])))))
        if turn < angle:
            continue
        way = np.array([along.X(), along.Y(), along.Z()]) / (along.Magnitude() or 1.0)
        if which in ("convex", "concave"):          # which way round the first face runs the edge
            walk, run = TopExp_Explorer(faces[0], TopAbs_EDGE), 1.0
            while walk.More():
                if walk.Current().IsSame(edge):
                    run = 1.0 if walk.Current().Orientation() == TopAbs_FORWARD else -1.0
                walk.Next()
            outside = float(np.cross(normals[0], normals[1]) @ way) * run > 0
            if outside != (which == "convex"):
                continue
        if which == "vertical" and abs(way[2]) < 0.99 or which == "horizontal" and abs(way[2]) > 0.01:
            continue
        if which in ("top", "bottom") and not any(n[2] * (1 if which == "top" else -1) > 0.7 for n in normals):
            continue
        out.append(edge)
    return out


def _joined(mode, ones, others):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
    from OCP.TopTools import TopTools_ListOfShape
    if mode == "intersect" and len(others) > 1:     # what is inside any of the copies
        others = [_joined("add", others[:1], others[1:])]
    make = {"add": BRepAlgoAPI_Fuse, "subtract": BRepAlgoAPI_Cut, "intersect": BRepAlgoAPI_Common}[mode]()
    a, b = TopTools_ListOfShape(), TopTools_ListOfShape()
    for s in ones:
        a.Append(s)
    for s in others:
        b.Append(s)
    make.SetArguments(a)
    make.SetTools(b)
    make.Build()
    if not make.IsDone():
        raise CadError("the parts can't be combined as solids")
    return make.Shape()


def _tidied(shape):
    """Faces and edges that a cut or a join split for nothing put back together."""
    from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    tidy = ShapeUpgrade_UnifySameDomain(shape, True, True, False)
    tidy.Build()
    return tidy.Shape() if _volume(tidy.Shape()) > 0 else shape


def _volume(shape):
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    said = GProp_GProps()
    # the careful way, span by span: the usual call is up to 1% out when a flat face has a spline round it
    BRepGProp.VolumePropertiesGK_s(shape, said, 1e-5, False, True, False, False, False)
    return said.Mass()


def _outward(shape):
    """Turned right side out, so its volume counts as material."""
    volume = _volume(shape)
    if abs(volume) < 1e-12:
        raise CadError("it encloses no space")
    return shape.Reversed() if volume < 0 else shape


def _sewn(faces):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS
    sew = BRepBuilderAPI_Sewing(1e-4)
    for f in faces:
        sew.Add(f)
    sew.Perform()
    found = TopExp_Explorer(sew.SewedShape(), TopAbs_SHELL)
    if found.More():
        shell = TopoDS.Shell_s(found.Current())
    else:                                           # one face that is closed all by itself
        from OCP.BRep import BRep_Builder
        from OCP.TopoDS import TopoDS_Shell
        shell = TopoDS_Shell()
        BRep_Builder().MakeShell(shell)
        BRep_Builder().Add(shell, faces[0])
    return BRepBuilderAPI_MakeSolid(shell).Solid()


def _rim(skin, v):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire
    return BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(skin.VIso(v)).Edge()).Wire()


def _skin(points, looped):
    """The smooth surface through a grid of points that closes round each row (its last column
    repeats the first). `looped`: the rows close up too, like a ring's."""
    from OCP.Geom import Geom_BSplineSurface
    from OCP.TColgp import TColgp_Array2OfPnt
    from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
    points = points[:, :-1]
    poles = _round_poles(points.transpose(1, 0, 2)).transpose(1, 0, 2)
    if looped:
        poles, v_knots, v_times = _round_poles(poles[:-1]), None, None
    else:
        poles, v_knots, v_times = _open_poles(poles)
    around = len(points[0])
    if looped:
        v_knots, v_times = np.arange(len(poles) + 1) / len(poles), [1] * (len(poles) + 1)
    P = TColgp_Array2OfPnt(1, around, 1, len(poles))
    for j, row in enumerate(poles):
        for i, p in enumerate(row):
            P.SetValue(i + 1, j + 1, _pnt(p))

    def arrays(knots, times):
        K, M = TColStd_Array1OfReal(1, len(knots)), TColStd_Array1OfInteger(1, len(knots))
        for k, (t, m) in enumerate(zip(knots, times)):
            K.SetValue(k + 1, float(t))
            M.SetValue(k + 1, int(m))
        return K, M
    (ku, mu), (kv, mv) = arrays(np.arange(around + 1) / around, [1] * (around + 1)), arrays(v_knots, v_times)
    return Geom_BSplineSurface(P, ku, kv, mu, mv, 3, 3, True, looped)


def _round_poles(data):
    """Control points of the evenly spaced cubic that closes on itself and passes through data."""
    n = len(data)
    first = np.zeros(n)
    first[0], first[1], first[-1] = 4 / 6, 1 / 6, 1 / 6
    solve = np.fft.ifft(1 / np.fft.fft(first)).real         # the inverse is a loop of weights as well
    index = (np.arange(n)[:, None] - np.arange(n)[None]) % n
    poles = np.tensordot(solve[index], data, axes=1)
    return np.roll(poles, 1, axis=0)                        # OpenCascade counts from the one before


def _open_poles(data):
    """The same for rows with two ends: (control points, knots, how often each counts)."""
    m = len(data) - 1
    t = np.arange(m + 1) / m
    inner = t[2:-2]
    flat = np.concatenate([[0.0] * 4, inner, [1.0] * 4])
    A = np.zeros((m + 1, m + 1))
    for r, x in enumerate(t):                               # de Boor's recurrence, one row at a time
        span = min(int(np.searchsorted(flat, x, side="right")) - 1, m)
        basis = [1.0]
        for d in range(1, 4):
            left = [x - flat[span + 1 - k] for k in range(1, d + 1)]
            right = [flat[span + k] - x for k in range(1, d + 1)]
            carry, row = 0.0, []
            for k in range(d):
                share = basis[k] / (right[k] + left[d - 1 - k])
                row.append(carry + right[k] * share)
                carry = left[d - 1 - k] * share
            basis = row + [carry]
        A[r, span - 3:span + 1] = basis
    poles = np.linalg.solve(A, data.reshape(m + 1, -1)).reshape(data.shape)
    return poles, np.concatenate([[0.0], inner, [1.0]]), [4] + [1] * len(inner) + [4]


def _astray(skin, at, us, vs):
    """How far the skin is from the maths at these places, at most (mm)."""
    true = at(*np.meshgrid(us, vs)) * MM
    return max(math.dist(p, (q.X(), q.Y(), q.Z())) for v, row in zip(vs, true) for u, p in zip(us, row)
               for q in (skin.Value(float(u), float(v)),))


# ---- for everyone --------------------------------------------------------------------------

def volume(made):
    """The volume of a CadQuery object, in mm3."""
    return _volume(made.wrapped)


def _uncounted(ops):
    """The same lines without the counts someone set by hand to keep a mesh light. A small one
    (`segments 6`) stays: it is there to make flat sides."""
    out = []
    for word, rest, line in ops:
        if word in ("profile", "path"):
            rest, kept = _uncounted(rest), rest
            if isinstance(kept, Outline):
                rest, rest.word, rest.args = Outline(rest), kept.word, kept.args
        elif word == "repeat":
            loop = Repeat(rest)
            loop.body, rest = _uncounted(rest.body), loop
        elif word in ("surface", "revolve", "arc", "curve", "follow", "spline"):
            rest = re.sub(r"\s(?:around|along|segments|steps)\s+(\d+)(?=\s|$)",
                          lambda m: "" if int(m[1]) >= FLAT_SIDES else m[0], rest)
        out.append((word, rest, line))
    return out


def _mesh(source, values, detail):
    shape = parse(source)
    if detail is not None:
        shape.detail = (detail, 0)
    shape.parts = [(name, mode, _uncounted(ops)) for name, mode, ops in shape.parts]
    parts = [p for p in shape.build_parts(values) if not p.solid.empty]
    return csg.combine(parts, shape.finish_options(values).get("bevels"))


def solid(source, values=None, check=True):
    """A shape's text -> (a CadQuery object in mm, [notes]). `values` sets sliders first.
    `check` measures it against the mesh of the same shape."""
    cq = _kernel()
    reader = _Exact(source, values)
    from OCP.Standard import Standard_Failure
    mesh = None
    if check:                                       # first: its messages know which line is wrong
        for p in reader.shape.parts:
            reader.read_part(*p)
        agree = AGREE
        try:
            mesh = _mesh(source, values, "fine")
        except ExprError:                           # a round beside a curve only fits a coarser one; anything
            mesh, agree = _mesh(source, values, None), 3 * AGREE        # really wrong says so again here
    try:
        made = cq.Shape.cast(reader.whole())
    except Standard_Failure as why:
        raise CadError(f"OpenCascade couldn't make this as a solid ({why})") from None
    pieces = made.Solids()
    if not pieces:
        raise CadError("nothing solid is left of this shape")
    if len(pieces) == 1:
        made = pieces[0]
    else:
        reader.notes.append(f"it is {len(pieces)} separate solids")
    if not made.isValid():
        raise CadError("OpenCascade made a solid with flaws in it, so it isn't written")
    if mesh is not None:
        # a mesh's gear teeth have straight-sided flanks and flat tips, however fine its detail
        if any(getattr(rest, "word", None) == "gear" for _n, _m, ops in reader.shape.parts
               for w, rest, _l in ops if w == "profile"):
            agree = 0.02
        size = volume(made) / MM ** 3
        off = size / mesh.volume - 1
        if abs(off) > agree:                        # small round things on a big shape have few sides
            try:
                mesh = _mesh(source, values, repr(1e-5 * float(np.ptp(mesh.verts, axis=0).max())))
            except ExprError:
                pass
            off = size / mesh.volume - 1
        if abs(off) > agree:
            double = reader.overlapping()
            reader.notes.append(f"copies overlap in part '{double}': here they are one solid, but the mesh counts the "
                                "overlap twice, so the two can't be compared" if double else
                                f"the solid's volume is {abs(off) * 100:.2g}% {'more' if off > 0 else 'less'} than the mesh's: look it over")
    if any(w in ("color", "roughness", "metal") for _n, _m, ops in reader.shape.parts for w, *_ in ops):
        reader.notes.append("colours and finishes stay with the mesh")
    if reader.shape.moving() or reader.m.keyed:
        reader.notes.append(f"the shape moves with time: this is how it stands at {reader.m.now['time']:g} s")
    if reader.shape.particles:
        reader.notes.append("particles stay behind: " + ", ".join(b[0] for b in reader.shape.particles))
    return made, reader.notes


def write(source, path, values=None, title=None):
    """Write a shape as a STEP file, in mm. Returns the notes."""
    made, notes = solid(source, values)
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.Interface import Interface_Static
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
    writer = STEPControl_Writer()
    name = (title or os.path.splitext(os.path.basename(os.fspath(path)))[0]).encode("ascii", "replace").decode()
    Interface_Static.SetCVal_s("write.step.product.name", name)
    writer.Transfer(made.wrapped, STEPControl_AsIs)
    if writer.Write(os.fspath(path)) != IFSelect_RetDone:
        raise CadError(f"couldn't write {path}")
    return notes
