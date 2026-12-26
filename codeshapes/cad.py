"""Reading a shape the way CAD needs it, for the writers that turn one into a solid.

A mesh only wants points. CAD wants to know what they came from: which numbers are lengths,
which curves are really arcs or straight lines, where each corner is rounded, what goes where.
`_Reader` works that out and writes nothing. Two writers build on it:

    partdown.py    a text CAD format, with the sliders still live
    step.py        an exact solid (OpenCascade, through CadQuery), and STEP files
"""

from __future__ import annotations

import ast
import copy
import math
import random

import numpy as np

from . import solids
from .expr import ExprError, evaluate, number
from .language import KEYWORDS, _groups, follow_call, parse, repeat_header, split_args

MM = 1000.0


class CadError(ExprError):
    """Something in the shape that a solid modeller can't make."""


class _NotLive(Exception):
    """Maths the other side has no word for, so it can't follow a slider."""


# ---- maths ------------------------------------------------------------------------------

def _num(value):
    return ast.Constant(float(value))


def _call(name, *args):
    return ast.Call(ast.Name(name), list(args), [])


def _op(a, kind, b):
    return ast.BinOp(a, kind(), b)


class _Maths:
    """The shape's sliders and lets, and how its maths is said in Partdown."""

    def __init__(self, shape, values=None, fixed=()):
        self.shape = shape
        self.now = shape.values(values)
        self.fixed = {n: self.now[n] for n in fixed}    # sliders written as today's number
        # a CAD part is the shape at one moment: the clock, and the sliders the animation
        # has keys for, are written as the numbers they are then
        self.keyed = [n for n, _s, _l in (shape.animation or {}).get("keys", ()) if not values or n not in values]
        self.fixed.update({n: self.now[n] for n in ("time", "frame", "loop")})
        self.fixed.update({n: self.now[n] for n in self.keyed})
        self.scopes = [self.now]
        dice = random.Random(7)
        for _ in range(60):                     # a few other slider settings, to test guesses on
            if len(self.scopes) >= 5 or not shape.params:
                break
            pick = {n: self.fixed.get(n, dice.uniform(lo, hi)) for n, _d, lo, hi in shape.params}
            try:
                self.scopes.append(shape.values(pick))
            except ExprError:
                continue
        self.dims = {}                          # name -> 1 (a length), 0 (a share, count or angle)
        self.names = {}                         # name -> what it is called in Partdown
        self.counts = set()
        self.used = set()
        self.exprs = []
        self.lets = {}
        self.frozen_lets = set()
        for name, source, _line in shape.lets:
            try:
                self.lets[name] = self.tree(source)
            except _NotLive:
                self.frozen_lets.add(name)

    # -- reading
    def tree(self, text, bind=None):
        """The expression with every def written out, and only words Partdown knows."""
        node = ast.parse(str(text).strip(), mode="eval").body
        return self._plain(node, bind or {}, 0)

    def _plain(self, node, bind, depth):
        if depth > 40:
            raise _NotLive("a def that calls itself")
        again = lambda n: self._plain(n, bind, depth)
        if isinstance(node, ast.Constant):
            return _num(node.value)
        if isinstance(node, ast.Name):
            if node.id in bind:
                return copy.deepcopy(bind[node.id])
            if node.id == "e":
                return _num(math.e)
            if node.id in self.fixed:
                return _num(self.fixed[node.id])
            return ast.Name(node.id)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            inner = again(node.operand)
            if isinstance(node.op, ast.UAdd):
                return inner
            return _num(-inner.value) if isinstance(inner, ast.Constant) else ast.UnaryOp(ast.USub(), inner)
        if isinstance(node, ast.BinOp):
            a, b = again(node.left), again(node.right)
            if isinstance(node.op, ast.FloorDiv):
                return _call("floor", _op(a, ast.Div, b))
            if isinstance(node.op, ast.Mod):
                return _op(a, ast.Sub, _op(copy.deepcopy(b), ast.Mult, _call("floor", _op(copy.deepcopy(a), ast.Div, b))))
            if isinstance(node.op, ast.Pow):
                return self._power(a, b)
            return ast.BinOp(a, node.op, b)
        if isinstance(node, ast.Tuple):
            return ast.Tuple([again(e) for e in node.elts])
        if isinstance(node, ast.Subscript):
            whole = again(node.value)
            if isinstance(whole, ast.Tuple):
                return whole.elts[node.slice.value]
            raise _NotLive("a point picked apart")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name, args = node.func.id, [again(a) for a in node.args]
            if name in self.shape.defs:
                inputs, body, _text, _line = self.shape.defs[name]
                if len(inputs) != len(args):
                    raise CadError(f"{name} takes {len(inputs)} inputs, got {len(args)}")
                return self._plain(body, dict(zip(inputs, args)), depth + 1)
            return self._function(name, args)
        raise _NotLive("a condition")

    def _power(self, a, b):
        n = b.value if isinstance(b, ast.Constant) else None
        if n == 0.5:
            return _call("sqrt", a)
        if n is not None and n == int(n) and 1 <= abs(n) <= 4:
            out = a
            for _ in range(int(abs(n)) - 1):
                out = _op(out, ast.Mult, copy.deepcopy(a))
            return out if n > 0 else _op(_num(1), ast.Div, out)
        raise _NotLive("a power")

    def _function(self, name, a):
        c = copy.deepcopy
        if name in ("sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sqrt", "abs", "floor", "ceil",
                    "round", "min", "max"):
            return _call(name, *a)
        if name == "pow":
            return self._power(*a)
        if name == "hypot":
            return _call("sqrt", _op(_op(a[0], ast.Mult, c(a[0])), ast.Add, _op(a[1], ast.Mult, c(a[1]))))
        if name == "mod":
            return _op(a[0], ast.Sub, _op(a[1], ast.Mult, _call("floor", _op(c(a[0]), ast.Div, c(a[1])))))
        if name == "clamp":
            lo, hi = a[1] if len(a) > 1 else _num(0), a[2] if len(a) > 2 else _num(1)
            return _call("min", _call("max", a[0], lo), hi)
        if name in ("mix", "lerp"):
            return _op(a[0], ast.Add, _op(_op(a[1], ast.Sub, c(a[0])), ast.Mult, a[2]))
        if name == "fract":
            return _op(a[0], ast.Sub, _call("floor", c(a[0])))
        if name == "radians":
            return _op(_op(a[0], ast.Div, _num(180)), ast.Mult, ast.Name("pi"))
        if name == "degrees":
            return _op(_op(a[0], ast.Div, ast.Name("pi")), ast.Mult, _num(180))
        raise _NotLive(f"{name}()")

    # -- which numbers are lengths
    def dim(self, node, want=None, guess=False):
        """What power of a length this is, or None while that isn't known. `want` is pushed
        down into it; each number and name it settles is remembered."""
        d = self._dim(node, want, guess)
        if want is not None and d is not None and abs(d - want) > 1e-9:
            raise CadError("a length is used as a plain number")
        return d if d is not None else want

    def _dim(self, node, want, guess):
        if isinstance(node, ast.Constant):
            if want is not None:
                node.d = want
            return getattr(node, "d", None)
        if isinstance(node, ast.Name):
            if node.id in ("pi", "tau"):
                return 0
            have = self.dims.get(node.id)
            if have is None and want is not None and node.id not in self.locals:
                self.dims[node.id] = want
                self.changed = True
            return 0 if node.id in self.locals else self.dims.get(node.id)
        if isinstance(node, ast.UnaryOp):
            return self.dim(node.operand, want, guess)
        if isinstance(node, ast.BinOp):
            a, b = node.left, node.right
            if isinstance(node.op, (ast.Add, ast.Sub)):
                return self._same([a, b], want, guess)
            sign = 1 if isinstance(node.op, ast.Mult) else -1
            da, db = self.dim(a, None, guess), self.dim(b, None, guess)
            if want is not None:
                if da is None and db is not None:
                    da = self.dim(a, want - sign * db, guess)
                elif db is None and da is not None:
                    db = self.dim(b, (want - da) * sign, guess)
                elif da is None and db is None and guess:
                    ca, cb = isinstance(a, ast.Constant), isinstance(b, ast.Constant)
                    if cb or not ca:
                        db = self.dim(b, 0, guess)
                        da = self.dim(a, want, guess)
                    else:
                        da = self.dim(a, 0, guess)
                        db = self.dim(b, want * sign, guess)
            elif guess:
                da = self.dim(a, 0, guess) if da is None else da
                db = self.dim(b, 0, guess) if db is None else db
            return None if da is None or db is None else da + sign * db
        if isinstance(node, ast.Call):
            name = node.func.id
            if name in ("sin", "cos", "tan", "asin", "acos", "atan"):
                self.dim(node.args[0], 0, guess)
                return 0
            if name == "atan2":
                self._same(node.args, None, guess)
                return 0
            if name == "sqrt":
                d = self.dim(node.args[0], None if want is None else want * 2, guess)
                return None if d is None else d / 2
            if name in ("floor", "ceil", "round"):
                return self.dim(node.args[0], 0, guess)
            return self._same(node.args, want, guess)
        raise _NotLive(type(node).__name__)

    def _same(self, nodes, want, guess):
        known = [d for d in (self.dim(n) for n in nodes) if d is not None]
        d = want if want is not None else (known[0] if known else None)
        if d is None and guess:
            d = 0
        if d is not None:
            for n in nodes:
                self.dim(n, d, guess)
        return d

    locals = frozenset({"i_", "u_", "v_"})

    def settle(self):
        """Work out every name's unit from all the maths there is."""
        for name in self.counts:
            self.dims[name] = 0
        jobs = list(self.exprs)

        def sweep(guess):
            self.changed = False
            for tree, want in jobs:
                self.dim(tree, want, guess)
            for name, tree in self.lets.items():
                d = self.dim(tree, self.dims.get(name), guess and name in self.dims)
                if d is not None and self.dims.get(name) is None:
                    self.dims[name] = d
                    self.changed = True
            return self.changed
        while sweep(False):
            pass
        for name, default, lo, hi in self.shape.params:      # whole numbers above 2 are rarely metres
            if self.dims.get(name) is None and min(default, hi) >= 2 and default == int(default):
                self.dims[name] = 0
                while sweep(False):
                    pass
        while sweep(True):
            pass
        for name, _d, _lo, _hi in self.shape.params:
            self.dims.setdefault(name, 0)
        for name in self.lets:
            self.dim(self.lets[name], self.dims.setdefault(name, 0), True)

    def plain_metres(self):
        """The fallback: every slider a plain number, still in metres."""
        self.dims = {n: 0 for n, *_ in self.shape.params}
        self.dims.update({n: 0 for n in self.lets})
        for tree in [t for t, _w in self.exprs] + list(self.lets.values()):
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant):
                    node.d = 0

    def units_hold(self):
        """Do the scaled expressions really give the same sizes, wherever the sliders are?"""
        for tree, want in self.exprs + [(t, self.dims[n]) for n, t in self.lets.items()]:
            for scope in self.scopes:
                names = dict(scope, i_=3.0, u_=0.3, v_=0.6)
                big = {k: v * MM ** self.dims.get(k, 0) if isinstance(v, float) else v for k, v in names.items()}
                scaled = copy.deepcopy(tree)
                for node in ast.walk(scaled):
                    if isinstance(node, ast.Constant):
                        node.value = node.value * MM ** (getattr(node, "d", 0) or 0)
                try:
                    a, b = float(evaluate(ast.unparse(tree), names)), float(evaluate(ast.unparse(scaled), big))
                except (ExprError, ValueError):
                    continue
                want_d = want or 0
                if abs(b - a * MM ** want_d) > 1e-6 * max(1.0, abs(b)):
                    return False
        return True


def _digits(value):
    text = f"{value:.9g}"
    if "e" in text:
        text = f"{value:.12f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


# ---- values that may or may not follow the sliders -----------------------------------------

class _Value:
    """A number in the shape: its tree if Partdown can say it, and what it is today."""
    __slots__ = ("tree", "text", "bind", "dim")

    def __init__(self, tree, text, bind, dim):
        self.tree, self.text, self.bind, self.dim = tree, text, bind, dim


class _Reader:
    """A shape read part by part: outlines as pieces, moves and copies as maths."""

    maths = _Maths
    live = True             # False: only today's numbers are wanted, so nothing is kept as a formula

    def __init__(self, source, values=None, fixed=()):
        self.source = source
        self.shape = parse(source)
        self.m = self.maths(self.shape, values, fixed)
        if not self.live:
            self.m.scopes = [self.m.now]
        self.notes = []
        self.frozen = set()

    # -- numbers
    def value(self, text, dim=1, bind=None):
        """Remember an expression; it is written later, once every unit is known."""
        bind = bind or {}
        try:
            tree = self.m.tree(text, bind)
            if any(isinstance(n, ast.Name) and n.id in self.m.frozen_lets for n in ast.walk(tree)):
                raise _NotLive("noise")
            self.m.exprs.append((tree, dim))
        except _NotLive as why:
            self.freeze(text, str(why))
            tree = None
        return _Value(tree, str(text), bind, dim)

    def freeze(self, text, why):
        used = self.sliders_in(text)
        if used:
            self.frozen |= used

    def sliders_in(self, text):
        """Which sliders an expression listens to, through lets and defs."""
        todo, seen, out = [text], set(), set()
        while todo:
            for node in ast.walk(ast.parse(str(todo.pop()).strip(), mode="eval")):
                if isinstance(node, ast.Name) and node.id not in seen:
                    seen.add(node.id)
                    if node.id in {n for n, *_ in self.shape.params}:
                        out.add(node.id)
                    todo += [s for n, s, _l in self.shape.lets if n == node.id]
                    if node.id in self.shape.defs:
                        todo.append(self.shape.defs[node.id][2])
        return out

    def now(self, v, scope=None):
        text = v.text if isinstance(v, _Value) else str(v)
        bind = v.bind if isinstance(v, _Value) else {}
        names = dict(scope or self.m.now)
        names.update({k: float(evaluate(ast.unparse(b), names)) for k, b in bind.items()
                      if not any(isinstance(n, ast.Name) and n.id in _Maths.locals for n in ast.walk(b))})
        return number(text, names)

    def always(self, test):
        """Is this true at every slider setting we try? (Errors at odd settings don't count.)"""
        for scope in self.m.scopes:
            try:
                if not test(scope):
                    return False
            except ExprError:
                if scope is self.m.now:
                    raise
        return True

    # -- outlines ----------------------------------------------------------------------
    def outline(self, ops, scale="1"):
        """A profile as pieces: [("line", x, y, corner) | ("arc", …) | ("spline", points)]."""
        out = {"pieces": [], "closed": False, "loop": None, "shell": None}
        word, args = getattr(ops, "word", None), getattr(ops, "args", None)
        ops = [o for o in ops if o[0] != "keep"]
        body = [o for o in ops if o[0] != "close"]
        grow = (lambda t: t) if scale == "1" else (lambda t: f"({t}) * ({scale})")
        if word == "circle":
            out["circle"] = tuple(self.value(grow(t)) for t in (args[0][0], args[1], args[2]))
        if word == "gear":                      # the CAD side draws its own, on the same curve
            (teeth, module), x, y, named = args
            self.count_sliders(teeth)
            play = self.value(grow(named["backlash"])) if named.get("backlash") else None
            out["gear"] = (self.value(teeth, 0), *(self.value(grow(t)) for t in (module, x, y)), play)
            return out
        if self.live and len(body) == 1 and body[0][0] == "repeat" and all(o[0] in ("move", "line") for o in body[0][1].body):
            loop = self.loop(body[0], grow)
            if loop:
                return dict(out, loop=loop, closed=any(o[0] == "close" for o in ops))


        def run(ops, bind):
            for word, rest, line in ops:
                if word == "repeat":
                    var, count = repeat_header(rest, line)
                    times = int(round(number(count, self.m.now)))
                    self.freeze(count, "repeat")
                    for i in range(times):
                        run(rest.body, dict(bind, **{var: _num(i)}))
                    continue
                if word == "close":
                    out["closed"] = True
                    continue
                pos, named = split_args(rest, KEYWORDS.get(word, ()))
                val = lambda text, dim=1: self.value(grow(text) if dim == 1 else text, dim, bind)
                if word == "shell":
                    out["shell"] = val(pos[0] if pos else named["thickness"])
                elif word in ("move", "line"):
                    corner = next(((k, val(named[k])) for k in ("round", "chamfer") if named.get(k)), None)
                    out["pieces"].append(("line", val(pos[0]), val(pos[1]), corner))
                elif word == "arc":
                    turn = str(named.get("clockwise", "")).lower() in ("1", "true", "yes")
                    out["pieces"].append(("arc", val(pos[0]), val(pos[1]), val(named["radius"]), turn))
                elif word == "spline":
                    pts = [tuple(g) for g in _groups(rest.split(" steps")[0].split(" as ")[0])]
                    self.through(out, pts, val, bind)
                elif word in ("curve", "follow"):
                    if word == "follow":
                        call = follow_call(pos, named, line)
                        xt, yt = f"({call})[0]", f"({call})[1]"
                    else:
                        xt, yt = named["x"], named["y"]
                    self.curve(out, grow(xt), grow(yt), bind)
        run(ops, {})
        return out

    def through(self, out, pts, val, bind):
        """Code Shapes' own spline, held by extra points between the given ones. Each is a mix
        of its neighbours in today's proportions, so it still moves with the sliders."""
        names = dict(self.m.now, **{k: b.value for k, b in bind.items()})
        given = [tuple(val(c) for c in p) for p in pts]
        if out["pieces"]:                       # it carries on from wherever the outline is
            last = out["pieces"][-1]
            end = last[1][-1] if last[0] == "spline" else last[1:3] if last[0] in ("line", "arc", "through") else None
            if end is None:
                end = [self.value(v.text, 1, dict(v.bind, u_=_num(1), t=_num(1))) for v in last[1:3]] if last[0] == "curve" \
                    else [self.value(repr(float(c)), 1) for c in last[1][-1]]
            given = [tuple(end)] + given
        else:
            out["pieces"].append(("line", *given[0], None))
        P = solids.spline_controls([[self.now(x), self.now(y)] for x, y in given])
        n, points = len(given), []
        for k in range(n - 1):
            for u in (0.25, 0.5, 0.75):
                w = _span_weights(P[k:k + 4], u)
                mix = {}                        # the mirrored points at the ends are 2a - b
                for j, share in zip(range(k - 1, k + 3), w):
                    for at, times in ((j, 1),) if 0 <= j < n else ((0, 2), (1, -1)) if j < 0 else ((n - 1, 2), (n - 2, -1)):
                        mix[at] = mix.get(at, 0) + share * times
                points.append(tuple(self.mixed([(given[at][c], round(share, 5)) for at, share in sorted(mix.items())], u)
                                    for c in (0, 1)))
            points.append(given[k + 1])
        out["pieces"].append(("spline", points))

    def mixed(self, parts, _u):
        """A weighted mix of values. The shares add up to 1, so the first is written as what's left."""
        same = parts[0][0].text
        if all(v.text == same for v, _s in parts):
            return parts[0][0]
        now = [(self.now(v), s) for v, s in parts]
        if any(v.tree is None for v, _s in parts):
            return self.value(repr(sum(a * s for a, s in now)), 1)
        left = 1 - sum(s for _v, s in parts[1:])
        groups = {}
        for (v, s) in [(parts[0][0], left)] + parts[1:]:
            groups.setdefault(ast.unparse(v.tree), [v, 0.0])[1] += s
        tree = None
        for v, s in groups.values():
            s = round(s, 5)
            if s:
                term = _op(_num(s), ast.Mult, copy.deepcopy(v.tree))
                for n in ast.walk(term):
                    if hasattr(n, "d"):
                        del n.d
                tree = term if tree is None else _op(tree, ast.Add, term)
        text = " + ".join(f"({s!r}) * ({v.text})" for v, s in groups.values())
        self.m.exprs.append((tree, 1))
        return _Value(tree, text, {k: b for v, _s in groups.values() for k, b in v.bind.items()}, 1)

    def count_sliders(self, text):
        self.m.counts |= {n.id for n in ast.walk(ast.parse(text, mode="eval"))
                          if isinstance(n, ast.Name) and n.id in {p[0] for p in self.shape.params}}

    def loop(self, op, grow):
        """`repeat k n` around a whole outline: one list worked out from the count, so the
        count slider keeps working (a gear's teeth)."""
        _w, rest, line = op
        var, count = repeat_header(rest, line)
        k = len(rest.body)
        turn = self.m.tree("i_") if k == 1 else self.m.tree(f"floor(i_ / {k})")
        rows, corners = [], []
        try:
            for _word, line_rest, _l in rest.body:
                pos, named = split_args(line_rest, KEYWORDS["line"])
                if named.get("chamfer"):
                    return None
                self.m.tree(pos[0], {var: turn}), self.m.tree(pos[1], {var: turn})
                rows.append(tuple(self.value(grow(p), 1, {var: turn}) for p in pos))
                corners.append(self.value(grow(named["round"]), 1, {var: turn}) if named.get("round") else None)
            total = self.value(count, 0)
        except _NotLive:
            return None
        self.count_sliders(count)
        return {"rows": rows, "corners": corners if any(corners) else None, "count": total, "per": k}

    def curve(self, out, xt, yt, bind):
        """A run of maths: an arc or a line if that is what it is, else a smooth curve."""
        t = np.linspace(0, 1, 33)

        def sampled(scope):
            names = dict(scope, t=t)
            names.update({k: b.value for k, b in bind.items()})
            return np.stack([np.broadcast_to(np.asarray(evaluate(s, names), float), t.shape) for s in (xt, yt)], -1)

        def straight(p):
            d = p[-1] - p[0]
            size = np.ptp(p, axis=0).max() or 1.0
            n = np.linalg.norm(d)
            return n > 1e-9 and np.abs((p - p[0]) @ np.array([-d[1], d[0]]) / n).max() < 1e-7 * size

        def fitted(p):                          # the circle through three of them, if all lie on it
            a, b, c = p[0], p[11], p[22]
            m = 2 * np.array([b - a, c - a])
            if abs(np.linalg.det(m)) < 1e-14:
                return False
            mid = np.linalg.solve(m, [b @ b - a @ a, c @ c - a @ a])
            r = np.linalg.norm(p - mid, axis=1)
            return np.ptp(r) < 1e-6 * r.mean()
        at = lambda f: tuple(self.value(s, 1, dict(bind, t=_num(f))) for s in (xt, yt))
        here = sampled(self.m.now)
        prev = out["pieces"]
        if not prev or prev[-1][0] == "line" and math.dist([self.now(v) for v in prev[-1][1:3]], here[0]) > 1e-7 \
                or prev and prev[-1][0] == "curve":
            if not prev or prev[-1][0] == "line":
                prev.append(("line", *at(0.0), None))
        if self.always(lambda s: straight(sampled(s))):
            prev.append(("line", *at(1.0), None))
        elif self.always(lambda s: fitted(sampled(s))):
            stops = (0.5, 1.0) if np.linalg.norm(here[-1] - here[0]) < 1e-9 + 0.2 * np.ptp(here, axis=0).max() else (1.0,)
            for k, stop in enumerate(stops):
                prev.append(("through", *at(stop), *at((k + 0.5) / len(stops))))
        else:
            whole = np.linalg.norm(here[-1] - here[0]) < 1e-7 and len(prev) == 1
            steps = self.enough(lambda tt: self._sample(xt, yt, bind, tt), whole)
            live = self.live
            try:
                self.m.tree(xt, dict(bind, t=ast.Name("u_"))), self.m.tree(yt, dict(bind, t=ast.Name("u_")))
            except _NotLive:
                live = False
                self.freeze(xt, "curve"), self.freeze(yt, "curve")
            if live:
                u = ast.Name("u_")
                prev.append(("curve", self.value(xt, 1, dict(bind, t=u)), self.value(yt, 1, dict(bind, t=u)), steps, whole))
            else:
                last = steps - 1 if whole else steps
                pts = self._sample(xt, yt, bind, np.arange(0 if whole else 1, last + 1) / steps)
                prev.append(("fixed", pts, whole))

    def _sample(self, xt, yt, bind, tt):
        names = dict(self.m.now, t=tt)
        names.update({k: b.value for k, b in bind.items()})
        return np.stack([np.broadcast_to(np.asarray(evaluate(s, names), float), tt.shape) for s in (xt, yt)], -1)

    @staticmethod
    def enough(sample, whole):
        """How many points a smooth curve needs to stay within a 5,000th of its size."""
        fine = np.linspace(0, 1, 513)
        true = sample(fine)
        size = np.ptp(true, axis=0).max() or 1.0
        for n in (8, 12, 16, 24, 32, 48):
            pts = sample(np.linspace(0, 1, n + 1))
            if np.abs(_cubic(pts, fine, whole) - true).max() < size / 5000:
                return n
        return 64

    def without_repeats(self, ps):
        """`close` after coming back to the start leaves the same corner twice."""
        spot = lambda p: (self.now(p[1]), self.now(p[2]))
        out = [ps[0]]
        for p in ps[1:]:
            if math.dist(spot(p), spot(out[-1])) > 1e-9:
                out.append(p)
        if len(out) > 1 and math.dist(spot(out[0]), spot(out[-1])) < 1e-9:
            out.pop()
        return out

    def cornered(self, o):
        """Rounds and chamfers beside curves, or chamfers anywhere: work their points out."""
        ps = o["pieces"]
        if o["loop"] or not any(p[0] == "line" and p[3] for p in ps) or \
                all(p[0] == "line" for p in ps) and not any(p[3] and p[3][0] == "chamfer" for p in ps):
            return
        if all(p[0] == "line" for p in ps):
            ps = self.without_repeats(ps)
        out, n = [], len(ps)
        for i, p in enumerate(ps):
            if p[0] != "line" or not p[3]:
                out.append(p)
                continue
            before, after = ps[i - 1], ps[(i + 1) % n]
            if after[0] != "line" or before[0] not in ("line", "spline") or i and before[0] == "spline":
                o.setdefault("later", []).append((len(out), p[3]))      # its edge, once it is solid
                out.append(("line", p[1], p[2], None))
                continue
            size = p[3][1]
            unit_in, unit_out = self.heading(before, p), self.heading(p, after)
            x, y, s = p[1].text, p[2].text, size.text
            if p[3][0] == "chamfer":
                back = s
            else:
                dot = f"(({unit_in[0]}) * ({unit_out[0]}) + ({unit_in[1]}) * ({unit_out[1]}))"
                square = self.always(lambda sc: abs(number(dot, sc)) < 1e-9)
                back = s if square else f"({s}) * sqrt((1 - {dot}) / (1 + {dot}))"
            v = lambda t: self.value(t, 1, p[1].bind)
            first = (v(f"({x}) - ({unit_in[0]}) * ({back})"), v(f"({y}) - ({unit_in[1]}) * ({back})"))
            then = (v(f"({x}) + ({unit_out[0]}) * ({back})"), v(f"({y}) + ({unit_out[1]}) * ({back})"))
            out.append(("line", *first, None))
            if p[3][0] == "chamfer":
                out.append(("line", *then, None))
            else:
                a, b = [number(t, self.m.now) for t in unit_in], [number(t, self.m.now) for t in unit_out]
                out.append(("arc", *then, size, a[0] * b[1] - a[1] * b[0] < 0))
        o["pieces"] = out

    def heading(self, p, q):
        """The direction from one corner to the next, as maths: plain -1, 0 or 1 along an axis."""
        dx, dy = f"(({q[1].text}) - ({p[1].text}))", f"(({q[2].text}) - ({p[2].text}))"
        for flat, along, order in ((dy, dx, 0), (dx, dy, 1)):
            if self.always(lambda s: abs(number(flat, s)) < 1e-12):
                sign = "1" if number(along, self.m.now) > 0 else "-1"
                return (sign, "0") if order == 0 else ("0", sign)
        length = f"sqrt({dx} * {dx} + {dy} * {dy})"
        return f"{dx} / {length}", f"{dy} / {length}"

    # -- parts ------------------------------------------------------------------------
    def read_part(self, name, mode, ops):
        """What the part is before anything is written: one solid, its moves and its copies."""
        part = {"name": name, "mode": mode, "base": None, "moves": [], "bevels": [], "color": None}
        profiles, path = [], None
        for word, rest, line in ops:
            if word == "profile":
                profiles.append(rest)
            elif word == "path":
                path = rest
            elif word in ("revolve", "extrude", "loft", "sweep", "surface"):
                part["base"] = (word, rest, line, profiles, path)
                profiles, path = [], None
            elif word in ("translate", "rotate", "scale", "array", "at", "mirror"):
                part["moves"].append((word, rest, line))
            elif word == "bevel":
                part["bevels"].append((rest, line))
            elif word == "color":
                part["color"] = rest
            elif word in ("displace", "relax", "drape"):
                raise CadError(f"line {line}: `{word}` moves the skin of a mesh, which a CAD solid doesn't have. "
                                    f"Part '{name}' stays a mesh: use `codeshapes build` for it")
            elif word == "scatter":
                raise CadError(f"line {line}: `scatter` spreads copies over a mesh's surface, which isn't translated yet. "
                                    f"Part '{name}' stays a mesh: use `codeshapes build` for it")
        if part["base"] is None:
            raise CadError(f"part '{name}' never becomes a solid")
        return part

    def vector(self, rest, word, default):
        pos, named = split_args(rest, KEYWORDS[word])
        if len(pos) == 1:
            return pos * 3
        return list(pos) if pos else [named.get(k) or default for k in "xyz"]

    def prepare(self, part):
        """Work out where the part goes, and which copies there are, still as maths."""
        turn = [["1", "0", "0"], ["0", "1", "0"], ["0", "0", "1"]]
        at, scale, copies = ["0", "0", "0"], "1", []
        for word, rest, line in part["moves"]:
            if word == "translate":
                by = self.vector(rest, word, "0")
                if any(c[0] == "around" or c[0] == "mirror" for c in copies):
                    raise CadError(f"line {line}: move the part before it is spun or mirrored, not after")
                at = [f"({a}) + ({b})" if b != "0" else a for a, b in zip(at, by)]
            elif word in ("rotate", "scale") and copies:
                raise CadError(f"line {line}: {word} the part before it is copied, not after")
            elif word == "scale":
                by = self.vector(rest, word, "1")
                if len(set(by)) > 1:
                    raise CadError(f"line {line}: a scale that differs by direction isn't translated yet")
                scale = by[0] if scale == "1" else f"({scale}) * ({by[0]})"
                at = [f"({a}) * ({by[0]})" if a != "0" else a for a in at]
            elif word == "rotate":
                for axis, deg in enumerate(self.vector(rest, word, "0")):
                    if deg == "0" or self.always(lambda s: abs(number(deg, s)) < 1e-12):
                        continue
                    c, s = f"cos(({deg}) / 180 * pi)", f"sin(({deg}) / 180 * pi)"
                    i, j = ((1, 2), (2, 0), (0, 1))[axis]
                    for col in [[turn[r][k] for r in range(3)] for k in range(3)] and range(3):
                        a, b = turn[i][col], turn[j][col]
                        turn[i][col], turn[j][col] = f"({a}) * {c} - ({b}) * {s}", f"({a}) * {s} + ({b}) * {c}"
                    a, b = at[i], at[j]
                    at[i], at[j] = f"({a}) * {c} - ({b}) * {s}", f"({a}) * {s} + ({b}) * {c}"
            elif word == "array":
                pos, named = split_args(rest, KEYWORDS["array"])
                count = pos[0] if pos else named.get("count", "2")
                self.count_sliders(count)
                if named.get("around"):
                    copies.append(("around", self.value(count, 0), named["around"].lower()))
                else:
                    copies.append(("row", self.value(count, 0), [named.get(k) or "0" for k in "xyz"], count))
            elif word == "at":
                copies.append(("at", [list(g) for g in _groups(rest)]))
            elif word == "mirror":
                copies.append(("mirror", "".join(rest.replace(",", " ").split()).lower()))
        part.update(turn=turn, at=at, scale=scale, copies=copies)
        word, rest, line, profiles, path = part["base"]
        pos, named = split_args(rest, KEYWORDS[word])
        axis = str(named.get("axis", "z")).lower().lstrip("+")
        if axis != "z":                         # the solid is built up z, then laid over
            lay = {"x": ((0, 0, 1), (0, 1, 0), (-1, 0, 0)), "y": ((1, 0, 0), (0, 0, -1), (0, 1, 0))}[axis]
            part["turn"] = [[" + ".join(f"({turn[r][k]}) * {lay[k][c]}" for k in range(3)) for c in range(3)] for r in range(3)]
        part["square"] = self.always(lambda s: all(
            abs(number(part["turn"][r][c], s) - (r == c)) < 1e-9 for r in range(3) for c in range(3)))
        part["pos"], part["named"], part["word"], part["line"] = pos, named, word, line
        grow = lambda t: t if scale == "1" else f"({t}) * ({scale})"
        part["grow"] = grow
        if word == "surface":
            return
        part["outlines"] = [self.outline(p, scale) for p in profiles]
        if not part["outlines"]:
            raise CadError(f"line {line}: {word} needs a profile above it")
        for o in part["outlines"]:
            self.cornered(o)
        if word == "revolve" and part["outlines"][0]["loop"] is None:
            self.maybe_cylinder(part)
        part["deps"] = {}
        v = self.value
        if part["word"] == "extrude":
            depth = part.get("depth") or grow(pos[0] if pos else named.get("depth", "1"))
            part["deep"] = v(depth)
            part["flip"] = self.now(part["deep"]) < 0
            part["high"] = v(f"-({depth})") if part["flip"] else part["deep"]
            base = depth if part["flip"] else "0"
            part["bottom"] = [f"({a}) + ({part['turn'][k][2]}) * ({base})" if base != "0" else a for k, a in enumerate(part["at"])]
            part["top"] = [f"({a}) + ({part['turn'][k][2]}) * ({'0' if part['flip'] else depth})" for k, a in enumerate(part["at"])]
            part["round"] = v(grow(named["round"])) if named.get("round") else None
            part["taper"] = v(named["taper"], 0) if named.get("taper") else None
        elif word == "revolve":
            part["angle"] = named.get("degrees") or named.get("angle")
            if part["angle"]:
                part["angle"] = v(f"-({part['angle']})", 0)      # Partdown turns the other way
        first = None                            # a list of places starts from the first of them
        for k, c in enumerate(copies):
            if c[0] == "at" and not (part["word"] == "extrude" and part["square"] and k == 0):
                first = c[1][0]
        shift = lambda p: [v(f"({a}) + ({b})" if first else a) for a, b in zip(p, first or "000")]
        for key in ("at", "bottom", "top"):
            if key in part:
                part[key + "_v"] = shift(part[key])
        part["turn_v"] = [[v(t, 0) for t in row] for row in part["turn"]]
        part["minus_y"] = [v(f"-({part['turn'][r][1]})", 0) for r in range(3)]
        done = []
        for c in copies:
            if c[0] == "row":
                n = c[3]
                ends = [v(f"({s}) * (({n}) - 1)") for s in c[2]]
                done.append(("row", c[1], [v(s) for s in c[2]], ends,
                             self.always(lambda sc: abs(number(c[2][2], sc)) < 1e-12)))
            elif c[0] == "at":
                rel = [[f"({a}) - ({b})" for a, b in zip(g, c[1][0])] for g in c[1]]
                flat = self.always(lambda sc: all(abs(number(g[2], sc)) < 1e-12 for g in c[1]))
                done.append(("at", [[v(t) for t in g] for g in c[1]], [[v(t) for t in g] for g in rel], flat))
            else:
                done.append(c)
        part["copies_v"] = done

    def maybe_cylinder(self, part):
        """A plain box of a profile against the axis, spun: that is a rod or a drilled hole."""
        o, named = part["outlines"][0], part["named"]
        ps = [p for p in o["pieces"]]
        if len(ps) == 5 and ps[-1][0] == "line":
            ps = self.without_repeats(ps) if all(p[0] == "line" for p in ps) else ps
        if len(ps) != 4 or any(p[0] != "line" or p[3] for p in ps) or named.get("degrees") or named.get("angle"):
            return
        near = lambda a, b, s: abs(self.now(a, s) - self.now(b, s)) < 1e-12
        zero = lambda a, s: abs(self.now(a, s)) < 1e-12
        a, b, c, d = ps
        if self.always(lambda s: zero(a[1], s) and zero(d[1], s) and near(a[2], b[2], s) and near(c[2], d[2], s)
                       and near(b[1], c[1], s)) and self.now(d[2]) > self.now(a[2]):
            part["word"], part["circle"] = "extrude", b[1]
            low, high = a[2].text, d[2].text
            part["depth"] = f"({high}) - ({low})"
            part["at"] = [f"({t}) + ({part['turn'][k][2]}) * ({low})" for k, t in enumerate(part["at"])]
            part["named"] = {}


def _span_weights(p, u):
    """How much of each of four points makes the spline's point at u between the middle two."""
    knot = lambda a, b: math.sqrt(max(math.dist(a, b), 1e-12))
    t1 = knot(p[0], p[1])
    t2 = t1 + knot(p[1], p[2])
    t3 = t2 + knot(p[2], p[3])
    t = t1 + u * (t2 - t1)
    mix = lambda a, b, ta, tb: a + (b - a) * (t - ta) / (tb - ta)
    one = np.eye(4)
    a1, a2, a3 = mix(one[0], one[1], 0.0, t1), mix(one[1], one[2], t1, t2), mix(one[2], one[3], t2, t3)
    return mix(mix(a1, a2, 0.0, t2), mix(a2, a3, t1, t3), t1, t2)


def _cubic(points, t, whole):
    """A cubic spline through evenly spaced points, to see how far a CAD one would stray."""
    n = len(points) - 1
    a = np.zeros((n + 1, n + 1))
    b = np.zeros((n + 1, 2))
    for i in range(1, n):
        a[i, i - 1:i + 2] = 1, 4, 1
        b[i] = 3 * (points[i + 1] - points[i - 1])
    if whole:
        a[0, [n - 1, 0, 1]] = 1, 4, 1
        b[0] = 3 * (points[1] - points[n - 1])
        a[n, 0], a[n, n] = 1, -1
    else:
        a[0, :2] = 1, 2 if n > 1 else 0
        b[0] = (5 * (points[1] - points[0]) + (points[2] - points[1])) / 2
        a[n, n - 1:] = 2, 1
        b[n] = ((points[n - 1] - points[n - 2]) + 5 * (points[n] - points[n - 1])) / 2
    slope = np.linalg.solve(a, b)
    s = np.clip(t * n, 0, n)
    k = np.minimum(s.astype(int), n - 1)
    f = (s - k)[:, None]
    p0, p1, m0, m1 = points[k], points[k + 1], slope[k], slope[k + 1]
    return (2 * f ** 3 - 3 * f ** 2 + 1) * p0 + (f ** 3 - 2 * f ** 2 + f) * m0 + (3 * f ** 2 - 2 * f ** 3) * p1 + (f ** 3 - f ** 2) * m1
