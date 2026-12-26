"""CAD export: write a shape as Partdown, a text CAD format, so one short text gives both
a game mesh and a true solid.

    from codeshapes import parse, partdown
    text, notes = partdown.convert(open("gear.shape").read())

Curves come out as real arcs, cylinders and fillets instead of facets, sliders stay sliders,
and the result can be stress tested or exported as STEP. The sizes are millimetres there and
metres here, so each number's unit is worked out from how it is used: `radius - 0.004` takes
4 mm off, `radius * 0.7` stays a share. That is checked with numbers before it is used.

What a solid modeller has no word for (displace, relax, drape) raises PartdownError. What it
can draw but not work out live (noise, repeats next to other lines) is written with today's
numbers, and `notes` says which sliders stopped working there.
"""

from __future__ import annotations

import ast
import math
import re

import numpy as np

from . import solids
from .cad import MM, CadError, _Maths, _NotLive, _num, _Reader, _digits, _Value
from .expr import ExprError, evaluate, number
from .language import KEYWORDS, follow_call, split_args

RESERVED = {"sketch", "part", "use", "on", "in", "mass", "volume", "area", "min_wall", "param", "let", "frame",
            "check", "joint", "pose", "color", "material", "made", "or", "bought", "com", "designation", "pi",
            "x", "y", "z", "xy", "xz", "yz", "true", "false", "none", "deg", "rad", "world", "ground", "size",
            "min", "max", "abs", "sqrt", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "floor", "ceil",
            "round", "rect", "circle", "slot", "polygon", "ngon", "path", "line", "arc", "spline", "ellipse",
            "stroke", "gear", "text", "import", "outline", "offset", "move", "turn", "mirror", "repeat", "spin",
            "row", "grid", "ring", "spread", "mirrored", "plot", "scaled", "placed", "formula", "extrude", "cut",
            "hole", "fillet", "chamfer", "revolve", "shell", "draft", "thread", "rib", "fill", "thicken", "loft",
            "tube", "sweep", "skin", "sew", "flange", "split", "lip", "place", "axis", "edges", "helix", "count",
            "length", "angle", "ratio", "keep", "inside", "gyroid", "zigzag", "top", "bottom", "left", "right",
            "front", "back", "sides", "start", "end", "assembly", "fit", "physics", "arm", "close", "datum",
            "tolerance", "finish", "units", "force", "speed", "time", "power", "stress", "pressure", "torque"}

PartdownError = CadError                # its name from before the STEP writer shared the reading


class _Words(_Maths):
    """The shape's maths, said in Partdown."""

    def write(self, tree, want=0):
        """The text of a tree, in mm (`want` 1) or as a plain number (0)."""
        text = self._write(tree)[0]
        if want == 1 and self.metres:
            return self._times(tree, MM)
        return text

    metres = False

    def _times(self, tree, k):
        text, rank, value = self._write(tree)
        if value is not None:
            return _digits(value * k)
        return f"{k:g} * {text if rank >= 2 else '(' + text + ')'}"

    def _write(self, node):
        """(text, how tightly it holds: 1 sum, 2 product, 3 sign, 4 whole; its value if fixed)"""
        if isinstance(node, ast.Constant):
            value = node.value * MM ** (getattr(node, "d", 0) or 0)
            return _digits(value), 4 if value >= 0 else 3, value
        if isinstance(node, ast.Name):
            if node.id == "pi":
                return "pi", 4, None
            if node.id == "tau":
                return "2 * pi", 2, None
            if node.id in self.locals:
                return node.id.rstrip("_"), 4, None
            if node.id in self.frozen_lets:
                raise _NotLive(node.id)
            self.used.add(node.id)
            return self.names[node.id], 4, None
        if isinstance(node, ast.UnaryOp):
            text, rank, value = self._write(node.operand)
            if value is not None:
                return self._fixed(-value)
            return "-" + (text if rank >= 2 else f"({text})"), 1.5, None
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, (ast.Add, ast.Sub)):
                return self._sum(node)
            (a, ra, va), (b, rb, vb) = self._write(node.left), self._write(node.right)
            kind = type(node.op)
            if va is not None and vb is not None:
                if kind is ast.Div and vb == 0:
                    raise PartdownError("something is divided by zero")
                return self._fixed(va * vb if kind is ast.Mult else va / vb)
            if kind is ast.Mult:
                if va == 0 or vb == 0:
                    return self._fixed(0.0)
                if va == 1:
                    return b, rb, vb
                if vb == 1:
                    return a, ra, va
                if va == -1:
                    return "-" + (b if rb >= 2 else f"({b})"), 1.5, None
                return f"{a if ra >= 1.5 else '(' + a + ')'} * {b if rb >= 2 else '(' + b + ')'}", min(ra, 2) if ra >= 1.5 else 2, None
            if va == 0:
                return self._fixed(0.0)
            if vb == 1:
                return a, ra, va
            return f"{a if ra >= 1.5 else '(' + a + ')'} / {b if rb >= 3 else '(' + b + ')'}", min(ra, 2) if ra >= 1.5 else 2, None
        name = node.func.id
        if name in ("sin", "cos", "tan"):
            value = self._write(node.args[0])[2]
            if value is not None:
                return self._fixed(getattr(math, name)(value))
            return f"{name}({self._angle(node.args[0])[0]})", 4, None
        if name in ("asin", "acos", "atan", "atan2"):
            args = [self._write(a) for a in node.args]
            if all(v is not None for _t, _r, v in args):
                return self._fixed(getattr(math, name)(*(v for _t, _r, v in args)))
            return f"{name}({', '.join(t for t, _r, _v in args)}) / 1 rad", 2, None
        args = [self._write(a) for a in node.args]
        if all(v is not None for _t, _r, v in args):
            fn = {"min": min, "max": max, "abs": abs, "sqrt": math.sqrt, "floor": math.floor,
                  "ceil": math.ceil, "round": round}[name]
            return self._fixed(float(fn(*(v for _t, _r, v in args))))
        return f"{name}({', '.join(t for t, _r, _v in args)})", 4, None

    def _sum(self, node):
        """A run of + and -, with its fixed numbers added up and anything taken off again gone."""
        terms, fixed = [], 0.0

        def gather(n, sign):
            nonlocal fixed
            if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub)):
                gather(n.left, sign)
                gather(n.right, sign if isinstance(n.op, ast.Add) else -sign)
            elif isinstance(n, ast.UnaryOp):
                gather(n.operand, -sign)
            else:
                text, rank, value = self._write(n)
                if value is not None:
                    fixed += sign * value
                    return
                if text.startswith("-") and rank < 2:
                    text, rank, sign = text[1:], 2, -sign
                if (-sign, text, rank) in terms:
                    terms.remove((-sign, text, rank))
                else:
                    terms.append((sign, text, rank))
        gather(node, 1)
        fixed = 0.0 if abs(fixed) < 1e-9 else fixed
        if not terms:
            return self._fixed(fixed)
        if len(terms) == 1 and fixed == 0:
            sign, text, rank = terms[0]
            return (text, rank, None) if sign > 0 else ("-" + (text if rank >= 2 else f"({text})"), 1.5, None)
        lead = [] if terms[0][0] > 0 or not fixed else [_digits(fixed)]
        out = lead[0] if lead else ("" if terms[0][0] > 0 else "-") + terms[0][1]
        for sign, text, _rank in terms[0 if lead else 1:]:
            out += (" + " if sign > 0 else " - ") + text
        if fixed and not lead:
            out += (" + " if fixed > 0 else " - ") + _digits(abs(fixed))
        return out, 1, None

    def _fixed(self, value):
        value = 0.0 if abs(value) < 1e-12 else float(value)
        return _digits(value), 4 if value >= 0 else 1.5, value

    def _angle(self, node):
        """An angle in degrees where the maths shows it is one, so it reads like a drawing."""
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Mult):
                for one, other in ((node.left, node.right), (node.right, node.left)):
                    if isinstance(one, ast.Name) and one.id in ("pi", "tau"):
                        text, rank, value = self._write(other)
                        turn = 180 if one.id == "pi" else 360
                        if value is not None:
                            return f"{_digits(value * turn)} deg", 2
                        return f"{text if rank >= 2 else '(' + text + ')'} * {turn} deg", 2
            if isinstance(node.op, (ast.Add, ast.Sub)):
                sign = "+" if isinstance(node.op, ast.Add) else "-"
                a, b = self._angle(node.left), self._angle(node.right)
                return f"{a[0]} {sign} {b[0] if b[1] >= 2 else '(' + b[0] + ')'}", 1
        if isinstance(node, ast.Name) and node.id in ("pi", "tau"):
            return ("180 deg" if node.id == "pi" else "360 deg"), 2
        text, rank, value = self._write(node)
        if value is not None:
            return f"{_digits(math.degrees(value))} deg", 2
        return f"{text if rank >= 2 else '(' + text + ')'} * 1 rad", 2


class _Writer(_Reader):
    maths = _Words

    def __init__(self, source, values=None, title=None, fixed=()):
        super().__init__(source, values, fixed)
        self.lines, self.taken = [], set()
        self.title = title

    def say(self, v):
        if v.tree is None:
            return _digits(self.now(v) * (MM if v.dim == 1 else 1.0))
        return self.m.write(v.tree, v.dim)

    def point(self, *vs):
        return "[" + ", ".join(self.say(v) for v in vs) + "]"

    # -- names
    def name(self, wanted):
        base = re.sub(r"[^a-z0-9_]+", "_", wanted.lower()).strip("_") or "shape"
        if base[0].isdigit():
            base = "p" + base
        if base in RESERVED:
            base += "_1"
        out, k = base, 2
        while out in self.taken:
            out, k = f"{base}_{k}", k + 1
        self.taken.add(out)
        return out

    # -- writing outlines
    def draw(self, o, dx=None, dy=None):
        """The Partdown shape for an outline, moved by dx, dy (values in mm)."""
        if o["shell"] is not None:
            raise PartdownError("`shell` in a profile isn't translated yet: draw both sides of the wall")
        move = "" if dx is None else f", by: {self.point(dx, dy)}"
        wrap = lambda s: f"move({s}{move})" if move else s
        if o["loop"]:
            lo, k = o["loop"], o["loop"]["per"]
            n = self.say(lo["count"])
            many = n if k == 1 else f"{n if re.fullmatch(r'[a-z0-9_.]+', n) else '(' + n + ')'} * {k}"
            pick = f"[i - {k} * floor(i / {k})]"
            each = lambda vs: self.say(vs[0]) if len({self.say(v) for v in vs}) == 1 else "[" + ", ".join(self.say(v) for v in vs) + "]" + pick
            pts = self.name("points")
            xs, ys = each([r[0] for r in lo["rows"]]), each([r[1] for r in lo["rows"]])
            self.lines.append(f"let {pts} = plot(i, from: 0, to: {many} - 1, count: {many}, at: [{xs}, {ys}])")
            corner = ""
            if lo["corners"]:
                rounds = self.name("roundings")
                zero = [c or self.zero() for c in lo["corners"]]
                self.lines.append(f"let {rounds} = plot(i, from: 0, to: {many} - 1, count: {many}, at: {each(zero)})")
                corner = f", corner: {rounds}"
            return wrap(f"polygon({pts}{corner})")
        if o.get("gear"):
            teeth, module, x, y, play = o["gear"]
            spot = self.point(x, y)
            text = f"gear({self.say(teeth)}, module: {self.say(module)}{', backlash: ' + self.say(play) if play else ''}, arcs: true)"
            return wrap(text if spot == "[0, 0]" else f"move({text}, by: {spot})")
        if o.get("circle"):
            r, x, y = o["circle"]
            place = self.point(x, y)
            return wrap(f"circle(r: {self.say(r)}{'' if place == '[0, 0]' else ', center: ' + place})")
        ps = o["pieces"]
        if all(p[0] == "line" for p in ps) and not any(p[3] and p[3][0] == "chamfer" for p in ps):
            ps = self.without_repeats(ps)
            corners = ""
            if any(p[3] for p in ps):
                each = [self.say(p[3][1]) if p[3] else "0" for p in ps]
                corners = f", corner: {each[0]}" if len(set(each)) == 1 else f", corner: [{', '.join(each)}]"
            return wrap(f"polygon([{', '.join(self.point(p[1], p[2]) for p in ps)}]{corners})")
        if len(ps) == 2 and ps[1][0] in ("curve", "fixed") and ps[1][-1]:
            return wrap(f"spline({self.run(ps[1])})")
        words = []
        for p in ps[1:]:
            if p[0] == "line":
                words.append(f"line({self.point(p[1], p[2])})")
            elif p[0] == "arc":
                words.append(f"arc({self.point(p[1], p[2])}, radius: {self.say(p[3])}, way: {'cw' if p[4] else 'ccw'})")
            elif p[0] == "through":
                words.append(f"arc({self.point(p[1], p[2])}, through: {self.point(p[3], p[4])})")
            elif p[0] == "spline":
                words.append(f"spline([{', '.join(self.point(*q) for q in p[1])}])")
            else:
                words.append(f"spline({self.run(p)})")
        return wrap(f"path({self.point(ps[0][1], ps[0][2])}, {', '.join(words)})")

    def run(self, p):
        if p[0] == "fixed":
            return "[" + ", ".join(f"[{_digits(round(x * MM, 5))}, {_digits(round(y * MM, 5))}]" for x, y in p[1]) + "]"
        _k, x, y, steps, whole = p
        lo, hi, n = ("0", _digits((steps - 1) / steps), steps) if whole else (_digits(1 / steps), "1", steps)
        return f"plot(u, from: {lo}, to: {hi}, count: {n}, at: {self.point(x, y)})"

    def zero(self):
        node = _num(0)
        node.d = 0
        return _Value(node, "0", {}, 0)

    # -- writing parts
    def write_part(self, part):
        mode, out = part["mode"], self.lines
        name = self.name(part["name"])
        plan = lambda k="": self.name(f"{name}_plan{k}")
        cut = mode != "add"
        extra = ", outside: true" if mode == "intersect" else ""
        copies = list(part["copies_v"]) if part["word"] != "surface" else []
        word = part["word"]
        if word == "extrude":
            spot = part["top_v"] if cut else part["bottom_v"]
            shape_line = None
            dx = dy = None
            if part["square"]:
                z = self.say(spot[2])
                plane = "xy" if z == "0" else f"xy({z})"
                if self.say(spot[0]) != "0" or self.say(spot[1]) != "0":
                    dx, dy = spot[0], spot[1]
            else:
                plane = self.frame(name, spot, [r[2] for r in part["turn_v"]], [r[0] for r in part["turn_v"]])
            if "circle" in part:
                centre = f", center: {self.point(dx, dy)}" if dx is not None else ""
                drawn = f"circle(r: {self.say(part['circle'])}{centre})"
            else:
                drawn = self.draw(part["outlines"][0], dx, dy)
            sketch = plan()
            body = [f"outline = {drawn}"]
            if part["square"] and not part.get("round"):    # copies drawn in the sketch are quickest
                shape = "outline"
                while copies:
                    c = copies[0]
                    if c[0] == "around" and c[2] == "z":
                        made = f"spin({shape}, count: {self.say(c[1])})"
                    elif c[0] == "row" and c[4]:
                        made = f"repeat({shape}, at: row(from: [0, 0], to: {self.point(c[3][0], c[3][1])}, count: {self.say(c[1])}))"
                    elif c[0] == "at" and c[3]:
                        spots = c[1] if len(copies) == len(part["copies_v"]) else c[2]
                        made = f"repeat({shape}, at: [{', '.join(self.point(p[0], p[1]) for p in spots)}])"
                    else:
                        break
                    copies.pop(0)
                    shape = f"copies{len(body)}"
                    body.append(f"{shape} = {made}")
            if len(body) == 1:
                out.append(f"sketch {sketch} on {plane} {{ {body[0]} }}")
            else:
                out.append(f"sketch {sketch} on {plane} {{")
                out.extend("  " + b for b in body)
                out.append("}")
            if part.get("taper"):
                out.append(self.taper(part, name, sketch, cut, extra, spot))
            else:
                high = self.say(part["high"])
                out.append(f"{name} = " + (f"cut({sketch}, depth: {high}{extra})" if cut else f"extrude({sketch}, {high})"))
            if part.get("round"):
                if cut:
                    raise PartdownError(f"line {part['line']}: rounded ends on a part that cuts aren't translated yet")
                soft = self.name(name + "_rounding")
                out.append(f"{soft} = fillet(edges({name}.start + {name}.end, {name}.sides), {self.say(part['round'])})")
                name_all = f"{name} + {soft}"
            else:
                name_all = name
        elif word == "revolve":
            spot, square = part["at_v"], part["square"]
            flat = square and self.say(spot[0]) == "0" and self.say(spot[1]) == "0"
            lift = flat and self.say(spot[2]) != "0"
            plane = "xz" if flat else self.frame(name, spot, part["minus_y"], [r[0] for r in part["turn_v"]])
            drawn = self.draw(part["outlines"][0], self.zero() if lift else None, spot[2] if lift else None)
            sketch = plan()
            out.append(f"sketch {sketch} on {plane} {{ outline = {drawn} }}")
            turn = f", angle: {self.degrees(part['angle'])}" if part["angle"] else ""
            out.append(f"{name} = {'cut' if cut else 'revolve'}({sketch}, axis: y{turn}{extra})")
            name_all = name
        elif word == "surface":
            name_all = self.surface(part, name, cut, extra)
        elif word == "loft":
            name_all = self.loft(part, name, cut, extra)
        else:
            name_all = self.sweep(part, name, cut, extra)
        for at, (kind, size) in (part["outlines"][0].get("later", []) if word in ("extrude", "revolve") else ()):
            soft = self.name(f"{name}_corner")
            faces = f"{name}.{'wall' if cut else 'side'}"
            out.append(f"{soft} = {'fillet' if kind == 'round' else 'chamfer'}"
                       f"(edges({faces}(seg[{at - 1}]), {faces}(seg[{at}])), {self.say(size)})")
            name_all += f" + {soft}"
        for c in copies:
            more = self.name(name + "_copies")
            if c[0] == "around":
                out.append(f"{more} = spin({name_all}, count: {self.say(c[1])}, about: {c[2]})")
            elif c[0] == "row":
                out.append(f"{more} = repeat({name_all}, count: {self.say(c[1])}, by: {self.point(*c[2])})")
            elif c[0] == "at":
                out.append(f"{more} = repeat({name_all}, at: [{', '.join(self.point(*p) for p in c[1])}])")
            else:
                for ax in c[1]:
                    out.append(f"{more} = mirror({name_all}, across: {'yz' if ax == 'x' else 'xz' if ax == 'y' else 'xy'})")
                    name_all += f" + {more}"
                    more = self.name(name + "_copies")
                continue
            name_all += f" + {more}"
        self.bevels(name, part["bevels"], name)
        if part["color"] and not cut:
            self.color(part, name)
        out.append("")
        return name

    def frame(self, name, spot, z, x):
        frame = self.name(name + "_seat")
        self.lines.append(f"frame {frame} = place(origin: {self.point(*spot)}, z: {self.point(*z)}, x: {self.point(*x)})")
        return frame

    def degrees(self, v):
        text = self.say(v)
        return f"{text} deg" if re.fullmatch(r"-?[0-9.]+", text) else f"({text}) * 1 deg"

    def taper(self, part, name, sketch, cut, extra, spot):
        o = part["outlines"][0]
        if not part["square"] or len(self.lines[-1]) and not self.lines[-1].startswith("sketch"):
            raise PartdownError(f"line {part['line']}: a taper on a turned or copied part isn't translated yet")
        if abs(self.now(part["taper"])) < 1e-9:
            raise PartdownError(f"line {part['line']}: a taper to a point isn't translated yet: use a cone (revolve)")
        far = self.name(f"{name}_end")
        z = self.say(part["bottom_v"][2] if cut else part["top_v"][2])
        self.lines.append(f"sketch {far} on xy({z}) {{ outline = {self.scaled(part)} }}")
        near = sketch
        if cut:                                   # the sketch above sits at the far end of a cut
            self.lines[-2], self.lines[-1] = (self.lines[-2].replace(self.drawn_of(self.lines[-2]), self.scaled(part)),
                                              self.lines[-1].replace(self.scaled(part), self.drawn_of(self.lines[-2])))
        return f"{name} = cut(loft: [{near}, {far}]{extra})" if cut else f"{name} = loft([{near}, {far}])"

    @staticmethod
    def drawn_of(line):
        return line.split("outline = ", 1)[1].rsplit(" }", 1)[0]

    def scaled(self, part):
        o = part["outlines"][0]
        if o["loop"] or o.get("gear") or any(p[0] != "line" or p[3] for p in o["pieces"]):
            raise PartdownError(f"line {part['line']}: a taper on a curved outline isn't translated yet")
        k = self.say(part["taper"])
        k = k if re.fullmatch(r"[a-z0-9_.]+", k) else f"({k})"
        pts = ", ".join(self.point(p[1], p[2]) for p in self.without_repeats(o["pieces"]))
        return f"polygon(scaled([{pts}], by: {k}))"

    def loft(self, part, name, cut, extra):
        if not part["square"] or any(self.say(v) != "0" for v in part["at_v"][:2]):
            raise PartdownError(f"line {part['line']}: a loft that is moved or turned isn't translated yet")
        plans, n = [], len(part["outlines"])
        for k, o in enumerate(part["outlines"]):
            drawn = self.draw(o)
            plan = self.name(f"{name}_plan{k + 1}")
            z = _digits(k / (n - 1) * MM * self.now(part["scale"]) + self.now(part["at_v"][2]) * MM)
            self.lines.append(f"sketch {plan} on xy({z}) {{ outline = {drawn} }}")
            plans.append(plan)
        made = []
        for a, b in zip(plans, plans[1:]):
            piece = name if len(plans) == 2 else self.name(f"{name}_{len(made) + 1}")
            self.lines.append(f"{piece} = " + (f"cut(loft: [{a}, {b}]{extra})" if cut else f"loft([{a}, {b}])"))
            made.append(piece)
        return " + ".join(made)

    def sweep(self, part, name, cut, extra):
        """A round profile along a path is a tube. Other outlines start turned in a way that
        only the mesh builder knows, so they are left to it."""
        line, path = part["line"], part["base"][4]
        o = part["outlines"][0]
        spots = [(self.now(p[1]), self.now(p[2])) for p in o["pieces"] if p[0] in ("line", "through", "arc")]
        round_ = not o["loop"] and not o.get("gear") and len(spots) == len(o["pieces"]) and any(p[0] in ("through", "arc") for p in o["pieces"])
        r = [math.hypot(*s) for s in spots]
        if not round_ or max(r) - min(r) > 1e-7 * max(r) or path is None or part["named"].get("scale"):
            raise PartdownError(f"line {line}: only a round profile centred on 0, 0 can be swept yet (it becomes a tube)")
        if not part["square"] or any(self.say(v) != "0" for v in part["at_v"]):
            raise PartdownError(f"line {line}: a sweep that is moved or turned isn't translated yet: move its path")
        along = self.route(path, line)
        d = _digits(2 * max(r) * MM)
        self.lines.append(f"{name} = {'cut' if cut else 'tube'}(along: {along}, d: {d}{extra})")
        return name

    def route(self, path, line):
        built = solids.Path()
        words = [w for w, _r, _l in path]
        if words == ["helix"]:
            _p, named = split_args(path[0][1], KEYWORDS["helix"])
            if "start" not in named:
                get = lambda k, dim: self.say_now(named[k], dim)
                return f"helix(d: {_digits(2 * MM * number(named['radius'], self.m.now))}, pitch: {get('pitch', 1)}, turns: {get('turns', 0)})"
        from .language import _build_path
        built = _build_path(path, self.m.now)
        pts = np.asarray(built.points, float)
        for _w, rest, _l in path:
            for text in re.findall(r"[^,()]+", re.sub(r"\b(x|y|z|steps|radius|pitch|turns|from|to)\b\s*=?", ",", rest)):
                try:
                    self.freeze(text, "path")
                except SyntaxError:
                    pass
        text = "[" + ", ".join("[" + ", ".join(_digits(round(c * MM, 4)) for c in p) + "]" for p in
                               (pts if set(words) <= {"move", "line"} else pts[np.linspace(0, len(pts) - 1, min(len(pts), 40)).round().astype(int)])) + "]"
        return f"{text}, bend: 0" if set(words) <= {"move", "line"} else f"spline({text})"

    def say_now(self, text, dim):
        self.freeze(text, "path")
        return _digits(number(text, self.m.now) * (MM if dim else 1))

    def surface(self, part, name, cut, extra):
        """A def of (u, v) as a smooth skin through a grid of its points, sewn into a solid."""
        from .language import _build_surface
        if part["moves"]:
            raise PartdownError(f"line {part['line']}: a surface that is moved or copied isn't translated yet: "
                                "put the move into its def")
        pos, named = part["pos"], part["named"]
        call = follow_call(pos, {}, part["line"]).replace("(0) + ((1) - (0)) * t", "u, v")
        wrap = lambda axis: np.stack([np.asarray(c, float) for c in evaluate(call, dict(self.m.now, **axis))], -1)
        around, up = 48, 24
        u, v = np.meshgrid(np.arange(around + 1) / around, np.arange(up + 1) / up)
        grid = np.stack([np.broadcast_to(np.asarray(c, float), u.shape) for c in evaluate(call, dict(self.m.now, u=u, v=v))], -1)
        size = np.ptp(grid.reshape(-1, 3), axis=0).max()
        if np.abs(grid[:, 0] - grid[:, -1]).max() > 1e-6 * size:
            raise PartdownError(f"line {part['line']}: only a surface that closes around u is a solid here")
        if any(np.ptp(row, axis=0).max() < 1e-6 * size for row in (grid[0], grid[-1])):
            raise PartdownError(f"line {part['line']}: a surface that closes to a point at its ends isn't translated yet")
        grid[:, -1] = grid[:, 0]
        self.freeze(call.replace("u, v", "0, 0"), "surface")
        rows = ",\n    ".join("[" + ", ".join("[" + ", ".join(_digits(round(c * MM, 3)) for c in p) + "]" for p in row) + "]"
                              for row in grid)
        grid_name = self.name(name + "_curves")
        self.lines.append(f"let {grid_name} = [\n    {rows}]")
        self.lines.append(f"{name} = {'cut(sew: ' if cut else 'sew('}[{grid_name}]{extra})")
        return name

    def bevels(self, name, bevels, faces):
        from .language import _bevel_options
        for rest, line in bevels:
            b = _bevel_options(rest, self.m.now, line)
            pos, named = split_args(rest, KEYWORDS["bevel"])
            text = b["texts"]["width"]
            try:
                width = _digits(b["width"] * MM)
                self.freeze(text, "bevel")
            except SyntaxError:
                pass
            where = []
            for s in b["select"] or ["all"]:
                if s == "all":
                    where.append(f"edges({faces})")
                elif s in ("vertical", "horizontal"):
                    where.append(f"edges({faces}, {s})")
                elif s in ("top", "bottom") and "+" not in faces:
                    where.append(f"edges({faces}.{s})")
                else:
                    self.notes.append(f"line {line}: bevel on '{s}' edges left out (Partdown names edges its own way)")
            for w in where:
                word = "chamfer" if b["segments"] < 2 else "fillet"
                self.lines.append(f"{self.name(name + '_edges')} = {word}({w}, {width})")

    def color(self, part, name):
        pos, _named = split_args(part["color"], ())
        try:
            rgb = [number(p, self.m.now) for p in pos]
        except ExprError:
            self.notes.append(f"part '{part['name']}': its colour changes from place to place, which CAD can't show")
            return
        rgb = rgb * 3 if len(rgb) == 1 else rgb
        bend = lambda c: 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055
        self.lines.append(f'color {name} "#' + "".join(f"{round(255 * min(1, max(0, bend(c)))):02x}" for c in rgb) + '"')

    # -- the file ---------------------------------------------------------------------
    def file(self):
        parts = [self.read_part(*p) for p in self.shape.parts]
        order = [p for p in parts if p["mode"] == "add"] + [p for p in parts if p["mode"] != "add"]
        for p in order:
            self.prepare(p)
        try:
            self.m.settle()
            good = self.m.units_hold()
        except PartdownError:
            good = False
        if not good:
            self.m.plain_metres()
            self.m.metres = True
            self.notes.append("couldn't tell which numbers are lengths, so the sliders are plain numbers in metres")
        for name, *_ in self.shape.params:
            self.m.names[name] = self.name(name)
        for name, *_ in self.shape.lets:
            self.m.names[name] = self.name(name)
        made = [self.write_part(p) for p in order]
        finish = [(rest, line) for word, rest, line in self.shape.finish if word == "bevel"]
        adds = [n for n, p in zip(made, order) if p["mode"] == "add"]
        if finish:
            self.bevels("finish", finish, " + ".join(adds))
        body, self.lines = self.lines, []
        lets = []
        for name, _source, _line in reversed(self.shape.lets):     # only the ones something uses
            if name in self.m.used:
                lets.append(f"let {self.m.names[name]} = {self.m.write(self.m.lets[name], 0)}")
        lets.reverse()
        return self.head(lets) + lets + ([""] if lets else []) + body

    def head(self, lets):
        labels = dict(re.findall(r"^\s*param\s+(\w+)[^#\n]*#\s*(.+?)\s*$", self.source, re.M))
        lines = []
        for name, default, lo, hi in self.shape.params:
            if name not in self.m.used:
                self.frozen.add(name)
                continue
            length = self.m.dims[name] == 1
            k = MM if length else 1.0
            kind = "count" if name in self.m.counts else "length" if length else "ratio"
            label = labels.get(name, name.replace("_", " ").capitalize()).split(" (")[0].replace('"', "'")
            value = self.m.now[name]
            lines.append(f'param {self.m.names[name]}: {kind} = {_digits(value * k)} in '
                         f'{_digits(lo * k)}..{_digits(hi * k)} "{label}"')
        return lines + ([""] if lines else [])


def convert(source, values=None, title=None):
    """A shape's text -> (Partdown text, [notes]). `values` sets sliders first."""
    if title is None:
        first = next((ln for ln in source.splitlines() if ln.strip()), "")
        title = first.lstrip("# ").partition(":")[0].strip() if first.lstrip().startswith("#") else "Shape"
    fixed = set()
    while True:                                 # a slider that can't move all of the shape moves none of it
        w = _Writer(source, values, title, fixed)
        lines = w.file()
        half = (w.frozen & w.m.used) - fixed
        if not half:
            break
        fixed |= half
    while lines and not lines[-1]:
        lines.pop()
    text = "partdown 2\n" + f'part "{title.replace(chr(34), chr(39))[:60]}" {{\n' + \
        "\n".join("  " + ln if ln else "" for ln in lines) + "\n}\n"
    gone = [n for n, *_ in w.shape.params if n in w.frozen]
    if gone:
        w.notes.append(f"written with today's numbers, so not sliders any more: {', '.join(gone)}")
    if w.shape.moving() or w.m.keyed:
        w.notes.append(f"the shape moves with time: this is how it stands at {w.m.now['time']:g} s"
                       + (f", and the sliders the animation moves are numbers ({', '.join(w.m.keyed)})" if w.m.keyed else ""))
    if w.shape.particles:
        w.notes.append("particles stay behind: " + ", ".join(b[0] for b in w.shape.particles))
    return text, w.notes
