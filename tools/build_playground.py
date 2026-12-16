"""The playground: every example on one live page. Pick a model, drag its sliders or edit its
source, and it rebuilds in the browser.

    python tools/build_playground.py [playground.html]
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from codeshapes import page  # noqa: E402
from codeshapes.__main__ import read  # noqa: E402

ORDER = ("knob", "pot", "glazed", "column", "stone", "cloth", "gear", "vase", "fitting", "housing", "pebble")
COLORS = {"knob": [0.09, 0.1, 0.11], "dish": [0.55, 0.52, 0.47]}

models = [read(os.path.join(ROOT, "examples", name + ".shape")) for name in ORDER]
out = next((a for a in sys.argv[1:] if a.endswith(".html")), os.path.join(ROOT, "playground.html"))
title, subtitle, source = models[0]
info = page.shape_page(out, source, title=title, subtitle=subtitle, examples=models[1:], colors=COLORS)
print(f"{out}: {info['bytes']:,} bytes; open it in a browser")
