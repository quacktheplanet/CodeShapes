"""The playground: every example on one live page. Pick a model, drag its sliders or edit its
source, and it rebuilds in the browser.

    python tools/build_playground.py [playground.html]
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from codeshapes import page  # noqa: E402
from codeshapes.__main__ import read  # noqa: E402

ORDER = ("knob", "pot", "glazed", "column", "stone", "cloth", "gear", "vase", "fitting", "housing", "pebble",
         "pulse", "meadow", "fountain", "sparkler", "confetti")
COLORS = {"knob": [0.09, 0.1, 0.11], "dish": [0.55, 0.52, 0.47]}

models = [read(os.path.join(ROOT, "examples", name + ".shape")) for name in ORDER]
out = next((a for a in sys.argv[1:] if a.endswith(".html")), os.path.join(ROOT, "playground.html"))
title, subtitle, source = models[0]
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
info = page.shape_page(out, source, title=title, subtitle=subtitle, examples=models[1:], colors=COLORS)
# the tab and link previews name the playground, not whichever model it opens on
with open(out, encoding="utf-8") as fh:
    html = fh.read()
head = ("<title>Code Shapes playground</title>\n"
        '<meta name="description" content="3D models written as code. Pick a model, drag its sliders or edit '
        'its source, and it rebuilds in your browser.">')
html, swapped = re.subn(r"<title>.*?</title>", lambda _m: head, html, count=1, flags=re.S)
if swapped != 1:
    raise SystemExit("the page has no <title> to replace")
with open(out, "w", encoding="utf-8") as fh:
    fh.write(html)
print(f"{out}: {len(html.encode('utf-8')):,} bytes; open it in a browser")
