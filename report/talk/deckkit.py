"""House kit for scientific PowerPoint decks (python-pptx).

One place for the look, the geometry, the slide types and the layout checks, so a
new talk writes content only.  Distilled from the delivered decks archived in
``presentations/archive/2026-12-04/smartpred/original/build/sources/`` and from the two builders that
reproduced them (``presentations/talks/2026-11-29-modern-agentic-ai/build_deck.py``
and ``presentations/internal/*/deckkit.py``).  Facts checked 2026-12-04.

Two looks:

* ``talk`` (default) — white slides with navy Arial titles and teal accents.
  Charts, diagram nodes and the editable theme share a categorical palette.
* ``au`` — the institutional AU template look: AU Passata, the AU_Blue colour
  scheme written into the theme part, navy cover and closing slides.

Course decks are NOT built here: ``teaching/slides/src/deckkit.py`` owns that
design system (Calibri/Carlito, Predict / IN DETAIL / Check-yourself slides,
provenance gates).  Import it instead of copying this file.

Conventions
-----------
* Inches everywhere; the canvas is 16:9, 13.333 x 7.5 in.
* Content titles use the real title placeholder of the "Title Only" layout, so
  the deck has an outline, navigable titles and screen-reader structure.
* Inline markup in any text: ``**bold**``, ``*italic*``, ``__underline__``,
  ```code``` (monospace), and ``{b|text}`` teal / ``{r|text}`` red /
  ``{g|text}`` green / ``{o|text}`` orange / ``{n|text}`` navy (all bold).
  ``\\n`` starts a new paragraph.
* Every text box is wrapped with real font metrics, so ``fit_report()``,
  ``overlap_report()`` and ``glyph_report()`` catch overflow, collisions and
  characters the font cannot draw before the deck is saved.
* Saving is reproducible: GUIDs derive from the stem and zip entries carry a
  fixed time, so an unchanged deck is left untouched on disk.
* A research talk tells a story: give each main-deck ``content`` slide a
  ``beat`` (see ``BEATS``), a ``link`` (the sentence that carries the room from
  the previous slide) and, on results, an ``evidence`` tag.  ``story_report()``
  then holds the arc to the same standard as the layout.
* Every slide that carries the story shows it.  ``visual_report()`` refuses a
  beat slide from background to result with no picture, a result without a
  plot or table, more than ``BODY_WORDS_MAX`` words of body text, and a house
  figure shown at another size than it was drawn (``new_figure``).  The native
  visuals (``forest``, ``limit_bars``, ``dot_array``, ``heatmap``,
  ``timeline``) are editable shapes held to the same text checks.
"""
from __future__ import annotations

import contextlib
import datetime
import glob
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import uuid
import zipfile
from pathlib import Path

import pptx.chart.xlsx as _chart_xlsx
from lxml import etree
from PIL import Image, ImageFont
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

A = "http://schemas.openxmlformats.org/drawingml/2006/main"
P14 = "http://schemas.microsoft.com/office/powerpoint/2010/main"
SECTION_URI = "{521415D9-36F7-43E2-AB2F-B90AF26B5E84}"
NO_STYLE_NO_GRID = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"

W, H = 13.333, 7.5


def I(x):
    return Emu(int(round(x * 914400)))


class _FixedDateWorkbook(_chart_xlsx.Workbook):
    """python-pptx stamps each chart's embedded workbook with the build time; a
    fixed date keeps a rebuilt deck byte-identical."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.set_properties({"created": datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)})


_chart_xlsx.Workbook = _FixedDateWorkbook


# --------------------------------------------------------------------------- looks
MARKS = ["0072B2", "BE4A00", "007A66", "7044AA", "536675"]
MARK_NAMES = ("blue", "orange", "jade", "violet", "slate")


def _tint(color, t=0.14):
    """``color`` mixed into white at strength ``t``: the pale fill of a panel in that colour."""
    rgb = [int(color[i:i + 2], 16) for i in (0, 2, 4)]
    return "".join(f"{round(255 + (v - 255) * t):02X}" for v in rgb)


# Each figure colour as a saturated tone (white text: the thing being discussed) and
# as a ``-tint`` (ink text: its context, a panel, a stage not yet reached).
_FIGURE_TONES = {name: (color, color) for name, color in zip(MARK_NAMES, MARKS)}
_FIGURE_TONES.update({f"{name}-tint": (_tint(color), color) for name, color in zip(MARK_NAMES, MARKS)})
_FIGURE_TONES["dim"] = ("F5F5F7", "D2D2D7")
RADIUS = 0.12      # inches: one corner radius for every box, card, cell and band

LOOKS = {
    "talk": {
        "font": "Arial",
        "mono": "Menlo",
        "navy": "002546", "ink": "1D1D1F", "accent": "2E7E93", "gray": "6E6E73",
        "red": "C00000", "orange": "A35A12", "green": "2E7D32",
        "rule": "E5E5EA", "card": "F5F5F7", "white": "FFFFFF", "line": "AEAEB2",
        "dark": "002546", "dark2": "0E3A5F", "on_dark": "FFFFFF", "on_dark_accent": "A9D3DE",
        "mx": 0.75, "title_y": 0.45, "title_h": 0.95, "title_sz": 34,
        "sub_y": 1.36, "sub_sz": 20, "top": 1.70, "top_sub": 1.95, "bot": 6.85,
        "band_y": 6.00, "band_h": 0.74, "band_top": 5.80, "foot_y": 6.98, "num_sz": 12,
        "body_sz": 20, "bullet_sz": 22, "table_sz": 18, "cite_sz": 12,
        "tones": {
            **_FIGURE_TONES,
            "teal": ("E3F0F3", "2E7E93"), "sand": ("FBF0DC", "A35A12"),
            "green": ("E4F1E8", "3C8D5A"), "coral": ("FBE5E0", "C0504D"),
            "gray": ("F5F5F7", "D2D2D7"), "white": ("FFFFFF", "D2D2D7"),
            "navy": ("002546", "002546"),
        },
        "bands": {"teal": ("EEF5F7", "2E7E93", "002546"), "red": ("FBEDEB", "C00000", "C00000")},
        "theme": {
            "name": "Research talk", "dk1": "172F42", "lt1": "FFFFFF", "dk2": "002546", "lt2": "F2F6F8",
            **{f"accent{i}": color for i, color in enumerate(MARKS, 1)}, "accent6": "2E7E93",
            "hlink": "0072B2", "folHlink": "7044AA",
        },
    },
    "au": {
        "font": "AU Passata",
        "mono": "Menlo",
        "navy": "002546", "ink": "1B2733", "accent": "183D83", "gray": "5A6772",
        "red": "A3173A", "orange": "B45309", "green": "166534",
        "rule": "D3DEE6", "card": "F1F6FA", "white": "FFFFFF", "line": "AEB7BF",
        "dark": "002546", "dark2": "0A3054", "on_dark": "FFFFFF", "on_dark_accent": "87D1F4",
        "mx": 0.60, "title_y": 0.55, "title_h": 0.95, "title_sz": 30,
        "sub_y": 1.42, "sub_sz": 18, "top": 1.75, "top_sub": 1.95, "bot": 6.85,
        "band_y": 6.00, "band_h": 0.74, "band_top": 5.80, "foot_y": 6.98, "num_sz": 11,
        "body_sz": 18, "bullet_sz": 20, "table_sz": 16, "cite_sz": 11,
        "tones": {
            **_FIGURE_TONES,
            "teal": ("E8EEF7", "183D83"), "sand": ("FBF0DC", "B45309"),
            "green": ("E7F0EA", "166534"), "coral": ("F7E7EB", "A3173A"),
            "gray": ("F1F4F6", "5A6772"), "white": ("FFFFFF", "C6C6C6"),
            "navy": ("002546", "002546"),
        },
        "bands": {"teal": ("E8EEF7", "183D83", "002546"), "red": ("F7E7EB", "A3173A", "A3173A")},
        # the AU_Blue scheme, read off two delivered AU decks on 2026-12-03
        "theme": {
            "name": "AU_Blue",
            "dk1": "000000", "lt1": "FFFFFF", "dk2": "002546", "lt2": "002546",
            "accent1": "0A1439", "accent2": "183D83", "accent3": "87D1F4",
            "accent4": "33525F", "accent5": "548195", "accent6": "C6C6C6",
            "hlink": "03428E", "folHlink": "03428E",
        },
    },
}

# Brand assets, newest first.  A deck may carry its own copies in assets/ or figures/own/.
PRESENTATIONS = Path("/Users/au507860/REPOS/presentations")
ASSET_DIRS = [
    PRESENTATIONS / "assets" / "logos",
    PRESENTATIONS / "talks" / "2026-11-29-modern-agentic-ai" / "figures" / "own",
]
DEFAULT_LOGOS = [("logo_smartbiomed_teal.png", "SMARTbiomed Pioneer Centre"),
                 ("logo_au_black.png", "Aarhus University")]


# The beats of a research talk, in the order a listener needs them.  ``story`` and
# ``data`` and ``meaning`` are optional; the rest are required once any slide has a beat.
BEATS = ("story", "background", "question", "method", "data", "result", "limits", "meaning", "takehome")
REQUIRED_BEATS = ("background", "question", "method", "result", "limits", "takehome")
BEAT_ORDER = (("background", "question"), ("question", "method"), ("method", "result"))
# A bridge that only announces the next item makes the talk a list.
LIST_BRIDGE = re.compile(r"\s*(next|and then|then|also|now|moving on|another|in addition|furthermore|finally)\b", re.I)
EVIDENCE_TONES = {"real data": "teal", "simulation": "sand", "theory": "gray", "published": "gray",
                  "schematic": "white"}

# Show, then say.  Beat slides that must carry a picture; the kinds that count as a
# result's evidence; the body-text budget per beat slide (bullets, text, quotes).
VISUAL_BEATS = ("background", "question", "method", "data", "result", "meaning")
DATA_VISUALS = {"figure", "table", "chart", "heatmap", "forest", "bars", "dots"}
# Marks a room reads as measurements: off a result slide they must say what they are.
DATA_LIKE = {"forest", "bars", "dots", "chart"}
BODY_WORDS_MAX = 45
BODY_NAMES = ("Bullets", "Text", "Quote")
FIG_DPI = 200                       # house figures: PNG at 200 dpi, tagged DeckFigure
SEQ_RAMP = ("EAF2F8", "0B3C6B")     # light to dark: a magnitude
DIV_RAMP = (MARKS[1], "F7F7F7", MARKS[0])  # orange, white at zero, blue: a signed value


def _mix(a, b, t):
    t = min(1.0, max(0.0, t))
    pa = [int(a[i:i + 2], 16) for i in (0, 2, 4)]
    pb = [int(b[i:i + 2], 16) for i in (0, 2, 4)]
    return "".join(f"{round(x + (y - x) * t):02X}" for x, y in zip(pa, pb))


def _nice_ticks(lo, hi, n=4):
    """About ``n`` round tick values covering [lo, hi]."""
    if hi <= lo:
        return [lo]
    raw = (hi - lo) / max(n, 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    first = math.floor(lo / step) * step
    ticks, t = [], first
    while t <= hi + step * 1e-9:
        ticks.append(round(t, 10))
        t += step
    if ticks[-1] < hi - step * 1e-9:
        ticks.append(round(ticks[-1] + step, 10))
    return ticks


# --------------------------------------------------------------------------- icons
# Lucide line icons (ISC licence; icons/LICENSE-lucide.txt), drawn as one native
# freeform per icon so the PI can recolour or resize them in PowerPoint.  The subset
# and its provenance are rebuilt by icons/fetch_icons.py.
ICON_DIRS = [Path(__file__).resolve().parent / "icons",
             Path("/Users/au507860/REPOS/agent-skills/skills/scientific-presentation/icons")]
_ICON_SET = None
_PATH_CMDS = "MmLlHhVvCcSsQqTtAaZz"
_NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def icon_names():
    """The icons the kit can draw (see icons/fetch_icons.py to add more)."""
    global _ICON_SET
    if _ICON_SET is None:
        _ICON_SET = {}
        for base in ICON_DIRS:
            f = base / "lucide.json"
            if f.is_file():
                _ICON_SET = json.loads(f.read_text(encoding="utf-8"))["icons"]
                break
    return _ICON_SET


def _cubic(p0, p1, p2, p3, k=12):
    return [tuple((1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t ** 2 * c + t ** 3 * e
                  for a, b, c, e in zip(p0, p1, p2, p3)) for t in (j / k for j in range(1, k + 1))]


def _arc(x1, y1, rx, ry, phi, fa, fs, x2, y2):
    """SVG endpoint arc to points (SVG 1.1, appendix F.6.5)."""
    if rx == 0 or ry == 0 or (x1, y1) == (x2, y2):
        return [(x2, y2)]
    rx, ry = abs(rx), abs(ry)
    c, s = math.cos(math.radians(phi)), math.sin(math.radians(phi))
    dx, dy = (x1 - x2) / 2, (y1 - y2) / 2
    xp, yp = c * dx + s * dy, -s * dx + c * dy
    lam = xp ** 2 / rx ** 2 + yp ** 2 / ry ** 2
    if lam > 1:
        rx, ry = rx * math.sqrt(lam), ry * math.sqrt(lam)
    num = rx * rx * ry * ry - rx * rx * yp * yp - ry * ry * xp * xp
    den = rx * rx * yp * yp + ry * ry * xp * xp
    co = math.sqrt(max(0.0, num / den)) if den else 0.0
    if fa == fs:
        co = -co
    cxp, cyp = co * rx * yp / ry, -co * ry * xp / rx
    cx, cy = c * cxp - s * cyp + (x1 + x2) / 2, s * cxp + c * cyp + (y1 + y2) / 2

    def ang(ux, uy, vx, vy):
        return math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)

    t1 = ang(1, 0, (xp - cxp) / rx, (yp - cyp) / ry)
    dt = ang((xp - cxp) / rx, (yp - cyp) / ry, (-xp - cxp) / rx, (-yp - cyp) / ry)
    if not fs and dt > 0:
        dt -= 2 * math.pi
    elif fs and dt < 0:
        dt += 2 * math.pi
    k = max(2, int(abs(dt) / (math.pi / 16)) + 1)
    return [(cx + rx * math.cos(t) * c - ry * math.sin(t) * s, cy + rx * math.cos(t) * s + ry * math.sin(t) * c)
            for t in (t1 + dt * j / k for j in range(1, k + 1))]


def _svg_path(d):
    """Flatten an SVG path into [(points, closed), ...]."""
    i, n = 0, len(d)

    def skip():
        nonlocal i
        while i < n and d[i] in " ,\t\n\r":
            i += 1

    def num():
        nonlocal i
        skip()
        m = _NUM.match(d, i)
        if not m:
            raise ValueError(f"cannot read a number at {i} in path {d!r}")
        i = m.end()
        return float(m.group())

    def flag():
        nonlocal i
        skip()
        i += 1
        return d[i - 1] == "1"

    subs, cur = [], []
    x = y = sx = sy = 0.0
    cmd, last_c, last_q = None, None, None
    while True:
        skip()
        if i >= n:
            break
        if d[i] in _PATH_CMDS:
            cmd = d[i]
            i += 1
        elif cmd is None:
            raise ValueError(f"path does not start with a command: {d!r}")
        rel, C = cmd.islower(), cmd.upper()
        ox, oy = (x, y) if rel else (0.0, 0.0)
        if C == "Z":
            if cur:
                subs.append((cur, True))
                cur = []
            x, y = sx, sy
            last_c = last_q = None
            continue
        if not cur and C != "M":
            cur = [(x, y)]
        if C == "M":
            if len(cur) > 1:
                subs.append((cur, False))
            x, y = num() + ox, num() + oy
            sx, sy, cur = x, y, [(x, y)]
            cmd = "l" if rel else "L"
            last_c = last_q = None
            continue
        if C == "L":
            x, y = num() + ox, num() + oy
            cur.append((x, y))
            last_c = last_q = None
        elif C == "H":
            x = num() + ox
            cur.append((x, y))
            last_c = last_q = None
        elif C == "V":
            y = num() + oy
            cur.append((x, y))
            last_c = last_q = None
        elif C in "CS":
            if C == "C":
                p1 = (num() + ox, num() + oy)
            else:
                p1 = (2 * x - last_c[0], 2 * y - last_c[1]) if last_c else (x, y)
            p2 = (num() + ox, num() + oy)
            end = (num() + ox, num() + oy)
            cur += _cubic((x, y), p1, p2, end)
            last_c, last_q = p2, None
            x, y = end
        elif C in "QT":
            if C == "Q":
                q = (num() + ox, num() + oy)
            else:
                q = (2 * x - last_q[0], 2 * y - last_q[1]) if last_q else (x, y)
            end = (num() + ox, num() + oy)
            p1 = (x + 2 / 3 * (q[0] - x), y + 2 / 3 * (q[1] - y))
            p2 = (end[0] + 2 / 3 * (q[0] - end[0]), end[1] + 2 / 3 * (q[1] - end[1]))
            cur += _cubic((x, y), p1, p2, end)
            last_q, last_c = q, None
            x, y = end
        elif C == "A":
            rx, ry, rot = num(), num(), num()
            fa, fs = flag(), flag()
            ex, ey = num() + ox, num() + oy
            cur += _arc(x, y, rx, ry, rot, fa, fs, ex, ey)
            x, y = ex, ey
            last_c = last_q = None
    if len(cur) > 1:
        subs.append((cur, False))
    return subs


def _icon_contours(elems):
    out = []
    for tag, a in elems:
        f = {k: float(v) for k, v in a.items() if k not in ("d", "points") and _NUM.fullmatch(v.strip())}
        if tag == "path":
            out += _svg_path(a["d"])
        elif tag in ("circle", "ellipse"):
            rx = f.get("r", f.get("rx", 0.0))
            ry = f.get("r", f.get("ry", rx))
            cx, cy = f.get("cx", 0.0), f.get("cy", 0.0)
            out.append(([(cx + rx * math.cos(2 * math.pi * k / 48), cy + ry * math.sin(2 * math.pi * k / 48))
                         for k in range(48)], True))
        elif tag == "rect":
            x0, y0, w, h = f.get("x", 0.0), f.get("y", 0.0), f["width"], f["height"]
            rx = min(f.get("rx", f.get("ry", 0.0)), w / 2)
            ry = min(f.get("ry", rx), h / 2)
            if rx:
                out += _svg_path(f"M{x0 + rx},{y0} H{x0 + w - rx} A{rx},{ry} 0 0 1 {x0 + w},{y0 + ry} "
                                 f"V{y0 + h - ry} A{rx},{ry} 0 0 1 {x0 + w - rx},{y0 + h} H{x0 + rx} "
                                 f"A{rx},{ry} 0 0 1 {x0},{y0 + h - ry} V{y0 + ry} A{rx},{ry} 0 0 1 {x0 + rx},{y0} Z")
            else:
                out.append(([(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)], True))
        elif tag == "line":
            out.append(([(f["x1"], f["y1"]), (f["x2"], f["y2"])], False))
        elif tag in ("polyline", "polygon"):
            v = [float(t) for t in _NUM.findall(a["points"])]
            out.append((list(zip(v[0::2], v[1::2])), tag == "polygon"))
    return out


# ------------------------------------------------------------------- font metrics
_FONT_DIRS = [
    os.environ.get("HOUSE_DECK_FONT_DIR", ""),
    "/Library/Fonts",
    os.path.expanduser("~/Library/Fonts"),
    "/System/Library/Fonts",
    "/System/Library/Fonts/Supplemental",
    "/Applications/LibreOffice.app/Contents/Resources/fonts/truetype",
    "/usr/share/fonts/truetype/crosextra",
    "/usr/share/fonts/truetype/dejavu",
    "/usr/lib/libreoffice/share/fonts/truetype",
    *sorted(glob.glob("/opt/libreoffice*/share/fonts/truetype"), reverse=True),
    os.path.expanduser("~/.fonts"),
]
_FONT_FILES = {
    ("Arial", False): ("Arial.ttf", "arial.ttf"),
    ("Arial", True): ("Arial Bold.ttf", "arialbd.ttf"),
    ("AU Passata", False): ("AUPassata_Rg.ttf",),
    ("AU Passata", True): ("AUPassata_Bold.ttf",),
    ("AU Passata Light", False): ("AUPassata_Light.ttf",),
    ("Carlito", False): ("Carlito-Regular.ttf", "calibri.ttf"),
    ("Carlito", True): ("Carlito-Bold.ttf", "calibrib.ttf"),
    ("Menlo", False): ("Menlo.ttc", "DejaVuSansMono.ttf", "consola.ttf"),
    ("Menlo", True): ("Menlo.ttc", "DejaVuSansMono-Bold.ttf", "consolab.ttf"),
}
_font_path_cache = {}
_font_cache = {}


def font_path(family, bold=False):
    key = (family, bool(bold))
    if key not in _font_path_cache:
        found = None
        for directory in _FONT_DIRS:
            if not directory:
                continue
            for filename in _FONT_FILES.get(key, ()):
                path = os.path.join(directory, filename)
                if os.path.isfile(path):
                    found = path
                    break
            if found:
                break
        _font_path_cache[key] = found
    return _font_path_cache[key]


def missing_fonts(families):
    return [f for f in families if font_path(f) is None or font_path(f, True) is None]


def _pil_font(family, size, bold):
    key = (family, round(size * 8), bool(bold))
    if key not in _font_cache:
        path = font_path(family, bold)
        try:
            _font_cache[key] = ImageFont.truetype(path, max(1, int(round(size * 8)))) if path else None
        except Exception:
            _font_cache[key] = None
    return _font_cache[key]


def _width_in(text, size, family, bold):
    f = _pil_font(family, size, bold)
    if f is None:                      # crude fallback: 0.5 em per glyph (0.6 mono)
        return len(text) * size * (0.6 if family == "Menlo" else 0.5) / 72
    return f.getlength(text) / 8 / 72


# AU Passata carries Latin only; Greek and other scripts fall back to a face that
# has them, exactly as PowerPoint would, instead of silently rendering tofu.
FALLBACK_FONT = "Arial"
_CMAPS = {}


def _cmap(family):
    if family not in _CMAPS:
        cm = None
        path = font_path(family)
        if path:
            try:
                from fontTools.ttLib import TTFont
                with TTFont(path, fontNumber=0) as font:
                    cm = set(font.getBestCmap())
            except Exception:
                cm = None
        _CMAPS[family] = cm
    return _CMAPS[family]


def _script_runs(text, family):
    """Split text into (chunk, family) runs so each script uses a face that has it."""
    cm = _cmap(family)
    if cm is None:
        return [(text, family)]
    fb = _cmap(FALLBACK_FONT)
    out, cur, cur_f = [], "", family
    for ch in text:
        f = family if ord(ch) in cm else (FALLBACK_FONT if fb and ord(ch) in fb else family)
        if f != cur_f and cur:
            out.append((cur, cur_f))
            cur = ""
        cur_f, cur = f, cur + ch
    if cur:
        out.append((cur, cur_f))
    return out


def _text_width(text, size, family, bold):
    return sum(_width_in(chunk, size, fam, bold) for chunk, fam in _script_runs(text, family))


# ------------------------------------------------------------------- contrast
def _lum(hexv):
    def lin(c):
        c /= 255.0
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(int(hexv[i:i + 2], 16)) for i in (0, 2, 4))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(fg, bg):
    """WCAG 2.1 contrast ratio of two hex colours."""
    l1, l2 = _lum(fg), _lum(bg)
    if l1 < l2:
        l1, l2 = l2, l1
    return (l1 + 0.05) / (l2 + 0.05)


# ------------------------------------------------------------------ inline markup
TOKEN = re.compile(r"(\*\*.+?\*\*|__[^\n]+?__|\*[^*\n]+?\*|`[^`\n]+?`|\{[brgon]\|[^}]+?\})")
_TAG = {"b": "accent", "r": "red", "g": "green", "o": "orange", "n": "navy"}


def parse(text, look):
    """'a **b** {r|c} `d`' -> [(text, {bold, italic, underline, mono, color}), ...]"""
    out = []
    for part in TOKEN.split(str(text)):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            out.append((part[2:-2], {"bold": True}))
        elif part.startswith("__") and part.endswith("__"):
            out.append((part[2:-2], {"underline": True}))
        elif part.startswith("`") and part.endswith("`"):
            out.append((part[1:-1], {"mono": True}))
        elif part.startswith("{"):
            out.append((part[3:-1], {"bold": True, "color": look[_TAG[part[1]]]}))
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            out.append((part[1:-1], {"italic": True}))
        else:
            out.append((part, {}))
    return out


def _seg_font(seg, look, bold):
    mono = seg[1].get("mono", False)
    return look["mono"] if mono else look["font"], bool(bold or seg[1].get("bold", False))


def _wrap(paras, w, look):
    """Greedy word wrap of recorded paragraphs -> (height, widest line) in inches.
    paras: [(segs, size, bold, indent, gap, line), ...]"""
    total = widest = 0.0
    for segs, size, bold, indent, gap, line in paras:
        avail = max(0.3, w - indent)
        lines, cur = 1, 0.0
        for text, st in segs:
            family, sbold = _seg_font((text, st), look, bold)
            scale = 0.92 if st.get("mono") else 1.0
            for tok in re.split(r"(\n|[ \t]+)", text):
                if not tok:
                    continue
                if tok == "\n":
                    widest = max(widest, indent + cur)
                    lines, cur = lines + 1, 0.0
                    continue
                wdt = _text_width(tok, size * scale, family, sbold)
                if tok.isspace():
                    cur += wdt
                elif cur + wdt > avail and cur > 0:
                    widest = max(widest, indent + cur)
                    lines, cur = lines + 1, wdt
                else:
                    cur += wdt
        widest = max(widest, indent + cur)
        total += lines * size * 1.2 * line / 72 + gap / 72
    return total, widest


# ----------------------------------------------------------------------- equations
TEX_PREAMBLE = r"""\documentclass[border=1.5pt,multi=eqpage]{standalone}
\usepackage{amsmath,amssymb}
\usepackage[T1]{fontenc}
\usepackage{sansmathfonts}
\renewcommand{\familydefault}{\sfdefault}
\usepackage{xcolor}
\begin{document}
"""
EQ_DPI = 1200          # rendered at 10 pt, so 24 pt on a slide is ~500 dpi
EQ_BASE_PT = 10.0


def _tool(name, extra=()):
    return shutil.which(name) or next((p for p in extra if os.path.isfile(p)), None)


TECTONIC = _tool("tectonic", (os.path.expanduser("~/.local/bin/tectonic"), os.path.expanduser("~/bin/tectonic"),
                              os.path.expanduser("~/tectonic")))
PDFTOCAIRO = _tool("pdftocairo", (os.path.expanduser("~/anaconda3/bin/pdftocairo"),))
SOFFICE = _tool("soffice", ("/Applications/LibreOffice.app/Contents/MacOS/soffice",
                            "/Applications/LibreOffice.app/Contents/MacOS/soffice.bin"))


def render_equation(tex, color, cache_dir):
    """Typeset one display equation to a transparent PNG, cached by content hash."""
    key = hashlib.sha1(f"{TEX_PREAMBLE}|{color}|{tex}".encode("utf-8")).hexdigest()[:16]
    cache_dir = Path(cache_dir)
    out = cache_dir / f"{key}.png"
    if out.is_file():
        return out
    if TECTONIC is None or PDFTOCAIRO is None:
        raise RuntimeError("a new equation needs tectonic and pdftocairo (Poppler) on PATH; "
                           f"found tectonic={TECTONIC} pdftocairo={PDFTOCAIRO}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp, "eq.tex")
        src.write_text(TEX_PREAMBLE
                       + "\\begin{eqpage}\\color[HTML]{%s}$\\displaystyle %s$\\end{eqpage}\n" % (color, tex)
                       + "\\end{document}\n", encoding="utf-8")
        r = subprocess.run([TECTONIC, "-X", "compile", "eq.tex"], cwd=tmp, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("tectonic failed:\n" + r.stdout[-2000:] + r.stderr[-2000:])
        subprocess.run([PDFTOCAIRO, "-png", "-transp", "-r", str(EQ_DPI), "eq.pdf", "eq"],
                       cwd=tmp, check=True, capture_output=True)
        made = Path(tmp, "eq-1.png")
        if not made.is_file():
            raise RuntimeError("pdftocairo produced no equation page")
        shutil.copy(made, out)
    return out


# --------------------------------------------------------------------------- deck
ANCHOR = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}
ALIGN = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}


class Deck:
    """A scientific talk.  ``stem`` names the output files and seeds every GUID,
    so a rebuild of unchanged content is byte-identical.  Keep one stem per deck
    and commit each revision; git holds the versions, not the file name."""

    def __init__(self, stem, outdir, look="talk", label=None, title=None, presenters=None,
                 affiliation=None, event=None, allow_font_fallback=False):
        if look not in LOOKS:
            raise ValueError(f"unknown look {look!r}; choose from {sorted(LOOKS)}")
        self.look_name = look
        self.look = LOOKS[look]
        self.stem = stem
        self.outdir = Path(outdir)
        self.label = label or stem.replace("_", " ")
        self.title = title or self.label
        self.presenters = presenters
        self.affiliation = affiliation
        self.event = event
        self.sections = []
        self._section_colors = {}  # section name -> hex
        self._records = []
        self._jobs = []          # (slide_no, name, x, y, w, h, anchor, align, paras)
        self._obstacles = []     # (slide_no, name, x, y, w, h)
        self._glyphs = []        # (slide_no, text, mono)
        self._equations = set()
        self._bg = self.look["white"]
        self._inks = []          # (slide_no, colour, size, bold, background)
        self._visuals = {}       # slide_no -> [kind, ...]
        self._scale_problems = []
        self.changed = self.notes_changed = False

        families = [self.look["font"], self.look["mono"]]
        missing = missing_fonts(families)
        if missing and not allow_font_fallback:
            raise RuntimeError(
                "cannot measure text without these faces: " + ", ".join(missing)
                + ". Install them, set HOUSE_DECK_FONT_DIR, or pass allow_font_fallback=True for a draft "
                  "(a crude width estimate misplaces text).")
        self.allow_font_fallback = bool(missing)

        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = I(W), I(H)
        if self.look["theme"]:
            self._patch_theme()
        self._title_layout = self.prs.slide_layouts[5]      # "Title Only"
        self._title_layout.name = "Content"

    # ------------------------------------------------------------------ internals
    def _guid(self, kind):
        return "{" + str(uuid.uuid5(uuid.NAMESPACE_URL, f"house-deck/{self.stem}/{kind}")).upper() + "}"

    def _patch_theme(self):
        master = self.prs.slide_masters[0]
        part = next(rel.target_part for rel in master.part.rels.values() if rel.reltype.endswith("/theme"))
        root = etree.fromstring(part.blob)
        scheme = root.find(f".//{{{A}}}clrScheme")
        theme = self.look["theme"]
        scheme.set("name", theme["name"])
        for slot, hexv in theme.items():
            if slot == "name":
                continue
            node = scheme.find(f"{{{A}}}{slot}")
            if node is None:
                continue
            for child in list(node):
                node.remove(child)
            etree.SubElement(node, f"{{{A}}}srgbClr").set("val", hexv)
        for tag in ("majorFont", "minorFont"):
            latin = root.find(f".//{{{A}}}{tag}/{{{A}}}latin")
            if latin is not None:
                latin.set("typeface", self.look["font"])
        part._blob = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)

    @property
    def n(self):
        return len(self.prs.slides)

    @property
    def mx(self):
        return self.look["mx"]

    @property
    def cw(self):
        return W - 2 * self.look["mx"]

    def _no_shadow(self, shape):
        style = shape._element.find(qn("p:style"))
        if style is not None and style.find(qn("a:effectRef")) is not None:
            style.find(qn("a:effectRef")).set("idx", "0")
        try:
            shape.shadow.inherit = False
        except Exception:
            pass

    def _frame(self, shape, anchor="t", margin=0.0):
        tf = shape.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = ANCHOR[anchor]
        for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
            setattr(tf, side, I(margin))
        return tf

    def _runs(self, par, segs, size, color, bold):
        for text, st in segs:
            family, sbold = _seg_font((text, st), self.look, bold)
            scale = 0.92 if st.get("mono") else 1.0
            ink = st.get("color", color)
            if "color" in st and color == self.look["on_dark"] and contrast(ink, self._bg) < 4.5:
                ink = color
            for chunk, fam in _script_runs(text, family):
                r = par.add_run()
                r.text = chunk
                f = r.font
                f.name = fam
                f.size = Pt(size * scale)
                f.bold = sbold
                f.italic = bool(st.get("italic", False))
                if st.get("underline"):
                    f.underline = True
                f.color.rgb = RGBColor.from_string(ink)
                self._glyphs.append((self.n, chunk, fam))
                self._inks.append((self.n, ink, size * scale, sbold, self._bg))

    def _record(self, name, x, y, w, h, anchor, align, paras, owner=None):
        self._jobs.append((self.n, name, x, y, w, h, anchor, align, paras, owner))

    def _obstacle(self, name, x, y, w, h, key=None):
        self._obstacles.append((self.n, name, x, y, w, h, key))

    def _dark(self, slide):
        """Put the look's full-bleed dark field behind the slide content."""
        sp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, I(W), I(H))
        sp.name = "Background"
        self._no_shadow(sp)
        sp.fill.solid()
        sp.fill.fore_color.rgb = RGBColor.from_string(self.look["dark"])
        sp.line.fill.background()
        tree = slide.shapes._spTree
        tree.remove(sp._element)
        tree.insert(2, sp._element)
        return sp

    def _slide(self, dark=False):
        s = self.prs.slides.add_slide(self._title_layout)
        self._bg = self.look["dark"] if dark else self.look["white"]
        if dark:
            self._dark(s)
        return s

    @contextlib.contextmanager
    def _on(self, bg):
        """Record text drawn on a panel, band or cell against that fill, not the slide."""
        prev = self._bg
        self._bg = bg
        try:
            yield
        finally:
            self._bg = prev

    def _spaced(self, run, pts=1.4):
        run._r.get_or_add_rPr().set("spc", str(int(pts * 100)))

    def _kicker(self, slide, text, y=0.20, dark=False, color=None):
        """Small letter-spaced uppercase label above the title: where the talk is now."""
        tb = self.text(slide, self.mx, y, self.cw, 0.24, str(text).upper(), size=11,
                       color=color or (self.look["on_dark_accent"] if dark else self.look["gray"]),
                       bold=True, name="Kicker", check=False)
        for par in tb.text_frame.paragraphs:
            for r in par.runs:
                self._spaced(r)
        return tb

    def _hairline(self, slide, y, dark=False):
        return self.rule(slide, self.mx, y, W - self.mx, y,
                         color=self.look["dark2"] if dark else self.look["rule"], width=0.75)

    def _accent_bar(self, slide, x, y, w=1.5, h=0.05, color=None):
        sp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, I(x), I(y), I(w), I(h))
        sp.name = "Accent bar"
        self._no_shadow(sp)
        sp.fill.solid()
        sp.fill.fore_color.rgb = RGBColor.from_string(color or self.look["accent"])
        sp.line.fill.background()
        return sp

    def _number(self, slide, dark=False):
        tb = slide.shapes.add_textbox(I(W - self.mx - 0.7), I(7.0), I(0.7), I(0.3))
        tb.name = "Slide number"
        p = self._frame(tb).paragraphs[0]
        p.alignment = PP_ALIGN.RIGHT
        fld = etree.SubElement(p._p, qn("a:fld"), id=self._guid(f"num/{self.n}"), type="slidenum")
        rpr = etree.SubElement(fld, qn("a:rPr"), lang="en-US", sz=str(int(self.look["num_sz"] * 100)))
        fill = etree.SubElement(rpr, qn("a:solidFill"))
        etree.SubElement(fill, qn("a:srgbClr")).set("val", self.look["on_dark_accent"] if dark else self.look["gray"])
        etree.SubElement(rpr, qn("a:latin")).set("typeface", self.look["font"])
        etree.SubElement(fld, qn("a:t")).text = f"{self.n:02d}"

    def _notes(self, slide, notes, source=None, key_points=None, link=None, addresses=None):
        parts = []
        if link:
            parts.append(f"Bridge: {str(link).strip()}")
        if addresses:
            parts.append(f"Addresses: {str(addresses).strip()}")
        if key_points:
            parts.append("Key points to mention\n" + "\n".join(f"- {p}" for p in key_points))
        if notes:
            parts.append(str(notes).strip())
        if source:
            parts.append(f"Source: {source}")
        if parts:
            slide.notes_slide.notes_text_frame.text = "\n\n".join(parts)

    def _title(self, slide, text, size=None, color=None, y=None, h=None, dark=False):
        size = self.look["title_sz"] if size is None else size
        color = color or (self.look["on_dark"] if dark else self.look["navy"])
        y = self.look["title_y"] if y is None else y
        h = self.look["title_h"] if h is None else h
        ph = slide.shapes.title
        ph.left, ph.top, ph.width, ph.height = I(self.mx), I(y), I(self.cw), I(h)
        tf = self._frame(ph, "m")
        paras = []
        for i, line in enumerate(str(text).split("\n")):
            par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            par.alignment = PP_ALIGN.LEFT
            segs = parse(line, self.look)
            self._runs(par, segs, size, color, True)
            if size >= 28:                       # display sizes read better slightly tighter
                for r in par.runs:
                    self._spaced(r, -0.4)
            paras.append((segs, size, True, 0.0, 0.0, 0.96))
        self._record("title", self.mx, y, self.cw, h, "m", "l", paras)
        return ph

    # --------------------------------------------------------------------- text
    def text(self, slide, x, y, w, h, content, size=None, color=None, align="l", anchor="t",
             bold=False, name=None, line=1.0, check=True, owner=None):
        size = self.look["body_sz"] if size is None else size
        color = color or self.look["ink"]
        tb = slide.shapes.add_textbox(I(x), I(y), I(w), I(h))
        tb.name = name or "Text"
        tf = self._frame(tb, anchor)
        paras = []
        for i, ln in enumerate(str(content).split("\n")):
            par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            par.alignment = ALIGN[align]
            segs = parse(ln, self.look)
            self._runs(par, segs, size, color, bold)
            paras.append((segs, size, bold, 0.0, 0.0, line))
        self._record(tb.name, x, y, w, h, anchor, align, paras, owner=owner)
        return tb

    def bullets(self, slide, x, y, w, h, items, size=None, sub=None, gap=10, anchor="t",
                color=None, name="Bullets"):
        """items: strings, or (string, 1) for a sub-bullet."""
        size = self.look["bullet_sz"] if size is None else size
        sub = size - 3 if sub is None else sub
        color = color or self.look["ink"]
        tb = slide.shapes.add_textbox(I(x), I(y), I(w), I(h))
        tb.name = name
        tf = self._frame(tb, anchor)
        paras = []
        for i, it in enumerate(items):
            txt, lvl = (it, 0) if isinstance(it, str) else it
            par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            sz = size if lvl == 0 else sub
            sp = gap if lvl == 0 else gap * 0.5
            par.space_after = Pt(sp)
            segs = parse(txt, self.look)
            self._runs(par, segs, sz, color, False)
            mar, ind = [(0.36, -0.36), (0.82, -0.30)][lvl]
            ppr = par._p.get_or_add_pPr()
            ppr.set("marL", str(int(I(mar))))
            ppr.set("indent", str(int(I(ind))))
            clr = etree.SubElement(ppr, qn("a:buClr"))
            etree.SubElement(clr, qn("a:srgbClr")).set("val", self.look["accent"])
            etree.SubElement(ppr, qn("a:buFont")).set("typeface", self.look["font"])
            etree.SubElement(ppr, qn("a:buChar")).set("char", "\u2022" if lvl == 0 else "\u2013")
            paras.append((segs, sz, False, mar, sp, 1.0))
        self._record(name, x, y, w, h, anchor, "l", paras)
        return tb

    def cite(self, slide, x, y, w, content, size=None, align="r"):
        """A short grey source line inside the body."""
        size = self.look["cite_sz"] if size is None else size
        return self.text(slide, x, y, w, 0.32, content, size=size, color=self.look["gray"],
                         align=align, name="Source", check=False)

    def link(self, slide, x, y, w, label, url, size=None, align="l"):
        size = self.look["body_sz"] if size is None else size
        tb = self.text(slide, x, y, w, 0.5, label, size=size, color=self.look["accent"],
                       align=align, bold=True, name="Link", check=False)
        run = tb.text_frame.paragraphs[0].runs[0]
        run.hyperlink.address = url
        run.font.underline = True
        return tb

    def quote(self, slide, x, y, w, content, who=None, size=None):
        """A quotation in italics behind an accent bar, with a grey attribution.
        Returns the y below it.  Quote real people and real sources only."""
        size = self.look["body_sz"] + 2 if size is None else size
        body = "\n".join(ln if "*" in ln else f"*{ln}*" for ln in str(content).split("\n"))
        tx, tw = x + 0.35, w - 0.35
        need, _ = _wrap([(parse(ln, self.look), size, False, 0.0, 0.0, 1.0) for ln in body.split("\n")],
                        tw, self.look)
        self.text(slide, tx, y, tw, need + 0.05, body, size=size, name="Quote")
        yy = y + need + 0.12
        if who:
            self.text(slide, tx, yy, tw, 0.36, f"\u2014 {who}", size=max(size - 6, 14),
                      color=self.look["gray"], name="Quote source")
            yy += 0.40
        return yy

    def symbols(self, slide, x, y, w, rows, size=None, sym_w=1.6, gap=0.14):
        """The legend under an equation: ``rows`` of (tex, meaning), each symbol
        typeset like the equation and each meaning in plain words.  Returns the y
        below the last row.  Every symbol the equation shows gets a row."""
        size = self.look["body_sz"] if size is None else size
        tx, tw = x + sym_w + 0.25, w - sym_w - 0.25
        for tex, meaning in rows:
            png = render_equation(tex, self.look["navy"], self.outdir / "equations")
            self._equations.add(tex)
            with Image.open(png) as im:
                pw, ph = im.size
            k = size / EQ_BASE_PT / EQ_DPI
            sw, sh = pw * k, ph * k
            if sw > sym_w:
                sw, sh = sym_w, sh * sym_w / sw
            need, _ = _wrap([(parse(meaning, self.look), size, False, 0.0, 0.0, 1.0)], tw, self.look)
            row_h = max(need, sh)
            pic = slide.shapes.add_picture(str(png), I(x + sym_w - sw), I(y + (row_h - sh) / 2), I(sw), I(sh))
            pic.name = "Symbol"
            pic._element.nvPicPr.cNvPr.set("descr", f"Symbol: {tex}")
            self._obstacle("Symbol", x + sym_w - sw, y + (row_h - sh) / 2, sw, sh)
            self.text(slide, tx, y, tw, row_h + 0.05, meaning, size=size, anchor="m", name="Symbol meaning")
            y += row_h + gap
        return y - gap

    def stat(self, slide, x, y, w, number, label, size=44, color=None, align="l", label_size=16,
             panel=False):
        """A big number with a short label under it.  Returns the y below the pair.
        ``panel`` seats the pair on a pale card so a column of numbers reads as a unit."""
        color = color or self.look["accent"]
        nh = size * 1.2 / 72
        if panel:
            self.card(slide, x - 0.18, y - 0.14, w + 0.36, nh + 0.86, name="Stat panel")
        with self._on(self.look["card"] if panel else self._bg):
            self.text(slide, x, y, w, nh, number, size=size, color=color, bold=True, align=align,
                      name="Stat value", check=False)
            self.text(slide, x, y + nh + 0.03, w, 0.7, label, size=label_size, color=self.look["ink"],
                      align=align, name="Stat label", check=False)
        return y + nh + 0.03 + 0.7

    def stat_row(self, slide, x, y, w, items, gap=0.35, size=44, label_size=16):
        """items: [(number, label), ...] spread across w."""
        n = len(items)
        cw = (w - gap * (n - 1)) / n
        for i, (number, label) in enumerate(items):
            self.stat(slide, x + i * (cw + gap), y, cw, number, label, size=size, label_size=label_size)
        return y + size * 1.2 / 72 + 0.73

    # ------------------------------------------------------------------- shapes
    def card(self, slide, x, y, w, h, fill=None, name="Card"):
        sp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, I(x), I(y), I(w), I(h))
        sp.name = name
        sp.adjustments[0] = min(0.5, RADIUS / max(0.01, min(w, h)))
        self._no_shadow(sp)
        sp.fill.solid()
        sp.fill.fore_color.rgb = RGBColor.from_string(fill or self.look["card"])
        sp.line.fill.background()
        return sp

    def box(self, slide, x, y, w, h, content, tone="blue", size=None, align="c", anchor="m",
            small_rest=False, name=None, line_w=1.25, ink=None, mark=True, icon=None):
        """A labelled diagram node. Saturated tones carry white text.  ``icon``
        puts a Lucide icon on the left, in the text colour, so the node is
        recognised before it is read."""
        if mark:
            self._mark("diagram")
        size = self.look["body_sz"] if size is None else size
        fill, line = self.look["tones"][tone]
        sp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, I(x), I(y), I(w), I(h))
        sp.name = name or "Box"
        sp.adjustments[0] = min(0.5, RADIUS / max(0.01, min(w, h)))
        self._no_shadow(sp)
        sp.fill.solid()
        sp.fill.fore_color.rgb = RGBColor.from_string(fill)
        if fill.upper() == "FFFFFF":            # white on white needs an edge; nothing else does
            sp.line.color.rgb = RGBColor.from_string(self.look["rule"] if line == fill else line)
            sp.line.width = Pt(0.75)
        else:
            sp.line.fill.background()
        tf = self._frame(sp, anchor, margin=0.1)
        if ink is None:
            ink = max((self.look["ink"], self.look["on_dark"]), key=lambda color: contrast(color, fill))
        lm = 0.1
        if icon:
            isz = min(0.62, h - 0.3)
            self.icon(slide, icon, x + 0.2, y + (h - isz) / 2, isz, color=ink)
            lm = 0.2 + isz + 0.15
            tf.margin_left = I(lm)
        paras = []
        with self._on(fill):
            for i, ln in enumerate(str(content).split("\n")):
                par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
                par.alignment = ALIGN[align]
                sz = size - 4 if (small_rest and i > 0) else size
                segs = parse(ln, self.look)
                self._runs(par, segs, sz, ink, False)
                paras.append((segs, sz, False, 0.2, 0.0, 1.0))
        self._record(sp.name, x + lm, y + 0.1, w - lm - 0.1, h - 0.2, anchor, align, paras)
        return sp

    def chip(self, slide, x, y, label, tone="navy", size=12, h=0.34, w=None):
        fill, line = self.look["tones"][tone]
        w = w or (0.34 + 0.085 * len(label))
        ink = max((self.look["navy"], self.look["on_dark"]), key=lambda color: contrast(color, fill))
        sp = self.box(slide, x, y, w, h, label, tone=tone, size=size, name="Chip", ink=ink, mark=False)
        sp.adjustments[0] = 0.5
        for par in sp.text_frame.paragraphs:
            for r in par.runs:
                r.font.bold = True
        return sp

    def rule(self, slide, x1, y1, x2, y2, color=None, width=1.0):
        c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, I(x1), I(y1), I(x2), I(y2))
        c.name = "Rule"
        self._no_shadow(c)
        c.line.color.rgb = RGBColor.from_string(color or self.look["rule"])
        c.line.width = Pt(width)
        return c

    def arrow(self, slide, x1, y1, x2, y2, color=None, width=1.75):
        c = self.rule(slide, x1, y1, x2, y2, color=color or self.look["line"], width=width)
        c.name = "Arrow"
        tail = etree.SubElement(c.line._get_or_add_ln(), qn("a:tailEnd"))
        tail.set("type", "triangle")
        tail.set("w", "med")
        tail.set("len", "med")
        return c

    def band(self, slide, content, tone="teal", size=None, y=None, h=None):
        """The one line to remember, on a pale rounded card.  Must stay on one
        line; the body above it ends at ``band_top``."""
        size = self.look["bullet_sz"] if size is None else size
        y = self.look["band_y"] if y is None else y
        h = self.look["band_h"] if h is None else h
        fill, bar, col = self.look["bands"][tone]
        sp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, I(self.mx), I(y), I(self.cw), I(h))
        sp.name = "Take-home"
        sp.adjustments[0] = min(0.5, RADIUS / max(0.01, min(self.cw, h)))
        self._no_shadow(sp)
        sp.fill.solid()
        sp.fill.fore_color.rgb = RGBColor.from_string(fill)
        sp.line.fill.background()
        tf = self._frame(sp, "m", margin=0.05)
        tf.margin_left = I(0.4)
        par = tf.paragraphs[0]
        par.alignment = PP_ALIGN.LEFT
        segs = parse(content, self.look)
        with self._on(fill):
            self._runs(par, segs, size, col, True)
        self._record("Take-home", self.mx + 0.4, y, self.cw - 0.5, h, "m", "l",
                     [(segs, size, True, 0.0, 0.0, 1.0)])
        return sp

    # ----------------------------------------------------------------- pictures
    def asset(self, name):
        """Resolve a brand asset or figure from the deck folder, then the shared dirs."""
        for base in (self.outdir / "assets", self.outdir / "figures" / "own", self.outdir, *ASSET_DIRS):
            path = Path(base) / name
            if path.is_file():
                return path
        raise FileNotFoundError(
            f"asset {name!r} not found; looked in " + ", ".join(
                str(p) for p in (self.outdir / "assets", self.outdir / "figures" / "own", *ASSET_DIRS)))

    def logo(self, name, dark=False):
        """Brand asset path; on a dark slide the black AU wordmark is recoloured
        white (alpha preserved) into assets/_white/, since no white copy ships."""
        path = self.asset(name)
        if not dark or name != "logo_au_black.png":
            return path
        out = self.outdir / "assets" / "_white" / name
        if not out.is_file():
            out.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(path) as im:
                white = Image.new("RGBA", im.size, (255, 255, 255, 255))
                white.putalpha(im.convert("RGBA").getchannel("A"))
                white.save(out)
        return out

    def image_background(self, slide, path, alt):
        """Fill the slide with an editable, centre-cropped photograph or illustration.

        Check the rendered text against the actual image. The contrast checker
        measures solid fills; use a clear area or a solid panel behind labels.
        """
        w, h = self.prs.slide_width, self.prs.slide_height
        pic = slide.shapes.add_picture(str(path), 0, 0, w, h)
        pic._element.crop_to_fit(pic.image.size, (w, h))
        pic.name = "Background image"
        self._mark("figure")
        pic._element.nvPicPr.cNvPr.set("descr", alt)
        tree = slide.shapes._spTree
        # The group's two property nodes precede its drawable shapes.
        layer = 3 if slide.shapes[0].name == "Background" else 2
        tree.remove(pic._element)
        tree.insert(layer, pic._element)
        return pic

    def figure(self, slide, path, x, y, w, h, crop=(0, 0, 0, 0), align="c", valign="m", alt=None,
               frame=False, kind="figure"):
        """Fit an image inside the box keeping its aspect; crop = fractions (l, t, r, b).
        ``kind="overview"`` marks the report's method-overview figure (Fig. 1, the
        graphical abstract), which the arc check accepts as the method at a glance.
        Returns the placed rectangle (x, y, w, h) so points can be set beside it."""
        path = Path(path)
        with Image.open(path) as im:
            pw, ph = im.size
            house = "DeckFigure" in im.info
            dpi = float((im.info.get("dpi") or (FIG_DPI,))[0]) or FIG_DPI
        cl, ct, cr, cb = crop
        aspect = (pw * (1 - cl - cr)) / (ph * (1 - ct - cb))
        fw, fh = (h * aspect, h) if w / h > aspect else (w, w / aspect)
        fx = x + {"l": 0, "c": (w - fw) / 2, "r": w - fw}[align]
        fy = y + {"t": 0, "m": (h - fh) / 2, "b": h - fh}[valign]
        pic = slide.shapes.add_picture(str(path), I(fx), I(fy))
        pic.crop_left, pic.crop_top, pic.crop_right, pic.crop_bottom = cl, ct, cr, cb
        pic.left, pic.top, pic.width, pic.height = I(fx), I(fy), I(fw), I(fh)
        pic.name = path.stem
        pic._element.nvPicPr.cNvPr.set("descr", alt or path.stem.replace("_", " "))
        if frame:
            self.rule(slide, fx, fy + fh, fx + fw, fy + fh)
        self._obstacle(pic.name, fx, fy, fw, fh)
        self._mark(kind)
        if house:
            ratio = fw / (pw * (1 - cl - cr) / dpi)
            if not 0.9 <= ratio <= 1.3:
                self._scale_problems.append(
                    f"slide {self.n}: {path.name} is shown at {ratio:.0%} of the size it was drawn at, so its "
                    f"labels change point size; draw it with new_figure({fw:.2f}, {fh:.2f})")
        return fx, fy, fw, fh

    def report_figure(self, slide, path, x, y, w, h, crop=(0, 0, 0, 0), label_pt=None, align="c", valign="m",
                      alt=None, kind="figure", min_pt=10):
        """A figure straight from the repo's technical report, as large as the box allows.
        A PDF is rendered from its vectors at the resolution the placed size needs, so it is
        sharp at any scale (cached in assets/report/); a PNG is placed as it is.  ``crop``
        (l, t, r, b fractions) picks one panel; crop the next panel on the next slide to build
        a busy figure up.  ``label_pt`` is the size the report set its labels in (7 for a
        6.5-in figure at 7 pt): the kit then checks they read at ``min_pt`` (10) or more
        where placed, and says how to fix it if not; aim for 12.  Use report figures freely:
        a figure the PI already made and trusts is usually the best picture on the slide.
        To change it mildly (bigger text, deck colours, one highlight), run the report's
        figure code under ``capture_figures`` and pass the figure to ``adapt_figure``.
        Returns the placed rectangle (x, y, w, h)."""
        path = Path(path)
        cl, ct, cr, cb = crop
        if path.suffix.lower() == ".pdf":
            raw = path.read_bytes()
            box = re.search(rb"/MediaBox\s*\[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", raw)
            nat_w = (float(box.group(3)) - float(box.group(1))) / 72 if box else 6.5
            need = w / max(0.01, nat_w * (1 - cl - cr))          # how much the placed figure is enlarged
            dpi = int(min(600, max(200, math.ceil(FIG_DPI * need / 50) * 50)))
            out = self.outdir / "assets" / "report" / f"{path.stem}-{hashlib.sha1(raw).hexdigest()[:10]}-{dpi}.png"
            if not out.exists():
                if not PDFTOCAIRO:
                    raise RuntimeError("a PDF report figure needs pdftocairo (Poppler); place the PNG instead")
                out.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory() as tmp:
                    subprocess.run([PDFTOCAIRO, "-png", "-singlefile", "-r", str(dpi), str(path),
                                    str(Path(tmp) / "fig")], check=True, capture_output=True)
                    with Image.open(Path(tmp) / "fig.png") as im:
                        im.save(out, dpi=(dpi, dpi))              # no timestamps: rebuilds stay identical
            png = out
        else:
            png = path
        with Image.open(png) as im:
            pw = im.size[0]
            dpi_in = float((im.info.get("dpi") or (FIG_DPI,))[0]) or FIG_DPI
        fx, fy, fw, fh = self.figure(slide, png, x, y, w, h, crop=crop, align=align, valign=valign,
                                     alt=alt or f"Report figure {path.stem}", kind=kind)
        self._mark("report")
        scale = fw / max(0.01, pw / dpi_in * (1 - cl - cr))
        if label_pt and label_pt * scale < min_pt - 0.25:
            self._scale_problems.append(
                f"slide {self.n}: {path.name} labels read at {label_pt * scale:.0f} pt ({label_pt} pt × {scale:.0%}); "
                f"crop to the panel this slide needs, give the figure more of the slide, or re-render it "
                f"from the report's figure script with larger text")
        return fx, fy, fw, fh

    def equation(self, slide, x, y, w, h, tex, size=24, color=None, align="c", valign="m",
                 panel=True):
        """A display equation at ``size`` pt, typeset by tectonic and cached in
        <outdir>/equations/.  ``panel`` seats it on a pale card with an accent bar."""
        color = color or self.look["ink"]
        png = render_equation(tex, color, self.outdir / "equations")
        self._equations.add(tex)
        self._mark("equation")
        with Image.open(png) as im:
            pw, ph = im.size
        want_w = pw / EQ_DPI * size / EQ_BASE_PT
        want_h = ph / EQ_DPI * size / EQ_BASE_PT
        k = min(1.0, w / want_w, h / want_h)
        want_w, want_h = want_w * k, want_h * k
        fx = x + {"l": 0, "c": (w - want_w) / 2, "r": w - want_w}[align]
        fy = y + {"t": 0, "m": (h - want_h) / 2, "b": h - want_h}[valign]
        if panel:
            self.card(slide, fx - 0.45, fy - 0.28, want_w + 0.9, want_h + 0.56, name="Equation panel")
        pic = slide.shapes.add_picture(str(png), I(fx), I(fy), I(want_w), I(want_h))
        pic.name = "Equation"
        pic._element.nvPicPr.cNvPr.set("descr", f"Equation: {tex}")
        self._obstacle("Equation", fx, fy, want_w, want_h)
        return fx, fy, want_w, want_h

    def fig_side(self, slide, fig, points=(), stats=(), fig_w=7.3, fig_h=4.6, gap=0.4,
                 point_size=None, crop=(0, 0, 0, 0), y=None, alt=None):
        """Figure left; a column of big numbers then bullet points right."""
        y0 = self.look["top"] if y is None else y
        placed = self.figure(slide, fig, self.mx, y0, fig_w, fig_h, crop=crop, align="l", valign="t", alt=alt)
        cx = self.mx + fig_w + gap
        cw = W - self.mx - cx
        yy = y0
        for number, label in stats:
            yy = self.stat(slide, cx, yy, cw, number, label, panel=True) + 0.16
        if points:
            self.bullets(slide, cx, yy + 0.05, cw, self.look["bot"] - yy - 0.05, points,
                         size=point_size or self.look["body_sz"], gap=8)
        return placed

    def fig_wide(self, slide, fig, points=(), fig_h=3.9, crop=(0, 0, 0, 0), point_size=None,
                 y=None, cols=1, alt=None):
        """Wide figure on top, bullet points underneath (optionally in columns)."""
        y0 = self.look["top"] if y is None else y
        fx, fy, fw, fh = self.figure(slide, fig, self.mx, y0, self.cw, fig_h, crop=crop, valign="t", alt=alt)
        if points:
            py = fy + fh + 0.25
            point_size = point_size or self.look["body_sz"]
            if cols == 1:
                self.bullets(slide, self.mx, py, self.cw, self.look["bot"] - py, points, size=point_size, gap=8)
            else:
                per = math.ceil(len(points) / cols)
                cw = (self.cw - 0.4 * (cols - 1)) / cols
                for c in range(cols):
                    chunk = points[c * per:(c + 1) * per]
                    if chunk:
                        self.bullets(slide, self.mx + c * (cw + 0.4), py, cw, self.look["bot"] - py,
                                     chunk, size=point_size, gap=8)
        return fx, fy, fw, fh

    # -------------------------------------------------------------------- table
    def table(self, slide, x, y, w, rows, col_w=None, size=None, row_h=0.55, align=None,
              colors=None, header=True):
        size = self.look["table_sz"] if size is None else size
        nr, nc = len(rows), len(rows[0])
        col_w = col_w or [w / nc] * nc
        gf = slide.shapes.add_table(nr, nc, I(x), I(y), I(w), I(row_h * nr))
        gf.name = "Table"
        self._mark("table")
        owner = f"table@{self.n}/{x:.2f},{y:.2f}"
        tbl = gf.table
        tblPr = gf._element.graphic.graphicData.tbl.tblPr
        sid = tblPr.find(qn("a:tableStyleId"))
        if sid is None:
            sid = etree.SubElement(tblPr, qn("a:tableStyleId"))
        sid.text = NO_STYLE_NO_GRID
        tbl.first_row, tbl.horz_banding = header, False
        for c in range(nc):
            tbl.columns[c].width = I(col_w[c])
        for r in range(nr):
            tbl.rows[r].height = I(row_h)
            for c in range(nc):
                cell = tbl.cell(r, c)
                head = header and r == 0
                cell_fill = self.look["white"]
                cell.fill.solid()
                cell.fill.fore_color.rgb = RGBColor.from_string(cell_fill)
                cell.margin_left = cell.margin_right = I(0.15)
                cell.margin_top = cell.margin_bottom = I(0.04)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                tcPr = cell._tc.get_or_add_tcPr()
                lnB = etree.SubElement(tcPr, qn("a:lnB"), w="19050" if head else "9525")
                etree.SubElement(etree.SubElement(lnB, qn("a:solidFill")), qn("a:srgbClr")).set(
                    "val", self.look["ink"] if head else self.look["rule"])
                cell.text_frame.word_wrap = True
                par = cell.text_frame.paragraphs[0]
                par.alignment = ALIGN[(align or {}).get(c, "l")]
                segs = parse(str(rows[r][c]), self.look)
                strong = head or (r, c) in (colors or {})
                ink = self.look["ink"] if head else (colors or {}).get((r, c), self.look["ink"])
                with self._on(cell_fill):
                    self._runs(par, segs, size, ink, strong)
                self._record(f"Table cell [{r},{c}]", x + sum(col_w[:c]) + 0.15, y + r * row_h + 0.04,
                             col_w[c] - 0.3, row_h - 0.08, "m", (align or {}).get(c, "l"),
                             [(segs, size, strong, 0.0, 0.0, 1.0)], owner=owner)
        self._obstacle("Table", x, y, w, row_h * nr, key=owner)
        return gf

    def bar_chart(self, slide, x, y, w, h, categories, series, colors=None, size=14, fmt="0.00",
                  horizontal=True, legend=None):
        """Native PowerPoint chart (editable data), house-styled.  series: [(name, values)]."""
        data = CategoryChartData()
        data.categories = categories
        for name, values in series:
            data.add_series(name, values)
        kind = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
        gf = slide.shapes.add_chart(kind, I(x), I(y), I(w), I(h), data)
        gf.name = "Chart"
        self._mark("chart")
        ch = gf.chart
        ch.has_title = False
        ch.has_legend = len(data) > 1 if legend is None else legend
        ch.font.name = self.look["font"]
        ch.font.size = Pt(size)
        ch.font.color.rgb = RGBColor.from_string(self.look["ink"])
        plot = ch.plots[0]
        plot.gap_width = 45
        plot.has_data_labels = True
        dl = plot.data_labels
        dl.number_format, dl.number_format_is_linked = fmt, False
        dl.position = XL_LABEL_POSITION.OUTSIDE_END
        dl.font.size = Pt(size)
        palette = colors or MARKS
        for i, ser in enumerate(plot.series):
            ser.format.fill.solid()
            ser.format.fill.fore_color.rgb = RGBColor.from_string(palette[i % len(palette)])
            ser.format.line.fill.background()
        cat, val = ch.category_axis, ch.value_axis
        if horizontal:
            cat.reverse_order = True
        cat.format.line.color.rgb = RGBColor.from_string(self.look["rule"])
        cat.has_major_gridlines = False
        cat.tick_labels.font.size = Pt(size)
        val.visible = False
        val.has_major_gridlines = False
        self._obstacle("Chart", x, y, w, h)
        return gf

    # ------------------------------------------------------------------ visuals
    def _mark(self, kind):
        self._visuals.setdefault(self.n, []).append(kind)

    def _shape(self, slide, kind, x, y, w, h, fill=None, line=None, line_w=1.0, name="Shape"):
        sp = slide.shapes.add_shape(kind, I(x), I(y), I(w), I(h))
        sp.name = name
        self._no_shadow(sp)
        if fill:
            sp.fill.solid()
            sp.fill.fore_color.rgb = RGBColor.from_string(fill)
        else:
            sp.fill.background()
        if line:
            sp.line.color.rgb = RGBColor.from_string(line)
            sp.line.width = Pt(line_w)
        else:
            sp.line.fill.background()
        return sp

    def _dash(self, connector):
        connector.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        return connector

    def _ink_on(self, fill):
        return max((self.look["ink"], self.look["white"]), key=lambda c: contrast(c, fill))

    def icon(self, slide, name, x, y, size=0.6, color=None, weight=1.0):
        """Draw a Lucide line icon as one editable freeform, ``size`` inches square.
        Icons name a thing (people, a reference panel, a laptop); they are labels
        for the eye, not evidence, so they never count as a slide's picture."""
        icons = icon_names()
        if name not in icons:
            raise KeyError(f"no icon {name!r}; add it to icons/fetch_icons.py NAMES or choose from "
                           + ", ".join(sorted(icons)))
        unit = 100                                    # local units per icon unit: integer precision
        contours = [(pts, closed) for pts, closed in _icon_contours(icons[name]) if len(pts) > 1]
        fb = None
        for pts, closed in contours:
            q = [(int(round(px * unit)), int(round(py * unit))) for px, py in pts]
            if fb is None:
                fb = slide.shapes.build_freeform(q[0][0], q[0][1], scale=I(size) / (24 * unit))
            else:
                fb.move_to(*q[0])
            fb.add_line_segments(q[1:], close=closed)
        sp = fb.convert_to_shape(I(x), I(y))
        sp.name = f"Icon {name}"
        self._no_shadow(sp)
        sp.fill.background()
        sp.line.color.rgb = RGBColor.from_string(color or self.look["navy"])
        sp.line.width = Pt(size * 72 * 2 / 24 * weight)
        ln = sp.line._get_or_add_ln()
        ln.set("cap", "rnd")
        etree.SubElement(ln, qn("a:round"))
        self._obstacle(sp.name, x, y, size, size)
        self._mark("icon")
        return sp

    def new_figure(self, w, h, nrows=1, ncols=1, **kwargs):
        """A matplotlib figure drawn at the size it will have on the slide, in the
        deck's face and palette: 16 pt labels stay 16 pt.  Returns (fig, axes).
        Place it with ``fig_wide``/``fig_side``/``figure`` in a box of the same
        size; ``save_figure`` tags the PNG so the kit can check the scale."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from cycler import cycler
        lk = self.look
        plt.rcParams.update({
            "font.family": "sans-serif", "font.sans-serif": [lk["font"], "Arial", "DejaVu Sans"],
            "font.size": 16, "axes.labelsize": 16, "axes.titlesize": 16, "xtick.labelsize": 14,
            "ytick.labelsize": 14, "legend.fontsize": 14, "legend.frameon": False,
            "text.color": "#" + lk["ink"], "axes.labelcolor": "#" + lk["ink"],
            "axes.edgecolor": "#" + lk["line"], "xtick.color": "#" + lk["gray"], "ytick.color": "#" + lk["gray"],
            "axes.linewidth": 1.0, "xtick.major.size": 4, "ytick.major.size": 0,
            "xtick.minor.size": 0, "ytick.minor.size": 0, "xtick.major.width": 1.0,
            "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
            "axes.axisbelow": True, "grid.color": "#" + lk["rule"], "grid.linewidth": 0.8,
            "axes.prop_cycle": cycler(color=["#" + c for c in MARKS]),
            "lines.linewidth": 2.6, "lines.markersize": 8, "svg.fonttype": "none",
        })
        kwargs.setdefault("layout", "constrained")
        return plt.subplots(nrows, ncols, figsize=(w, h), dpi=FIG_DPI, **kwargs)

    def save_figure(self, fig, name):
        """Save a ``new_figure`` into <deck>/assets/ as a tagged PNG; returns the path."""
        import matplotlib.pyplot as plt
        out = self.outdir / "assets" / name
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=FIG_DPI, transparent=True, metadata={"Software": None, "DeckFigure": "1"})
        plt.close(fig)
        return out

    @contextlib.contextmanager
    def capture_figures(self):
        """Run a report's own figure code without letting it write: every
        ``Figure.savefig`` inside the block keeps the figure instead of saving it,
        so the report's files are untouched and the slide can adapt the figure
        (``adapt_figure``) rather than redraw it.  Yields the list of figures.

            sys.path.insert(0, str(REPO / "report")); import figures as rf
            with d.capture_figures() as figs:
                rf.timing()
            path = d.adapt_figure(figs[0], "timing.png", d.cw, 4.6)
        """
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib.figure import Figure
        caught, orig = [], Figure.savefig

        def keep(fig, *args, **kwargs):
            if fig not in caught:
                caught.append(fig)

        Figure.savefig = keep
        try:
            yield caught
        finally:
            Figure.savefig = orig

    def adapt_figure(self, fig, name, w, h, min_pt=14, font_scale=None, colors=None, edit=None, restyle=True):
        """Mildly modify a report figure for the slide, keeping its data and design:
        resize it to the placed box (w × h in), scale every text so the smallest reads
        ``min_pt`` (or by ``font_scale``), thicken the data lines and markers to match,
        and with ``restyle`` set the deck's face and pale grid.  ``colors`` maps report
        colours to deck colours (``{"#2a6fdb": MARKS[0]}``); ``edit(fig)`` does anything
        else (drop a legend for direct labels, grey out a panel, add one highlight).
        Saved as a house figure, so the scale check holds.  Never change the data, the
        axis ranges that show it, or the uncertainty."""
        import matplotlib.colors as mcolors
        from matplotlib.collections import Collection
        from matplotlib.patches import Patch
        from matplotlib.text import Text
        lk = self.look
        fig.set_size_inches(w, h)
        fig.canvas.draw()                                  # tick labels exist only after a draw
        ticks = {id(t) for ax in fig.axes for axis in (ax.xaxis, ax.yaxis)
                 for t in axis.get_ticklabels(which="both")}
        texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip() and id(t) not in ticks]
        sizes = [t.get_fontsize() for t in texts]
        tick_sz = {}
        for ax in fig.axes:
            for nm, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
                labs = [t for t in axis.get_ticklabels() if t.get_text()]
                if labs:
                    tick_sz[(id(ax), nm)] = labs[0].get_fontsize()
                    sizes.append(labs[0].get_fontsize())
        k = font_scale or max(1.0, (min_pt - 2) / min(sizes, default=min_pt))   # tick labels may be 2 pt smaller
        face = [lk["font"], "Arial", "DejaVu Sans"]
        for t in texts:
            t.set_fontsize(t.get_fontsize() * k)
            if restyle:
                t.set_fontfamily(face)
        for ax in fig.axes:
            for nm, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
                if (id(ax), nm) in tick_sz:
                    axis.set_tick_params(which="both", labelsize=tick_sz[(id(ax), nm)] * k)
                    if restyle:
                        for t in axis.get_ticklabels(which="both"):
                            t.set_fontfamily(face)
        g = k ** 0.5
        data_lines = [ln for ax in fig.axes for ln in ax.get_lines()]
        from matplotlib.legend import Legend
        legends = [ax.get_legend() for ax in fig.axes] + list(fig.legends)
        legends += [a for ax in fig.axes for a in ax.artists if isinstance(a, Legend)]   # add_artist legends
        for leg in legends:
            if leg is not None:
                data_lines += list(leg.get_lines())
        for ln in data_lines:
            ln.set_linewidth(ln.get_linewidth() * g)
            ln.set_markersize(ln.get_markersize() * g)
        for c in fig.findobj(Collection):
            if hasattr(c, "get_sizes") and len(c.get_sizes()):
                c.set_sizes(c.get_sizes() * k)
        if restyle:
            for ax in fig.axes:
                for gl in ax.xaxis.get_gridlines() + ax.yaxis.get_gridlines():
                    gl.set_color("#" + lk["rule"])
                    gl.set_linewidth(0.8)
                for sp in ax.spines.values():
                    sp.set_color("#" + lk["line"])
        if colors:
            remap = {mcolors.to_hex(a).lower(): "#" + b.lstrip("#") for a, b in colors.items()}

            def swap(rgba):
                return remap.get(mcolors.to_hex(rgba).lower(), rgba)

            for ln in data_lines:
                ln.set_color(swap(ln.get_color()))
                ln.set_markerfacecolor(swap(ln.get_markerfacecolor()))
                ln.set_markeredgecolor(swap(ln.get_markeredgecolor()))
            for c in fig.findobj(Collection):
                if len(c.get_facecolors()):
                    c.set_facecolors([swap(v) for v in c.get_facecolors()])
                if len(c.get_edgecolors()):
                    c.set_edgecolors([swap(v) for v in c.get_edgecolors()])
            for pa in fig.findobj(Patch):
                pa.set_facecolor(swap(pa.get_facecolor()))
                pa.set_edgecolor(swap(pa.get_edgecolor()))
            for t in texts:
                t.set_color(swap(t.get_color()))
        if edit:
            edit(fig)
        try:
            fig.set_layout_engine("constrained")
        except RuntimeError:
            pass                                  # a hand-placed grid keeps its own layout
        return self.save_figure(fig, name)

    def forest(self, slide, x, y, w, rows, ref=None, ref_label=None, xlim=None, ticks=None, fmt="{:.2f}",
               label_w=3.0, value_w=2.8, row_h=0.62, size=18, axis_label=None):
        """Estimates with intervals on one axis: the default picture of a result
        with a comparator.  rows: (label, estimate, low, high[, colour]); ``ref``
        draws a dashed reference line (zero, the truth, the old method).  The
        value column repeats each estimate and interval in figures.  Returns
        the y below the axis."""
        lk = self.look
        owner = f"forest@{self.n}/{x:.2f},{y:.2f}"
        self._mark("forest")
        px0, px1 = x + label_w + 0.2, x + w - value_w
        vals = [v for r in rows for v in r[1:4]] + ([ref] if ref is not None else [])
        lo, hi = xlim or (min(vals), max(vals))
        ticks = ticks or _nice_ticks(lo, hi)
        lo, hi = min(lo, ticks[0]), max(hi, ticks[-1])

        def X(v):
            return px0 + (v - lo) / (hi - lo) * (px1 - px0)

        plot_h = len(rows) * row_h
        for t in ticks:
            self.rule(slide, X(t), y, X(t), y + plot_h, color=lk["rule"], width=0.75)
        if ref is not None:
            self._dash(self.rule(slide, X(ref), y - 0.1, X(ref), y + plot_h, color=lk["gray"], width=1.5))
        for i, r in enumerate(rows):
            label, est, a, b = r[:4]
            col = r[4] if len(r) > 4 else lk["navy"]
            cy = y + (i + 0.5) * row_h
            self.text(slide, x, cy - row_h / 2, label_w, row_h, label, size=size, anchor="m", name="Row label")
            self.rule(slide, X(a), cy, X(b), cy, color=col, width=3.0)
            for v in (a, b):
                self.rule(slide, X(v), cy - 0.09, X(v), cy + 0.09, color=col, width=2.0)
            d = 0.22
            self._shape(slide, MSO_SHAPE.OVAL, X(est) - d / 2, cy - d / 2, d, d, fill=col, name="Estimate")
            self.text(slide, px1 + 0.25, cy - row_h / 2, value_w - 0.25, row_h,
                      f"{fmt.format(est)} ({fmt.format(a)}, {fmt.format(b)})", size=size - 2, anchor="m",
                      align="r", name="Row value")
        ay = y + plot_h + 0.05
        self.rule(slide, px0, ay, px1, ay, color=lk["line"], width=1.0)
        for t in ticks:
            self.text(slide, X(t) - 0.6, ay + 0.06, 1.2, 0.34, fmt.format(t).rstrip("0").rstrip(".")
                      if "." in fmt.format(t) else fmt.format(t), size=size - 4, color=lk["gray"],
                      align="c", name="Tick label")
        yy = ay + 0.42
        if ref is not None and ref_label:
            self.text(slide, X(ref) - 1.5, y - 0.5, 3.0, 0.36, ref_label, size=size - 4, color=lk["gray"],
                      align="c", name="Reference label")
        if axis_label:
            self.text(slide, px0, yy, px1 - px0, 0.36, axis_label, size=size - 3, color=lk["gray"], align="c",
                      name="Axis label")
            yy += 0.4
        self._obstacle("Forest", px0, y, px1 - px0, plot_h, key=owner)
        return yy

    def limit_bars(self, slide, x, y, w, items, limit, limit_label=None, unit="", fmt="{:.1f}",
                   label_w=2.8, row_h=0.62, size=18, vmax=None):
        """Bars against a capacity line: memory against the machine, time against
        a budget, a sample against what a test needs.  items: (label, value[,
        colour[, note]]); a value of None prints the note ("did not run") where
        the bar would be.  Returns the y below the last bar."""
        lk = self.look
        self._mark("bars")
        top = y + 0.45
        bx0, bx1 = x + label_w + 0.2, x + w - 1.7
        vmax = vmax or max([limit] + [it[1] for it in items if it[1] is not None]) * 1.04

        def X(v):
            return bx0 + min(v, vmax) / vmax * (bx1 - bx0)

        for i, it in enumerate(items):
            label, value = it[0], it[1]
            col = it[2] if len(it) > 2 and it[2] else lk["gray"]
            note = it[3] if len(it) > 3 else "did not run"
            cy = top + (i + 0.5) * row_h
            self.text(slide, x, cy - row_h / 2, label_w, row_h, label, size=size, anchor="m", name="Row label")
            if value is None:
                self.text(slide, bx0 + 0.1, cy - row_h / 2, bx1 - bx0, row_h, f"*{note}*", size=size - 2,
                          color=lk["gray"], anchor="m", name="Bar note")
                continue
            bar = self._shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, bx0, cy - row_h * 0.32, X(value) - bx0,
                              row_h * 0.64, fill=col, name="Bar")
            bar.adjustments[0] = min(0.5, 0.06 / max(0.01, min(X(value) - bx0, row_h * 0.64)))
            vtxt = f"{fmt.format(value)} {unit}".strip()
            vx = X(value) + 0.1
            vw = _text_width(vtxt, size - 2, lk["font"], True) + 0.1
            if vx - 0.15 < X(limit) < vx + vw:        # never write a value across the limit line
                vx = X(limit) + 0.12
            self.text(slide, vx, cy - row_h / 2, 1.6, row_h, vtxt,
                      size=size - 2, anchor="m", bold=True, color=col, name="Bar value")
        bottom = top + len(items) * row_h
        self._dash(self.rule(slide, X(limit), top - 0.12, X(limit), bottom, color=lk["red"], width=2.0))
        self.text(slide, X(limit) - 2.0, y, 4.0, 0.38, limit_label or f"{fmt.format(limit)} {unit}".strip(),
                  size=size - 3, color=lk["red"], bold=True, align="c", name="Limit label")
        self.rule(slide, bx0, top, bx0, bottom, color=lk["line"], width=1.0)
        return bottom + 0.1

    def dot_array(self, slide, x, y, w, groups, cols=10, size=18, max_d=0.42, legend=True, icon=None):
        """Counts as dots, so "57 of 60" is seen before it is read.  groups:
        [(count, colour, label[, hollow])]; groups fill in order.  ``icon``
        (e.g. "user") draws an icon array instead; use it only when each unit
        is that thing, one person per person.  Returns the y below the legend."""
        self._mark("dots")
        total = sum(g[0] for g in groups)
        gap = 0.1
        d = min(max_d, (w - gap * (cols - 1)) / cols)
        k = 0
        for count, col, _label, *rest in groups:
            hollow = bool(rest and rest[0])
            for _ in range(count):
                r, c = divmod(k, cols)
                if icon:
                    self.icon(slide, icon, x + c * (d + gap), y + r * (d + gap), d, color=col,
                              weight=0.8 if hollow else 1.25)
                else:
                    self._shape(slide, MSO_SHAPE.OVAL, x + c * (d + gap), y + r * (d + gap), d, d,
                                fill=None if hollow else col, line=col if hollow else None, line_w=2.0, name="Dot")
                k += 1
        yy = y + math.ceil(total / cols) * (d + gap) + 0.1
        if legend:
            for count, col, label, *_ in groups:
                self.text(slide, x, yy, w, 0.4, f"{count} {label}", size=size, color=col, bold=True,
                          name="Dot legend")
                yy += 0.42
        return yy

    def heatmap(self, slide, x, y, w, matrix, labels=None, scale="seq", vmin=None, vmax=None,
                values=True, fmt="{:.1f}", size=14, highlight=(), label_w=0.8, key=None, show_key=True):
        """A small matrix as native cells: an LD block, a correlation table.
        ``scale="seq"`` runs light to dark for a magnitude; ``"div"`` is white at
        zero for a signed value.  ``highlight`` = [(i, j), ...] outlines the
        cells the slide is about; ``key`` labels the scale ("r", "LD r");
        ``show_key=False`` lets two heatmaps on one scale share one key.
        Returns the y below the key."""
        lk = self.look
        self._mark("heatmap")
        m = [[float(v) for v in row] for row in matrix]
        nr, nc = len(m), len(m[0])
        flat = [v for row in m for v in row]
        lw = label_w if labels else 0.0
        cell = (w - lw) / nc
        top = y + (0.38 if labels else 0.0)
        if scale == "div":
            lim = vmax if vmax is not None else max(abs(v) for v in flat) or 1.0
            lo, hi = -lim, lim
        else:
            lo = min(flat) if vmin is None else vmin
            hi = max(flat) if vmax is None else vmax

        def fill(v):
            t = 0.5 if hi == lo else (v - lo) / (hi - lo)
            if scale == "div":
                return _mix(DIV_RAMP[0], DIV_RAMP[1], t * 2) if t < 0.5 else _mix(DIV_RAMP[1], DIV_RAMP[2], t * 2 - 1)
            return _mix(SEQ_RAMP[0], SEQ_RAMP[1], t)

        owner = f"heatmap@{self.n}/{x:.2f},{y:.2f}"
        for i, row in enumerate(m):
            for j, v in enumerate(row):
                f = fill(v)
                cx, cy = x + lw + j * cell, top + i * cell
                self._shape(slide, MSO_SHAPE.RECTANGLE, cx, cy, cell - 0.03, cell - 0.03, fill=f, name="Cell")
                if values:
                    with self._on(f):
                        self.text(slide, cx, cy, cell - 0.03, cell - 0.03, fmt.format(v), size=size,
                                  color=self._ink_on(f), align="c", anchor="m", name="Cell value", owner=owner)
        for i, j in highlight:
            self._shape(slide, MSO_SHAPE.RECTANGLE, x + lw + j * cell - 0.02, top + i * cell - 0.02,
                        cell + 0.01, cell + 0.01, line=lk["navy"], line_w=2.25, name="Highlight")
        if labels:
            for j, lab in enumerate(labels):
                self.text(slide, x + lw + j * cell, y, cell, 0.34, lab, size=size, align="c", bold=True,
                          name="Column label")
            for i, lab in enumerate(labels):
                self.text(slide, x, top + i * cell, lw - 0.08, cell, lab, size=size, align="r", anchor="m",
                          bold=True, name="Row label")
        self._obstacle("Heatmap", x + lw, top, nc * cell, nr * cell, key=owner)
        yy = top + nr * cell + 0.15
        if not show_key:
            return yy
        sw = min(0.45, (nc * cell) / 7)
        for k in range(7):
            v = lo + (hi - lo) * k / 6
            self._shape(slide, MSO_SHAPE.RECTANGLE, x + lw + k * sw, yy, sw, 0.18, fill=fill(v), name="Key")
        ktxt = f"{fmt.format(lo)} to {fmt.format(hi)}" + (f" {key}" if key else "")
        self.text(slide, x + lw + 7 * sw + 0.12, yy - 0.1, _text_width(ktxt, size - 2, lk["font"], False) + 0.1,
                  0.36, ktxt, size=size - 2, color=lk["gray"], name="Key label")
        return yy + 0.4

    def timeline(self, slide, x, y, w, events, highlight=(), size=20, h=None):
        """Who showed what, when, on one line; evenly spaced, not to scale.
        events: [(when, what)]; ``highlight`` = indices of the events this talk
        builds on, drawn in the accent colour.  With ``h`` (the body height) the
        line sits in the middle of it.  Returns the y below the text."""
        lk = self.look
        self._mark("timeline")
        hl = {highlight} if isinstance(highlight, int) else set(highlight)
        n = len(events)
        colw = w / n
        need = max(_wrap([(parse(what, lk), size, i in hl, 0.0, 0.0, 1.0)], colw - 0.2, lk)[0]
                   for i, (_, what) in enumerate(events))
        if h is not None:
            y += max(0.0, (h - (0.85 + need)) / 2)
        ly = y + 0.6
        self.rule(slide, x, ly, x + w, ly, color=lk["rule"], width=2.5)
        need = 0.0
        for i, (when, what) in enumerate(events):
            cx = x + (i + 0.5) * colw
            on = i in hl
            col = lk["accent"] if on else lk["gray"]
            d = 0.32 if on else 0.24
            self._shape(slide, MSO_SHAPE.OVAL, cx - d / 2, ly - d / 2, d, d, fill=col, name="Event")
            self.text(slide, cx - colw / 2 + 0.05, y, colw - 0.1, 0.45, str(when), size=size + 4, bold=True,
                      color=lk["navy"] if on else lk["gray"], align="c", name="Event date")
            paras = [(parse(what, lk), size, on, 0.0, 0.0, 1.0)]     # measured as drawn: bold when highlighted
            h, _ = _wrap(paras, colw - 0.2, lk)
            self.text(slide, cx - colw / 2 + 0.1, ly + 0.25, colw - 0.2, h + 0.05, what, size=size, align="c",
                      bold=on, name="Event text")
            need = max(need, h)
        return ly + 0.3 + need

    def _tone_pair(self, tone):
        """(saturated, pale) for a tone name or a hex colour."""
        tones = self.look["tones"]
        if tone in tones:
            solid = tones[tone][1]
            pale = tones.get(f"{tone}-tint", (tones[tone][0] if tones[tone][0] != solid else _tint(solid),))[0]
            return solid, pale
        solid = str(tone).lstrip("#").upper()
        return solid, _tint(solid)

    def panel(self, slide, x, y, w, h, title=None, tone="blue", icon=None, size=None, head_h=0.62):
        """A region tinted in one colour with a header in the saturated colour: it
        groups what belongs to one stage, method or arm so the eye reads it as one
        thing.  ``tone`` is a figure colour (blue, orange, jade, violet, slate), a
        tone name or a hex.  Returns the y where the panel's own content starts."""
        self._mark("diagram")
        solid, pale = self._tone_pair(tone)
        sp = self._shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h, fill=pale, name="Panel")
        sp.adjustments[0] = min(0.5, RADIUS / max(0.01, min(w, h)))
        if not title:
            return y + 0.15
        size = self.look["body_sz"] if size is None else size
        head = self._shape(slide, MSO_SHAPE.ROUND_2_SAME_RECTANGLE, x, y, w, head_h, fill=solid, name="Panel header")
        head.adjustments[0] = min(0.5, RADIUS / max(0.01, min(w, head_h)))
        ink = self._ink_on(solid)
        lm = 0.15
        if icon:
            isz = min(0.42, head_h - 0.16)
            self.icon(slide, icon, x + 0.15, y + (head_h - isz) / 2, isz, color=ink)
            lm = 0.15 + isz + 0.12
        with self._on(solid):
            self.text(slide, x + lm, y, w - lm - 0.1, head_h, f"**{title}**", size=size, color=ink, anchor="m",
                      name="Panel title")
        return y + head_h + 0.12

    def overview(self, slide, x, y, w, h, stages, highlight=None, size=None, head_h=0.9, gap=0.6, fill=False):
        """The whole method at a glance: its stages left to right, each a panel in
        its own colour with a header (the stage's name and an icon) and one to
        three short lines saying what goes in or comes out, joined by arrows.
        stages: [(title, body, tone[, icon]), ...].  Show it before the worked
        example; repeat it later with ``highlight=i`` (or a set) and the other
        stages turn grey, so the room knows which part of the method is on the
        screen.  Panels are as tall as their text and centred in ``h``;
        ``fill=True`` uses all of ``h`` and leaves room under the text.  Returns
        [(x, y, w, h), ...], the free body of each stage under its text, for a
        mini figure or icon."""
        self._mark("overview")
        lk = self.look
        size = lk["body_sz"] if size is None else size
        on = None if highlight is None else ({highlight} if isinstance(highlight, int) else set(highlight))
        n = len(stages)
        pw = (w - gap * (n - 1)) / n
        need = max((_wrap([(parse(ln, lk), size - 2, False, 0.0, 0.0, 1.0) for ln in str(st[1]).split("\n")],
                          pw - 0.3, lk)[0] if st[1] else 0.0) for st in stages)
        if not fill:
            ph = min(h, head_h + 0.12 + need + 0.45)
            y, h = y + (h - ph) / 2, ph
        out = []
        for i, st in enumerate(stages):
            title, body, tone = st[0], st[1], st[2]
            icon = st[3] if len(st) > 3 else None
            dim = on is not None and i not in on
            px = x + i * (pw + gap)
            top = self.panel(slide, px, y, pw, h, title=title, tone="dim" if dim else tone, icon=icon,
                             size=size, head_h=head_h)
            pale = self._tone_pair("dim" if dim else tone)[1]
            if body:
                with self._on(pale):
                    self.text(slide, px + 0.15, top, pw - 0.3, y + h - top - 0.12, body, size=size - 2,
                              color=lk["gray"] if dim else lk["ink"], name="Stage text")
            out.append((px + 0.15, top + need + 0.1, pw - 0.3, max(0.0, y + h - top - need - 0.25)))
            if i < n - 1:
                dim_next = on is not None and (i + 1) not in on
                col = lk["rule"] if dim_next else self._tone_pair(stages[i + 1][2])[0]
                isz = min(0.42, gap - 0.12)
                self.icon(slide, "arrow-right", px + pw + (gap - isz) / 2, y + h / 2 - isz / 2, isz, color=col,
                          weight=1.3)
        return out

    VERDICTS = {"yes": ("green", "circle-check"), "part": ("sand", "triangle-alert"),
                "no": ("coral", "circle-x")}

    def gap_matrix(self, slide, x, y, w, columns, rows, highlight=None, size=None, row_h=0.78, label_w=2.6,
                   head_h=0.75):
        """Why a new method is needed: the methods (rows) against what they handle
        (columns: a problem, an assumption, a data type), each cell coloured by
        verdict, green handles it, sand partly, coral fails, with the reason in
        the cell.  rows: [(method, cells[, colour]), ...]; a cell is "yes",
        "part", "no", None (not applicable) or (verdict, "short reason").
        ``highlight`` = the index of our row, outlined.  Show it where the gap is
        introduced and again at the take-home with our row filled in.  Every
        verdict about someone else's method needs its citation in the source line.
        Returns the y below the matrix."""
        self._mark("matrix")
        lk = self.look
        size = (lk["body_sz"] - 2) if size is None else size
        nc = len(columns)
        cw_ = (w - label_w) / nc
        owner = f"gap@{self.n}/{x:.2f},{y:.2f}"
        for j, col in enumerate(columns):
            self.text(slide, x + label_w + j * cw_, y, cw_ - 0.08, head_h - 0.08, f"**{col}**", size=size,
                      align="c", anchor="b", name="Column label")
        top = y + head_h
        for i, row in enumerate(rows):
            name, cells = row[0], row[1]
            colour = row[2] if len(row) > 2 else None
            ry = top + i * row_h
            if colour:
                self._shape(slide, MSO_SHAPE.OVAL, x, ry + row_h / 2 - 0.08, 0.16, 0.16, fill=colour,
                            name="Row colour")
            self.text(slide, x + (0.3 if colour else 0.0), ry, label_w - 0.4, row_h, f"**{name}**", size=size,
                      anchor="m", name="Row label")
            for j, cell in enumerate(cells):
                verdict, why = (cell, None) if not isinstance(cell, (tuple, list)) else (cell[0], cell[1])
                cx, cy, cwid, ch = x + label_w + j * cw_, ry + 0.05, cw_ - 0.08, row_h - 0.1
                if verdict is None:
                    blank = self._shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, cx, cy, cwid, ch, fill=lk["card"],
                                        name="Cell")
                    blank.adjustments[0] = min(0.5, RADIUS / max(0.01, min(cwid, ch)))
                    with self._on(lk["card"]):
                        self.text(slide, cx, cy, cwid, ch, why or "–", size=size - 4, color=lk["gray"], align="c",
                                  anchor="m", name="Cell text", owner=owner)
                    continue
                if verdict not in self.VERDICTS:
                    raise ValueError(f"gap_matrix verdict {verdict!r}; use yes, part, no or None")
                tone, icon = self.VERDICTS[verdict]
                fill, line = lk["tones"][tone]
                sp = self._shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, cx, cy, cwid, ch, fill=fill, name="Cell")
                sp.adjustments[0] = min(0.5, RADIUS / max(0.01, min(cwid, ch)))
                isz = min(0.4, ch - 0.2)
                if why:
                    self.icon(slide, icon, cx + 0.12, cy + (ch - isz) / 2, isz, color=line)
                    with self._on(fill):
                        self.text(slide, cx + 0.22 + isz, cy, cwid - 0.3 - isz, ch, why, size=size - 4,
                                  anchor="m", name="Cell text", owner=owner)
                else:
                    self.icon(slide, icon, cx + (cwid - isz) / 2, cy + (ch - isz) / 2, isz, color=line)
        if highlight is not None:
            hl = self._shape(slide, MSO_SHAPE.ROUNDED_RECTANGLE, x - 0.08, top + highlight * row_h - 0.01, w + 0.1,
                             row_h + 0.02, line=lk["navy"], line_w=2.0, name="Highlight")
            hl.adjustments[0] = min(0.5, RADIUS / max(0.01, min(w, row_h)))
        return top + len(rows) * row_h + 0.1

    # --------------------------------------------------------------- slide types
    def cover(self, title, subtitle=None, presenters=None, affiliation=None, event=None,
              logos=None, notes=None, dark=None):
        dark = (self.look_name == "au") if dark is None else dark
        s = self._slide(dark=dark)
        ink = self.look["on_dark"] if dark else self.look["navy"]
        accent = self.look["on_dark_accent"] if dark else self.look["accent"]
        body = self.look["on_dark"] if dark else self.look["ink"]
        muted = self.look["on_dark_accent"] if dark else self.look["gray"]
        self._kicker(s, event or self.event or self.label, y=0.85, dark=dark, color=accent)
        self._title(s, title, size=44, color=ink, y=1.25, h=1.65)
        if subtitle:
            self.text(s, self.mx, 3.05, self.cw, 0.8, subtitle, size=22, color=muted, name="Subtitle")
        who = presenters or self.presenters
        aff = affiliation or self.affiliation
        ev = event or self.event
        if who:
            self.text(s, self.mx, 4.05, self.cw, 0.45, who, size=20, color=body, bold=True, name="Presenter")
        if aff:
            self.text(s, self.mx, 4.55, self.cw, 0.4, aff, size=16, color=muted, name="Affiliation")
        if ev:
            self.text(s, self.mx, 4.98, self.cw, 0.35, ev, size=14, color=muted, name="Event")
        for name, alt in (DEFAULT_LOGOS if logos is None else logos):
            try:
                path = self.logo(name, dark=dark)
            except FileNotFoundError:
                continue
            left = name.startswith("logo_smartbiomed")
            self.figure(s, path, self.mx if left else W - self.mx - 4.46, 5.86 if left else 6.0,
                        4.51 if left else 4.46, 1.36 if left else 0.94, align="l", alt=alt)
        self._notes(s, notes)
        self._record_slide(s, "cover", title)
        return s

    def content(self, title, sub=None, notes=None, source=None, band=None, band_tone="teal",
                key_points=None, dark=False, title_size=None, kicker=None, beat=None, link=None,
                evidence=None, allow_text=False, addresses=None):
        """The workhorse: a claim title, an optional teal sub-heading, and a body
        region from ``top`` (``top_sub`` with a sub-heading) to ``bot`` — or to
        ``band_top`` when a take-home band is asked for.  ``kicker`` defaults to
        the current section name, so every page says where the talk is.

        ``beat`` is the slide's job in the story (one of ``BEATS``); ``link`` is
        the sentence that gets the room here from the previous slide and opens
        the notes; ``evidence`` ("real data", "simulation", "theory", "published",
        or your own label) is drawn as a tag top-right, so nobody has to ask
        which kind of result this is.  ``allow_text=True`` exempts a slide from
        ``visual_report`` (a quotation slide, a list of decisions); the notes name
        every exempt slide, so it stays a choice.  ``addresses`` names the
        limitation of current methods that this slide's method or component
        removes ("Z-score LCV assumes one sample size"); it goes into the notes
        and the story in titles, and the arc needs at least one."""
        if beat is not None and beat not in BEATS:
            raise ValueError(f"unknown beat {beat!r}; choose from {BEATS}")
        s = self._slide(dark=dark)
        section = self.sections[-1][0] if self.sections else None
        if kicker is None:
            kicker = section
        tint = self._section_colors.get(section)
        if kicker:
            self._kicker(s, kicker, dark=dark, color=None if dark else tint)
        self._title(s, title, size=title_size, dark=dark)
        if evidence:
            label = str(evidence).upper()
            cw_ = 0.40 + 0.095 * len(label)
            self.chip(s, W - self.mx - cw_, 0.06, label, size=11, h=0.40, w=cw_,
                      tone=EVIDENCE_TONES.get(str(evidence).lower(), "gray"))
        if sub:
            self.text(s, self.mx, self.look["sub_y"], self.cw, 0.42, sub,
                      size=self.look["sub_sz"], color=self.look["on_dark_accent"] if dark else self.look["gray"],
                      name="Sub-heading")
        if band:
            self.band(s, band, tone=band_tone)
        if source:
            self.text(s, self.mx, self.look["foot_y"], self.cw - 1.0, 0.3, source,
                      size=self.look["cite_sz"], color=self.look["on_dark_accent"] if dark else self.look["gray"],
                      name="Source", check=False)
        self._number(s, dark=dark)
        self._notes(s, notes, source=source, key_points=key_points, link=link, addresses=addresses)
        self._record_slide(s, "content", title, sub=sub, source=source, band=band, beat=beat,
                           link=link, evidence=evidence, allow_text=allow_text, addresses=addresses)
        return s

    def body_box(self, sub=False, band=False):
        """(top, bottom) of the free body region on a content slide."""
        top = self.look["top_sub"] if sub else self.look["top"]
        return top, (self.look["band_top"] if band else self.look["bot"])

    def agenda(self, items, title="Story of this talk", highlight=None, notes=None, source=None):
        """The recurring agenda page.  Rebuild it with ``highlight=i`` to mark
        where the talk is now — the delivered decks repeat this page per section."""
        s = self.content(title, notes=notes, source=source, kicker="Plan")
        items = list(items)
        n = max(len(items), 1)
        top, bot = self.body_box()
        gap = 0.16
        h = min(0.95, (bot - top - gap * (n - 1)) / n)
        block = n * h + (n - 1) * gap
        y0 = top + max(0.0, (bot - top - block) / 2)
        for i, it in enumerate(items):
            on = highlight is not None and i == highlight
            y = y0 + i * (h + gap)
            fill = self.look["tones"]["teal"][0] if on else self.look["card"]
            self.card(s, self.mx, y, self.cw, h, fill=fill, name=f"Agenda {i + 1}")
            with self._on(fill):
                self.text(s, self.mx + 0.32, y, 0.7, h, f"{i + 1:02d}", size=20,
                          color=self.look["accent"] if on else self.look["gray"], bold=True,
                          anchor="m", name="Agenda number")
                self.text(s, self.mx + 1.15, y, self.cw - 1.45, h, it,
                          size=self.look["body_sz"], color=self.look["navy"] if on else self.look["ink"],
                          bold=on, anchor="m", name="Agenda item")
        self._record_slide(s, "agenda", title)
        return s

    def divider(self, kicker, title, question=None, notes=None, index=None):
        s = self._slide(dark=True)
        num = re.match(r"\s*(\d+)", str(kicker))
        if num:
            self.text(s, W - self.mx - 2.6, 0.38, 2.6, 1.7, num.group(1), size=96,
                      color=self.look["dark2"], bold=True, align="r", anchor="m",
                      name="Section number", check=False)
        self._kicker(s, kicker, y=1.45, dark=True)
        self._title(s, title, size=38, color=self.look["on_dark"], y=2.2, h=1.7)
        if question:
            self.text(s, self.mx, 4.1, self.cw, 1.2, question, size=22, color=self.look["on_dark_accent"],
                      name="Question")
        self._number(s, dark=True)
        self._notes(s, notes)
        self._record_slide(s, "divider", title, kicker=kicker)
        if index is not None:
            self.section(kicker, index)
        return s

    def closing(self, title="Thank you", lines=(), logos=None, notes=None):
        dark = self.look_name == "au"
        s = self._slide(dark=dark)
        ink = self.look["on_dark"] if dark else self.look["navy"]
        muted = self.look["on_dark_accent"] if dark else self.look["gray"]
        self._title(s, title, size=44, color=ink, y=1.6, h=1.2)
        yy = 3.25
        for ln in lines:
            self.text(s, self.mx, yy, self.cw, 0.5, ln, size=18, color=muted, name="Closing line")
            yy += 0.55
        for name, alt in (DEFAULT_LOGOS if logos is None else logos):
            try:
                path = self.logo(name, dark=dark)
            except FileNotFoundError:
                continue
            left = name.startswith("logo_smartbiomed")
            self.figure(s, path, self.mx if left else W - self.mx - 4.46, 5.86 if left else 6.0,
                        4.51 if left else 4.46, 1.36 if left else 0.94, align="l", alt=alt)
        self._notes(s, notes)
        self._record_slide(s, "closing", title)
        return s

    def section(self, name, start_slide=None, color=None):
        """Start a PowerPoint section at ``start_slide`` (1-based; default: the next slide).
        ``color`` (a figure colour name such as "jade", or a hex) runs a stripe along
        the top of every content slide in the section and colours its kicker: give
        a section the colour of the method it is about, so the room always knows
        which method is on the screen."""
        idx = len(self.prs.slides) if start_slide is None else start_slide - 1
        self.sections.append((name, idx))
        if color:
            hexv = self.look["tones"][color][1] if color in self.look["tones"] else str(color).lstrip("#").upper()
            if contrast(hexv, self.look["white"]) < 4.5:
                raise ValueError(f"section colour {color!r} is {contrast(hexv, self.look['white']):.2f}:1 on white; "
                                 "the kicker needs 4.5:1 (use a figure colour: " + ", ".join(MARK_NAMES) + ")")
            self._section_colors[name] = hexv

    def _record_slide(self, slide, kind, title, **meta):
        self._records.append({"number": self.n, "kind": kind, "title": " ".join(str(title).split()),
                              "section": self.sections[-1][0] if self.sections else None, **meta})

    # ------------------------------------------------------------------- checks
    def fit_report(self):
        out = []
        for no, name, x, y, w, h, anchor, align, paras, owner in self._jobs:
            need, _ = _wrap(paras, w, self.look)
            if need > h + 0.05:
                out.append(f"slide {no}: {name} needs {need:.2f} in, has {h:.2f}")
        return out

    def overlap_report(self, tol=0.05):
        ink, solid = {}, {}
        for no, name, x, y, w, h, anchor, align, paras, owner in self._jobs:
            if not any(t.strip() for segs, *_ in paras for t, _ in segs):
                continue
            th, tw = _wrap(paras, w, self.look)
            tw = min(tw, w)
            ex = x + {"l": 0.0, "c": (w - tw) / 2, "r": w - tw}[align]
            ey = y + {"t": 0.0, "m": (h - th) / 2, "b": h - th}[anchor]
            ink.setdefault(no, []).append((name, ex, ey, tw, th, owner))
        for no, name, x, y, w, h, key in self._obstacles:
            solid.setdefault(no, []).append((name, x, y, w, h, key))

        def cut(a, b):
            dx = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
            dy = min(a[2] + a[4], b[2] + b[4]) - max(a[2], b[2])
            return (dx, dy) if dx > tol and dy > tol else None

        out = []
        for no, boxes in sorted(ink.items()):
            others = solid.get(no, [])
            for k, a in enumerate(boxes):
                for b in boxes[k + 1:] + others:
                    if a[5] is not None and a[5] == b[5]:
                        continue        # text inside its own table or card
                    hit = cut(a, b)
                    if hit:
                        out.append(f"slide {no}: {a[0]} overlaps {b[0]} by {hit[0]:.2f} x {hit[1]:.2f} in")
        return out

    def bounds_report(self, edge=0.15):
        """Inked text and placed pictures must stay on the canvas."""
        out = []
        for no, name, x, y, w, h, anchor, align, paras, owner in self._jobs:
            if not any(t.strip() for segs, *_ in paras for t, _ in segs):
                continue
            _, tw = _wrap(paras, w, self.look)
            tw = min(tw, w)
            ex = x + {"l": 0.0, "c": (w - tw) / 2, "r": w - tw}[align]
            if ex < edge - 0.05 or ex + tw > W - edge + 0.05 or y + 0.05 < 0 or y + h > H + 0.05:
                out.append(f"slide {no}: {name} runs off the slide")
        for no, name, x, y, w, h, key in self._obstacles:
            if name != "Background image" and (x < -0.01 or y < -0.01 or x + w > W + 0.01 or y + h > H + 0.01):
                out.append(f"slide {no}: {name} runs off the slide")
        return out

    def glyph_report(self):
        if _cmap(self.look["font"]) is None:
            return ["glyph check unavailable: install fonttools and the measurement faces"]
        bad = {}
        for no, text, family in self._glyphs:
            cm = _cmap(family)
            if cm is None:
                continue
            for ch in text:
                if ord(ch) > 127 and ord(ch) not in cm and ch not in "\u00a0\u202f":
                    bad.setdefault(ch, set()).add(no)
        return [f"slide(s) {sorted(v)}: {ch!r} (U+{ord(ch):04X}) is not in the font"
                for ch, v in sorted(bad.items())]

    def contrast_report(self):
        """WCAG AA on every run against the fill it actually sits on: 4.5:1 for
        body text, 3:1 for large text (>=18 pt, or >=14 pt bold).  Display
        numerals >=60 pt are decoration and are not held to the text floor."""
        out = []
        for no, color, size, bold, bg in self._inks:
            if size >= 60:
                continue
            need = 3.0 if (size >= 18 or (bold and size >= 14)) else 4.5
            ratio = contrast(color, bg)
            if ratio < need:
                out.append(f"slide {no}: #{color} on #{bg} is {ratio:.2f}:1, needs {need:.1f}:1 "
                           f"at {size:.0f} pt{' bold' if bold else ''}")
        return out

    def arc(self):
        """[(slide number, beat, title), ...] for the slides that carry a beat."""
        return [(r["number"], r["beat"], r["title"]) for r in self._records if r.get("beat")]

    def story_report(self):
        """The narrative held to account.  Silent until a slide carries a ``beat``;
        then the talk needs a motivation, a question, a method, results, the
        limits and a take-home, in an order a listener can follow; every result
        names its source and its kind of evidence; and every slide after the
        first says why it follows the one before."""
        main = [r for r in self._records if r.get("beat")]
        if not main:
            return []
        out, first = [], {}
        for r in main:
            first.setdefault(r["beat"], r["number"])
        for need in REQUIRED_BEATS:
            if need not in first:
                out.append(f"arc: no slide carries the '{need}' beat")
        for a, b in BEAT_ORDER:
            if a in first and b in first and first[b] < first[a]:
                out.append(f"arc: the first '{b}' slide ({first[b]}) comes before the first '{a}' slide ({first[a]})")
        methods = [r for r in main if r["beat"] == "method"]
        if methods and not any("overview" in self._visuals.get(r["number"], ()) for r in methods):
            out.append("arc: no method slide shows the whole method at a glance; draw it with overview(...) "
                       "or place the report's overview figure with figure(..., kind='overview')")
        if methods and not any(r.get("addresses") for r in methods):
            out.append("arc: no method slide says which limitation of current methods it removes; "
                       "name it with content(addresses=...) on the slide that removes it")
        results = [r["number"] for r in main if r["beat"] == "result"]
        if results and "takehome" in first and first["takehome"] < max(results):
            out.append(f"arc: the take-home (slide {first['takehome']}) comes before the last result (slide {max(results)})")
        for i, r in enumerate(main):
            no = r["number"]
            if r["beat"] == "result":
                if not r.get("source"):
                    out.append(f"slide {no}: a result needs a source line (run-id or citation)")
                if not r.get("evidence"):
                    out.append(f"slide {no}: a result needs evidence=... (real data, simulation, theory, published)")
            if i and not r.get("link"):
                out.append(f"slide {no}: no bridge from slide {main[i - 1]['number']} (link=...)")
            elif r.get("link") and LIST_BRIDGE.match(r["link"]):
                out.append(f"slide {no}: the bridge only lists ('{r['link'].split()[0]} ...'); "
                           "say why this slide follows: But, So, Because, Which means")
        return out

    def _body_words(self, no):
        return sum(len(t.split()) for n, name, *_rest in self._jobs if n == no and name in BODY_NAMES
                   for segs, *_p in _rest[6] for t, _ in segs)

    def visuals(self, no):
        """The kinds of picture on slide ``no`` (figure, table, forest, diagram, ...)."""
        return sorted(set(self._visuals.get(no, ())))

    def visual_report(self):
        """Show, then say.  A beat slide from background to result needs a
        picture; a result needs its numbers as a plot or table; body text stays
        within ``BODY_WORDS_MAX`` words; a house figure is shown at the size it
        was drawn.  ``content(allow_text=True)`` exempts one slide."""
        out = list(self._scale_problems)
        for r in self._records:
            beat, no = r.get("beat"), r["number"]
            if not beat or r.get("allow_text"):
                continue
            kinds = set(self._visuals.get(no, ())) - {"icon"}
            ev = str(r.get("evidence") or "").lower()
            if beat == "result" and ev == "schematic":
                out.append(f"slide {no}: a result must be data; a schematic belongs on a method or question slide")
            if beat != "result" and kinds & DATA_LIKE and not ev:
                out.append(f"slide {no} ({beat}): {', '.join(sorted(kinds & DATA_LIKE))} read as measurements; "
                           "tag evidence='schematic' if the numbers are illustrative, or name the evidence")
            if beat in VISUAL_BEATS and not kinds:
                out.append(f"slide {no} ({beat}): text only (icons do not count); show it as a figure, "
                           "diagram, table or equation and keep the words as its caption")
            elif beat == "result" and not kinds & DATA_VISUALS:
                out.append(f"slide {no}: a result shows its numbers as a plot or table (figure, forest, "
                           "limit_bars, dot_array, heatmap, table, chart), not as text or stat panels alone")
            words = self._body_words(no)
            if words > BODY_WORDS_MAX:
                out.append(f"slide {no}: {words} words of body text (budget {BODY_WORDS_MAX}); let the "
                           "picture carry it and move the rest to the notes")
        return out

    def check(self):
        return (self.fit_report() + self.bounds_report() + self.overlap_report() + self.glyph_report()
                + self.contrast_report()
                + self.story_report() + self.visual_report())

    # --------------------------------------------------------------------- save
    def _write_sections(self):
        if not self.sections:
            return
        root = self.prs._element
        ext_lst = root.find(qn("p:extLst"))
        if ext_lst is None:
            ext_lst = etree.SubElement(root, qn("p:extLst"))
        ext = etree.SubElement(ext_lst, qn("p:ext"), uri=SECTION_URI)
        sl = etree.SubElement(ext, "{%s}sectionLst" % P14, nsmap={"p14": P14})
        bounds = [(name, idx) for name, idx in self.sections] + [(None, len(self.prs.slides))]
        for i, (name, start) in enumerate(bounds[:-1]):
            if name is None:
                continue
            end = bounds[i + 1][1]
            ids = [s.slide_id for s in list(self.prs.slides)[start:end]]
            if not ids:
                continue
            sec = etree.SubElement(sl, "{%s}section" % P14, name=name, id=self._guid(f"section/{name}"))
            lst = etree.SubElement(sec, "{%s}sldIdLst" % P14)
            for sid in ids:
                etree.SubElement(lst, "{%s}sldId" % P14, id=str(sid))

    def notes_markdown(self):
        def safe(text):
            parts = re.split(r"(`[^`]*`)", str(text))
            for i in range(0, len(parts), 2):
                parts[i] = re.sub(r"<([a-zA-Z][a-zA-Z0-9_-]*)>", r"`<\1>`", parts[i])
            return "".join(parts)

        lines = [f"# {self.title} — speaker notes", "",
                 f"- **Deck:** [{self.stem}.pptx]({self.stem}.pptx) · [{self.stem}.pdf]({self.stem}.pdf)",
                 f"- **Slides:** {self.n}",
                 f"- **Look:** {self.look_name}"]
        if self.event:
            lines.append(f"- **Event:** {self.event}")
        lines += ["", "Generated by the deck builder. Each slide's PPTX notes open with the **Bridge** from "
                  "the slide before, then **Key points to mention**, the detail and the source.", ""]
        if self.arc():
            lines += ["## The story in titles", "",
                      "Read these aloud in order. They should be the talk; where two of them "
                      "only connect with \"and then\", the story has a hole.", ""]
            fixes = {r["number"]: r.get("addresses") for r in self._records}
            lines += [f"- Slide {no} · *{beat}* · {safe(title)} · "
                      f"{', '.join(self.visuals(no)) or 'text only'}"
                      + (f" · addresses: {safe(fixes[no])}" if fixes.get(no) else "")
                      for no, beat, title in self.arc()]
            exempt = [r["number"] for r in self._records if r.get("beat") and r.get("allow_text")]
            if exempt:
                lines.append(f"\nText slides by choice (allow_text): {', '.join(map(str, exempt))}.")
            lines.append("")
        cur = None
        for rec in self._records:
            if rec["section"] and rec["section"] != cur:
                cur = rec["section"]
                lines += [f"## {safe(cur)}", ""]
            badge = {"cover": "Title", "agenda": "Agenda", "divider": "Section",
                     "closing": "Closing"}.get(rec["kind"])
            badge = badge or rec.get("beat")
            suffix = f" *({badge})*" if badge else ""
            title = safe(rec["title"])
            lines += [f"### Slide {rec['number']} — {title}{suffix}", ""]
            slide = list(self.prs.slides)[rec["number"] - 1]
            note = slide.notes_slide.notes_text_frame.text.strip() if slide.has_notes_slide else ""
            if note:
                lines += [safe(note), ""]
            if rec.get("band"):
                lines += [f"**Take-home:** {safe(rec['band'])}", ""]
        return "\n".join(lines).rstrip() + "\n"

    def save(self, pdf=False, notes=True, strict=True):
        """Check, write the PPTX (only if the bytes changed), the notes markdown,
        and optionally the PDF.  Refuses to touch a deck open in PowerPoint."""
        out = self.outdir / f"{self.stem}.pptx"
        lock = self.outdir / f"~${self.stem}.pptx"
        if lock.exists():
            raise SystemExit(f"{out.name} is open in PowerPoint. Close it and rebuild.")
        problems = self.check()
        for p in problems:
            print("CHECK:", p)
        if problems and strict:
            raise SystemExit(f"{len(problems)} problem(s); fix them or pass strict=False for a draft.")
        self.outdir.mkdir(parents=True, exist_ok=True)
        self._write_sections()
        cp = self.prs.core_properties
        cp.title = self.title
        cp.subject = self.event or self.label
        cp.author = self.presenters or "Deck builder"
        cp.comments = f"Built with the house scientific-presentation kit ({self.look_name} look)."
        buf = io.BytesIO()
        self.prs.save(buf)
        data = _fixed_zip_times(buf.getvalue())
        try:
            self.changed = out.read_bytes() != data
        except FileNotFoundError:
            self.changed = True
        if self.changed:
            out.write_bytes(data)
        result = {"pptx": out, "pptx_changed": self.changed, "slides": self.n, "problems": problems}
        if notes:
            nout = self.outdir / f"{self.stem}_notes.md"
            content = self.notes_markdown()
            try:
                self.notes_changed = nout.read_text(encoding="utf-8") != content
            except FileNotFoundError:
                self.notes_changed = True
            if self.notes_changed:
                nout.write_text(content, encoding="utf-8")
            result["notes"] = nout
        if pdf:
            result["pdf"] = self.export_pdf(out)
        return result

    def export_pdf(self, pptx=None):
        """LibreOffice headless, with a private profile and a fontconfig that sees
        the system fonts (otherwise it renders only its bundled faces)."""
        pptx = Path(pptx or self.outdir / f"{self.stem}.pptx")
        if SOFFICE is None:
            raise RuntimeError("PDF export needs LibreOffice; install it or put soffice on PATH")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            dirs = ["<dir>/System/Library/Fonts</dir>", "<dir>/System/Library/Fonts/Supplemental</dir>",
                    "<dir>/Library/Fonts</dir>", "<dir>~/Library/Fonts</dir>",
                    "<dir>/Applications/LibreOffice.app/Contents/Resources/fonts/truetype</dir>",
                    "<dir>/usr/share/fonts</dir>", "<dir>~/.fonts</dir>"]
            conf = ('<?xml version="1.0"?>\n<!DOCTYPE fontconfig SYSTEM "fonts.dtd">\n<fontconfig>\n'
                    + "\n".join(dirs)
                    + f"\n<cachedir>{tmp / 'fc-cache'}</cachedir>\n"
                    + '<alias binding="same"><family>Calibri</family><prefer><family>Carlito</family></prefer></alias>\n'
                    + '<alias binding="same"><family>Consolas</family><prefer><family>Menlo</family>'
                      '<family>DejaVu Sans Mono</family></prefer></alias>\n</fontconfig>\n')
            (tmp / "fc-cache").mkdir()
            (tmp / "fonts.conf").write_text(conf, encoding="utf-8")
            env = dict(os.environ, FONTCONFIG_FILE=str(tmp / "fonts.conf"))
            outdir = tmp / "out"
            outdir.mkdir()
            filt = ('pdf:impress_pdf_Export:{"UseLosslessCompression":{"type":"boolean","value":"true"},'
                    '"ReduceImageResolution":{"type":"boolean","value":"false"},'
                    '"UseTaggedPDF":{"type":"boolean","value":"true"}}')
            r = subprocess.run([SOFFICE, f"-env:UserInstallation={(tmp / 'lo_profile').resolve().as_uri()}",
                                "--headless", "--convert-to", filt, "--outdir", str(outdir), str(pptx)],
                               capture_output=True, text=True, env=env)
            made = outdir / (pptx.stem + ".pdf")
            if r.returncode != 0 or not made.is_file() or made.stat().st_size == 0:
                raise RuntimeError(f"LibreOffice produced no PDF:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
            target = pptx.with_suffix(".pdf")
            target.write_bytes(made.read_bytes())
            return target

    def render_pages(self, pdf=None, outdir=None, dpi=110, pages=None):
        """Rasterise the exported PDF so the deck can actually be looked at."""
        pdf = Path(pdf or self.outdir / f"{self.stem}.pdf")
        outdir = Path(outdir or self.outdir / "previews")
        outdir.mkdir(parents=True, exist_ok=True)
        if PDFTOCAIRO is None:
            raise RuntimeError("rendering previews needs pdftocairo (Poppler)")
        cmd = [PDFTOCAIRO, "-png", "-r", str(dpi)]
        if pages:
            cmd += ["-f", str(pages[0]), "-l", str(pages[1])]
        cmd += [str(pdf), str(outdir / "page")]
        subprocess.run(cmd, check=True, capture_output=True)
        return sorted(outdir.glob("page-*.png"))


def _fixed_zip_times(blob):
    """Rewrite a zip with every entry stamped 1980-01-01 (python-pptx stamps the save time)."""
    src = zipfile.ZipFile(io.BytesIO(blob))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as dst:
        for info in src.infolist():
            fixed = zipfile.ZipInfo(info.filename, date_time=(1980, 1, 1, 0, 0, 0))
            fixed.compress_type, fixed.external_attr = info.compress_type, info.external_attr
            dst.writestr(fixed, src.read(info.filename))
    return out.getvalue()
