"""What the talk takes from the report: its figures, panel by panel, and its numbers."""

import re
from pathlib import Path

REPORT = Path(__file__).resolve().parents[1]
FIGURES = REPORT / "figures"
SMALLEST_LABEL_PT = 6      # tick labels in report/overview_figures.py


def numbers():
    """The macros in report/tables/overview_numbers.tex as plain strings."""
    text = (REPORT / "tables" / "overview_numbers.tex").read_text(encoding="utf-8")
    found = re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", text)
    return {name: value.replace("{,}", ",") for name, value in found}


def panel_crop(name, letters):
    """Crop fractions (left, top, right, bottom) that keep panels ``letters`` of a report figure.

    Panels are located from their bold 8 pt letters, so a redrawn figure keeps its crops.
    """
    import pymupdf

    page = pymupdf.open(FIGURES / f"overview_{name}.pdf")[0]
    width = page.rect.width
    marks = sorted(
        (span["bbox"][0], span["text"].strip())
        for block in page.get_text("dict")["blocks"] for line in block.get("lines", ())
        for span in line["spans"]
        if "Bold" in span["font"] and abs(span["size"] - 8) < 0.3 and span["text"].strip() in tuple("abcdef"))
    order = [letter for _, letter in marks]
    start = dict((letter, x) for x, letter in marks)
    after = order.index(letters[-1]) + 1
    right = start[order[after]] - 4 if after < len(order) else width
    left = 0.0 if letters[0] == order[0] else start[letters[0]] - 2    # the first panel keeps its left margin
    return (left / width, 0, 1 - right / width, 0)


def place(d, slide, name, letters, x, y, w, h, alt, align="c"):
    """Place panels of a report figure as they are; returns the placed rectangle."""
    return d.report_figure(slide, FIGURES / f"overview_{name}.pdf", x, y, w, h,
                           crop=panel_crop(name, letters), label_pt=SMALLEST_LABEL_PT, align=align, alt=alt)


def figure_and_numbers(d, slide, name, letters, stats, caption, alt, box_w=7.3):
    """A report panel on the left; beside it at most two large numbers and one sentence."""
    top, bottom = d.body_box(sub=True)
    fx, _, fw, _ = place(d, slide, name, letters, d.mx, top, box_w, bottom - top - 0.1, alt, align="l")
    x = fx + fw + 0.55
    width = d.mx + d.cw - x
    y = top + 0.35
    for number, label in stats:
        y = d.stat(slide, x, y, width, number, label, size=40, label_size=17) + 0.15
    d.text(slide, x, y + 0.1, width, bottom - y - 0.2, caption, size=17, color=d.look["gray"], name="Caption")
