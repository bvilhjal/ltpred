#!/usr/bin/env python3
"""Render print-size, greyscale and deuteranopia proofs of a saved figure PDF.

The report's figures are written by report/overview_figures.py rather than by
figkit.save, so this renders the same three proofs from the saved PDF:

    ~/anaconda3/bin/python report/figure_proofs.py FIGURE.pdf OUTDIR
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, "/Users/au507860/REPOS/agent-skills/skills/publication-figure")
import figkit as fk  # noqa: E402


def main():
    pdf, outdir = Path(sys.argv[1]), Path(sys.argv[2])
    outdir.mkdir(parents=True, exist_ok=True)
    stem = pdf.stem
    png = outdir / f"{stem}.png"
    subprocess.run(["pdftocairo", "-png", "-r", "300", "-singlefile", str(pdf), str(png.with_suffix(""))],
                   check=True)
    rgb = np.asarray(Image.open(png).convert("RGB"), float) / 255.0
    grey = np.repeat((rgb @ np.array([0.2126, 0.7152, 0.0722]))[..., None], 3, axis=2)
    deut = fk.simulate(rgb, "deuteranopia")
    for name, arr in (("_gray", grey), ("_deuteranopia", deut)):
        Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).save(outdir / f"{stem}{name}.png")
    # Panel a of the three-panel speed figure, at twice the size, for label checks.
    if stem == "overview_speed":
        h, w = rgb.shape[:2]
        crop = rgb[:, : int(w * 0.40)]
        big = Image.fromarray((crop * 255).astype(np.uint8)).resize(
            (crop.shape[1] * 2, crop.shape[0] * 2), Image.LANCZOS)
        big.save(outdir / f"{stem}_panel_a_2x.png")
    print(f"{png} {rgb.shape[1]}x{rgb.shape[0]} px at 300 dpi")


if __name__ == "__main__":
    main()
