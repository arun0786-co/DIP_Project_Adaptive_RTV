"""Extract the figure images of Sun et al. (2022) from its PDF, for the panel
checks of the reproduce_panels stage.

    python tools/extract_paper_figures.py

Reads papers/sun2022_core/sun2022_lowlight_msr_abc.pdf (open access, CC BY; not
in git) and writes papers/sun2022_core/figures/fig4.png, fig5.png, fig6.png,
fig7.png and fig10.png. Needs PyMuPDF (pip install pymupdf), which nothing
else in the project uses."""

from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "papers" / "sun2022_core" / "sun2022_lowlight_msr_abc.pdf"
# (page, index of the image on the page) of each figure
FIGURES = {"fig4": (6, 0), "fig5": (7, 0), "fig6": (7, 1), "fig7": (8, 0), "fig10": (10, 0)}


def main():
    doc = pymupdf.open(PDF)
    out = PDF.parent / "figures"
    out.mkdir(exist_ok=True)
    for name, (page, index) in FIGURES.items():
        pix = pymupdf.Pixmap(doc, doc[page - 1].get_images(full=True)[index][0])
        if pix.n - pix.alpha >= 4:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
        pix.save(out / f"{name}.png")
        print(f"wrote {out / (name + '.png')} ({pix.width} x {pix.height})")


if __name__ == "__main__":
    main()
