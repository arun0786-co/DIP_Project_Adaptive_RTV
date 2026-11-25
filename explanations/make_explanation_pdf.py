"""Build explanations/proposal_and_variants_E_N.pdf: the two plain-language explanations, with the
project's own result figures, photos and numbers as evidence.

Run from anywhere (the paths are found from this file's location):

    python explanations/make_explanation_pdf.py              # writes explanations/proposal_and_variants_E_N.pdf
    python explanations/make_explanation_pdf.py other.pdf    # or another output file

Needs: the Python packages reportlab and pillow (pip install reportlab pillow), the command pdftoppm
(poppler-utils, which renders the report's PDF charts to images) and the DejaVu fonts
(/usr/share/fonts/truetype/dejavu/, standard on Ubuntu). The text, captions and table numbers are written
below; the charts come from report/figures/*.pdf and the photos from report/figures/photos/."""

import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "proposal_and_variants_E_N.pdf")
PHOTOS = ROOT / "report" / "figures" / "photos"
CHARTS = ("sensitivity", "paired_lol_rerun", "rtv_exposure", "exposure_sweep", "cross_dataset", "noise", "sice")

# render the report's vector charts to PNG in a temporary folder (removed when the script ends)
_tmp = tempfile.TemporaryDirectory()
FIGS = Path(_tmp.name)
for name in CHARTS:
    subprocess.run(["pdftoppm", "-r", "170", "-png", "-singlefile", str(ROOT / "report" / "figures" / f"{name}.pdf"),
                    str(FIGS / name)], check=True)

FONT_DIR = "/usr/share/fonts/truetype/dejavu/"
pdfmetrics.registerFont(TTFont("DV", FONT_DIR + "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DV-B", FONT_DIR + "DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("DV-I", FONT_DIR + "DejaVuSans-Oblique.ttf"))
pdfmetrics.registerFont(TTFont("DV-BI", FONT_DIR + "DejaVuSans-BoldOblique.ttf"))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-BI")
pdfmetrics.registerFont(TTFont("Mono", FONT_DIR + "DejaVuSansMono.ttf"))
pdfmetrics.registerFontFamily("Mono", normal="Mono", bold="Mono", italic="Mono", boldItalic="Mono")

ACCENT = colors.HexColor("#1f4e79")
LIGHT = colors.HexColor("#eaf1f8")
TEXT_W = 16.6 * cm
body = ParagraphStyle("body", fontName="DV", fontSize=10.5, leading=15, spaceAfter=6)
title = ParagraphStyle("title", parent=body, fontName="DV-B", fontSize=19, leading=24, alignment=TA_CENTER,
                       textColor=ACCENT, spaceAfter=4)
subtitle = ParagraphStyle("subtitle", parent=body, alignment=TA_CENTER, textColor=colors.grey, spaceAfter=10)
h1 = ParagraphStyle("h1", parent=body, fontName="DV-B", fontSize=15, leading=20, textColor=ACCENT,
                    spaceBefore=6, spaceAfter=8)
h2 = ParagraphStyle("h2", parent=body, fontName="DV-B", fontSize=12, leading=16, textColor=ACCENT,
                    spaceBefore=10, spaceAfter=5)
cell = ParagraphStyle("cell", parent=body, fontSize=9, leading=12, spaceAfter=0)
cell_b = ParagraphStyle("cellb", parent=cell, fontName="DV-B", textColor=colors.white)
cell_c = ParagraphStyle("cellc", parent=cell, alignment=TA_CENTER)
caption = ParagraphStyle("caption", parent=body, fontSize=8.8, leading=12, textColor=colors.HexColor("#333333"),
                         spaceAfter=10)
label = ParagraphStyle("label", parent=body, fontSize=7.8, leading=9.5, alignment=TA_CENTER, spaceAfter=0)
box = ParagraphStyle("box", parent=body, spaceAfter=3)

FIG_NO = [0]


def P(text, style=body):
    return Paragraph(text, style)


def mono(t):
    return f"<font name='Mono'>{t}</font>"


def bullets(items, numbered=False):
    """items: strings or (string, [sub-items])."""
    flow = []
    for it in items:
        if isinstance(it, tuple):
            text, subs = it
            flow.append(ListItem([P(text), bullets(subs)], leftIndent=14))
        else:
            flow.append(ListItem(P(it), leftIndent=14))
    kw = dict(bulletType="1", bulletFormat="%s.") if numbered else dict(bulletType="bullet", start="•")
    return ListFlowable(flow, leftIndent=14, bulletFontName="DV", bulletFontSize=10, **kw)


def fig_caption(text):
    FIG_NO[0] += 1
    return P(f"<b>Figure {FIG_NO[0]}.</b> {text}", caption), FIG_NO[0]


def chart(path, text, width=TEXT_W):
    """a result chart scaled to width, with a numbered caption; returns (flowable, figure number)."""
    w, h = PILImage.open(path).size
    img = Image(str(path), width=width, height=width * h / w)
    cap, n = fig_caption(text)
    return KeepTogether([Spacer(1, 4), img, Spacer(1, 3), cap]), n


def photo_grid(items, text, cols, cell_w=None):
    """items: (photo path, label) pairs, laid out in a grid with a label under each photo."""
    cell_w = cell_w or (TEXT_W - 0.25 * cm * (cols - 1)) / cols
    cells = []
    for path, lab in items:
        w, h = PILImage.open(path).size
        cells.append([Image(str(path), width=cell_w, height=cell_w * h / w), P(lab, label)])
    rows = [cells[k:k + cols] for k in range(0, len(cells), cols)]
    rows[-1] += [""] * (cols - len(rows[-1]))
    t = Table(rows, colWidths=[cell_w + 0.25 * cm] * cols)
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 1),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 1), ("TOPPADDING", (0, 0), (-1, -1), 2),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    cap, n = fig_caption(text)
    return KeepTogether([Spacer(1, 4), t, Spacer(1, 2), cap]), n


def data_table(rows, widths, text, highlight=()):
    """rows[0] is the header; highlight: row indices to tint. Returns (flowable, figure number)."""
    data = [[P(str(c), cell_b if i == 0 else (cell if j == 0 else cell_c)) for j, c in enumerate(r)]
            for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths)
    style = [("BACKGROUND", (0, 0), (-1, 0), ACCENT),
             ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f6f9")]),
             ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#b8c7d6")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
    style += [("BACKGROUND", (0, r), (-1, r), colors.HexColor("#fff3d6")) for r in highlight]
    t.setStyle(TableStyle(style))
    cap, n = fig_caption(text)
    return KeepTogether([Spacer(1, 4), t, Spacer(1, 3), cap]), n


def note_box(paras, bg=LIGHT):
    t = Table([[[P(x, box) for x in paras]]], colWidths=[TEXT_W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("BOX", (0, 0), (-1, -1), 0.8, ACCENT),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                           ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return t


def variants_table():
    rows = [("Variant", "Simple idea"),
            ("A: Illumination-adaptive", "Smooth the darker areas more, because dark areas are noisier."),
            ("B: Texture-adaptive", "Smooth textured or noisy areas more and real edges less, using RTV's own way "
                                    "of telling texture from edges."),
            ("C: Multi-scale", "Run RTV several times with different settings (gentle, medium, strong) and combine "
                               "the results."),
            ("D: Combined", "The better of A or B, used inside C.")]
    data = [[P(a, cell_b if i == 0 else cell), P(b, cell_b if i == 0 else cell)] for i, (a, b) in enumerate(rows)]
    t = Table(data, colWidths=[4.6 * cm, 12.0 * cm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), ACCENT),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f6f9")]),
                           ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#b8c7d6")),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    return t


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("DV", 8.5)
    canvas.setFillColor(colors.grey)
    canvas.drawCentredString(A4[0] / 2, 1.2 * cm, f"DIP project explanations  ·  page {doc.page}")
    canvas.restoreState()


def ph(name):
    return PHOTOS / name


s = []
s += [P("Understanding the DIP Project", title),
      P("Part 1: what the proposal promised  ·  Part 2: variants E and N, explained simply<br/>"
        "with the project's own result photos, graphs and numbers as evidence", subtitle)]
s.append(note_box([
    "<b>How to read the scores in this document</b>",
    "<b>SSIM</b> (Structural Similarity): how much the enhanced photo looks like the properly lit reference photo, "
    "from 0 to 1. <b>Higher is better.</b>",
    "<b>LPIPS</b> (Learned Perceptual Image Patch Similarity): how different the two photos look to a neural "
    "network trained to imitate human judgement. <b>Lower is better.</b>",
    "A difference of 0.01 to 0.02 in either score is small but real when it repeats on almost every image; "
    "a difference of 0.1 or more is large.",
    "Every photo, graph and number below comes from the project repository (" + mono("report/figures/") + ", "
    + mono("results/") + ", " + mono("docs/results.md") + "). Nothing was re-run or invented for this document."]))
s.append(Spacer(1, 8))

# ================================================================== part 1
s.append(P("Part 1: What the proposal promised", h1))
s.append(P("The proposal promised more than just copying the paper. You promised three things: rebuild the paper's "
           "method, try to improve one part of it, and test it much more fairly than the paper did."))

s.append(P("First, what the original paper does", h2))
s.append(P("Sun et al. (2022) take a dark photo and make it brighter and clearer. Their method is a <b>pipeline</b>, "
           "meaning a chain of steps where each step's output feeds the next."))
s.append(P("The idea behind it is called <b>Retinex</b>. It treats a photo as two layers multiplied together:"))
s.append(bullets(["<b>Illumination:</b> how much light falls on each part of the scene. It changes smoothly, like a "
                  "soft shadow.",
                  "<b>Reflectance:</b> the actual colours and details of the objects."]))
s.append(P("If you can estimate the illumination, you can remove the darkness and keep the details. How well this "
           "works depends mostly on how good that illumination estimate is."))
s.append(P("To estimate the illumination, the paper uses a tool called <b>RTV</b> (Relative Total Variation). RTV is "
           "a smoothing filter. It blurs away fine texture and noise but keeps strong edges, like the outline of a "
           "table."))
s.append(P("RTV has two settings that control how it smooths:"))
s.append(bullets(["<b>λ (lambda):</b> how strongly it smooths.",
                  "<b>σ (sigma):</b> how big a pattern has to be before it counts as \"detail\" rather than "
                  "\"texture to remove.\""]))
s.append(P("The paper's pipeline also makes two versions of the image, one bright and sharp and one smooth, and "
           "blends them. A search method called <b>ABC</b> (Artificial Bee Colony, a trial-and-error search inspired "
           "by how bees look for food) picks the blending amounts. Figure 1 shows every step on a real photo."))
f, F_STAGES = photo_grid(
    [(ph("stages_input_x4.jpg"), "(a) dark input<br/>(brightened 4× so you can see it)"),
     (ph("stages_rtv_x4.jpg"), "(b) after RTV smoothing<br/>(brightened 4×)"),
     (ph("stages_msrcr.jpg"), "(c) after the Retinex step<br/>(MSRCR)"),
     (ph("stages_comp.jpg"), "(d) \"smooth\" layer, after<br/>equalising, gamma and filter"),
     (ph("stages_main.jpg"), "(e) \"sharp\" layer"),
     (ph("stages_output.jpg"), "(f) final output:<br/>(d) and (e) blended by ABC"),
     (ph("stages_reference.jpg"), "(g) the properly lit<br/>reference photo")],
    "The paper's pipeline, step by step, on one of the paper's own test images (LOL image our485/59), as rebuilt "
    "by the team with the paper's RTV setting. Notice how blurry (b) is: RTV has smoothed away most of the detail. "
    "Source: " + mono("report/figures/photos/stages_*.jpg") + ".", cols=4)
s.append(f)

s.append(P("What the proposal pointed out as problems", h2))
s.append(bullets([
    "<b>The RTV settings are fixed and never explained.</b> The paper uses one λ and one σ for every pixel of every "
    "image and never says why. It doesn't even say what values it used. Your proposal says this is the place to "
    "improve.",
    ("<b>The paper's evaluation is weak.</b> It judges results with only three scores on only 10 images:",
     ["<b>SD (Standard Deviation):</b> how much contrast the image has.",
      "<b>IE (Information Entropy):</b> how many different brightness levels appear.",
      "<b>AG (Average Gradient):</b> how sharp the edges are."]),
], numbered=True))
s.append(P("All three go up when you just add contrast or amplify grainy noise. So a worse-looking, noisier image "
           "can score higher. They can't tell you whether the result actually looks like the real scene. "
           "The project's own measurements prove this (Figure 2):"))
f, F_METRICS = data_table(
    [["image (115 LOL test photos, average)", "SD ↑", "AG ↑", "SSIM ↑", "LPIPS ↓"],
     ["after the Retinex step (Figure 1c)", "35.8", "2.0", "<b>0.711</b>", "<b>0.396</b>"],
     ["  + histogram equalisation", "74.8", "4.6", "0.610", "0.433"],
     ["the \"sharp\" layer (Figure 1e)", "<b>76.1</b>", "<b>14.0</b>", "0.412", "0.546"],
     ["final blended output", "71.2", "9.6", "0.512", "0.457"]],
    [7.0 * cm, 2.2 * cm, 2.2 * cm, 2.6 * cm, 2.6 * cm],
    "The paper's scores and the honest scores disagree. ↑ means the paper (or SSIM) calls higher better; "
    "↓ means lower is better. The \"sharp\" layer has the <b>highest</b> SD and AG, so the paper's scores call it "
    "the best image, yet it is the <b>least</b> similar to the real scene by SSIM and LPIPS. Its high AG is mostly "
    "amplified grain. Source: " + mono("results/stage_ablation/per_image.csv") + " (tuned RTV setting).",
    highlight=(3,))
s.append(f)

s.append(P("What you promised (the \"Main Objectives\")", h2))
s.append(P("<b>1. Rebuild the paper's method</b> and document it as your \"baseline,\" the starting point you compare "
           "against."))
s.append(P("<b>2. Improve it by making RTV adaptive.</b> This is the new idea you proposed. Instead of one smoothing "
           "strength for the whole image, the strength can change from pixel to pixel. You proposed four versions:"))
s.append(variants_table())
s.append(Spacer(1, 6))
s.append(P("The proposal calls each one a <b>drop-in replacement</b>. Only the RTV step changes and the rest of the "
           "pipeline stays the same, so any difference in the result comes from your change."))
s.append(P("<b>3. Compare everything fairly</b>, against two baselines:"))
s.append(bullets([
    "The paper's method with its original fixed setting.",
    "The same method with the fixed setting <b>tuned</b>, meaning you try many λ and σ values and pick the best. "
    "This matters because if your adaptive version only beats an untuned setting, maybe tuning alone would have "
    "done just as well. The proposal calls this \"the fair comparison that adaptive methods must beat.\""]))
s.append(P("The comparison uses:"))
s.append(bullets([
    "<b>Better data:</b> the full LOL test set instead of 10 hand-picked images. <b>LOL</b> is a public collection "
    "of photo pairs, each with a dark photo and a properly lit photo of the same scene.",
    ("<b>Better scores:</b>",
     ["<b>PSNR, SSIM, LPIPS</b> compare your result to the properly lit photo. In short: how close is it to the "
      "real thing?",
      "<b>NIQE</b> judges how natural an image looks without a reference photo.",
      "<b>LOE</b> checks whether bright and dark areas keep their correct order.",
      "The paper's own SD, IE and AG, so your numbers can be compared with theirs."]),
    "<b>Statistical tests</b>, which check whether a difference is real or could just be luck.",
    ("<b>Two ways of handling the ABC blending step:</b>",
     ["Freeze the blending amounts, so you see only the effect of the RTV change.",
      "Re-run ABC several times with different random starts, so its randomness isn't mistaken for an "
      "improvement."]),
]))
s.append(P("<b>4. Answer: does any variant actually help?</b> If one does, how much extra computing time does it "
           "cost, and on what kinds of images does it help or fail?"))

s.append(P("The concrete deliverables you promised", h2))
s.append(bullets([
    "A code repository with everything you implemented.",
    "The rebuilt paper results on LOL, with notes on every setting the paper didn't specify and how you chose it.",
    "A <b>sensitivity analysis</b> of λ and σ, meaning plots and tables of how the results change as you vary these "
    "two settings. This includes the tuned baseline (Figure 3).",
    "Comparison tables of all eight scores for all methods, with statistical tests, <b>ablations</b> and run times. "
    "An ablation means removing or changing one piece to see how much it matters.",
    ("Side-by-side picture crops showing where the original method causes problems, and how each variant behaves "
     "(Figure 4):",
     ["<b>Halos:</b> bright or dark glows around edges.",
      "<b>Noise:</b> grainy speckles.",
      "<b>Over-smoothing:</b> a blurry, plastic look."]),
], numbered=True))
f, F_SENS = chart(FIGS / "sensitivity.png",
                  "The sensitivity analysis. Each square is one (λ, σ) setting, scored on the 40 tuning photos; "
                  "darker blue is better in both panels. The <b>square</b> marks the paper's setting (λ 0.01, σ 3); "
                  "the <b>circle</b> marks the tuned setting the team picked (λ 0.001, σ 0.5). Moving left (less "
                  "smoothing) helps a lot; moving up or down (changing σ) barely matters. Source: "
                  + mono("report/figures/sensitivity.pdf") + ".")
s.append(f)
f, F_VAR = photo_grid(
    [(ph("variants_eval15_778_input_x4.jpg"), "dark input<br/>(brightened 4×)"),
     (ph("variants_eval15_778_reference.jpg"), "reference<br/>(the goal)"),
     (ph("variants_eval15_778_default.jpg"), "paper's setting<br/>0.540 / 0.334"),
     (ph("variants_eval15_778_tuned.jpg"), "tuned fixed λ<br/>0.550 / 0.315"),
     (ph("variants_eval15_778_none.jpg"), "no RTV at all<br/>0.524 / 0.326"),
     (ph("variants_eval15_778_A.jpg"), "A<br/>0.550 / 0.314"),
     (ph("variants_eval15_778_B.jpg"), "B<br/>0.550 / 0.316"),
     (ph("variants_eval15_778_C.jpg"), "C<br/>0.550 / 0.314"),
     (ph("variants_eval15_778_C0.jpg"), "C0<br/>0.551 / 0.310"),
     (ph("variants_eval15_778_D.jpg"), "D<br/>0.550 / 0.314")],
    "The proposal's variants on a crop of LOL test image eval15/778 (stadium seats), enlarged twice. Numbers are "
    "SSIM / LPIPS of the whole image. The <b>paper's setting</b> is the haziest (over-smoothed). <b>No RTV</b> keeps "
    "all the grain (look at the dark top-right corner). A, B, C, C0 and D look almost identical to the tuned fixed "
    "λ, and their scores agree. Source: " + mono("report/figures/photos/variants_eval15_778_*.jpg") + ".", cols=5)
s.append(f)

s.append(P("How it turned out", h2))
s.append(P("The repo delivered all of this. One honest result: the adaptive variants A to D mostly did <b>not</b> "
           "beat a well-tuned fixed setting. Only C0, a simpler version of C, helped slightly. Figure 5 is the proof "
           "across all 115 test photos."))
f, F_PAIRED = chart(FIGS / "paired_lol_rerun.png",
                    "Every variant compared with the tuned fixed λ on the 115 LOL test photos. Each grey dot is one "
                    "photo; the blue dot is the average. <b>Above the zero line = better than the tuned setting</b> "
                    "(in the LPIPS panel the team flipped the sign so that up is also better). A, B, C and D sit on "
                    "or below zero: no gain. C0 is a tiny bit above. E, E+C0, N and N+C0 (Part 2) are clearly above "
                    "in LPIPS. Source: " + mono("report/figures/paired_lol_rerun.pdf") + ".")
s.append(f)
s.append(P("The team then went beyond the proposal: variants E and N, extra test datasets, and the "
           + mono("lowlight") + " command-line tool. Part 2 explains E and N."))

# ================================================================== part 2
s.append(PageBreak())
s.append(P("Part 2: Variants E and N", h1))
s.append(P("E and N fix one problem, step by step: E fixes the first version of it, and N fixes what E got wrong. "
           "The problem comes first."))

s.append(P("The problem: RTV's strength depends on how bright the photo is", h2))
s.append(P("Recall that RTV is the smoothing filter, and <b>λ (lambda)</b> is its \"smoothing strength\" knob."))
s.append(P("The team found a hidden catch, which they proved exactly (a <b>scaling law</b>): <b>the same λ smooths a "
           "dark photo much more than a bright one.</b>"))
s.append(P("Why: RTV decides what to smooth by looking at <b>gradients</b>, meaning how sharply brightness changes "
           "from one pixel to the next. In a dark photo every change is small, because everything is close to black. "
           "RTV sees all those small changes and thinks \"this is all just faint texture,\" so it smooths almost "
           "everything away."))
s.append(P("Roughly, making a photo c times darker has the same effect as multiplying λ by 1/c<super>2</super>."))
s.append(P("An analogy: imagine a volume knob that turns quieter songs up much harder than loud ones. The number on "
           "the knob only means something once you know how loud the song was to begin with."))
f, F_RTVEXP = chart(FIGS / "rtv_exposure.png",
                    "<b>(a)</b> The team took 40 photos and made copies at 8 brightness levels (left = darker, right = "
                    "brighter), then measured how much of each copy's detail RTV keeps. With a fixed λ (grey and "
                    "black lines) RTV keeps <b>less and less</b> detail as the photo gets darker: the paper's setting "
                    "keeps under 5% at LOL's darkness. E (blue lines) keeps the <b>same amount at every brightness</b>. "
                    "<b>(b)</b> How bright each dataset's dark photos are. The dashed line is a normally lit photo; "
                    "LOL is far to the left of it. Source: " + mono("report/figures/rtv_exposure.pdf") + ".")
s.append(f)
s.append(P("Why this matters here:"))
s.append(bullets(["RTV's default λ = 0.01 was designed for normally exposed photos.",
                  "The LOL dark photos are about 7 to 8 times darker than normal (Figure %d b)." % F_RTVEXP,
                  "So the paper's λ was effectively far too strong, and the images came out blurry."]))
s.append(P("This explains an earlier result: when the team tuned λ on dark photos, the best value was <b>0.001, ten "
           "times smaller</b> than the paper's (the circle in Figure %d)." % F_SENS))

s.append(P("Variant E: exposure-normalised RTV", h2))
s.append(P("<b>Exposure</b> means how bright the photo is overall. <b>Normalising</b> means bringing it to a standard "
           "level."))
s.append(P("E does three simple steps:"))
s.append(bullets(["<b>Brighten</b> the dark photo so its average brightness is \"normal\" (a fixed target of 0.5 on a "
                  "0 to 1 scale).",
                  "Run RTV on this brightened copy.",
                  "<b>Darken</b> the result back by the same amount."], numbered=True))
s.append(P("Now RTV always \"sees\" a normally bright photo, so λ means the same thing for every image, however dark. "
           "It costs no extra time; it is just a multiply before and a divide after. Figure %d shows the difference "
           "on a real photo." % (FIG_NO[0] + 1)))
f, F_RTVPHOTO = photo_grid(
    [(ph("rtvexp_input.jpg"), "dark input"),
     (ph("rtvexp_default.jpg"), "RTV with the paper's λ 0.01"),
     (ph("rtvexp_E0.jpg"), "E0: the same λ 0.01, but on<br/>the brightened copy")],
    "What RTV produces from the same dark photo (LOL test image eval15/1). All three are brightened equally for "
    "display. With the paper's λ, the books and the cat drawing are smeared into blobs. E0 uses the <b>same</b> λ, "
    "only on a normally bright copy, and keeps the shelf, book edges and drawing. Source: "
    + mono("report/figures/photos/rtvexp_*.jpg") + ".", cols=3)
s.append(f)
s.append(P("<b>Results:</b>"))
s.append(bullets([
    "<b>E0 is E with the original default λ = 0.01 and no tuning at all.</b> It got almost all of the improvement "
    "that tuning had found. In plain words, the default setting was fine all along; it just had to be used on a "
    "normally bright image.",
    "<b>Tuned E did a bit better still.</b> <b>LPIPS</b> is a \"how different does this look from the real photo\" "
    "score, where lower is better. Tuned E improved LPIPS by about 0.02 over the tuned fixed λ, on 91 to 100%% of the "
    "LOL test images (the E column of Figure %d, right panel)." % F_PAIRED,
    "<b>E also held up better when photos got darker.</b> In a test that made the inputs darker or brighter, the "
    "fixed-λ results got worse about twice as fast as E's (Figure %d)." % (FIG_NO[0] + 2)]))
f, F_E1 = photo_grid(
    [(ph("qual_eval15_1_input_crop.jpg"), "dark input"),
     (ph("qual_eval15_1_default_crop.jpg"), "paper's setting<br/>0.689 / 0.331"),
     (ph("qual_eval15_1_tuned_crop.jpg"), "tuned fixed λ<br/>0.732 / 0.239"),
     (ph("qual_eval15_1_E_crop.jpg"), "E<br/>0.732 / 0.235"),
     (ph("qual_eval15_1_N_crop.jpg"), "N<br/>0.731 / 0.210"),
     (ph("qual_eval15_1_reference_crop.jpg"), "reference (the goal)")],
    "Final outputs of the whole pipeline on a crop of eval15/1, enlarged twice; numbers are SSIM / LPIPS of the "
    "whole image. The paper's setting gives a pale, hazy result. The tuned λ, E and N are much closer to the "
    "reference and to each other; N has the best LPIPS here. This photo was picked by the team as a <i>typical</i> "
    "case (the median difference between N and the tuned λ), not a lucky one. Source: "
    + mono("report/figures/photos/qual_eval15_1_*_crop.jpg") + ".", cols=6)
s.append(f)
f, F_SWEEP = chart(FIGS / "exposure_sweep.png",
                   "The 115 LOL test photos made darker (gain 0.5 = half as bright) or brighter (gain 2) before "
                   "enhancing. Look at the <b>right panel (LPIPS, lower is better)</b>: going from gain 2 to gain 0.5, "
                   "the fixed-λ lines (grey dashed, black) climb by about 0.045, while E and N (solid and dotted "
                   "blue) climb by only about 0.02. Source: " + mono("report/figures/exposure_sweep.pdf") + ".")
s.append(f)

s.append(P("Where E failed", h2))
s.append(P("The team then tested on <b>LOL-v2</b>, which has two parts:"))
s.append(bullets(["<b>Real:</b> photos actually taken in the dark, like LOL.",
                  "<b>Synthetic:</b> normal photos darkened later on a computer."]))
s.append(P("E worked on the real ones but did <b>worse</b> on the synthetic ones (Figure %d). The reason teaches the "
           "key lesson." % (FIG_NO[0] + 1)))
f, F_CROSS = chart(FIGS / "cross_dataset.png",
                   "LOL-v2, compared with the tuned fixed λ (above zero = better, in every panel). Left column, "
                   "<b>real</b> dark photos: E and N are above zero. Right column, <b>synthetic</b> darkened photos: "
                   "E falls <b>below</b> zero in both SSIM and LPIPS (worse on 77 of 100 photos by LPIPS), while N "
                   "is back above zero. Note that in the synthetic LPIPS panel \"no RTV\" is the highest: on clean "
                   "photos, not smoothing at all is best. Source: " + mono("report/figures/cross_dataset.pdf") + ".")
s.append(f)
s.append(P("<b>E secretly assumed that a darker photo is a noisier photo.</b> <b>Noise</b> is the random grainy "
           "speckle in an image. This assumption is true for real dark photos: in low light the camera's sensor gets "
           "so little light that random graininess becomes a big part of the picture. So smoothing more when it's "
           "darker made sense."))
s.append(P("But a normal photo darkened on a computer is dark <i>without</i> extra grain. E brightened it, assumed it "
           "was grainy, and smoothed away real detail that wasn't noise at all."))
s.append(P("So <b>darkness was only a stand-in for noise</b>, and the stand-in failed whenever the two didn't go "
           "together. Figure %d measures this directly: the synthetic photos are about seven times less noisy than "
           "the real LOL photos." % (FIG_NO[0] + 1)))
f, F_NOISE = chart(FIGS / "noise.png",
                   "<b>Only the left panel (a) matters here.</b> Each dot is one photo's measured noise (higher = "
                   "grainier, note the scale jumps by ×10 per grid line); the black bar is the middle value. The real "
                   "dark photos (LOL-v1, LOL-v2 real) sit around 0.03 to 0.04. The synthetic LOL-v2 photos and the "
                   "SICE photos sit around 0.006 to 0.007, far cleaner, even though they are also dark. (Panel (b) is "
                   "about the blending step and is not needed for E and N.) Source: "
                   + mono("report/figures/noise.pdf") + ".")
s.append(f)

s.append(P("Variant N: noise-aware RTV", h2))
s.append(P("N's idea: stop guessing the noise from the darkness. <b>Measure the noise directly.</b>"))
s.append(P("<b>How it measures noise:</b>"))
s.append(bullets([
    "<b>The filter:</b> it uses a small 3×3-pixel pattern (from a 1996 method by Immerkær) that cancels out smooth "
    "areas and simple edges, so what's left is mostly noise.",
    "<b>The middle value:</b> it takes the <b>median</b> of the leftover values rather than the average. The median "
    "is the middle value when you sort them, and it isn't fooled by a few strong edges.",
    "<b>On the brightened copy:</b> the measurement is done on E's brightened version of the photo. So it measures "
    "<b>noise relative to the image's brightness</b>, which is what actually makes a photo look grainy."]))
s.append(P("<b>Then it adjusts λ:</b>"))
s.append(bullets([
    "It compares the image's noise to a <b>typical noise level</b> (s_ref = 0.0308, the middle value over the 40 "
    "tuning images).",
    ("The more the noise exceeds the typical level, the more λ goes up, by the square of the ratio:",
     ["twice as noisy → 4× the smoothing", "half as noisy → ¼ of the smoothing"]),
    "<b>Limits:</b> λ is never more than 4× stronger, and never weaker than 1/100 of the base value.",
    "<b>A typical image gets exactly E.</b> A clean image gets very little smoothing."]))
s.append(P("<b>Results:</b>"))
s.append(bullets([
    "<b>On real dark photos (LOL), N matched E:</b> LPIPS about 0.022 to 0.024 better than the tuned fixed λ "
    "(the N column of Figure %d)." % F_PAIRED,
    "<b>On synthetic LOL-v2, where E had lost, N won:</b> better than the tuned fixed λ on 77 of 100 images "
    "(Figure %d, right column, and Figure %d)." % (F_CROSS, FIG_NO[0] + 1),
    ("<b>On SICE, N was the best version of the pipeline.</b> SICE is another collection of real photos of the "
     "same scenes, each taken at several exposures.",
     ["On <b>Part 1</b>, N won on 106 of 115 shots (Figure %d)." % (FIG_NO[0] + 2),
      "On <b>Part 2</b>, which no setting was ever tuned on, N was again the best of the RTV settings tested "
      "(Figure %d)." % (FIG_NO[0] + 3)])]))
f, F_SYN = photo_grid(
    [(ph("qual_v2syn_r1915909et_input_crop.jpg"), "dark input"),
     (ph("qual_v2syn_r1915909et_tuned_crop.jpg"), "tuned fixed λ<br/>0.752 / 0.392"),
     (ph("qual_v2syn_r1915909et_E_crop.jpg"), "E<br/>0.738 / 0.401"),
     (ph("qual_v2syn_r1915909et_N_crop.jpg"), "N<br/>0.754 / 0.369"),
     (ph("qual_v2syn_r1915909et_reference_crop.jpg"), "reference (the goal)")],
    "A synthetic LOL-v2 photo (r1915909et, a forested hillside), crop enlarged twice; SSIM / LPIPS of the whole "
    "image. E is the worst of the three here and shows coloured fringes in the trees; N has the best scores. "
    "Honestly, all three pipeline outputs look harsh next to the reference, and the differences are easier to see "
    "in the numbers than by eye; Figure %d is the stronger evidence. Source: " % F_CROSS
    + mono("report/figures/photos/qual_v2syn_r1915909et_*_crop.jpg") + ".", cols=5)
s.append(f)
f, F_SICE = chart(FIGS / "sice.png",
                  "SICE Part 1: 115 real under-exposed shots, grouped from darkest (left) to brightest (right). Compare "
                  "the solid blue line (<b>N</b>) with the black line (tuned fixed λ) and the light-blue line (E): N "
                  "is higher in SSIM and lower (better) in LPIPS in every group. (The other two lines, \"first "
                  "stage\" and Zero-DCE, are a shortened pipeline and a deep-learning method, shown for comparison.) "
                  "Source: " + mono("report/figures/sice.pdf") + ".")
s.append(f)
f, F_SICE2 = data_table(
    [["full pipeline (with ABC) on SICE Part 2, 767 shots", "SSIM ↑", "LPIPS ↓", "N better on"],
     ["paper's setting (λ 0.01, σ 3)", "0.550", "0.387", ""],
     ["tuned fixed λ", "0.571", "0.358", "614 of 767 shots (LPIPS)"],
     ["E", "0.572", "0.367", "649 of 767 shots (LPIPS)"],
     ["<b>N</b>", "<b>0.578</b>", "<b>0.337</b>", "–"]],
    [7.4 * cm, 2.2 * cm, 2.2 * cm, 4.8 * cm],
    "SICE Part 2, the test that nothing was tuned on and that was planned before the data were downloaded. N is "
    "the best of the four RTV settings. Source: " + mono("docs/results.md") + " section 22 "
    "(" + mono("results/sice2/") + ").", highlight=(4,))
s.append(f)

s.append(P("A bug they found and fixed in N", h2))
s.append(P("On two photos that were mostly pure black, the noise measurement came out as <b>zero</b>. Pure black "
           "areas have no variation at all, so more than half the values were exactly zero, and the median became "
           "zero. N then thought these photos were perfectly clean and didn't smooth them. Figure %d shows the "
           "scene where it happened." % (FIG_NO[0] + 1)))
f, F_BUG = photo_grid(
    [(ph("sice_dark_input.jpg"), "the darkest shot: about 9 in 10<br/>pixels are (almost) pure black"),
     (ph("sice_bright_input.jpg"), "a brighter shot of the<br/>same scene"),
     (ph("sice_reference.jpg"), "reference (the goal)")],
    "SICE Part 1, scene sample_46 (a church interior), shown exactly as the camera saved it. In the darkest shot only "
    "the window is visible; the report counts 87% of its pixels as exactly 0 in every colour. That is the kind of "
    "photo on which the noise measurement broke. Source: " + mono("report/figures/photos/sice_*.jpg") + ".", cols=3)
s.append(f)
s.append(P("<b>The fix:</b> ignore any small 3×3 patch where all nine pixels are pure black or pure white, since such "
           "patches say nothing about noise. If almost the whole image is like that, N falls back to plain E. The "
           "team re-ran everything that depended on N after this fix. On the broken shots it helped (one shot's SSIM "
           "went from 0.382 to 0.495); elsewhere it changed almost nothing."))

s.append(P("The honest caveats", h2))
s.append(bullets([
    "<b>N was designed after seeing E fail on some test data.</b> So on those datasets N's results are not a fully "
    "\"blind\" test. SICE Part 2 is the clean test: it was planned before being downloaded and never tuned on.",
    "<b>Not smoothing at all was sometimes even better.</b> On very clean photos, N still smooths a little, and "
    "skipping RTV entirely did better there (Figure %d). That idea led to the " % (FIG_NO[0] + 1) + mono("msrcr-auto")
    + " switch in the command-line tool.",
    "<b>The audit caveat.</b> These gains happen in the team's main reading of the paper, where RTV smooths the "
    "image before MSRCR (MSRCR is the Retinex step that pulls out details and colour). When the team re-ran "
    "everything using the reading the paper's own figures suggest, where RTV is only used to estimate the lighting, "
    "E and N no longer beat a simply tuned λ on real photos (Figure %d)." % (FIG_NO[0] + 2)], numbered=True))
f, F_CLEAN = data_table(
    [["clean test set", "MSRCR <b>with</b> N's smoothing<br/>SSIM / LPIPS", "MSRCR with <b>no</b> smoothing<br/>"
                                                                            "SSIM / LPIPS"],
     ["LOL-v2 synthetic (100 photos)", "0.754 / 0.287", "<b>0.799 / 0.243</b>"],
     ["SICE Part 1 (115 shots)", "0.719 / 0.291", "<b>0.735 / 0.271</b>"],
     ["SICE Part 2 (767 shots)", "0.605 / 0.339", "0.605 / <b>0.306</b>"]],
    [6.0 * cm, 5.3 * cm, 5.3 * cm],
    "On the clean photo collections, even N's small amount of smoothing loses to no smoothing at all (bold = "
    "better). On the noisy real LOL photos it is the other way round (0.753 vs 0.569 SSIM). Source: "
    + mono("docs/results.md") + " section 24 (" + mono("results/switch/means.csv") + ").")
s.append(f)
f, F_AUDIT = data_table(
    [["LOL holdout, 100 photos, ABC re-run", "team's main reading<br/>SSIM / LPIPS",
      "reading the paper's figures suggest<br/>SSIM / LPIPS"],
     ["tuned fixed λ", "0.511 / 0.466", "<b>0.456 / 0.500</b>"],
     ["E", "<b>0.516 / 0.441</b>", "0.454 / 0.505"],
     ["N", "0.515 / 0.442", "0.449 / 0.509"]],
    [6.0 * cm, 5.3 * cm, 5.3 * cm],
    "The same three methods under the two readings of the paper (bold = best in its column). Under the team's main "
    "reading, E and N beat the tuned λ, mainly in LPIPS. Under the figure-supported reading the tuned λ is best and "
    "E and N lose a little. Notice also that everything scores much lower under that reading. Source: "
    + mono("docs/results.md") + " sections 5, 13, 18 and 27.")
s.append(f)

s.append(Spacer(1, 8))
s.append(KeepTogether([note_box([
    "<b>In short</b>",
    "<b>E:</b> \"the right smoothing depends on brightness, so standardise the brightness first.\" "
    "Evidence: Figures %d, %d and %d." % (F_RTVEXP, F_RTVPHOTO, F_SWEEP),
    "<b>N:</b> \"really it depends on noise, so measure the noise.\" "
    "Evidence: Figures %d, %d, %d and %d." % (F_CROSS, F_NOISE, F_SICE, F_SICE2)])]))

doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=2 * cm,
                        bottomMargin=2 * cm, title="Understanding the DIP Project",
                        subject="The proposal and variants E and N, explained simply, with evidence")
doc.build(s, onFirstPage=footer, onLaterPages=footer)
print(f"{FIG_NO[0]} figures")
