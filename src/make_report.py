"""Builds the final (simple) PDF report from results/ (tables + figures).

Run:  python src/make_report.py   ->  Report.pdf in the project folder.
"""
import os

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

import arabic_reshaper
from bidi.algorithm import get_display
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

TEAM = [
    "محمد ماهر محمد",
    "محمود احمد ابراهيم",
    "محمد خالد",
    "محمد علي",
    "محمد صابر",
    "محمد عبده",
]

# Arabic needs a font with Arabic glyphs + letter shaping + right-to-left ordering
pdfmetrics.registerFont(TTFont("Arabic", os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts", "arial.ttf")))


def ar(text):
    return get_display(arabic_reshaper.reshape(text))

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
OUT_PDF = os.path.join(ROOT, "Report.pdf")

BLUE = colors.HexColor("#1f3b6f")
ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=15, spaceBefore=12, spaceAfter=6, textColor=BLUE)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=3, textColor=BLUE)
P = ParagraphStyle("P", parent=ss["BodyText"], fontSize=11, leading=15, spaceAfter=6)
B = ParagraphStyle("B", parent=P, leftIndent=14, bulletIndent=3, spaceAfter=3)
CAP = ParagraphStyle("CAP", parent=P, fontSize=9, textColor=colors.HexColor("#444444"), alignment=TA_CENTER)
CELL = ParagraphStyle("CELL", parent=P, fontSize=10, leading=13, spaceAfter=0)
W = A4[0] - 4 * cm


def para(t): return Paragraph(t, P)
def bullets(items): return [Paragraph(i, B, bulletText="\u2022") for i in items]


def fig(name, caption, width=W):
    path = os.path.join(FIG, name)
    iw, ih = ImageReader(path).getSize()
    h = width * ih / iw
    if h > 21 * cm:
        width, h = width * 21 * cm / h, 21 * cm
    return KeepTogether([Image(path, width=width, height=h), Paragraph(caption, CAP), Spacer(1, 8)])


def grid_table(rows, col_w, header_bg=BLUE, zebra=True, highlight=()):
    t = Table(rows, colWidths=col_w, repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), header_bg), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
          ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 10), ("FONT", (0, 1), (-1, -1), "Helvetica", 10),
          ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#bbbbbb")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
    if zebra:
        st.append(("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f5fa")]))
    for i in highlight:
        st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#dff0df")))
    t.setStyle(TableStyle(st))
    return t


def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 8); c.setFillColor(colors.grey)
    c.drawString(2 * cm, 1.2 * cm, "License Plate Image Enhancement - LPBlur")
    c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {d.page}")
    c.restoreState()


def build():
    ov = pd.read_csv(os.path.join(RES, "table_overall.csv"), index_col=0)
    bl = pd.read_csv(os.path.join(RES, "table_by_lighting.csv"), header=[0, 1], index_col=0)
    t1 = pd.read_csv(os.path.join(RES, "t1_summary.csv"), index_col=0)
    ocr = pd.read_csv(os.path.join(RES, "table_ocr.csv"), index_col=0)
    n_low, n_norm = int(t1.loc["low-light", "count"]), int(t1.loc["normal", "count"])
    g = lambda m, c: ov.loc[m, c]

    s = []
    # ------------------------------------------------------------------ cover
    s += [Spacer(1, 3 * cm),
          Paragraph("Image Processing Course Project", ParagraphStyle("c", parent=P, fontSize=13, alignment=TA_CENTER)),
          Spacer(1, 0.4 * cm),
          Paragraph("License Plate Image Enhancement", ParagraphStyle("T", parent=ss["Title"], fontSize=24, leading=30)),
          Paragraph("Making blurred license plate images clearer using grayscale image processing",
                    ParagraphStyle("c2", parent=P, fontSize=12, alignment=TA_CENTER)),
          Spacer(1, 1.8 * cm),
          Paragraph("<b>Team members</b>", ParagraphStyle("tmh", parent=P, alignment=TA_CENTER, fontSize=12)),
          Paragraph("<br/>".join(ar(n) for n in TEAM),
                    ParagraphStyle("tm", parent=P, fontName="Arabic", alignment=TA_CENTER, fontSize=14, leading=24)),
          Spacer(1, 1.5 * cm),
          Paragraph("Benha University - 4th year - 2026", ParagraphStyle("c3", parent=P, alignment=TA_CENTER)),
          PageBreak()]

    # ------------------------------------------------------------------ 1
    s.append(Paragraph("1. What is the project?", H1))
    s.append(para("Cameras on the road take pictures of car license plates. When the car is moving, the picture "
                  "becomes <b>blurred</b> (shaky), and sometimes it is also <b>too dark</b>. Then it is hard to read the "
                  "letters and numbers on the plate."))
    s.append(para("In this project we take blurred plate images, try <b>8 image processing methods</b> to make them clearer, "
                  "and then <b>measure with numbers</b> which method works best."))
    s.append(para("All work is done on <b>grayscale</b> (black and white) images, as the project asks."))

    # ------------------------------------------------------------------ 2
    s.append(Paragraph("2. The dataset (LPBlur)", H1))
    s += bullets([
        "Downloaded from: github.com/haoyGONG/LPDGAN",
        "It has 10,408 pairs of images. Each pair = one <b>blurred</b> image + the same plate as a <b>clear (sharp)</b> image.",
        "The clear image is the \"correct answer\". We compare our result with it.",
        "We used <b>600 images</b>: 100 to choose the best settings, and <b>500 to test</b> (the final numbers).",
        f"{n_low} images are dark (low-light) and {n_norm} are normal light.",
    ])
    s.append(fig("t1_pairs.png", "Figure 1 - Left: blurred image. Right: the clear image of the same plate.", width=W * 0.62))
    s.append(fig("t1_histograms.png", "Figure 2 - Left: brightness of blurred and clear images is almost the same. "
                                      "Right: how bright the images are (left of the red line = dark images)."))
    s.append(para("<b>What we learned:</b> the blurred and clear images have almost the same brightness. "
                  "The real problem is that the <b>edges of the letters are smeared</b> by the motion, not the light."))

    # ------------------------------------------------------------------ 3
    s.append(PageBreak())
    s.append(Paragraph("3. What we did (step by step)", H1))
    steps = [
        "Load each blurred image and its clear image.",
        "Convert both to grayscale.",
        "Apply each method to the blurred image.",
        "Choose the best settings of each method using the 100 \"settings\" images only (never the test images).",
        "Run every method on the 500 test images.",
        "Compare the result with the clear image using 3 numbers: PSNR, SSIM and MSE.",
        "Try to read the plate text with an OCR program (reads text from images) before and after.",
    ]
    s += [Paragraph(f"{i + 1}. {t}", B) for i, t in enumerate(steps)]

    s.append(Paragraph("The 8 methods", H2))
    meth = [
        ("Histogram Equalization (HE)", "Spreads the brightness over the full range, so the whole image gets more contrast."),
        ("CLAHE", "Same idea as HE, but on small parts of the image one by one, so it does not overdo it."),
        ("Gamma Correction", "Makes dark images brighter (or bright images darker)."),
        ("Gaussian Filter", "Smooths the image a little to remove small noise dots."),
        ("Median Filter", "Removes noise dots, and keeps edges better than Gaussian."),
        ("Unsharp Masking", "Makes edges sharper by adding back the fine details."),
        ("Wiener Filter", "Tries to <b>undo the blur</b> itself, by guessing how the camera moved."),
        ("Retinex", "Removes uneven lighting from the image."),
    ]
    rows = [["Method", "What it does (simple)"]] + [[Paragraph(f"<b>{a}</b>", CELL), Paragraph(b, CELL)] for a, b in meth]
    s.append(grid_table(rows, [4.8 * cm, W - 4.8 * cm]))
    s.append(Spacer(1, 4))
    s.append(para("We also tried 2 combinations: <b>Median + Unsharp</b> (clean, then sharpen) and "
                  "<b>Wiener + CLAHE</b> (undo blur, then add contrast)."))

    s.append(Paragraph("The 3 numbers we use", H2))
    nums = [["Number", "Meaning", "Better when"],
            ["PSNR", "How close the pixels are to the clear image", "Higher"],
            ["SSIM", "How similar the shapes / structure are (from 0 to 1)", "Higher (closer to 1)"],
            ["MSE", "Average error between the two images", "Lower"]]
    s.append(grid_table(nums, [2.5 * cm, W - 6.5 * cm, 4 * cm]))

    # ------------------------------------------------------------------ 4
    s.append(PageBreak())
    s.append(Paragraph("4. Results", H1))
    order = list(ov.index)
    rows = [["Method", "PSNR", "SSIM", "MSE", "Better or worse than blurred?"]]
    for m in order:
        if m == "Blurred":
            verdict = "(starting point)"
        else:
            d = ov.loc[m, "dSSIM"]
            verdict = "Slightly better" if d > 0.0005 else ("Same" if d > -0.0005 else ("Worse" if d > -0.05 else "Much worse"))
        rows.append([m if m != "Blurred" else "Blurred (no method)", f"{ov.loc[m, 'PSNR']:.2f}", f"{ov.loc[m, 'SSIM']:.3f}",
                     f"{ov.loc[m, 'MSE']:.0f}", verdict])
    hl = [order.index(m) + 1 for m in ["Gaussian", "Median", "Wiener"]]
    s.append(grid_table(rows, [4.2 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, W - 10.8 * cm], highlight=hl))
    s.append(Paragraph("Table 1 - Average results on the 500 test images (green = best methods).", CAP))

    s.append(Paragraph("How to read this", H2))
    s += bullets([
        f"<b>Gaussian, Median and Wiener</b> are the best. They make the image a little closer to the clear one "
        f"(on about 95% of the images), but the improvement is <b>very small</b>.",
        f"<b>CLAHE, Gamma, HE and Retinex</b> get <b>lower</b> numbers. They change the brightness, so the image no longer "
        f"matches the clear one, even if the letters look clearer to the eye.",
        "<b>No method could bring back letters that the blur has completely smeared.</b>",
    ])

    rows = [["Method", "SSIM (normal)", "SSIM (dark)"]]
    for m in ["Blurred", "HE", "CLAHE", "Gamma", "Retinex", "Wiener"]:
        rows.append([m if m != "Blurred" else "Blurred (no method)", f"{bl[('SSIM', 'normal')][m]:.3f}", f"{bl[('SSIM', 'low-light')][m]:.3f}"])
    s.append(KeepTogether([Paragraph("Dark images vs normal images", H2), grid_table(rows, [5 * cm, 4 * cm, 4 * cm]),
                           Paragraph("Table 2 - SSIM for normal and dark images.", CAP)]))
    s.append(fig("metrics_bars.png", "Figure 3 - The same numbers as bars. The dashed line is the blurred image with no method."))

    # ------------------------------------------------------------------ 5
    s.append(PageBreak())
    s.append(Paragraph("5. Before and after (10 plates)", H1))
    s.append(para("Each column is one plate. The top row is the clear image, the second row is the blurred input, "
                  "and the other rows are the result of each method. The yellow numbers are PSNR | SSIM."))
    s.append(fig("examples_1.png", "Figure 4 - Plates 1 to 5."))
    s.append(fig("examples_2.png", "Figure 5 - Plates 6 to 10 (the last 4 are dark images)."))

    # ------------------------------------------------------------------ 6
    s.append(Paragraph("6. Answers to the project questions", H1))
    qa = [
        ("Which method makes the letters easier to see?",
         "<b>CLAHE.</b> It increases the contrast of each small area, so the letters stand out more to the eye."),
        ("Which method is best for dark images?",
         f"<b>CLAHE.</b> It brightens dark images without adding too much noise. On dark images its SSIM is "
         f"{bl[('SSIM', 'low-light')]['CLAHE']:.2f}, better than Gamma ({bl[('SSIM', 'low-light')]['Gamma']:.2f}) and "
         f"HE ({bl[('SSIM', 'low-light')]['HE']:.2f})."),
        ("Which method removes blur without adding noise?",
         "<b>None of them really removes this blur.</b> Wiener is the only method made for this. When we make it strong, it "
         "creates wave-like lines (called <i>ringing</i>, see Figure 6). So the best setting for Wiener is a weak one, which "
         "only helps a little."),
        ("Which method keeps the edges of the letters?",
         "<b>Wiener</b> (with weak settings). HE and Retinex damage the edges the most."),
    ]
    for q, a in qa:
        s.append(Paragraph(q, H2)); s.append(para(a))
    s.append(fig("wiener_ringing.png", "Figure 6 - Wiener filter: when we make it strong, it creates wave lines and the image gets worse."))
    s.append(Paragraph("Why didn't any method work well?", H2))
    s.append(para("The blur in this dataset is <b>real</b> camera shake. It is long, and every image is shaken in a "
                  "different way. Classical methods (like the ones in our course) cannot undo this kind of blur. "
                  "The authors of the dataset needed a <b>deep learning</b> model (LPDGAN) to fix it."))

    # ------------------------------------------------------------------ 7
    s.append(Paragraph("7. Can a computer read the plates? (OCR)", H1))
    b = ocr.loc["Blurred", "char_similarity"]
    c = ocr.loc["CLAHE", "char_similarity"]
    s.append(para(f"We used an OCR program (EasyOCR) to read the text of the clear image, then the text of each result, "
                  f"and checked how many characters match. On blurred images only about <b>{b * 100:.0f}%</b> of the characters "
                  f"matched, and with the best method (CLAHE) about <b>{c * 100:.0f}%</b>. So <b>the computer still cannot read "
                  f"these plates</b> after any of the methods. CLAHE helped a little, but not enough."))

    # ------------------------------------------------------------------ 8
    s.append(Paragraph("8. Good and bad points of each method", H1))
    disc = [
        ("HE", "Very simple, big contrast.", "Too strong, makes the plate white and adds noise."),
        ("CLAHE", "Letters look clearer; best for dark images.", "Numbers go down because brightness changes."),
        ("Gamma", "Good for making dark images brighter.", "Only changes brightness, adds no detail."),
        ("Gaussian", "Removes noise; small improvement.", "Makes the image a bit softer."),
        ("Median", "Removes noise and keeps edges.", "Does not remove blur."),
        ("Unsharp", "Edges look sharper.", "Also makes noise sharper."),
        ("Wiener", "The only method that tries to undo blur.", "Wave lines (ringing) if the settings are strong."),
        ("Retinex", "Fixes uneven lighting.", "Changes the image too much; worst numbers."),
    ]
    rows = [["Method", "Good", "Bad"]] + [[Paragraph(f"<b>{a}</b>", CELL), Paragraph(x, CELL), Paragraph(y, CELL)] for a, x, y in disc]
    s.append(grid_table(rows, [2.6 * cm, (W - 2.6 * cm) / 2, (W - 2.6 * cm) / 2]))

    # ------------------------------------------------------------------ 9
    s.append(Paragraph("9. Conclusion", H1))
    s += bullets([
        "We tested 8 grayscale methods (plus 2 combinations) on 500 blurred license plate images.",
        "Gaussian, Median and Wiener give the best numbers, but the improvement is very small.",
        "CLAHE makes the letters look clearer to the eye and is the best for dark images.",
        "None of the classical methods can fix strong, real motion blur. That needs deep learning.",
        "Important: \"looks sharper\" is not the same as \"closer to the real image\". This is why we measured with numbers.",
    ])

    # ------------------------------------------------------------------ 10
    s.append(Paragraph("10. Our program (code and demo)", H1))
    s.append(para("The project is written in <b>Python</b> (libraries: OpenCV, scikit-image, NumPy)."))
    files = [["File", "What is inside"],
             ["src/methods.py", "The 8 enhancement methods"],
             ["src/metrics.py", "PSNR, SSIM, MSE"],
             ["src/data.py", "Loading the dataset and choosing the 600 images"],
             ["src/run_experiments.py", "Runs all methods on all images, makes the tables and figures"],
             ["src/ocr_eval.py", "Reads the plate text with OCR"],
             ["src/gui.py", "The demo program (below)"]]
    s.append(grid_table(files, [5 * cm, W - 5 * cm]))
    s.append(Spacer(1, 8))
    s.append(fig("gui.png", "Figure 7 - Demo program: choose a plate and a method, move the slider, and see the result "
                            "and the numbers immediately."))

    doc = SimpleDocTemplate(OUT_PDF, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                            title="License Plate Image Enhancement - LPBlur", author="LPBlur project team")
    doc.build(s, onFirstPage=lambda c, d: None, onLaterPages=footer)
    print("written", OUT_PDF)


if __name__ == "__main__":
    build()
