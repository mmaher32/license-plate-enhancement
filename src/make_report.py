# Builds Report.pdf from the results folder. Run main.py first.

import csv
import os

import arabic_reshaper
from bidi.algorithm import get_display
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

RESULTS_DIR = "results"
TEAM = ["محمد ماهر محمد", "محمود احمد ابراهيم", "محمد خالد", "محمد علي", "محمد صابر", "محمد عبده"]

pdfmetrics.registerFont(TTFont("Arabic", "C:/Windows/Fonts/arial.ttf"))
styles = getSampleStyleSheet()
title, h, text = styles["Title"], styles["Heading2"], styles["BodyText"]
arabic = styles["BodyText"].clone("arabic", fontName="Arabic", fontSize=12, alignment=1, leading=18)


def read_csv(file_name):
    with open(os.path.join(RESULTS_DIR, file_name)) as f:
        return list(csv.reader(f))


def table(rows, widths=None):
    t = Table(rows, colWidths=widths)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                           ("FONTSIZE", (0, 0), (-1, -1), 9)]))
    return t


def picture(file_name, width):
    img = Image(os.path.join(RESULTS_DIR, file_name))
    img.drawHeight = img.drawHeight * width / img.drawWidth
    img.drawWidth = width
    return img


all_table = read_csv("table_all.csv")
dark = read_csv("table_dark.csv")
normal = read_csv("table_normal.csv")
ssim_rows = [["method", "SSIM normal images", "SSIM dark images"]]
for n, d in zip(normal[1:], dark[1:]):
    ssim_rows.append([n[0], n[2], d[2]])

story = [
    Paragraph("Grayscale License Plate Image Enhancement", title),
    Paragraph("Image Processing project - LPBlur dataset", text),
    Spacer(1, 0.4 * cm),
    Paragraph("Team members", h),
]
story += [Paragraph(get_display(arabic_reshaper.reshape(name)), arabic) for name in TEAM]

story += [
    Paragraph("1. The problem", h),
    Paragraph("Cameras on the road take pictures of moving cars, so the license plate is often blurred "
              "(motion blur) or dark. We apply 4 classical enhancement methods to blurred plates and "
              "compare the result with the sharp image of the same plate using PSNR, SSIM and MSE.", text),

    Paragraph("2. Dataset (Task 1)", h),
    Paragraph("LPBlur gives each plate twice: a blurred image and a sharp image. We randomly chose "
              "500 pairs (random seed 42) and converted all of them to grayscale. An image is called "
              f"<b>dark</b> if the mean gray level of the blurred image is below 80: "
              f"{dark[1][4]} dark and {normal[1][4]} normal images.", text),
    picture("1_pairs.png", 11 * cm),
    Paragraph("Figure 1: blurred images (left) and their sharp images (right).", text),
    picture("2_histograms.png", 16 * cm),
    Paragraph("Figure 2 (left): the histogram counts how many pixels have each gray level. The blurred "
              "histogram is smoother than the sharp one because blur mixes dark letters with the light "
              "background. Right: brightness of the 500 blurred images; left of the red line = dark.", text),

    Paragraph("3. The 4 methods (Task 2)", h),
    table([["Method", "What it does", "OpenCV"],
           ["HE", "Spreads gray levels over 0-255 to raise contrast", "equalizeHist"],
           ["Gamma (0.7)", "out = 255*(in/255)^0.7, makes dark images brighter", "LUT"],
           ["Gaussian 3x3", "Weighted average of neighbours, removes noise", "GaussianBlur"],
           ["Median 3x3", "Middle value of neighbours, removes noise, keeps edges", "medianBlur"]],
          [3 * cm, 9.5 * cm, 3 * cm]),

    Paragraph("4. Metrics (Task 4)", h),
    Paragraph("Each enhanced image is compared with the sharp image. <b>MSE</b>: average squared "
              "difference (lower is better). <b>PSNR</b>: 10*log10(255^2/MSE) in dB (higher is better). "
              "<b>SSIM</b>: similarity of brightness, contrast and structure, 1 = identical (higher is better).", text),

    PageBreak(),
    Paragraph("5. Results on the 500 images", h),
    Paragraph("Table 1: mean of every metric. The first row is the blurred image without any method.", text),
    table(all_table),
    Spacer(1, 0.3 * cm),
    Paragraph("Table 2: SSIM for normal and dark images separately.", text),
    table(ssim_rows),
    Spacer(1, 0.3 * cm),
    Paragraph("Gaussian and Median give a very small improvement. Gamma and HE make the numbers worse "
              "because they change the brightness, while the sharp reference keeps the original brightness. "
              "HE is the worst: it over-stretches the contrast and makes the plate white and noisy.", text),

    PageBreak(),
    Paragraph("6. Before and after: 10 examples", h),
    Paragraph("Each row is one plate: blurred, the 4 methods, and the sharp image. "
              "The last 4 plates are dark images.", text),
    picture("3_examples_1.png", 17 * cm),
    picture("3_examples_2.png", 17 * cm),

    PageBreak(),
    Paragraph("7. Answers to the questions (Task 3)", h),
    Paragraph("<b>Which method makes the characters most visible?</b> HE gives the strongest contrast, "
              "but it also amplifies noise and merges letters. Gamma is a softer choice.", text),
    Paragraph("<b>Which works best in low light?</b> Gamma: it brightens dark plates and keeps SSIM "
              f"much higher than HE on dark images ({dark[3][2]} vs {dark[2][2]}).", text),
    Paragraph("<b>Which reduces blur without adding noise?</b> None of the 4 removes motion blur. "
              "Gaussian and Median remove noise without adding any, and slightly improve SSIM.", text),
    Paragraph("<b>Which keeps the edges?</b> Median, because it ignores extreme pixels instead of "
              "averaging them, so edges stay sharper than with Gaussian.", text),

    Paragraph("8. Advantages and disadvantages", h),
    table([["Method", "Advantage", "Disadvantage"],
           ["HE", "Simple, strong contrast", "Over-enhances, amplifies noise"],
           ["Gamma", "Good for dark images", "Changes brightness only, no detail"],
           ["Gaussian", "Removes noise", "Smooths edges a little"],
           ["Median", "Removes noise, keeps edges", "Does not remove blur"]],
          [3 * cm, 6 * cm, 6.5 * cm]),

    Paragraph("9. Conclusion", h),
    Paragraph("The 4 classical methods cannot remove the strong motion blur in LPBlur. Gaussian and Median "
              "give the best numbers but only a very small gain. Gamma helps dark plates look brighter. "
              "HE gives the worst numbers. Real deblurring of these plates needs stronger methods such as deep learning.", text),

    Paragraph("10. Program", h),
    Paragraph("enhancement.py: the 4 methods. main.py: loads the 500 images, applies the methods, "
              "computes PSNR/SSIM/MSE and draws the figures. gui.py: a window to try the methods on any plate.", text),
    picture("4_gui.png", 15 * cm),
]

SimpleDocTemplate("Report.pdf", pagesize=A4, title="License Plate Enhancement",
                  leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.5 * cm, bottomMargin=1.5 * cm).build(story)
print("Report.pdf written")
