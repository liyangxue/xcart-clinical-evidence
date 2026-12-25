"""Draw the cohort diagram from the counts in Table 1.

Python-only deterministic renderer. Pillow produces a 600-dpi RGB PNG and
ReportLab produces an embedded-font vector PDF. An equivalent SVG is retained.
Run this script in the figures directory or by its path.
"""

import hashlib
import html
import json
import os
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


def check(condition, detail="Figure did not pass its layout or count checks"):
    if not condition:
        raise ValueError(detail)


HERE = Path(__file__).resolve().parent
WIDTH_MM, HEIGHT_MM, DPI = 161.29, 167, 600
SCALE = DPI / 25.4
W, H = round(WIDTH_MM * SCALE), round(HEIGHT_MM * SCALE)
FONT_DIR = Path(os.environ.get("FIGURE_ARIAL_DIR", "/System/Library/Fonts/Supplemental"))
FONT_FILES = {"regular": FONT_DIR / "Arial.ttf", "bold": FONT_DIR / "Arial Bold.ttf"}


def main():
    fonts = {
        name: ImageFont.truetype(str(path), round(8 * DPI / 72))
        for name, path in FONT_FILES.items()
    }
    for name, path in FONT_FILES.items():
        pdfmetrics.registerFont(TTFont("FigureArial" + name, str(path)))
    image = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(image)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH_MM}mm" height="{HEIGHT_MM}mm" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="white"/>',
    ]
    pdf = Canvas(str(HERE / "Figure_1.pdf"), pagesize=(WIDTH_MM / 25.4 * 72, HEIGHT_MM / 25.4 * 72))
    pdf.setTitle("Figure 1")
    pdf.setAuthor("")
    pdf.setCreator("ReportLab")
    pdf.setSubject("Study design and evaluated cohorts")
    colours = {
        "orange": ("#9F571D", "#FBF4ED"),
        "blue": ("#266A91", "#F0F5F8"),
        "neutral": ("#596572", "#F4F5F6"),
    }
    text_boxes = []
    nodes = []
    segments = []

    def px(v):
        return v * SCALE

    def line(points, colour="#64707A", width=1):
        pts = [(px(x), px(HEIGHT_MM - y)) for x, y in points]
        draw.line(pts, fill=colour, width=round(width * DPI / 72))
        svg.append(
            '<polyline points="'
            + " ".join(f"{x},{y}" for x, y in pts)
            + f'" fill="none" stroke="{colour}" stroke-width="{width * DPI / 72}"/>'
        )
        pdf.setStrokeColor(colour)
        pdf.setLineWidth(width)
        for (a, b), (c, d) in zip(points, points[1:], strict=False):
            pdf.line(a / 25.4 * 72, b / 25.4 * 72, c / 25.4 * 72, d / 25.4 * 72)

    def text(x, top, content, colour="#202830", bold=False, align="left"):
        fkey = "bold" if bold else "regular"
        font = fonts[fkey]
        x, y = px(x), px(HEIGHT_MM - top)
        lines = content.split("\n")
        line_height = px(4.0)
        boxes = []
        for i, value in enumerate(lines):
            tw = draw.textlength(value, font=font)
            lx = x - tw / 2 if align == "center" else x
            ly = y + i * line_height
            b = draw.textbbox((lx, ly), value, font=font, anchor="lt")
            check(b[0] >= 0 and b[2] <= W and b[1] >= 0 and b[3] <= H, (value, b, W, H))
            draw.text((lx, ly), value, fill=colour, font=font, anchor="lt")
            svg.append(
                f'<text x="{lx}" y="{ly}" fill="{colour}" font-family="Arial" font-size="{font.size}" font-weight="'
                + ("bold" if bold else "normal")
                + '" dominant-baseline="text-before-edge">'
                + html.escape(value)
                + "</text>"
            )
            # Match the same font and actual glyph-top alignment in the vector PDF.
            bbox0 = font.getbbox(value, anchor="ls")
            baseline_px = ly - bbox0[1]
            pdf.setFont("FigureArial" + fkey, 8)
            pdf.setFillColor(colour)
            pdf.drawString(lx / DPI * 72, (H - baseline_px) / DPI * 72, value)
            boxes.append(b)
            text_boxes.append((value, b))
        return boxes

    def node(x, y, w, h, title, detail, palette, center=False):
        edge, fill = colours[palette]
        rect = (px(x), px(HEIGHT_MM - y - h), px(x + w), px(HEIGHT_MM - y))
        draw.rectangle(rect, fill=fill, outline=edge, width=round(DPI / 72))
        svg.append(
            f'<rect x="{rect[0]}" y="{rect[1]}" width="{px(w)}" height="{px(h)}" fill="{fill}" stroke="{edge}" stroke-width="{DPI / 72}"/>'
        )
        pdf.setFillColor(fill)
        pdf.setStrokeColor(edge)
        pdf.setLineWidth(1)
        pdf.rect(x / 25.4 * 72, y / 25.4 * 72, w / 25.4 * 72, h / 25.4 * 72, fill=1, stroke=1)
        ax = x + w / 2 if center else x + 2
        if center:
            title_h = fonts["bold"].getbbox(title, anchor="lt")[3]
            detail_h = (
                px(4.0) * (len(detail.split("\n")) - 1)
                + fonts["regular"].getbbox(detail.split("\n")[-1], anchor="lt")[3]
            )
            gap = px(1.1)
            total = title_h + gap + detail_h
            top = HEIGHT_MM - ((rect[1] + rect[3] - total) / 2) / SCALE
            bb = text(ax, top, title, edge, True, "center")
            bb += text(ax, top - (title_h + gap) / SCALE, detail, align="center")
            group = (min(b[1] for b in bb) + max(b[3] for b in bb)) / 2
            check(abs(group - (rect[1] + rect[3]) / 2) < 0.5)
        else:
            bb = text(ax, y + h - 2.5, title, edge, True)
            bb += text(ax, y + h - 7.2, detail)
        for b in bb:
            check(
                rect[0] <= b[0] <= b[2] <= rect[2] and rect[1] <= b[1] <= b[3] <= rect[3],
                (title, b, rect),
            )
        nodes.append((x, y, w, h))

    def arrow(x0, y0, x1, y1):
        line([(x0, y0), (x1, y1)])
        tri = [
            (px(x1), px(HEIGHT_MM - y1)),
            (px(x1 - 1.4), px(HEIGHT_MM - y1 + 0.7)),
            (px(x1 - 1.4), px(HEIGHT_MM - y1 - 0.7)),
        ]
        draw.polygon(tri, fill="#64707A")
        svg.append(
            '<polygon points="' + " ".join(f"{x},{y}" for x, y in tri) + '" fill="#64707A"/>'
        )
        pdf.setFillColor("#64707A")
        p = pdf.beginPath()
        for i, (x, y) in enumerate(tri):
            (p.moveTo if i == 0 else p.lineTo)(x / DPI * 72, (H - y) / DPI * 72)
        p.close()
        pdf.drawPath(p, fill=1, stroke=0)

    def branch(origin, targets):
        segments.extend([((55, origin), (64, origin)), ((64, min(targets)), (64, max(targets)))])
        line([(55, origin), (64, origin)])
        line([(64, min(targets)), (64, max(targets))])
        for y in targets:
            segments.append(((64, y), (72.3, y)))
            arrow(64, y, 72.3, y)

    cohorts = {}
    for row in (HERE / "cohort_counts_source.md").read_text().splitlines():
        m = re.match(
            r"^\| (.+?) \| ([\d,]+) \| ([\d,]+) \| ([\d,]+) \| ([\d,]+) (?:pairs|states) \|$", row
        )
        if m:
            cohorts[m[1]] = tuple(int(v.replace(",", "")) for v in m.groups()[1:])
    original, original_records, original_turns, original_states = cohorts["X-CART full reference"]
    matched, matched_records, matched_turns, matched_states = cohorts["X-CART comparison"]
    total, total_records, total_turns, total_pairs = cohorts["EHRNote-ChatQA full dataset"]
    initial, initial_records, initial_turns, initial_pairs = cohorts["Initial cohort"]
    extension, extension_records, extension_turns, extension_pairs = cohorts["Extended cohort"]
    reserved, reserved_records, reserved_turns, reserved_pairs = cohorts["Reserved allocation"]
    check(
        original == original_turns == original_states and matched == matched_turns == matched_states
    )
    check(original > matched and initial + extension + reserved == total)
    for j in range(4):
        check(
            sum(cohorts[k][j] for k in ["Initial cohort", "Extended cohort", "Reserved allocation"])
            == cohorts["EHRNote-ChatQA full dataset"][j]
        )
    check(total_turns == total_pairs * 2)
    text(4, 162, "Study cohorts and scoring units", bold=True)
    text(4, 151, "a", bold=True)
    text(10, 151, "X-CART oncology scenarios", bold=True)
    node(
        4,
        110,
        51,
        25,
        f"{original} scenarios",
        f"{original_records} oncology records\n{original_turns} questions, {original_states} states",
        "orange",
        True,
    )
    node(
        73,
        125,
        WIDTH_MM - 77,
        19,
        f"{matched} scenarios in the comparison",
        f"{matched_records} records, {matched_turns} questions, {matched_states} states\nExact match to the state on the query date",
        "orange",
    )
    node(
        73,
        101,
        WIDTH_MM - 77,
        19,
        f"{original - matched} scenarios excluded",
        "Earlier runs stopped during decoding.\nOne had a conflicted reference state.",
        "neutral",
    )
    branch(122.5, (110.5, 134.5))
    text(4, 95, "b", bold=True)
    text(10, 95, "EHRNote-ChatQA patient conversations", bold=True)
    node(
        4,
        43,
        51,
        25,
        f"{total} patients",
        f"{total_records:,} discharge summaries\n{total_turns:,} turns, {total_pairs:,} pairs",
        "blue",
        True,
    )
    node(
        73,
        70,
        WIDTH_MM - 77,
        19,
        f"{initial} patients in the fixed-section comparison",
        f"{initial_records} summaries, {initial_turns} turns, {initial_pairs} pairs\nWhole and trimmed sections across four models",
        "blue",
    )
    node(
        73,
        46,
        WIDTH_MM - 77,
        19,
        f"{extension} patients in the extension",
        f"{extension_records} summaries, {extension_turns:,} turns, {extension_pairs:,} pairs\nRanking, assembly and supplementation",
        "blue",
    )
    node(
        73,
        22,
        WIDTH_MM - 77,
        19,
        f"{reserved} patients held in reserve",
        f"{reserved_records:,} summaries, {reserved_turns:,} turns, {reserved_pairs:,} pairs\nNot used in the reported analyses",
        "neutral",
    )
    branch(55.5, (31.5, 55.5, 79.5))
    line([(4, 15), (WIDTH_MM - 4, 15)], "#DEE4E8")
    text(
        4,
        12,
        "Each pair includes a clinical question and a follow-up question about the supporting source.",
    )
    text(
        4,
        8,
        "All four models were tested on X-CART and the 40-patient cohort. The extension used Qwen and Llama.",
    )
    for (x0, y0), (x1, y1) in segments:
        check(x0 == x1 or y0 == y1)
        for x, y, w, h in nodes:
            crossing = (
                x < x0 < x + w and max(min(y0, y1), y) < min(max(y0, y1), y + h)
                if x0 == x1
                else y < y0 < y + h and max(min(x0, x1), x) < min(max(x0, x1), x + w)
            )
            check(not crossing)
    check(nodes[0][1] + nodes[0][3] / 2 == (nodes[1][1] + nodes[1][3] + nodes[2][1]) / 2)
    check(nodes[3][1] + nodes[3][3] / 2 == (nodes[4][1] + nodes[4][3] + nodes[6][1]) / 2)
    image.save(HERE / "Figure_1.png", dpi=(DPI, DPI))
    (HERE / "Figure_1.svg").write_text("\n".join(svg + ["</svg>"]))
    pdf.save()
    files = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in HERE.glob("Figure_1.*")}
    (HERE / "Figure_1_QA.json").write_text(
        json.dumps(
            {
                "dimensions_px": [W, H],
                "dpi": DPI,
                "boxes": len(nodes),
                "connectors": len(segments),
                "text_boxes_checked": len(text_boxes),
                "node_text_bounds_checked": True,
                "left_nodes_and_text_centered": True,
                "orthogonal_nonintersecting_connectors": True,
                "data_counts": cohorts,
                "files": files,
            },
            indent=2,
        )
    )
    print(
        json.dumps(
            {"status": "GEOMETRY_VERIFIED", "dimensions_px": [W, H], "files": files}, indent=2
        )
    )


if __name__ == "__main__":
    main()
