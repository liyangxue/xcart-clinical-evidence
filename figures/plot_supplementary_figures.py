#!/usr/bin/env python3
"""Draw Supplementary Figures 1 and 2 from the study aggregates."""

import hashlib
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.text import Text
from PIL import Image


def check(condition, detail="Figure did not pass its layout or count checks"):
    if not condition:
        raise ValueError(detail)


HERE = Path(__file__).resolve().parent
SNAPSHOT = HERE / "figure_aggregates.json"
WIDTH = 161.29
DPI = 600
FONT = "Arial"
BLUE = "#266A91"
ORANGE = "#B76A29"
INK = "#202830"
GRAY = "#64707A"
LIGHT = "#DEE4E8"
MODELS = ("Qwen3-4B-Instruct-2507", "Llama-3.1-8B-Instruct")
NAMES = {MODELS[0]: "Qwen3-4B", MODELS[1]: "Llama-3.1-8B"}
RANKINGS = ("Hybrid", "Hybrid–reranker", "Lexical–hybrid", "Four-channel")
LABELS = ("Hybrid", "Hybrid + reranker", "Lexical–hybrid", "Four-channel")
QA = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def setup():
    font = font_manager.findfont(FONT, fallback_to_default=False)
    plt.rcParams.update(
        {
            "font.family": FONT,
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": GRAY,
            "axes.linewidth": 1,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.width": 1,
            "ytick.major.width": 1,
            "lines.linewidth": 1,
            "lines.markeredgewidth": 1,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )
    return font


def canvas(height):
    fig = plt.figure(figsize=(WIDTH / 25.4, height / 25.4), dpi=100)
    return fig


def text_mm(fig, height, x, y, text, **kwargs):
    return fig.text(x / WIDTH, y / height, text, fontsize=8, **kwargs)


def clean_axis(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_linewidth(1)
    ax.tick_params(axis="y", length=0, pad=4, width=1)
    ax.tick_params(axis="x", length=3, width=1)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E5E9EC", linewidth=1)


def figure_s1(rows):
    height = 127
    fig = canvas(height)
    lookup = {(r["model"], r["ranking"], r["assembly"]): r for r in rows}
    text_mm(
        fig,
        height,
        4,
        123,
        "Joint answer–source correctness in 180 patients",
        fontweight="bold",
        va="top",
    )
    handles = [
        Line2D(
            [],
            [],
            marker="D",
            linestyle="none",
            color=GRAY,
            markersize=4,
            label="Original comparators",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markerfacecolor="white",
            color=INK,
            markersize=4,
            label="Identity-aware assembly",
        ),
        Line2D(
            [],
            [],
            marker="s",
            linestyle="none",
            color=INK,
            markersize=4,
            label="Complete-pool assembly",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 116 / height),
        ncol=3,
        frameon=False,
        fontsize=8,
        handletextpad=0.35,
        columnspacing=0.8,
    )
    ys = [6, 5, 3.6, 2.6, 1.6, 0.6]
    for index, model in enumerate(MODELS):
        x = 47 if index == 0 else 112
        count_x = 81 if index == 0 else 145.5
        ax = fig.add_axes([x / WIDTH, 29 / height, 31.5 / WIDTH, 66 / height])
        color = (BLUE, ORANGE)[index]
        text_mm(fig, height, x - 5, 105, "ab"[index], fontweight="bold", va="bottom")
        text_mm(
            fig,
            height,
            x + 15.75,
            105,
            NAMES[model],
            fontweight="bold",
            color=color,
            ha="center",
            va="bottom",
        )
        text_mm(
            fig, height, count_x, 99, "Correct\npairs", color=GRAY, va="bottom", linespacing=1.1
        )
        original_ranking = "Multilevel lexical" if index == 0 else "Hybrid–reranker"
        comparators = (
            (6, original_ranking, "Original"),
            (5, "Four-channel + local dependencies", "Common"),
        )
        for y, ranking, assembly in comparators:
            row = lookup[(model, ranking, assembly)]
            ax.plot(float(row["joint_pct"]), y, "D", color=GRAY, markersize=4, markeredgewidth=1)
            ax.text(
                (count_x - x) / 31.5,
                y,
                str(row["joint_correct"]),
                transform=ax.get_yaxis_transform(),
                va="center",
                fontsize=8,
                color=GRAY,
            )
        check(len(ys[2:]) == len(RANKINGS))
        for offset, ranking in enumerate(RANKINGS, start=2):
            y = ys[offset]
            a = lookup[(model, ranking, "Identity-aware")]
            b = lookup[(model, ranking, "Complete-pool")]
            ax.plot(
                [float(a["joint_pct"]), float(b["joint_pct"])],
                [y + 0.10, y - 0.10],
                color=color,
                linewidth=1,
            )
            ax.plot(
                float(a["joint_pct"]),
                y + 0.10,
                "o",
                markerfacecolor="white",
                markeredgecolor=color,
                markersize=4,
                markeredgewidth=1,
            )
            ax.plot(
                float(b["joint_pct"]), y - 0.10, "s", color=color, markersize=3.8, markeredgewidth=1
            )
            ax.text(
                (count_x - x) / 31.5,
                y,
                f"{a['joint_correct']} / {b['joint_correct']}",
                transform=ax.get_yaxis_transform(),
                va="center",
                fontsize=8,
            )
        ax.axhline(4.3, color=LIGHT, linewidth=1)
        ax.set(ylim=(0, 6.7), xlim=(40, 60), xticks=[40, 50, 60], yticks=ys)
        ax.set_yticklabels(
            ["Assigned comparator", "Four-channel fusion\nwith local dependencies", *LABELS]
            if index == 0
            else []
        )
        ax.set_xlabel("Joint correctness (%)", labelpad=4, fontsize=8)
        clean_axis(ax)
    text_mm(
        fig,
        height,
        4,
        13,
        "Each condition: 1,465 pairs. Both content and source answers must be correct.",
        va="top",
    )
    text_mm(
        fig,
        height,
        4,
        8,
        "Paired counts: identity-aware / complete-pool assembly.",
        va="top",
        color=GRAY,
    )
    text_mm(
        fig,
        height,
        4,
        3,
        "Assigned comparator: multilevel lexical for Qwen, hybrid + reranker for Llama.",
        va="top",
        color=GRAY,
    )
    return fig


def qa_text(fig, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    W, H = fig.canvas.get_width_height()
    count = 0
    for artist in fig.findobj(Text):
        if not artist.get_visible() or not artist.get_text():
            continue
        check(";" not in artist.get_text(), (name, "SEMICOLON_IN_VISIBLE_TEXT"))
        bb = artist.get_window_extent(renderer)
        check(
            bb.x0 >= -0.5 and bb.x1 <= W + 0.5 and bb.y0 >= -0.5 and bb.y1 <= H + 0.5,
            (name, artist.get_text(), bb.bounds, (W, H)),
        )
        check(artist.get_fontsize() >= 8, (name, artist.get_text()))
        count += 1
    QA[name] = {
        "nonempty_text_artists_in_canvas": count,
        "text_clipped": 0,
        "minimum_font_points": 8,
    }


def export(fig, name):
    qa_text(fig, name)
    pdf = HERE / (name + ".pdf")
    fig.savefig(
        pdf,
        format="pdf",
        dpi=DPI,
        facecolor="white",
        metadata={"Title": name.replace("_", " "), "Creator": "Matplotlib"},
    )
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=DPI, facecolor="white")
    buffer.seek(0)
    with Image.open(buffer) as source:
        image = source.convert("RGB")
        image.save(HERE / (name + ".png"), dpi=(DPI, DPI))
        image.save(HERE / (name + ".tiff"), dpi=(DPI, DPI), compression="tiff_lzw")
    plt.close(fig)
    entries = []
    for ext in ("pdf", "png", "tiff"):
        path = HERE / (name + "." + ext)
        row = {"path": path.name, "sha256": sha(path), "bytes": path.stat().st_size}
        if ext != "pdf":
            with Image.open(path) as im:
                row.update(mode=im.mode, pixels=list(im.size), dpi=list(map(float, im.info["dpi"])))
                check(im.mode == "RGB" and min(row["dpi"]) >= 599)
        else:
            row.update(vector=True, editable_text=True, pdf_fonttype=42)
        entries.append(row)
    print(json.dumps({"status": "EXPORTED", "figure": name, "directory": str(HERE)}), flush=True)
    return entries


def figure_s2(rows):
    height = 145
    fig = canvas(height)
    lookup = {(r["model"], r["ranking"]): r for r in rows}
    text_mm(
        fig,
        height,
        4,
        141,
        "Complete-pool versus identity-aware assembly",
        fontweight="bold",
        va="top",
    )
    for index, model in enumerate(MODELS):
        bottom = 90 if index == 0 else 30
        header = 130 if index == 0 else 70
        ax = fig.add_axes([43 / WIDTH, bottom / height, 42 / WIDTH, 32 / height])
        table = fig.add_axes([92 / WIDTH, bottom / height, 65.2 / WIDTH, 32 / height])
        table.axis("off")
        color = (BLUE, ORANGE)[index]
        text_mm(fig, height, 4, header, "ab"[index], fontweight="bold", va="bottom")
        text_mm(fig, height, 10, header, NAMES[model], fontweight="bold", color=color, va="bottom")
        text_mm(
            fig, height, 92, header, "Difference [95% interval]", fontweight="bold", va="bottom"
        )
        text_mm(
            fig,
            height,
            157.2,
            header,
            "Net pairs\n(rescue/harm)",
            fontweight="bold",
            ha="right",
            va="bottom",
            linespacing=1.1,
        )
        for offset, ranking in enumerate(RANKINGS):
            y = 3 - offset
            row = lookup[(model, ranking)]
            estimate, low, high = [
                float(row[k])
                for k in ("delta_pp", "patient_cluster_95_low_pp", "patient_cluster_95_high_pp")
            ]
            ax.errorbar(
                estimate,
                y,
                xerr=[[estimate - low], [high - estimate]],
                fmt="o" if index == 0 else "s",
                color=color,
                markersize=4,
                linewidth=1.1,
                capsize=2,
                capthick=1,
                markeredgewidth=1,
            )
            table.text(0, y, f"{estimate:+.2f} [{low:+.2f}, {high:+.2f}]", fontsize=8, va="center")
            table.text(
                1,
                y,
                f"{int(row['fixed_correct_delta']):+d} ({row['rescue']}/{row['harm']})",
                ha="right",
                va="center",
                fontsize=8,
            )
        ax.axvline(0, color=GRAY, linewidth=1, linestyle=(0, (3, 3)))
        ax.set(
            xlim=(-0.9, 0.9),
            ylim=(-0.5, 3.5),
            yticks=[3, 2, 1, 0],
            xticks=[-0.8, -0.4, 0, 0.4, 0.8],
        )
        ax.set_yticklabels(LABELS)
        table.set_ylim(ax.get_ylim())
        ax.set_xlabel("Joint correctness difference\n(percentage points)", fontsize=8, labelpad=4)
        clean_axis(ax)
    text_mm(
        fig,
        height,
        4,
        10,
        "Each panel: 1,465 pairs. Intervals resample 180 complete patients (5,000 draws).",
        va="top",
    )
    text_mm(
        fig,
        height,
        4,
        5,
        "Unadjusted 95% intervals. All include zero. Net change = rescued pairs − harmed pairs.",
        va="top",
        color=GRAY,
    )
    return fig


def main():
    setup()
    data = json.loads(SNAPSHOT.read_text())
    s1, s2 = data["figure_s1_data"], data["figure_s2_data"]
    check(len(s1) == 20 and all(int(row["fixed_pairs"]) == 1465 for row in s1))
    check(len(s2) == 8 and all(int(row["denominator"]) == 1465 for row in s2))
    export(figure_s1(s1), "Supplementary_Figure_S1")
    export(figure_s2(s2), "Supplementary_Figure_S2")


if __name__ == "__main__":
    main()
