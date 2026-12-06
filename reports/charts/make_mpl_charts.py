"""Generate 4 publication-grade Matplotlib variants for the 4x3 KPI comparison."""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

OUT_DIR = Path(__file__).resolve().parent

SERIES = [
    ("Маятники (база)", "#D9534F"),
    ("Наш алгоритм (без ЗС)", "#006DB4"),
    ("Наш алгоритм + 2 ЗС", "#0E7A4E"),
]

METRICS = [
    {
        "title": "Цена за 1 кг",
        "subtitle": "₽/кг (ниже — лучше)",
        "vals": [4472.0, 949.0, 987.0],
        "labels": ["4 472 ₽", "949 ₽", "987 ₽"],
        "ylim": (0, 5400),
        "belf": None,
    },
    {
        "title": "Загрузка бортов",
        "subtitle": "% (выше — лучше)",
        "vals": [27.3, 73.7, 80.5],
        "labels": ["27%", "74%", "81%"],
        "ylim": (0, 98),
        "belf": 26.0,
    },
    {
        "title": "Срывов по АКБ",
        "subtitle": "падений в год (меньше — лучше)",
        "vals": [573.0, 0.0, 0.0],
        "labels": ["573", "0", "0"],
        "ylim": (0, 690),
        "belf": None,
    },
    {
        "title": "Прибыль компании",
        "subtitle": "млн ₽ / год (выше — лучше)",
        "vals": [0.52, 13.15, 14.48],
        "labels": ["+0,5М", "+13,2М", "+14,5М*"],
        "ylim": (0, 17.8),
        "belf": None,
    },
]

FOOTER = (
    "52 недели, 39 сёл Якутии, seed=42  •  "
    "Маятники: плановый итог −31,3М ₽ (факт без срывов +0,5М ₽)  •  "
    "*+14,5М ₽ до OPEX 2 ЗС (3,6М/год)"
)


def _setup_rc() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Inter", "Liberation Sans"],
            "axes.edgecolor": "#C3DCE9",
            "axes.linewidth": 1.1,
            "grid.color": "#E5EFF6",
            "grid.linewidth": 0.9,
            "xtick.color": "#496579",
            "ytick.color": "#7690A4",
            "svg.fonttype": "none",
        }
    )


def _save_both(fig: plt.Figure, stem: str) -> None:
    for ext in ("png", "svg"):
        fig.savefig(
            OUT_DIR / f"{stem}.{ext}",
            dpi=300,
            facecolor="#FFFFFF",
            edgecolor="none",
            bbox_inches="tight",
            pad_inches=0.22,
        )
    plt.close(fig)


def make_v1_grouped_4panel() -> None:
    """Variant 1: Classic 1x4 grouped bar chart (3 bars per metric)."""
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.9), facecolor="#FFFFFF")
    fig.subplots_adjust(wspace=0.28, top=0.76, bottom=0.16, left=0.04, right=0.98)

    colors = [c for _, c in SERIES]
    x = [0, 1, 2]

    for ax, m in zip(axes, METRICS):
        bars = ax.bar(x, m["vals"], width=0.64, color=colors, edgecolor="none", zorder=3)
        ax.set_ylim(*m["ylim"])
        ax.set_xticks([])
        ax.grid(axis="x", visible=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_facecolor("#F7FAFC")

        sub = f"{m['subtitle']} · BELF 26%" if m["belf"] is not None else m["subtitle"]
        ax.set_title(f"{m['title']}\n{sub}", fontsize=11.5, fontweight="bold", color="#103569", pad=10)

        if m["belf"] is not None:
            ax.axhline(m["belf"], color="#0E7A4E", linestyle="--", linewidth=1.3, zorder=2)

        y_span = m["ylim"][1] - m["ylim"][0]
        for b, lbl, col in zip(bars, m["labels"], colors):
            h = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2,
                h + 0.025 * y_span,
                lbl,
                ha="center",
                va="bottom",
                fontsize=11,
                fontweight="bold",
                color=col,
            )

    handles = [Patch(facecolor=c, edgecolor="none", label=name) for name, c in SERIES]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.97),
        ncol=3,
        frameon=True,
        framealpha=1.0,
        facecolor="#FFFFFF",
        edgecolor="#C3DCE9",
        fontsize=11,
    )
    fig.text(0.5, 0.03, FOOTER, ha="center", fontsize=8.8, color="#7690A4")
    _save_both(fig, "mpl_v1_grouped_4panel")


def make_v2_nested_matryoshka() -> None:
    """Variant 2: Recursive nested (matryoshka) bar chart directly in Matplotlib."""
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 5.1), facecolor="#FFFFFF")
    fig.subplots_adjust(wspace=0.28, top=0.76, bottom=0.18, left=0.04, right=0.98)

    colors = [c for _, c in SERIES]
    widths = [0.76, 0.50, 0.28]

    for ax, m in zip(axes, METRICS):
        ax.set_xlim(-0.55, 0.55)
        ax.set_ylim(*m["ylim"])
        ax.set_xticks([])
        ax.grid(axis="x", visible=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_facecolor("#F7FAFC")
        ax.set_title(f"{m['title']}\n{m['subtitle']}", fontsize=11.5, fontweight="bold", color="#103569", pad=10)

        order = sorted(range(3), key=lambda i: m["vals"][i], reverse=True)
        y_span = m["ylim"][1] - m["ylim"][0]

        for rank, idx in enumerate(order):
            val = m["vals"][idx]
            w = widths[rank]
            col = colors[idx]
            ax.bar(
                0.0,
                val,
                width=w,
                color=col,
                edgecolor="#FFFFFF",
                linewidth=2.2,
                zorder=3 + rank,
            )

        if m["title"] == "Цена за 1 кг":
            ax.text(0.0, 4472 + 0.03 * y_span, "4 472 ₽", ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=colors[0], zorder=10)
            ax.annotate(
                "987 ₽ (+2 ЗС)",
                xy=(0.18, 987),
                xytext=(0.15, 2550),
                ha="center",
                fontsize=9.2,
                fontweight="bold",
                color=colors[2],
                bbox=dict(boxstyle="round,pad=0.32", fc="#FFFFFF", ec=colors[2], lw=1.2),
                arrowprops=dict(arrowstyle="->", color="#FFFFFF", lw=1.5),
                zorder=10,
            )
            ax.annotate(
                "949 ₽ (без ЗС)",
                xy=(-0.03, 949),
                xytext=(-0.12, 1750),
                ha="center",
                fontsize=9.5,
                fontweight="bold",
                color=colors[1],
                bbox=dict(boxstyle="round,pad=0.32", fc="#FFFFFF", ec=colors[1], lw=1.3),
                arrowprops=dict(arrowstyle="->", color="#FFFFFF", lw=1.5),
                zorder=10,
            )
        elif m["title"] == "Загрузка бортов":
            ax.text(0.0, 80.5 + 0.025 * y_span, "81% (+2 ЗС)", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=colors[2], zorder=10)
            ax.text(0.0, 54.0, "74%", ha="center", va="center", fontsize=12.5, fontweight="bold", color="white", zorder=10)
            ax.text(0.0, 14.0, "27%", ha="center", va="center", fontsize=11.5, fontweight="bold", color="white", zorder=10)
        elif m["title"] == "Срывов по АКБ":
            ax.text(0.0, 573 + 0.03 * y_span, "573", ha="center", va="bottom", fontsize=13, fontweight="bold", color=colors[0], zorder=10)
            ax.scatter([-0.14, 0.14], [32, 32], s=440, color=[colors[1], colors[2]], edgecolors="white", linewidths=2, zorder=9)
            ax.text(-0.14, 32, "0", ha="center", va="center", fontsize=11.5, fontweight="bold", color="white", zorder=10)
            ax.text(0.14, 32, "0", ha="center", va="center", fontsize=11.5, fontweight="bold", color="white", zorder=10)
            ax.text(0.0, 88, "без ЗС  /  +2 ЗС", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="white", zorder=10)
        elif m["title"] == "Прибыль компании":
            ax.text(0.0, 14.48 + 0.025 * y_span, "+14,5М*", ha="center", va="bottom", fontsize=11, fontweight="bold", color=colors[2], zorder=10)
            ax.text(0.0, 9.8, "+13,2М", ha="center", va="center", fontsize=11.5, fontweight="bold", color="white", zorder=10)
            ax.annotate("+0,5М", xy=(0.0, 0.6), xytext=(0.0, 3.4), ha="center", fontsize=10, fontweight="bold", color="white", arrowprops=dict(arrowstyle="->", color="white", lw=1.4), zorder=10)

    handles = [Patch(facecolor=c, edgecolor="none", label=name) for name, c in SERIES]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.97),
        ncol=3,
        frameon=True,
        framealpha=1.0,
        facecolor="#FFFFFF",
        edgecolor="#C3DCE9",
        fontsize=11,
    )
    fig.text(0.5, 0.03, FOOTER, ha="center", fontsize=8.8, color="#7690A4")
    _save_both(fig, "mpl_v2_nested_matryoshka")


def make_v3_horizontal_2x2() -> None:
    """Variant 3: 2x2 horizontal bar charts ('на боку') with direct labels."""
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 7.0), facecolor="#FFFFFF")
    fig.subplots_adjust(hspace=0.45, wspace=0.18, top=0.84, bottom=0.10, left=0.04, right=0.97)

    y_pos = [2, 1, 0]
    colors = [c for _, c in SERIES]

    for ax, m in zip(axes.flat, METRICS):
        bars = ax.barh(y_pos, m["vals"], height=0.56, color=colors, edgecolor="none", zorder=3)
        ax.set_xlim(*m["ylim"])
        ax.set_ylim(-0.55, 2.75)
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_facecolor("#F7FAFC")
        ax.set_title(f"{m['title']}  ·  {m['subtitle']}", fontsize=12, fontweight="bold", color="#103569", loc="left", pad=8)

        if m["belf"] is not None:
            ax.axvline(m["belf"], color="#0E7A4E", linestyle="--", linewidth=1.3, zorder=2)
            ax.text(m["belf"] + 1.5, 2.46, "BELF 26%", fontsize=8.8, fontweight="bold", color="#0E7A4E")

        x_span = m["ylim"][1] - m["ylim"][0]
        for b, lbl, col in zip(bars, m["labels"], colors):
            w = b.get_width()
            ax.text(
                w + 0.025 * x_span,
                b.get_y() + b.get_height() / 2,
                lbl,
                va="center",
                ha="left",
                fontsize=11.5,
                fontweight="bold",
                color=col,
            )

    handles = [Patch(facecolor=c, edgecolor="none", label=name) for name, c in SERIES]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.505, 0.97),
        ncol=3,
        frameon=True,
        framealpha=1.0,
        facecolor="#FFFFFF",
        edgecolor="#C3DCE9",
        fontsize=11,
    )
    fig.text(0.505, 0.02, FOOTER, ha="center", fontsize=8.8, color="#7690A4")
    _save_both(fig, "mpl_v3_horizontal_2x2")


def make_v4_dumbbell_clean() -> None:
    """Variant 4: Minimalist 2x2 Dumbbell / Economist dot-plot."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 5.5), facecolor="#FFFFFF")
    fig.subplots_adjust(hspace=0.58, wspace=0.22, top=0.80, bottom=0.14, left=0.05, right=0.96)
    colors = [c for _, c in SERIES]

    for ax, m in zip(axes.flat, METRICS):
        vals = m["vals"]
        vmin, vmax = min(vals), max(vals)
        x_span = m["ylim"][1] - m["ylim"][0]
        ax.set_xlim(-0.08 * x_span, m["ylim"][1])
        ax.set_ylim(-0.62, 0.72)
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.set_facecolor("#F7FAFC")
        ax.set_title(f"{m['title']}  ·  {m['subtitle']}", fontsize=12, fontweight="bold", color="#103569", loc="left", pad=8)

        ax.hlines(0, vmin, vmax, color="#9EB7C9", linewidth=5.0, alpha=0.55, zorder=2)

        if m["belf"] is not None:
            ax.axvline(m["belf"], color="#0E7A4E", linestyle="--", linewidth=1.2, zorder=1)
            ax.text(m["belf"], -0.46, "BELF 26%", ha="center", fontsize=8.5, fontweight="bold", color="#0E7A4E")

        if m["title"] == "Цена за 1 кг":
            x_shifts = [0.0, 0.0, 0.0]
            y_offsets = [0.24, -0.34, 0.28]
            pts_y = [0.0, -0.06, 0.06]
        elif m["title"] == "Загрузка бортов":
            x_shifts = [3.5, 0.0, 0.0]
            y_offsets = [0.24, -0.34, 0.24]
            pts_y = [0.0, 0.0, 0.0]
        elif m["title"] == "Срывов по АКБ":
            x_shifts = [0.0, 0.0, 0.0]
            y_offsets = [0.24, 0.26, -0.34]
            pts_y = [0.0, 0.06, -0.06]
        else:
            x_shifts = [0.0, 0.0, 0.0]
            y_offsets = [0.24, -0.34, 0.24]
            pts_y = [0.0, 0.0, 0.0]

        for val, dx, py, dy, lbl, col in zip(vals, x_shifts, pts_y, y_offsets, m["labels"], colors):
            ax.scatter([val], [py], s=210, color=col, edgecolors="white", linewidths=2.2, zorder=5)
            ax.text(val + dx, py + dy, lbl, ha="center", va="center", fontsize=11.5, fontweight="bold", color=col, zorder=6)

    handles = [
        Line2D([0], [0], marker="o", color="w", label=name, markerfacecolor=c, markersize=11)
        for name, c in SERIES
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=3,
        frameon=True,
        framealpha=1.0,
        facecolor="#FFFFFF",
        edgecolor="#C3DCE9",
        fontsize=11,
    )
    fig.text(0.5, 0.03, FOOTER, ha="center", fontsize=8.8, color="#7690A4")
    _save_both(fig, "mpl_v4_dumbbell_clean")


def make_v5_aco_vs_alns_zs_2x2() -> None:
    """Variant 5: 2x2 horizontal bar comparison of ACO + 3 ZS vs ALNS + 3 ZS."""
    aco_series = [
        ("Муравьиный алгоритм (ACO) + 3 ЗС", "#D9534F"),
        ("Наш алгоритм ALNS + 3 ЗС", "#0E7A4E"),
    ]
    aco_metrics = [
        {
            "title": "Цена за 1 кг  ·  ₽/кг (ниже — лучше)",
            "vals": [1140.2, 986.6],
            "labels": ["1 140 ₽", "987 ₽  (−13%)"],
            "xlim": (0, 1580),
            "xticks": None,
            "belf": None,
        },
        {
            "title": "Загрузка бортов  ·  % (выше — лучше)",
            "vals": [72.8, 80.5],
            "labels": ["73%", "81%  (+8 п.п.)"],
            "xlim": (0, 112),
            "xticks": [0, 20, 40, 60, 80, 100],
            "belf": 26.0,
        },
        {
            "title": "Время расчёта  ·  сек (быстрее — лучше)",
            "vals": [14.0, 4.5],
            "labels": ["14,0 с", "4,5 с  (3,1× быстрее)"],
            "xlim": (0, 18.8),
            "xticks": None,
            "belf": None,
        },
        {
            "title": "Прибыль компании  ·  млн ₽ / год (выше — лучше)",
            "vals": [13.89, 14.48],
            "labels": ["+13,9М", "+14,5М*  (+0,6М)"],
            "xlim": (0, 22.0),
            "xticks": None,
            "belf": None,
        },
    ]
    aco_footer = (
        "52 недели, 39 сёл Якутии, 3 ЗС (Тюнгюлю, Майя, Кердём), seed=42  •  "
        "0 срывов по АКБ у обоих  •  Вылеты: 312 vs 243 (−22%)  •  *до OPEX ЗС"
    )

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 7.0), facecolor="#FFFFFF")
    fig.subplots_adjust(hspace=0.45, wspace=0.18, top=0.84, bottom=0.10, left=0.04, right=0.97)

    y_pos = [1, 0]
    colors = [c for _, c in aco_series]

    for ax, m in zip(axes.flat, aco_metrics):
        bars = ax.barh(y_pos, m["vals"], height=0.46, color=colors, edgecolor="none", zorder=3)
        ax.set_xlim(*m["xlim"])
        ax.set_ylim(-0.55, 1.72)
        ax.set_yticks([])
        if m["xticks"] is not None:
            ax.set_xticks(m["xticks"])
        ax.grid(axis="y", visible=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_facecolor("#F7FAFC")
        ax.set_title(m["title"], fontsize=12, fontweight="bold", color="#103569", loc="left", pad=8)

        if m["belf"] is not None:
            ax.axvline(m["belf"], color="#0E7A4E", linestyle="--", linewidth=1.3, zorder=2)
            ax.text(m["belf"] + 1.5, 1.42, "BELF 26%", fontsize=8.8, fontweight="bold", color="#0E7A4E")

        x_span = m["xlim"][1] - m["xlim"][0]
        for b, lbl, col in zip(bars, m["labels"], colors):
            w = b.get_width()
            ax.text(
                w + 0.025 * x_span,
                b.get_y() + b.get_height() / 2,
                lbl,
                va="center",
                ha="left",
                fontsize=11.5,
                fontweight="bold",
                color=col,
            )

    handles = [Patch(facecolor=c, edgecolor="none", label=name) for name, c in aco_series]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.505, 0.97),
        ncol=2,
        frameon=True,
        framealpha=1.0,
        facecolor="#FFFFFF",
        edgecolor="#C3DCE9",
        fontsize=11,
    )
    fig.text(0.505, 0.02, aco_footer, ha="center", fontsize=8.8, color="#7690A4")
    _save_both(fig, "mpl_aco_vs_alns_zs_2x2")


def main() -> None:
    _setup_rc()
    make_v1_grouped_4panel()
    make_v2_nested_matryoshka()
    make_v3_horizontal_2x2()
    make_v4_dumbbell_clean()
    make_v5_aco_vs_alns_zs_2x2()
    print("Generated 5 Matplotlib chart variants (PNG + SVG) in", OUT_DIR)


if __name__ == "__main__":
    main()
