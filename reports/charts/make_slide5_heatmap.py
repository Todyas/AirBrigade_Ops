"""Generate an ultra-clean, minimal-UI Slide 5 visual: multi-factor heatmap + bare minimum interface."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, RegularPolygon
import numpy as np
from PIL import Image, ImageEnhance

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from uav_routing.charger_placement import _make_swap_charger
from uav_routing.solver_alns import ALNSSolver
from uav_routing.synthetic_data import DEX_AERO_FLEET_COUNTS, generate_yakutia_instance

OUT_DIR = Path(__file__).resolve().parent
TILE_CACHE_DIR = OUT_DIR / ".tile_cache"
OUT_PNG = OUT_DIR / "slide_05_heatmap_interface.png"

NAVY = "#103569"
BLUE = "#006DB4"
CARD_BG = "#F7FAFC"
BORDER = "#C3DCE9"
MUTED = "#5B758B"
SLATE = "#64748B"
GREEN = "#0E7A4E"
GREEN_BRIGHT = "#10B981"
AMBER = "#D97706"
CRIMSON = "#E11D48"

EARTH_R = 6378137.0
ZOOM = 9

# 16:9 QHD (2240 x 1260 px)
FIG_W, FIG_H, DPI = 11.2, 6.3, 200

# 72% Map, 26% Minimalist Sidebar — airy, uncluttered, high-impact
MAP_RECT = [0.016, 0.032, 0.708, 0.936]
UI_RECT = [0.740, 0.032, 0.244, 0.936]
MAP_ASPECT = (MAP_RECT[2] * FIG_W) / (MAP_RECT[3] * FIG_H)


def setup_fonts() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "Inter Display", "DejaVu Sans", "Liberation Sans"],
            "axes.unicode_minus": False,
        }
    )


def lonlat_to_merc(lon: float, lat: float) -> tuple[float, float]:
    x = math.radians(lon) * EARTH_R
    lat_c = max(-85.0511, min(85.0511, lat))
    y = math.log(math.tan(math.pi / 4.0 + math.radians(lat_c) / 2.0)) * EARTH_R
    return x, y


def merc_to_lat(y: float) -> float:
    return math.degrees(2.0 * math.atan(math.exp(y / EARTH_R)) - math.pi / 2.0)


def merc_to_lon(x: float) -> float:
    return math.degrees(x / EARTH_R)


def deg2num(lat_deg: float, lon_deg: float, zoom: int) -> tuple[int, int]:
    lat_rad = math.radians(lat_deg)
    n = 2.0**zoom
    xtile = int((lon_deg + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return xtile, ytile


def num2deg(xtile: int, ytile: int, zoom: int) -> tuple[float, float]:
    n = 2.0**zoom
    lon_deg = xtile / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1.0 - 2.0 * ytile / n)))
    return math.degrees(lat_rad), lon_deg


def compute_viewport() -> tuple[float, float, float, float]:
    lon_min, lon_max = 128.15, 132.75
    lat_center = 61.98
    x_min, y_center = lonlat_to_merc(lon_min, lat_center)
    x_max, _ = lonlat_to_merc(lon_max, lat_center)
    x_span = x_max - x_min
    y_span = x_span / MAP_ASPECT
    return x_min, x_max, y_center - y_span * 0.5, y_center + y_span * 0.5


def load_cached_basemap(
    x_min: float, x_max: float, y_min: float, y_max: float
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    lat_s, lat_n = merc_to_lat(y_min), merc_to_lat(y_max)
    lon_w, lon_e = merc_to_lon(x_min), merc_to_lon(x_max)
    tx0, ty0 = deg2num(lat_n, lon_w, ZOOM)
    tx1, ty1 = deg2num(lat_s, lon_e, ZOOM)

    nx = tx1 - tx0 + 1
    ny = ty1 - ty0 + 1
    canvas = Image.new("RGB", (nx * 256, ny * 256), (242, 246, 250))
    ok = 0
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            p = TILE_CACHE_DIR / f"gray_z{ZOOM}_{tx}_{ty}.png"
            if p.exists():
                tile = Image.open(p).convert("RGB")
                canvas.paste(tile, ((tx - tx0) * 256, (ty - ty0) * 256))
                ok += 1
    if ok == 0:
        raise RuntimeError(f"No cached Zoom-{ZOOM} tiles found in {TILE_CACHE_DIR}")

    canvas_enh = ImageEnhance.Contrast(canvas).enhance(1.36)
    arr = np.asarray(canvas_enh, dtype=np.float32)
    water_mask = (arr[:, :, 2] - arr[:, :, 0]) > 4.0
    arr[water_mask, 0] = np.clip(arr[water_mask, 0] * 0.80, 0, 255)
    arr[water_mask, 1] = np.clip(arr[water_mask, 1] * 0.91, 0, 255)
    arr[water_mask, 2] = np.clip(arr[water_mask, 2] * 1.05, 0, 255)
    arr = arr * 0.92 + 255.0 * 0.08
    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)

    lat_nw, lon_nw = num2deg(tx0, ty0, ZOOM)
    lat_se, lon_se = num2deg(tx1 + 1, ty1 + 1, ZOOM)
    ex_min, ey_max = lonlat_to_merc(lon_nw, lat_nw)
    ex_max, ey_min = lonlat_to_merc(lon_se, lat_se)
    return arr_u8, (ex_min, ex_max, ey_min, ey_max)


def build_composite_heatmap_grid(
    inst: Any,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    nx: int = 620,
    ny: int = 480,
) -> np.ndarray:
    xs = np.linspace(x_min, x_max, nx)
    ys = np.linspace(y_min, y_max, ny)
    gx, gy = np.meshgrid(xs, ys)

    pts_x, pts_y, weights = [], [], []
    for o in inst.orders:
        n = inst.nodes[o.node_id]
        mx, my = lonlat_to_merc(n.lon, n.lat)
        pts_x.append(mx)
        pts_y.append(my)
        weights.append(float(o.effective_value_rub(True)))

    px = np.asarray(pts_x)[:, None, None]
    py = np.asarray(pts_y)[:, None, None]
    pw = np.asarray(weights)[:, None, None]

    d2 = (gx[None, :, :] - px) ** 2 + (gy[None, :, :] - py) ** 2
    kde_broad = np.sum(pw * np.exp(-0.5 * d2 / (50_000.0**2)), axis=0)
    kde_core = np.sum(pw * np.exp(-0.5 * d2 / (21_000.0**2)), axis=0)

    kde = 0.40 * (kde_broad / max(1e-9, kde_broad.max())) + 0.60 * (
        kde_core / max(1e-9, kde_core.max())
    )
    kde /= max(1e-9, kde.max())
    kde = np.power(np.clip(kde, 0.0, 1.0), 0.70)
    kde = np.where(kde < 0.05, 0.0, (kde - 0.05) / 0.95)
    return kde


def make_heat_cmap() -> LinearSegmentedColormap:
    cdict = {
        "red": [(0.0, 1.0, 1.0), (0.28, 0.996, 0.996), (0.60, 0.984, 0.984), (1.0, 0.882, 0.882)],
        "green": [(0.0, 0.94, 0.94), (0.28, 0.920, 0.920), (0.60, 0.540, 0.540), (1.0, 0.114, 0.114)],
        "blue": [(0.0, 0.54, 0.54), (0.28, 0.460, 0.460), (0.60, 0.210, 0.210), (1.0, 0.282, 0.282)],
        "alpha": [(0.0, 0.0, 0.0), (0.14, 0.30, 0.30), (0.45, 0.68, 0.68), (0.80, 0.88, 0.88), (1.0, 0.96, 0.96)],
    }
    return LinearSegmentedColormap("yakutia_heat_clean", cdict)


def draw_rbox(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str = "#FFFFFF",
    ec: str = BORDER,
    lw: float = 1.1,
    r: float = 0.018,
    alpha: float = 1.0,
    zorder: int = 2,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        alpha=alpha,
        transform=ax.transAxes,
        zorder=zorder,
    )
    ax.add_patch(box)


def draw_pill(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fc: str,
    fg: str,
    ec: str = "none",
    lw: float = 0.8,
    fs: float = 8.5,
    r: float = 0.012,
    zorder: int = 5,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        transform=ax.transAxes,
        zorder=zorder,
    )
    ax.add_patch(box)
    ax.text(
        x + w * 0.5,
        y + h * 0.50,
        text,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight="bold",
        color=fg,
        zorder=zorder + 1,
    )


def draw_toggle_switch(ax: plt.Axes, x: float, y: float, color: str, zorder: int = 6) -> None:
    sw_w, sw_h = 0.115, 0.026
    track = FancyBboxPatch(
        (x, y),
        sw_w,
        sw_h,
        boxstyle="round,pad=0.0,rounding_size=0.013",
        facecolor=color,
        edgecolor="none",
        transform=ax.transAxes,
        zorder=zorder,
    )
    ax.add_patch(track)
    ax.plot(
        x + sw_w - 0.026,
        y + sw_h * 0.5,
        transform=ax.transAxes,
        marker="o",
        markersize=6.2,
        mfc="#FFFFFF",
        mec="none",
        zorder=zorder + 1,
    )


def add_hex_grid_overlay(
    ax_map: plt.Axes,
    heat_grid: np.ndarray,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> None:
    hex_r = 12_500.0
    dx = hex_r * 1.73205
    dy = hex_r * 1.5
    ny, nx = heat_grid.shape

    patches = []
    face_cols = []
    cmap = LinearSegmentedColormap.from_list("hex_c", ["#FEF08A", "#FB923C", "#E11D48"])

    row = 0
    y = y_min + hex_r
    while y < y_max - hex_r:
        x_off = (0.5 * dx) if (row % 2 == 1) else 0.0
        x = x_min + hex_r + x_off
        while x < x_max - hex_r:
            ix = int(round((x - x_min) / (x_max - x_min) * (nx - 1)))
            iy = int(round((y - y_min) / (y_max - y_min) * (ny - 1)))
            val = float(heat_grid[max(0, min(ny - 1, iy)), max(0, min(nx - 1, ix))])
            if val > 0.20:
                patches.append(RegularPolygon((x, y), numVertices=6, radius=hex_r * 0.94, orientation=0.0))
                rgba = cmap(val)
                face_cols.append((rgba[0], rgba[1], rgba[2], 0.14 + 0.16 * val))
            x += dx
        y += dy
        row += 1

    if patches:
        pc = PatchCollection(
            patches,
            facecolors=face_cols,
            edgecolors=(1.0, 1.0, 1.0, 0.55),
            linewidths=0.9,
            zorder=3,
        )
        ax_map.add_collection(pc)


def main() -> None:
    setup_fonts()

    inst = generate_yakutia_instance(
        seed=42,
        season_mode="offseason_ice_drift",
        num_chargers=0,
        fleet_counts=DEX_AERO_FLEET_COUNTS,
        fleet_profile="dex_aero",
    )
    inst.chargers = {
        "CH_TYUNGYULYU": _make_swap_charger(inst, "TYUNGYULYU"),
        "CH_MAYA": _make_swap_charger(inst, "MAYA"),
    }
    res = ALNSSolver(iterations=100, seed=42).solve(inst)
    dec_by_node = {d.node_id: d for d in res.decisions}
    ord_by_node = {o.node_id: o for o in inst.orders}

    view_extent = compute_viewport()
    x_min, x_max, y_min, y_max = view_extent
    basemap, tile_extent = load_cached_basemap(*view_extent)
    heat_grid = build_composite_heatmap_grid(inst, *view_extent)
    heat_cmap = make_heat_cmap()

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor="#FFFFFF")

    # =========================================================================
    # 1. HERO MAP (72% WIDTH): CLEAN HEATMAP + HEXBINS + KEY DOTS
    # =========================================================================
    ax_map = fig.add_axes(MAP_RECT, facecolor="#EBF3F9")
    ax_map.set_xlim(x_min, x_max)
    ax_map.set_ylim(y_min, y_max)
    ax_map.set_xticks([])
    ax_map.set_yticks([])
    for sp in ax_map.spines.values():
        sp.set_edgecolor(BORDER)
        sp.set_linewidth(1.5)

    ex0, ex1, ey0, ey1 = tile_extent
    ax_map.imshow(basemap, extent=(ex0, ex1, ey0, ey1), origin="upper", interpolation="bilinear", zorder=0)

    ax_map.imshow(
        heat_grid,
        extent=(x_min, x_max, y_min, y_max),
        origin="lower",
        cmap=heat_cmap,
        vmin=0.0,
        vmax=1.0,
        alpha=0.84,
        interpolation="bilinear",
        zorder=2,
    )
    add_hex_grid_overlay(ax_map, heat_grid, x_min, x_max, y_min, y_max)

    # Settlement points sized by population
    for nid, node in inst.nodes.items():
        if node.node_type == "DEPOT":
            continue
        mx, my = lonlat_to_merc(node.lon, node.lat)
        if not (x_min <= mx <= x_max and y_min <= my <= y_max):
            continue
        dec = dec_by_node.get(nid)
        status = dec.status if dec else "UNKNOWN"
        ms = 5.4 + math.sqrt(max(100, node.population)) * 0.092

        if status == "GROUND_ONLY":
            ax_map.plot(mx, my, marker="o", ms=ms, mfc=SLATE, mec="#FFFFFF", mew=1.3, alpha=0.92, zorder=6)
        elif status == "SERVED":
            col = CRIMSON if ord_by_node[nid].total_mass_kg >= 12 else "#EA580C"
            ax_map.plot(mx, my, marker="o", ms=ms, mfc=col, mec="#FFFFFF", mew=1.4, alpha=0.96, zorder=7)
        else:
            ax_map.plot(mx, my, marker="o", ms=ms * 0.88, mfc="#F59E0B", mec="#FFFFFF", mew=1.1, alpha=0.85, zorder=6)

    # Depots
    for did, lbl, off, ha in [
        ("YAKUTSK", "Якутск", (-12, 10), "right"),
        ("POKROVSK", "Покровск", (-12, 8), "right"),
    ]:
        dn = inst.nodes[did]
        dx, dy = lonlat_to_merc(dn.lon, dn.lat)
        ax_map.plot(dx, dy, marker="s", ms=13.0, mfc=BLUE, mec="#FFFFFF", mew=2.2, zorder=10)
        ax_map.text(dx, dy, "Б", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#FFFFFF", zorder=11)
        ax_map.annotate(
            lbl, (dx, dy), xytext=off, textcoords="offset points", ha=ha, va="center",
            fontsize=11.0, fontweight="bold", color=NAVY,
            path_effects=[pe.withStroke(linewidth=3.4, foreground="#FFFFFF")], zorder=11,
        )

    # Swap Stations (#1 Тюнгюлю, #2 Майя)
    for rank, nid, off, ha in [
        (1, "TYUNGYULYU", (12, -6), "left"),
        (2, "MAYA", (12, -8), "left"),
    ]:
        nd = inst.nodes[nid]
        sx, sy = lonlat_to_merc(nd.lon, nd.lat)
        ax_map.plot(sx, sy, marker="o", ms=19.5, mfc="none", mec=CRIMSON, mew=1.8, alpha=0.30, zorder=9)
        ax_map.plot(sx, sy, marker="o", ms=14.5, mfc=CRIMSON, mec="#FFFFFF", mew=2.0, zorder=10)
        ax_map.text(sx, sy, f"#{rank}", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#FFFFFF", zorder=11)
        ax_map.annotate(
            f"ЗС {nd.name}", (sx, sy), xytext=off, textcoords="offset points", ha=ha, va="center",
            fontsize=10.2, fontweight="bold", color=CRIMSON,
            path_effects=[pe.withStroke(linewidth=3.2, foreground="#FFFFFF")], zorder=11,
        )

    # Just 4 crisp key landmarks
    for nid, lbl, off, ha, col in [
        ("NAMTSY", "Намцы (Авто · отсев)", (-12, 6), "right", SLATE),
        ("BOROGONTSY", "Борогонцы", (10, 6), "left", "#334155"),
        ("CHURAPCHA", "Чурапча", (-10, 10), "right", "#334155"),
        ("NIZHNY_BESTYAKH", "Н. Бестях", (10, 6), "left", "#334155"),
    ]:
        nd = inst.nodes[nid]
        nx_m, ny_m = lonlat_to_merc(nd.lon, nd.lat)
        ax_map.annotate(
            lbl, (nx_m, ny_m), xytext=off, textcoords="offset points", ha=ha, va="center",
            fontsize=9.2, fontweight="bold", color=col,
            path_effects=[pe.withStroke(linewidth=3.0, foreground="#FFFFFF")], zorder=11,
        )

    # Clean compact legend at bottom-left
    draw_rbox(ax_map, 0.018, 0.022, 0.455, 0.062, fc="#FFFFFF", ec=BORDER, lw=1.1, r=0.013, alpha=0.96, zorder=13)
    leg = [
        (0.038, "s", BLUE, "База"),
        (0.125, "o", CRIMSON, "ЗС 4G"),
        (0.228, "o", "#EA580C", "Очаг БПЛА"),
        (0.362, "o", SLATE, "Наземка"),
    ]
    for lx, lmk, lcol, ltxt in leg:
        ax_map.plot(lx, 0.053, transform=ax_map.transAxes, marker=lmk, ms=7.8, mfc=lcol, mec="#FFFFFF", mew=1.1, zorder=14)
        ax_map.text(lx + 0.016, 0.053, ltxt, transform=ax_map.transAxes, va="center", fontsize=8.4, fontweight="bold", color=NAVY, zorder=14)

    # =========================================================================
    # 2. MINIMALIST SIDEBAR (BARE MINIMUM UI: 5 LAYER TOGGLES + COLORBAR + KPI)
    # =========================================================================
    ax_ui = fig.add_axes(UI_RECT, facecolor="#FFFFFF")
    ax_ui.set_axis_off()

    ax_ui.text(0.01, 0.972, "Тепловая карта спроса", transform=ax_ui.transAxes, fontsize=16.0, fontweight="bold", color=NAVY, va="center")
    ax_ui.text(0.01, 0.934, "5 слоёв в одном скоринге", transform=ax_ui.transAxes, fontsize=9.8, fontweight="bold", color=MUTED, va="center")

    # 5 ultra-clean layer switches (NO paragraphs, just crisp label + switch!)
    toggles = [
        ("Население и дети", BLUE),
        ("Изоляция (р. Лена)", AMBER),
        ("Покрытие 4G / LTE", GREEN),
        ("Грузы + Backhaul", CRIMSON),
        ("Погода (Open-Meteo)", "#0284C7"),
    ]
    y0 = 0.822
    th = 0.068
    tgap = 0.014
    for idx, (t_lbl, t_col) in enumerate(toggles):
        ty = y0 - idx * (th + tgap)
        draw_rbox(ax_ui, 0.0, ty, 1.0, th, fc=CARD_BG, ec=BORDER, lw=1.1, r=0.022, zorder=2)
        stripe = FancyBboxPatch((0.008, ty + 0.010), 0.022, th - 0.020, boxstyle="round,pad=0.0,rounding_size=0.009", facecolor=t_col, edgecolor="none", transform=ax_ui.transAxes, zorder=3)
        ax_ui.add_patch(stripe)
        ax_ui.text(0.065, ty + th * 0.50, t_lbl, transform=ax_ui.transAxes, fontsize=10.5, fontweight="bold", color=NAVY, va="center", zorder=4)
        draw_toggle_switch(ax_ui, 0.84, ty + th * 0.31, t_col, zorder=4)

    # Colorbar Card
    draw_rbox(ax_ui, 0.0, 0.350, 1.0, 0.115, fc=CARD_BG, ec=BORDER, lw=1.1, r=0.022, zorder=2)
    ax_ui.text(0.05, 0.436, "ПОТЕНЦИАЛ БПЛА", transform=ax_ui.transAxes, fontsize=8.8, fontweight="bold", color=MUTED, va="center")
    grad = np.linspace(0.0, 1.0, 200)[None, :]
    ax_ui.imshow(
        grad,
        extent=(0.05, 0.95, 0.388, 0.415),
        aspect="auto",
        cmap=LinearSegmentedColormap.from_list("bar", ["#CBD5E1", "#FEF08A", "#FB923C", "#E11D48"]),
        transform=ax_ui.transAxes,
        zorder=4,
    )
    ax_ui.text(0.05, 0.366, "Наземка", transform=ax_ui.transAxes, fontsize=8.4, color=SLATE, va="center")
    ax_ui.text(0.95, 0.366, "Очаг + ЗС", transform=ax_ui.transAxes, ha="right", fontsize=8.4, fontweight="bold", color=CRIMSON, va="center")

    # 2 Big Airy Summary Cards (matching 01_demand.png scale & clarity)
    draw_rbox(ax_ui, 0.0, 0.180, 1.0, 0.145, fc=CARD_BG, ec=BORDER, lw=1.1, r=0.024, zorder=2)
    ax_ui.text(0.06, 0.294, "КОНТУР ДАННЫХ", transform=ax_ui.transAxes, fontsize=8.8, fontweight="bold", color=MUTED, va="center")
    ax_ui.text(0.06, 0.238, "39 сёл · 87,2к", transform=ax_ui.transAxes, fontsize=20.0, fontweight="bold", color=NAVY, va="center")
    ax_ui.text(0.06, 0.197, "29 за рекой · 10 авто (отсев)", transform=ax_ui.transAxes, fontsize=9.0, color=MUTED, va="center")

    draw_rbox(ax_ui, 0.0, 0.012, 1.0, 0.145, fc=CARD_BG, ec=BORDER, lw=1.1, r=0.024, zorder=2)
    ax_ui.text(0.06, 0.126, "СПРОС В ОПТИМИЗАТОР", transform=ax_ui.transAxes, fontsize=8.8, fontweight="bold", color=MUTED, va="center")
    ax_ui.text(0.06, 0.070, "284 кг/нед", transform=ax_ui.transAxes, fontsize=20.5, fontweight="bold", color=CRIMSON, va="center")
    ax_ui.text(0.06, 0.029, "медицина · почта · инкассация", transform=ax_ui.transAxes, fontsize=9.0, color=MUTED, va="center")

    fig.savefig(OUT_PNG, dpi=DPI, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved {OUT_PNG} ({OUT_PNG.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
