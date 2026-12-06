"""Generate a clean, minimal-UI Kepler/Deck.gl-style 3D Hexbin + Routes Slide 5 visual."""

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
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Polygon
import numpy as np
from PIL import Image, ImageEnhance

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from uav_routing.demo_server import solve_demo_request
from uav_routing.synthetic_data import generate_yakutia_instance

OUT_DIR = Path(__file__).resolve().parent
TILE_CACHE_DIR = OUT_DIR / ".tile_cache"
OUT_PNG = OUT_DIR / "slide_05_kepler_3d.png"

BG_APP = "#0B1120"
PANEL_BG = "#0F172A"
CARD_BG = "#1E293B"
BORDER = "#334155"
TEXT_MAIN = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
CYAN = "#38BDF8"
EMERALD = "#10B981"
AMBER = "#F59E0B"
CRIMSON = "#F43F5E"
SLATE_NODE = "#64748B"

EARTH_R = 6378137.0
ZOOM = 9

FIG_W, FIG_H, DPI = 11.2, 6.3, 200

PITCH_DEG = 44.0
PITCH_RAD = math.radians(PITCH_DEG)
COS_T = math.cos(PITCH_RAD)
SIN_T = math.sin(PITCH_RAD)
CAM_D = 3.25
FOCAL = 2.85

KEPLER_COLORS = ["#12939A", "#5DBB9F", "#F5D061", "#F28E2B", "#E15759", "#B01729"]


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


def load_dark_basemap_for_uv(
    x_min: float, x_max: float, y_min: float, y_max: float
) -> np.ndarray:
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
                canvas.paste(Image.open(p).convert("RGB"), ((tx - tx0) * 256, (ty - ty0) * 256))
                ok += 1
    if ok == 0:
        raise RuntimeError(f"No cached Zoom-{ZOOM} tiles in {TILE_CACHE_DIR}")

    arr = np.asarray(ImageEnhance.Contrast(canvas).enhance(1.55), dtype=np.float32)
    water_mask = (arr[:, :, 2] - arr[:, :, 0]) > 4.0

    lum = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]) / 255.0
    dark = np.zeros_like(arr)
    inv_feat = np.clip((0.93 - lum) * 2.4, 0.0, 1.0)
    dark[:, :, 0] = 20.0 + inv_feat * 28.0
    dark[:, :, 1] = 29.0 + inv_feat * 38.0
    dark[:, :, 2] = 47.0 + inv_feat * 54.0

    dark[water_mask, 0] = 10.0
    dark[water_mask, 1] = 30.0
    dark[water_mask, 2] = 56.0
    dark_u8 = np.clip(dark, 0, 255).astype(np.uint8)

    lat_nw, lon_nw = num2deg(tx0, ty0, ZOOM)
    lat_se, lon_se = num2deg(tx1 + 1, ty1 + 1, ZOOM)
    ex_min, ey_max = lonlat_to_merc(lon_nw, lat_nw)
    ex_max, ey_min = lonlat_to_merc(lon_se, lat_se)

    h_img, w_img = dark_u8.shape[:2]
    px0 = max(0, min(w_img - 1, int(round((x_min - ex_min) / (ex_max - ex_min) * w_img))))
    px1 = max(px0 + 1, min(w_img, int(round((x_max - ex_min) / (ex_max - ex_min) * w_img))))
    py0 = max(0, min(h_img - 1, int(round((ey_max - y_max) / (ey_max - ey_min) * h_img))))
    py1 = max(py0 + 1, min(h_img, int(round((ey_max - y_min) / (ey_max - ey_min) * h_img))))

    cropped = Image.fromarray(dark_u8[py0:py1, px0:px1]).resize((1600, 1600), Image.Resampling.LANCZOS)
    return np.asarray(cropped, dtype=np.uint8)


def project_3d(u: float, v: float, h: float = 0.0) -> tuple[float, float, float]:
    x_c = u
    y_c = v * COS_T + h * SIN_T
    z_c = CAM_D + v * SIN_T - h * COS_T
    sx = FOCAL * x_c / max(0.1, z_c)
    sy = FOCAL * y_c / max(0.1, z_c)
    return sx, sy, z_c


def warp_basemap_to_screen(
    tex: np.ndarray,
    sx_lim: tuple[float, float],
    sy_lim: tuple[float, float],
    out_w: int = 1600,
    out_h: int = 1200,
) -> np.ndarray:
    sxs = np.linspace(sx_lim[0], sx_lim[1], out_w)
    sys_arr = np.linspace(sy_lim[1], sy_lim[0], out_h)
    gsx, gsy = np.meshgrid(sxs, sys_arr)

    denom = FOCAL * COS_T - gsy * SIN_T
    denom = np.where(np.abs(denom) < 1e-4, 1e-4, denom)
    v = (gsy * CAM_D) / denom
    u = (gsx * CAM_D * COS_T) / denom

    th, tw = tex.shape[:2]
    ix = np.round((u + 1.0) * 0.5 * (tw - 1)).astype(np.int32)
    iy = np.round((1.0 - (v + 1.0) * 0.5) * (th - 1)).astype(np.int32)
    valid = (u >= -1.0) & (u <= 1.0) & (v >= -1.0) & (v <= 1.0)

    ix_c = np.clip(ix, 0, tw - 1)
    iy_c = np.clip(iy, 0, th - 1)
    out = np.full((out_h, out_w, 3), np.array([11, 17, 32], dtype=np.uint8), dtype=np.uint8)
    out[valid] = tex[iy_c[valid], ix_c[valid]]

    if np.any(valid):
        fade = np.clip((v - 0.55) / 0.45, 0.0, 1.0) * 0.42
        fade_3 = fade[:, :, None]
        bg = np.array([11.0, 17.0, 32.0], dtype=np.float32)
        out_f = out.astype(np.float32) * (1.0 - fade_3) + bg * fade_3
        out = np.clip(out_f, 0, 255).astype(np.uint8)
    return out


def shade_hex(rgb: tuple[float, float, float], factor: float) -> tuple[float, float, float, float]:
    return (
        max(0.0, min(1.0, rgb[0] * factor)),
        max(0.0, min(1.0, rgb[1] * factor)),
        max(0.0, min(1.0, rgb[2] * factor)),
        0.92,
    )


def draw_rbox(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str = PANEL_BG,
    ec: str = BORDER,
    lw: float = 1.1,
    r: float = 0.016,
    alpha: float = 0.90,
    zorder: int = 20,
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


def main() -> None:
    setup_fonts()

    demo = solve_demo_request(
        {
            "source": "builtin_pilot",
            "season_mode": "offseason_ice_drift",
            "temp_c": 20,
            "num_chargers": 3,
            "fleet_mode": "full_sml",
            "depots_mode": "pilot_2_depots",
            "era_mode": "all_active",
            "iterations": 80,
        }
    )
    inst = generate_yakutia_instance(seed=42, season_mode="offseason_ice_drift", num_chargers=3)
    ord_by_node = {o.node_id: o for o in inst.orders}
    dec_by_node = {d["node_id"]: d for d in demo["decisions"]}

    lon_min, lon_max = 128.10, 132.85
    lat_c = 61.98
    x_min, y_c = lonlat_to_merc(lon_min, lat_c)
    x_max, _ = lonlat_to_merc(lon_max, lat_c)
    half_span = 0.5 * (x_max - x_min)
    y_min, y_max = y_c - half_span, y_c + half_span

    def to_uv(lon: float, lat: float) -> tuple[float, float]:
        mx, my = lonlat_to_merc(lon, lat)
        return 2.0 * (mx - x_min) / (x_max - x_min) - 1.0, 2.0 * (my - y_min) / (y_max - y_min) - 1.0

    tex = load_dark_basemap_for_uv(x_min, x_max, y_min, y_max)
    sx_lim = (-0.98, 1.02)
    sy_lim = (-0.64, 0.72)
    warped_bg = warp_basemap_to_screen(tex, sx_lim, sy_lim, out_w=1600, out_h=1180)

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor=BG_APP)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=BG_APP)
    ax.set_xlim(*sx_lim)
    ax.set_ylim(*sy_lim)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    ax.imshow(warped_bg, extent=(sx_lim[0], sx_lim[1], sy_lim[0], sy_lim[1]), origin="upper", interpolation="bilinear", zorder=0)

    # Subtle map grid
    for g in np.linspace(-0.9, 0.9, 7):
        p1, p2 = project_3d(g, -0.95, 0.0), project_3d(g, 0.95, 0.0)
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#1E293B", lw=0.65, alpha=0.55, zorder=1)
        p3, p4 = project_3d(-0.95, g, 0.0), project_3d(0.95, g, 0.0)
        ax.plot([p3[0], p4[0]], [p3[1], p4[1]], color="#1E293B", lw=0.65, alpha=0.55, zorder=1)

    # 3D Hexbin Grid (Kepler HexagonLayer)
    hex_r = 0.056
    dx = hex_r * 1.73205
    dy = hex_r * 1.5
    bins: list[dict[str, Any]] = []
    pts = []
    for nid, n in inst.nodes.items():
        if n.node_type == "DEPOT":
            continue
        u, v = to_uv(n.lon, n.lat)
        o = ord_by_node[nid]
        iso_mult = 0.22 if n.access_type == "YEAR_ROUND" else (1.15 if n.access_type == "FERRY_ICE" else 0.90)
        pts.append((u, v, o.total_mass_kg * iso_mult))

    row = 0
    vc = -0.76
    while vc <= 0.86:
        u_off = 0.5 * dx if (row % 2 == 1) else 0.0
        uc = -0.84 + u_off
        while uc <= 0.86:
            cell_val = 0.0
            for pu, pv, sc in pts:
                dist = math.hypot(pu - uc, pv - vc)
                if dist <= hex_r * 1.25:
                    cell_val += sc * math.exp(-0.5 * (dist / (hex_r * 0.72)) ** 2)
            if cell_val > 1.8:
                bins.append({"u": uc, "v": vc, "val": cell_val})
            uc += dx
        vc += dy
        row += 1

    max_val = max((b["val"] for b in bins), default=1.0)
    kepler_cmap = LinearSegmentedColormap.from_list("kepler6", KEPLER_COLORS)
    bins.sort(key=lambda b: b["v"], reverse=True)

    angles = [math.radians(60 * k + 30) for k in range(6)]
    for b in bins:
        uc, vc, val = b["u"], b["v"], b["val"]
        norm = min(1.0, (val / max_val) ** 0.75)
        h_hex = 0.020 + 0.215 * norm
        rgb = kepler_cmap(norm)[:3]
        ring_uv = [(uc + hex_r * 0.88 * math.cos(a), vc + hex_r * 0.88 * math.sin(a)) for a in angles]
        bot_pts = [project_3d(ru, rv, 0.0) for ru, rv in ring_uv]
        top_pts = [project_3d(ru, rv, h_hex) for ru, rv in ring_uv]

        for i1, i2, shade_f in [(2, 3, 0.58), (3, 4, 0.72), (4, 5, 0.84), (5, 0, 0.65)]:
            poly_xy = [
                (bot_pts[i1][0], bot_pts[i1][1]),
                (bot_pts[i2][0], bot_pts[i2][1]),
                (top_pts[i2][0], top_pts[i2][1]),
                (top_pts[i1][0], top_pts[i1][1]),
            ]
            ax.add_patch(Polygon(poly_xy, closed=True, facecolor=shade_hex(rgb, shade_f), edgecolor=(1, 1, 1, 0.14), lw=0.5, zorder=4))
        ax.add_patch(Polygon([(p[0], p[1]) for p in top_pts], closed=True, facecolor=shade_hex(rgb, 1.05), edgecolor=(1, 1, 1, 0.35), lw=0.65, zorder=5))

    # Ground Nodes
    for nid, n in inst.nodes.items():
        if n.node_type == "DEPOT":
            continue
        u, v = to_uv(n.lon, n.lat)
        if not (-0.98 <= u <= 0.98 and -0.95 <= v <= 0.95):
            continue
        sx, sy, _ = project_3d(u, v, 0.005)
        st = dec_by_node.get(nid, {}).get("status", "UNKNOWN")
        ms = 4.8 + math.sqrt(max(100, n.population)) * 0.075
        if st == "SERVED":
            ax.plot(sx, sy, marker="o", ms=ms, mfc=EMERALD, mec="#FFFFFF", mew=1.2, zorder=8)
        elif st == "GROUND_ONLY":
            ax.plot(sx, sy, marker="o", ms=ms, mfc=SLATE_NODE, mec="#CBD5E1", mew=1.0, alpha=0.88, zorder=7)
        else:
            ax.plot(sx, sy, marker="o", ms=ms * 0.8, mfc="#475569", mec="#94A3B8", mew=0.8, alpha=0.65, zorder=6)

    # Depots & Chargers
    for did, lbl, off, ha in [
        ("YAKUTSK", "Якутск", (-12, 8), "right"),
        ("POKROVSK", "Покровск", (-12, 0), "right"),
    ]:
        dn = inst.nodes[did]
        u, v = to_uv(dn.lon, dn.lat)
        sx, sy, _ = project_3d(u, v, 0.012)
        ax.plot(sx, sy, marker="s", ms=11.5, mfc=CYAN, mec="#FFFFFF", mew=1.8, zorder=11)
        ax.annotate(lbl, (sx, sy), xytext=off, textcoords="offset points", ha=ha, va="center", fontsize=10.0, fontweight="bold", color="#E0F2FE", path_effects=[pe.withStroke(linewidth=3.0, foreground=BG_APP)], zorder=15)

    for rank, nid, off, ha in [
        (1, "TYUNGYULYU", (14, 2), "left"),
        (2, "MAYA", (-12, -8), "right"),
        (3, "KERDEM", (12, -8), "left"),
    ]:
        nd = inst.nodes[nid]
        u, v = to_uv(nd.lon, nd.lat)
        sx, sy, _ = project_3d(u, v, 0.014)
        ax.plot(sx, sy, marker="o", ms=13.0, mfc=CRIMSON, mec="#FFFFFF", mew=1.8, zorder=12)
        ax.text(sx, sy, f"#{rank}", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#FFFFFF", zorder=13)
        ax.annotate(f"ЗС {nd.name}", (sx, sy), xytext=off, textcoords="offset points", ha=ha, va="center", fontsize=9.0, fontweight="bold", color="#FDA4AF", path_effects=[pe.withStroke(linewidth=2.8, foreground=BG_APP)], zorder=15)

    # 3D Parabolic Route Arcs (consistently Emerald=4G Online, Amber=Offline Store-and-Forward)
    t_vals = np.linspace(0.0, 1.0, 34)
    for a in demo["arcs_all"]:
        u1, v1 = to_uv(a["start_lon"], a["start_lat"])
        u2, v2 = to_uv(a["end_lon"], a["end_lat"])
        dist = math.hypot(u2 - u1, v2 - v1)
        h_peak = min(0.36, 0.09 + 0.32 * dist)

        sh_pts = [project_3d(u1 + (u2 - u1) * t, v1 + (v2 - v1) * t, 0.002) for t in t_vals]
        ax.plot([p[0] for p in sh_pts], [p[1] for p in sh_pts], color="#000000", lw=2.2, alpha=0.35, zorder=9)

        arc_pts = [project_3d(u1 + (u2 - u1) * t, v1 + (v2 - v1) * t, 4.0 * h_peak * t * (1.0 - t) + 0.015) for t in t_vals]
        is_off = a["link_state"] == "BLIND_OFFLINE"
        col = AMBER if is_off else EMERALD
        ax.plot([p[0] for p in arc_pts], [p[1] for p in arc_pts], color="#FFFFFF", lw=3.8, alpha=0.20, solid_capstyle="round", zorder=11)
        ax.plot([p[0] for p in arc_pts], [p[1] for p in arc_pts], color=col, lw=2.5, alpha=0.95, solid_capstyle="round", zorder=12)

    # Just 3 clean landmark labels
    for nid, lbl, off, ha, col in [
        ("NAMTSY", "Намцы (Авто)", (-10, 6), "right", TEXT_MUTED),
        ("BOROGONTSY", "Борогонцы", (10, 5), "left", "#E2E8F0"),
        ("CHURAPCHA", "Чурапча", (8, 5), "left", "#CBD5E1"),
    ]:
        nd = inst.nodes[nid]
        u, v = to_uv(nd.lon, nd.lat)
        sx, sy, _ = project_3d(u, v, 0.01)
        ax.annotate(lbl, (sx, sy), xytext=off, textcoords="offset points", ha=ha, va="center", fontsize=8.8, fontweight="bold", color=col, path_effects=[pe.withStroke(linewidth=2.8, foreground=BG_APP)], zorder=15)

    # =========================================================================
    # SINGLE COMPACT KEPLER HUD (TOP-LEFT CORNER ONLY — 85% MAP FREE!)
    # =========================================================================
    draw_rbox(ax, 0.018, 0.535, 0.242, 0.435, fc=PANEL_BG, ec=BORDER, lw=1.2, r=0.016, alpha=0.90, zorder=20)
    ax.text(0.032, 0.940, "AirBridge Ops · 3D", transform=ax.transAxes, fontsize=11.5, fontweight="bold", color=CYAN, va="center", zorder=21)
    ax.text(0.032, 0.905, "Hexbin спроса + маршруты", transform=ax.transAxes, fontsize=8.0, color=TEXT_MUTED, va="center", zorder=21)

    layers = [
        ("Население · 87,2 тыс.", CYAN),
        ("Изоляция · р. Лена", AMBER),
        ("Связь 4G · отбор ЗС", CRIMSON),
        ("Погода · Open-Meteo", EMERALD),
    ]
    for i, (lt, lc) in enumerate(layers):
        ly = 0.858 - i * 0.044
        ax.plot(0.040, ly, transform=ax.transAxes, marker="o", ms=5.5, mfc=lc, mec="none", zorder=22)
        ax.text(0.056, ly, lt, transform=ax.transAxes, fontsize=8.4, fontweight="bold", color=TEXT_MAIN, va="center", zorder=22)

    # Colorbar
    grad = np.linspace(0.0, 1.0, 180)[None, :]
    ax.imshow(grad, extent=(0.032, 0.244, 0.655, 0.678), aspect="auto", cmap=kepler_cmap, transform=ax.transAxes, zorder=22)
    ax.text(0.032, 0.635, "Низкий спрос", transform=ax.transAxes, fontsize=7.2, color=TEXT_MUTED, va="center", zorder=22)
    ax.text(0.244, 0.635, "Очаг БПЛА", transform=ax.transAxes, ha="right", fontsize=7.2, fontweight="bold", color="#FDA4AF", va="center", zorder=22)

    # Compact legend lines
    ax.plot([0.032, 0.054], [0.588, 0.588], transform=ax.transAxes, color=EMERALD, lw=2.6, zorder=22)
    ax.text(0.062, 0.588, "4G Online", transform=ax.transAxes, fontsize=7.6, color=TEXT_MAIN, va="center", zorder=22)
    ax.plot([0.140, 0.162], [0.588, 0.588], transform=ax.transAxes, color=AMBER, lw=2.6, zorder=22)
    ax.text(0.170, 0.588, "Offline", transform=ax.transAxes, fontsize=7.6, color=TEXT_MAIN, va="center", zorder=22)
    ax.text(0.032, 0.556, "1 327 ₽/кг · +301,9 тыс. ₽/нед", transform=ax.transAxes, fontsize=8.0, fontweight="bold", color=EMERALD, va="center", zorder=22)

    fig.savefig(OUT_PNG, dpi=DPI, facecolor=BG_APP)
    plt.close(fig)
    print(f"Saved {OUT_PNG} ({OUT_PNG.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
