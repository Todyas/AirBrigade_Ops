"""Generate a Full HD (1920x1080, 25 FPS, 10.0 s) 3D-perspective Before/After + Demand Heatmap GIF & MP4."""

from __future__ import annotations

import math
import multiprocessing
import os
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from reports.charts._geo3d import Camera3D, fetch_osm_stitched
from uav_routing.charger_placement import _make_swap_charger
from uav_routing.solver_alns import ALNSSolver
from uav_routing.solver_baselines import NaivePointToPointSolver
from uav_routing.synthetic_data import DEX_AERO_FLEET_COUNTS, generate_yakutia_instance

OUT_DIR = Path(__file__).resolve().parent
TILE_CACHE_DIR = OUT_DIR / ".tile_cache"
PREVIEW_DIR = OUT_DIR / "demo_frames_preview"
TMP_FRAMES_DIR = OUT_DIR / ".tmp_gif_frames"

GIF_PATH = OUT_DIR / "demo_before_after_heatmap.gif"
MP4_PATH = OUT_DIR / "demo_before_after_heatmap.mp4"

# Palette matching make_mpl_charts.py
NAVY = "#103569"
CARD_BG = "#F7FAFC"
BORDER = "#C3DCE9"
MUTED = "#5B758B"
ORANGE = "#D97706"
RED = "#D9534F"
RED_DARK = "#B91C1C"
BLUE = "#006DB4"
GREEN = "#0E7A4E"
STATION_RED = "#E11D48"

# Canvas: 1920x1080 (16:9 Full HD, exact even dimensions for H.264)
FIG_W, FIG_H, DPI = 11.2, 6.3, 1200 / 7
MAP_RECT = [0.015, 0.03, 0.635, 0.94]
UI_RECT = [0.668, 0.03, 0.317, 0.94]
MAP_W_PX = int(round(MAP_RECT[2] * 1920))  # 1219
MAP_H_PX = int(round(MAP_RECT[3] * 1080))  # 1015

FPS = 25
TOTAL_FRAMES = 250  # 10.0 s seamless loop


@dataclass(frozen=True)
class ActSpec:
    act_id: int
    start_frame: int
    end_frame: int
    accent: str
    pill_label: str
    title: str
    subtitle: str


ACTS = [
    ActSpec(0, 0, 39, "#D97706", "1 Спрос", "Карта спроса", "39 сёл Якутии · ледоход (−10°C)"),
    ActSpec(1, 40, 104, RED, "2 ДО", "ДО · Маятники", "Прямые рейсы туда-обратно"),
    ActSpec(2, 105, 169, BLUE, "3 Алгоритм", "Наш алгоритм", "Кольцевые маршруты без ЗС"),
    ActSpec(3, 170, 249, GREEN, "4 + 2 ЗС", "Алгоритм + 2 ЗС", "Станции в Тюнгюлю и Майе"),
]

_WORKER_CTX: dict[str, Any] = {}


def ease_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def ease_in_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def ease_out_back(t: float) -> float:
    t = max(0.0, min(1.0, t))
    c1 = 1.45
    c3 = c1 + 1.0
    return 1.0 + c3 * ((t - 1.0) ** 3) + c1 * ((t - 1.0) ** 2)


def lerp_hex(c1: str, c2: str, t: float) -> str:
    t = max(0.0, min(1.0, t))
    r1, g1, b1 = int(c1[1:3], 16), int(c1[3:5], 16), int(c1[5:7], 16)
    r2, g2, b2 = int(c2[1:3], 16), int(c2[3:5], 16), int(c2[5:7], 16)
    r = int(round(r1 + (r2 - r1) * t))
    g = int(round(g1 + (g2 - g1) * t))
    b = int(round(b1 + (b2 - b1) * t))
    return f"#{r:02X}{g:02X}{b:02X}"


def fmt_int_ru(val: float) -> str:
    n = int(round(val))
    sign = "−" if n < 0 else ""
    s = f"{abs(n):,}".replace(",", " ")
    return f"{sign}{s}"


def build_route_3d(stops: list[Any], cam: Camera3D, is_naive: bool = False) -> dict[str, Any]:
    """Concatenate 3D parabolic flight legs and their ground shadows into screen-pixel polylines."""
    arc_us, arc_vs, shad_us, shad_vs = [], [], [], []
    for idx in range(len(stops) - 1):
        s1, s2 = stops[idx], stops[idx + 1]
        bend = 0.0 if is_naive else (0.06 if idx % 2 == 0 else -0.05)
        steps = 22 if is_naive else 36
        au, av, su, sv = cam.arc_3d_leg(s1.lon, s1.lat, s2.lon, s2.lat, bend=bend, steps=steps)
        if idx > 0:
            au, av, su, sv = au[1:], av[1:], su[1:], sv[1:]
        arc_us.append(au)
        arc_vs.append(av)
        shad_us.append(su)
        shad_vs.append(sv)

    au_cat = np.concatenate(arc_us)
    av_cat = np.concatenate(arc_vs)
    su_cat = np.concatenate(shad_us)
    sv_cat = np.concatenate(shad_vs)
    seg_len = np.hypot(np.diff(au_cat), np.diff(av_cat))
    cum = np.concatenate(([0.0], np.cumsum(seg_len)))
    total = max(1e-6, float(cum[-1]))
    return {
        "arc_u": au_cat,
        "arc_v": av_cat,
        "shad_u": su_cat,
        "shad_v": sv_cat,
        "cum": cum,
        "total": total,
    }


def slice_3d_poly(
    poly: dict[str, Any], frac: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if frac <= 0.0 or len(poly["arc_u"]) < 2:
        empty = np.array([])
        return empty, empty, empty, empty
    if frac >= 1.0:
        return poly["arc_u"], poly["arc_v"], poly["shad_u"], poly["shad_v"]

    target = frac * poly["total"]
    cum = poly["cum"]
    idx = int(np.searchsorted(cum, target, side="right")) - 1
    idx = max(0, min(idx, len(poly["arc_u"]) - 2))
    seg = max(1e-6, cum[idx + 1] - cum[idx])
    ratio = (target - cum[idx]) / seg
    hu = poly["arc_u"][idx] + ratio * (poly["arc_u"][idx + 1] - poly["arc_u"][idx])
    hv = poly["arc_v"][idx] + ratio * (poly["arc_v"][idx + 1] - poly["arc_v"][idx])
    hsu = poly["shad_u"][idx] + ratio * (poly["shad_u"][idx + 1] - poly["shad_u"][idx])
    hsv = poly["shad_v"][idx] + ratio * (poly["shad_v"][idx + 1] - poly["shad_v"][idx])
    return (
        np.append(poly["arc_u"][: idx + 1], hu),
        np.append(poly["arc_v"][: idx + 1], hv),
        np.append(poly["shad_u"][: idx + 1], hsu),
        np.append(poly["shad_v"][: idx + 1], hsv),
    )


def draw_rounded_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str = CARD_BG,
    edgecolor: str = BORDER,
    lw: float = 1.2,
    accent: str | None = None,
    zorder: int = 2,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.025",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        transform=ax.transAxes,
        zorder=zorder,
    )
    ax.add_patch(box)
    if accent:
        bar = FancyBboxPatch(
            (x + 0.004, y + 0.014),
            0.018,
            h - 0.028,
            boxstyle="round,pad=0.0,rounding_size=0.008",
            facecolor=accent,
            edgecolor="none",
            transform=ax.transAxes,
            zorder=zorder + 1,
        )
        ax.add_patch(bar)


def draw_badge(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    bg: str,
    fg: str = "#FFFFFF",
    fontsize: float = 9.0,
    pad_x: float = 0.025,
    h: float = 0.048,
    alpha: float = 1.0,
    zorder: int = 5,
) -> None:
    w = max(0.18, 0.029 * len(text) + pad_x)
    w = min(w, 0.94 - x)
    pill = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.014",
        facecolor=bg,
        edgecolor="none",
        alpha=alpha,
        transform=ax.transAxes,
        zorder=zorder,
    )
    ax.add_patch(pill)
    ax.text(
        x + w * 0.5,
        y + h * 0.49,
        text,
        transform=ax.transAxes,
        va="center",
        ha="center",
        fontsize=fontsize,
        fontweight="bold",
        color=fg,
        alpha=alpha,
        zorder=zorder + 1,
    )


def render_frame(
    frame_idx: int,
    out_path: Path,
    cam: Camera3D,
    base_rgb: np.ndarray,
    heat_rgba: np.ndarray,
    inst: Any,
    kg_by_node: dict[str, float],
    sorted_customers: list[tuple[str, Any, float, float]],
    naive_data: dict[str, Any],
    alns0_data: dict[str, Any],
    alns2_data: dict[str, Any],
) -> None:
    """Render one Full HD 1920x1080 3D-perspective frame."""
    act_idx = 0
    for a in ACTS:
        if a.start_frame <= frame_idx <= a.end_frame:
            act_idx = a.act_id
            break
    act = ACTS[act_idx]
    local_f = frame_idx - act.start_frame
    loop_out_t = ease_in_out((frame_idx - 238) / 11.0) if frame_idx >= 238 else 0.0

    if act_idx == 0:
        ui_accent = act.accent
    elif act_idx == 1:
        ui_accent = lerp_hex(ORANGE, RED, ease_in_out(local_f / 10.0))
    elif act_idx == 2:
        ui_accent = lerp_hex(RED, BLUE, ease_in_out(local_f / 13.0))
    else:
        ui_accent = lerp_hex(BLUE, GREEN, ease_in_out(local_f / 13.0))

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor="#FFFFFF")
    ax_map = fig.add_axes(MAP_RECT, facecolor="#E8F1F6")
    ax_ui = fig.add_axes(UI_RECT, facecolor="#FFFFFF")
    ax_ui.set_axis_off()

    ax_map.set_xlim(0, cam.w_px)
    ax_map.set_ylim(cam.h_px, 0)
    ax_map.set_xticks([])
    ax_map.set_yticks([])
    for sp in ax_map.spines.values():
        sp.set_edgecolor(BORDER)
        sp.set_linewidth(1.5)

    # 1. Pre-warped 3D OSM Basemap + Pre-warped 3D Demand Heatmap (fast 2 ms NumPy composite)
    if act_idx == 0:
        heat_alpha = 0.56 + 0.18 * ease_out(local_f / 9.0)
    elif act_idx == 1:
        t_h = ease_in_out(local_f / 12.0)
        heat_alpha = 0.74 * (1.0 - t_h) + 0.28 * t_h
    elif act_idx == 2:
        t_h = ease_in_out(local_f / 10.0)
        heat_alpha = 0.28 * (1.0 - t_h) + 0.32 * t_h
    else:
        heat_alpha = 0.32 * (1.0 - loop_out_t) + 0.56 * loop_out_t

    a_mask = (heat_rgba[:, :, 3:4] / 255.0) * min(0.85, heat_alpha)
    comp = base_rgb * (1.0 - a_mask) + heat_rgba[:, :, :3] * a_mask
    ax_map.imshow(
        np.clip(comp, 0, 255).astype(np.uint8),
        extent=(0, cam.w_px, cam.h_px, 0),
        origin="upper",
        interpolation="nearest",
        zorder=0,
    )

    # 2. Settlements (3D demand columns in Act 0 -> tilted 3D discs in Acts 1..3)
    omap_served0 = alns0_data["served_nodes"]
    omap_served2 = alns2_data["served_nodes"]
    naive_failed = naive_data["failed_nodes"]

    pillar_scale = 0.0
    if act_idx == 0:
        pillar_scale = 0.15 + 0.85 * ease_out(local_f / 14.0)
    elif act_idx == 1 and local_f < 14:
        pillar_scale = 1.0 - ease_in_out(local_f / 14.0)
    elif act_idx == 3 and loop_out_t > 0.0:
        pillar_scale = 0.15 * loop_out_t

    for nid, node, u_pt, v_pt in sorted_customers:
        if not (-20 <= u_pt <= cam.w_px + 20 and -20 <= v_pt <= cam.h_px + 20):
            continue
        kg = kg_by_node.get(nid, 5.0)
        rad_m = 4_800.0 + math.sqrt(max(1.0, kg)) * 950.0
        demand_col = "#EA580C" if kg >= 15 else "#F59E0B"

        if pillar_scale > 0.02:
            h_m = (10_000.0 + kg * 1_850.0) * pillar_scale
            if kg >= 18:
                s_l, s_r, t_c = "#BE123C", "#E11D48", "#FB7185"
            elif kg >= 10:
                s_l, s_r, t_c = "#C2410C", "#EA580C", "#FB923C"
            else:
                s_l, s_r, t_c = "#B45309", "#D97706", "#FBBF24"
            cam.draw_pillar_3d(
                ax_map,
                node.lon,
                node.lat,
                height_m=h_m,
                radius_m=4_200.0,
                side_left=s_l,
                side_right=s_r,
                top_col=t_c,
                alpha=0.88 * min(1.0, pillar_scale * 1.4),
                zorder=5,
            )

        if act_idx == 0:
            cam.draw_disc_3d(ax_map, node.lon, node.lat, rad_m * 0.82, mfc=demand_col, mec="#FFFFFF", mew=0.9, alpha=0.75, zorder=3)
        elif act_idx == 1:
            t_col = ease_in_out(local_f / 12.0)
            is_fail = nid in naive_failed
            target_col = "#FCA5A5" if is_fail else "#94A3B8"
            col = lerp_hex(demand_col, target_col, t_col)
            mec = lerp_hex("#FFFFFF", "#1E293B", t_col)
            cam.draw_disc_3d(ax_map, node.lon, node.lat, rad_m * 0.90, mfc=col, mec=mec, mew=1.0, alpha=0.88, zorder=4)
            if is_fail and local_f >= 10:
                pop_t = ease_out_back((local_f - 10) / 12.0)
                fade_t = ease_out((local_f - 10) / 9.0)
                ax_map.plot(
                    u_pt,
                    v_pt,
                    marker="X",
                    markersize=11.0 * max(0.01, pop_t),
                    mfc="#DC2626",
                    mec="#FFFFFF",
                    mew=1.2,
                    alpha=min(1.0, fade_t),
                    zorder=11,
                )
        elif act_idx == 2:
            t_col = ease_in_out(local_f / 14.0)
            is_served = nid in omap_served0
            prev_col = "#FCA5A5" if nid in naive_failed else "#94A3B8"
            target_col = BLUE if is_served else "#94A3B8"
            col = lerp_hex(prev_col, target_col, t_col)
            mec = "#FFFFFF" if is_served else "#334155"
            cam.draw_disc_3d(
                ax_map,
                node.lon,
                node.lat,
                rad_m * (1.02 if is_served else 0.78),
                mfc=col,
                mec=mec,
                mew=1.15 if is_served else 0.85,
                alpha=0.95 if is_served else 0.70,
                zorder=5 if is_served else 3,
            )
            if nid in naive_failed and local_f < 14:
                xf_t = 1.0 - ease_in_out(local_f / 14.0)
                ax_map.plot(
                    u_pt,
                    v_pt,
                    marker="X",
                    markersize=11.0 * (0.60 + 0.40 * xf_t),
                    mfc="#DC2626",
                    mec="#FFFFFF",
                    mew=1.2,
                    alpha=xf_t,
                    zorder=11,
                )
        else:
            t_col = ease_in_out(local_f / 14.0)
            t_new = ease_in_out((local_f - 15) / 15.0)
            in_new = nid in alns2_data["new_nodes"]
            was_served0 = nid in omap_served0
            is_served2 = nid in omap_served2
            prev_col = BLUE if was_served0 else "#94A3B8"
            if in_new:
                col = lerp_hex("#94A3B8", GREEN, t_new)
                if 14 <= local_f <= 38:
                    wave = (local_f - 14) / 24.0
                    ring_a = 0.85 * (1.0 - wave) * math.sin(min(1.0, wave * 2.5) * math.pi * 0.5)
                    if ring_a > 0.02:
                        cam.draw_ring_3d(
                            ax_map, node.lon, node.lat, rad_m + 24_000.0 * ease_out(wave), color=GREEN, lw=2.3, alpha=ring_a, zorder=6
                        )
            else:
                target_col = GREEN if is_served2 else "#94A3B8"
                col = lerp_hex(prev_col, target_col, t_col)
            if loop_out_t > 0.0:
                col = lerp_hex(col, demand_col, loop_out_t)
            mec = "#FFFFFF" if (is_served2 or loop_out_t > 0.5) else "#334155"
            cam.draw_disc_3d(
                ax_map,
                node.lon,
                node.lat,
                rad_m * (1.02 if (is_served2 or loop_out_t > 0.5) else 0.78),
                mfc=col,
                mec=mec,
                mew=1.15 if is_served2 else 0.85,
                alpha=(0.95 if is_served2 else 0.65) * (1.0 - loop_out_t) + 0.85 * loop_out_t,
                zorder=5 if is_served2 else 3,
            )

    # 3. Unreached Borogontsy 3D ground highlight ring in Act 2
    if (act_idx == 2 and local_f >= 18) or (act_idx == 3 and local_f < 14):
        bn = inst.nodes["BOROGONTSY"]
        if act_idx == 2:
            fade_b = ease_out((local_f - 18) / 10.0)
            r_ring = 17_000.0 + 4_500.0 * math.sin(min(1.0, (local_f - 18) / 18.0) * math.pi)
        else:
            fade_b = 1.0 - ease_in_out(local_f / 14.0)
            r_ring = 17_000.0
        cam.draw_ring_3d(ax_map, bn.lon, bn.lat, r_ring, color=ORANGE, lw=2.5, alpha=0.90 * fade_b, zorder=7)

    # 4. 3D Elevated Parabolic Routes + Ground Shadows
    # Act 1 Red 3D Arcs
    if act_idx == 1 or (act_idx == 2 and local_f < 14):
        if act_idx == 1:
            ray_prog = ease_in_out(local_f / 20.0)
            ray_alpha_mult = 1.0
        else:
            ray_prog = 1.0
            ray_alpha_mult = 1.0 - ease_in_out(local_f / 14.0)

        n_rays = max(1, len(naive_data["polylines"]))
        for idx, r_poly in enumerate(naive_data["polylines"]):
            local_p = max(0.0, min(1.0, (ray_prog * 1.40) - 0.40 * (idx / n_rays)))
            au, av, su, sv = slice_3d_poly(r_poly, local_p)
            if len(au) < 2:
                continue
            ax_map.plot(su, sv, color="#0F172A", lw=1.2, alpha=0.14 * ray_alpha_mult, zorder=5)
            if r_poly["feasible"]:
                ax_map.plot(au, av, color=RED, lw=1.65, alpha=0.65 * ray_alpha_mult, solid_capstyle="round", zorder=7)
            else:
                ax_map.plot(au, av, color=RED_DARK, lw=2.05, linestyle="--", alpha=0.80 * ray_alpha_mult, zorder=8)

    # Act 2 Blue 3D Arches
    if act_idx == 2 or (act_idx == 3 and local_f < 14):
        if act_idx == 2:
            loop_prog = ease_in_out((local_f - 4) / 26.0)
            alpha_mult = 1.0
        else:
            loop_prog = 1.0
            alpha_mult = 1.0 - ease_in_out(local_f / 14.0)
        if loop_prog > 0.005:
            for r_poly in alns0_data["polylines"]:
                au, av, su, sv = slice_3d_poly(r_poly, loop_prog)
                if len(au) < 2:
                    continue
                ax_map.plot(su, sv, color="#0F172A", lw=2.2, alpha=0.18 * alpha_mult, solid_capstyle="round", zorder=6)
                ax_map.plot(au, av, color="#FFFFFF", lw=5.2, alpha=0.88 * alpha_mult, solid_capstyle="round", zorder=8)
                ax_map.plot(au, av, color=BLUE, lw=3.0, alpha=0.96 * alpha_mult, solid_capstyle="round", zorder=9)
                if 0.02 < loop_prog < 0.995:
                    ax_map.plot(au[-1], av[-1], marker="o", ms=7.2, mfc="#FFFFFF", mec=BLUE, mew=2.2, alpha=alpha_mult, zorder=11)

    # Act 3 Swap Stations (3D ground discs) + Emerald 3D Arches
    if act_idx == 3:
        st_pop = ease_out_back(local_f / 12.0)
        st_alpha = min(1.0, ease_out(local_f / 9.0)) * (1.0 - loop_out_t)
        loop_prog = ease_in_out((local_f - 8) / 26.0)
        loop_alpha = 1.0 - loop_out_t

        for rank, nid in enumerate(["TYUNGYULYU", "MAYA"], start=1):
            node = inst.nodes[nid]
            su_pt, sv_pt = cam.project(node.lon, node.lat, 0.0)
            if st_alpha > 0.01:
                if 1 <= local_f <= 19:
                    w_t = (local_f - 1) / 18.0
                    cam.draw_ring_3d(
                        ax_map, node.lon, node.lat, 12_000.0 + 32_000.0 * ease_out(w_t),
                        color=STATION_RED, lw=2.4, alpha=0.78 * (1.0 - w_t) * (1.0 - loop_out_t), zorder=9
                    )
                else:
                    cam.draw_ring_3d(
                        ax_map, node.lon, node.lat, 15_500.0, color=STATION_RED, lw=1.6, alpha=0.28 * (1.0 - loop_out_t), zorder=9
                    )
                cam.draw_disc_3d(
                    ax_map, node.lon, node.lat, 11_500.0 * max(0.05, st_pop),
                    mfc=STATION_RED, mec="#FFFFFF", mew=2.2, alpha=st_alpha, zorder=12
                )
                ax_map.text(
                    su_pt, sv_pt, f"#{rank}", ha="center", va="center",
                    fontsize=7.6, fontweight="bold", color="#FFFFFF", alpha=st_alpha, zorder=13
                )

        if loop_prog > 0.005 and loop_alpha > 0.01:
            for r_poly in alns2_data["polylines"]:
                au, av, su, sv = slice_3d_poly(r_poly, loop_prog)
                if len(au) < 2:
                    continue
                ax_map.plot(su, sv, color="#0F172A", lw=2.3, alpha=0.19 * loop_alpha, solid_capstyle="round", zorder=6)
                ax_map.plot(au, av, color="#FFFFFF", lw=5.4, alpha=0.90 * loop_alpha, solid_capstyle="round", zorder=8)
                ax_map.plot(au, av, color=GREEN, lw=3.1, alpha=0.96 * loop_alpha, solid_capstyle="round", zorder=9)
                if 0.02 < loop_prog < 0.995:
                    ax_map.plot(au[-1], av[-1], marker="o", ms=7.4, mfc="#FFFFFF", mec=GREEN, mew=2.2, alpha=loop_alpha, zorder=11)

    # 5. Depots (3D blue pads) & 6 Clean Landmark Labels
    for did, d_label, dx_off, dy_off, d_ha in [
        ("YAKUTSK", "Якутск", -13, 8, "right"),
        ("POKROVSK", "Покровск", -13, 6, "right"),
    ]:
        dn = inst.nodes[did]
        du, dv = cam.project(dn.lon, dn.lat, 0.0)
        cam.draw_disc_3d(ax_map, dn.lon, dn.lat, 12_000.0, mfc=BLUE, mec="#FFFFFF", mew=2.2, zorder=12)
        ax_map.text(du, dv, "Б", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#FFFFFF", zorder=13)
        ax_map.annotate(
            d_label,
            (du, dv),
            xytext=(dx_off, dy_off),
            textcoords="offset points",
            ha=d_ha,
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color=NAVY,
            path_effects=[pe.withStroke(linewidth=3.2, foreground="#FFFFFF")],
            zorder=14,
        )

    landmarks = [
        ("BOROGONTSY", "Борогонцы", (10, 6), "left"),
        ("CHURAPCHA", "Чурапча", (-10, 8), "right"),
        ("TYUNGYULYU", "ЗС Тюнгюлю" if (act_idx == 3 and loop_out_t < 0.5) else "Тюнгюлю", (12, -8), "left"),
        ("MAYA", "ЗС Майя" if (act_idx == 3 and loop_out_t < 0.5) else "Майя", (12, -8), "left"),
    ]
    for nid, lbl, offset, ha in landmarks:
        nd = inst.nodes[nid]
        lu, lv = cam.project(nd.lon, nd.lat, 0.0)
        is_station_lbl = act_idx == 3 and nid in ("TYUNGYULYU", "MAYA") and loop_out_t < 0.5
        is_boro_highlight = nid == "BOROGONTSY" and act_idx in (2, 3) and loop_out_t < 0.5
        if is_station_lbl:
            lbl_col = STATION_RED
        elif is_boro_highlight and act_idx == 3:
            lbl_col = GREEN
        elif is_boro_highlight and act_idx == 2:
            lbl_col = ORANGE
        else:
            lbl_col = "#1E293B"
        ax_map.annotate(
            lbl,
            (lu, lv),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=9.3 if (is_station_lbl or is_boro_highlight) else 8.8,
            fontweight="bold",
            color=lbl_col,
            path_effects=[pe.withStroke(linewidth=3.0, foreground="#FFFFFF")],
            zorder=14,
        )

    # Top-right sleek 3D badge on map
    b3d = FancyBboxPatch(
        (0.765, 0.935),
        0.215,
        0.045,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        facecolor="#0F172A",
        edgecolor="#334155",
        linewidth=1.0,
        alpha=0.88,
        transform=ax_map.transAxes,
        zorder=14,
    )
    ax_map.add_patch(b3d)
    ax_map.text(
        0.872,
        0.957,
        "3D карта · OSM (Рус)",
        transform=ax_map.transAxes,
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color="#E2E8F0",
        zorder=15,
    )

    # Bottom-left compact map legend
    leg_box = FancyBboxPatch(
        (0.02, 0.022),
        0.52,
        0.064,
        boxstyle="round,pad=0.0,rounding_size=0.014",
        facecolor="#FFFFFF",
        edgecolor=BORDER,
        linewidth=1.1,
        alpha=0.93,
        transform=ax_map.transAxes,
        zorder=14,
    )
    ax_map.add_patch(leg_box)
    ax_map.plot(0.046, 0.054, transform=ax_map.transAxes, marker="o", ms=8.0, mfc=BLUE, mec="#FFFFFF", mew=1.0, zorder=15)
    ax_map.text(0.066, 0.054, "База", transform=ax_map.transAxes, va="center", fontsize=8.5, color=NAVY, fontweight="bold", zorder=15)
    ax_map.plot(0.165, 0.054, transform=ax_map.transAxes, marker="o", ms=8.0, mfc=STATION_RED, mec="#FFFFFF", mew=1.0, zorder=15)
    ax_map.text(0.185, 0.054, "ЗС АКБ", transform=ax_map.transAxes, va="center", fontsize=8.5, color=NAVY, fontweight="bold", zorder=15)
    ax_map.plot(0.305, 0.054, transform=ax_map.transAxes, marker="X", ms=8.0, mfc="#DC2626", mec="#FFFFFF", mew=0.8, zorder=15)
    ax_map.text(0.325, 0.054, "Срыв АКБ", transform=ax_map.transAxes, va="center", fontsize=8.5, color=NAVY, fontweight="bold", zorder=15)
    ax_map.plot(0.455, 0.054, transform=ax_map.transAxes, marker="o", ms=7.5, mfc="#FB923C", mec="#FFFFFF", mew=0.8, zorder=15)
    ax_map.text(0.473, 0.054, "Спрос", transform=ax_map.transAxes, va="center", fontsize=8.5, color=NAVY, fontweight="bold", zorder=15)

    # =========================================================================
    # RIGHT SIDEBAR: CLEAN 3-CARD KPI PANEL
    # =========================================================================
    px = 0.0
    pw = 0.235
    gap = 0.02
    for s_idx, spec in enumerate(ACTS):
        active = s_idx == act_idx
        pbg = ui_accent if active else "#EEF4F8"
        pfg = "#FFFFFF" if active else MUTED
        pedge = ui_accent if active else "#D7E6F0"
        pill = FancyBboxPatch(
            (px, 0.935), pw, 0.055, boxstyle="round,pad=0.0,rounding_size=0.014",
            facecolor=pbg, edgecolor=pedge, linewidth=1.0, transform=ax_ui.transAxes, zorder=4
        )
        ax_ui.add_patch(pill)
        ax_ui.text(
            px + pw * 0.5, 0.962, spec.pill_label, transform=ax_ui.transAxes,
            ha="center", va="center", fontsize=8.3, fontweight="bold" if active else "normal", color=pfg, zorder=5
        )
        px += pw + gap

    ax_ui.text(0.005, 0.875, act.title, transform=ax_ui.transAxes, ha="left", va="center", fontsize=20.0, fontweight="bold", color=ui_accent if act_idx > 0 else NAVY)
    ax_ui.text(0.005, 0.828, act.subtitle, transform=ax_ui.transAxes, ha="left", va="center", fontsize=10.5, color=MUTED, fontweight="bold")

    card_ys = [0.565, 0.305, 0.045]
    card_h = 0.225

    if act_idx == 0:
        draw_rounded_card(ax_ui, 0.0, card_ys[0], 1.0, card_h, accent=ORANGE)
        ax_ui.text(0.06, card_ys[0] + 0.178, "НАСЕЛЁННЫХ ПУНКТОВ", transform=ax_ui.transAxes, fontsize=9.2, fontweight="bold", color=MUTED)
        ax_ui.text(0.06, card_ys[0] + 0.105, "39 сёл", transform=ax_ui.transAxes, fontsize=27.0, fontweight="bold", color=NAVY)
        ax_ui.text(0.06, card_ys[0] + 0.036, "2 базы: Якутск и Покровск", transform=ax_ui.transAxes, fontsize=9.8, color=MUTED)

        draw_rounded_card(ax_ui, 0.0, card_ys[1], 1.0, card_h, accent=ORANGE)
        ax_ui.text(0.06, card_ys[1] + 0.178, "НЕДЕЛЬНЫЙ СПРОС", transform=ax_ui.transAxes, fontsize=9.2, fontweight="bold", color=MUTED)
        ax_ui.text(0.06, card_ys[1] + 0.105, "284 кг", transform=ax_ui.transAxes, fontsize=27.0, fontweight="bold", color=NAVY)
        ax_ui.text(0.06, card_ys[1] + 0.036, "медицина · почта · инкассация", transform=ax_ui.transAxes, fontsize=9.8, color=MUTED)

        draw_rounded_card(ax_ui, 0.0, card_ys[2], 1.0, card_h, accent=STATION_RED)
        ax_ui.text(0.06, card_ys[2] + 0.178, "ПЛОТНОСТЬ СПРОСА (3D)", transform=ax_ui.transAxes, fontsize=9.2, fontweight="bold", color=MUTED)
        grad = np.linspace(0.0, 1.0, 200)[None, :]
        ax_ui.imshow(
            grad, extent=(0.06, 0.94, card_ys[2] + 0.088, card_ys[2] + 0.132), aspect="auto",
            cmap=LinearSegmentedColormap.from_list("bar", ["#FEF08A", "#FB923C", "#E11D48"]), transform=ax_ui.transAxes, zorder=4
        )
        ax_ui.text(0.06, card_ys[2] + 0.042, "Низкий спрос", transform=ax_ui.transAxes, fontsize=9.0, color=MUTED)
        ax_ui.text(0.94, card_ys[2] + 0.042, "Очаг спроса", transform=ax_ui.transAxes, ha="right", fontsize=9.0, color=STATION_RED, fontweight="bold")
    else:
        m1, m2, m3 = naive_data["metrics"], alns0_data["metrics"], alns2_data["metrics"]
        if act_idx == 1:
            t_num = ease_in_out(local_f / 18.0)
            t_badge = ease_out((local_f - 6) / 10.0)
            flights_v = m1["flights"] * t_num
            fails_v = m1["fails"] * ease_out((local_f - 6) / 14.0)
            lf_v = m1["lf"] * t_num
            net_k_v = m1["net_k"] * t_num
            pill1_txt = f"{int(round(fails_v))} срывов АКБ"
            pill1_bg, pill1_fg, pill1_a = "#FEE2E2", RED_DARK, t_badge
            lf_sub = "порог окупаемости 26%"
            net_sub = "убыток из-за 39 вылетов и срывов"
        elif act_idx == 2:
            t_num = ease_in_out(local_f / 16.0)
            t_b = ease_in_out(local_f / 13.0)
            flights_v = m1["flights"] + (m2["flights"] - m1["flights"]) * t_num
            lf_v = m1["lf"] + (m2["lf"] - m1["lf"]) * t_num
            net_k_v = m1["net_k"] + (m2["net_k"] - m1["net_k"]) * t_num
            pill1_txt = "0 срывов · −85% вылетов"
            pill1_bg, pill1_fg, pill1_a = lerp_hex("#FEE2E2", "#E0F2FE", t_b), lerp_hex(RED_DARK, BLUE, t_b), 1.0
            lf_sub = "порог 26% пройден в 2,9×"
            net_sub = f"{m2['villages']} сёл · {m2['kg']:.0f} кг · Борогонцы вне сети"
        else:
            t_num = ease_in_out(local_f / 16.0)
            t_b = ease_in_out(local_f / 13.0)
            flights_v = m2["flights"] + (m3["flights"] - m2["flights"]) * t_num
            lf_v = m2["lf"] + (m3["lf"] - m2["lf"]) * t_num
            net_k_v = m2["net_k"] + (m3["net_k"] - m2["net_k"]) * t_num
            pill1_txt = f"0 срывов · {m3['villages']} село"
            pill1_bg, pill1_fg, pill1_a = lerp_hex("#E0F2FE", "#DCFCE7", t_b), lerp_hex(BLUE, GREEN, t_b), 1.0
            lf_sub = "до +8 п.п. к базе без ЗС"
            net_sub = f"+{m3['villages'] - m2['villages']} села (Борогонцы + Маягас) · {m3['kg']:.0f} кг"

        draw_rounded_card(ax_ui, 0.0, card_ys[0], 1.0, card_h, accent=ui_accent)
        ax_ui.text(0.06, card_ys[0] + 0.178, "ВЫЛЕТОВ В НЕДЕЛЮ", transform=ax_ui.transAxes, fontsize=9.2, fontweight="bold", color=MUTED)
        ax_ui.text(0.06, card_ys[0] + 0.105, f"{int(round(flights_v))}", transform=ax_ui.transAxes, fontsize=28.0, fontweight="bold", color=ui_accent)
        if pill1_a > 0.01:
            draw_badge(ax_ui, 0.06, card_ys[0] + 0.025, pill1_txt, bg=pill1_bg, fg=pill1_fg, fontsize=9.2, alpha=pill1_a)

        draw_rounded_card(ax_ui, 0.0, card_ys[1], 1.0, card_h, accent=ui_accent)
        ax_ui.text(0.06, card_ys[1] + 0.178, "ЗАГРУЗКА БОРТОВ", transform=ax_ui.transAxes, fontsize=9.2, fontweight="bold", color=MUTED)
        ax_ui.text(0.06, card_ys[1] + 0.112, f"{int(round(lf_v))}%", transform=ax_ui.transAxes, fontsize=26.5, fontweight="bold", color=ui_accent)
        bar_x, bar_y, bar_w, bar_h = 0.06, card_ys[1] + 0.064, 0.88, 0.028
        ax_ui.add_patch(FancyBboxPatch((bar_x, bar_y), bar_w, bar_h, boxstyle="round,pad=0.0,rounding_size=0.008", facecolor="#E2E8F0", edgecolor="none", transform=ax_ui.transAxes, zorder=4))
        fill_w = max(0.02, bar_w * min(1.0, lf_v / 100.0))
        ax_ui.add_patch(FancyBboxPatch((bar_x, bar_y), fill_w, bar_h, boxstyle="round,pad=0.0,rounding_size=0.008", facecolor=ui_accent, edgecolor="none", transform=ax_ui.transAxes, zorder=5))
        tick_x = bar_x + bar_w * 0.26
        ax_ui.plot([tick_x, tick_x], [bar_y - 0.008, bar_y + bar_h + 0.008], color=NAVY, lw=1.6, linestyle="--", transform=ax_ui.transAxes, zorder=6)
        ax_ui.text(0.06, card_ys[1] + 0.022, lf_sub, transform=ax_ui.transAxes, fontsize=8.8, color=MUTED)

        draw_rounded_card(ax_ui, 0.0, card_ys[2], 1.0, card_h, accent=ui_accent)
        ax_ui.text(0.06, card_ys[2] + 0.178, "ПРИБЫЛЬ В НЕДЕЛЮ", transform=ax_ui.transAxes, fontsize=9.2, fontweight="bold", color=MUTED)
        sign_prefix = "+" if net_k_v > 0.5 else ""
        ax_ui.text(0.06, card_ys[2] + 0.105, f"{sign_prefix}{fmt_int_ru(net_k_v)} тыс. ₽", transform=ax_ui.transAxes, fontsize=24.0, fontweight="bold", color=ui_accent)
        ax_ui.text(0.06, card_ys[2] + 0.032, net_sub, transform=ax_ui.transAxes, fontsize=8.8, color=MUTED)

    ax_ui.text(0.5, 0.008, "Якутия · 39 сёл · 284 кг/нед", transform=ax_ui.transAxes, ha="center", va="center", fontsize=8.2, color="#7690A4")

    fig.savefig(out_path, dpi=DPI, facecolor="#FFFFFF", pil_kwargs={"compress_level": 1})
    plt.close(fig)


def _worker_render(frame_idx: int) -> int:
    ctx = _WORKER_CTX
    render_frame(
        frame_idx,
        ctx["tmp_dir"] / f"frame_{frame_idx:04d}.png",
        ctx["cam"],
        ctx["base_rgb"],
        ctx["heat_rgba"],
        ctx["inst"],
        ctx["kg_by_node"],
        ctx["sorted_customers"],
        ctx["naive_d"],
        ctx["alns0_d"],
        ctx["alns2_d"],
    )
    return frame_idx


def prepare_scene_data(cam: Camera3D) -> tuple[Any, dict[str, float], dict[str, Any], dict[str, Any], dict[str, Any]]:
    inst0 = generate_yakutia_instance(
        seed=42, season_mode="offseason_ice_drift", num_chargers=0,
        fleet_counts=DEX_AERO_FLEET_COUNTS, fleet_profile="dex_aero",
    )
    kg_by_node: dict[str, float] = {}
    for o in inst0.orders:
        kg_by_node[o.node_id] = kg_by_node.get(o.node_id, 0.0) + o.delivery_kg + o.backhaul_kg

    naive = NaivePointToPointSolver().solve(inst0)
    alns0 = ALNSSolver(iterations=100, seed=42).solve(inst0)

    inst2 = generate_yakutia_instance(
        seed=42, season_mode="offseason_ice_drift", num_chargers=0,
        fleet_counts=DEX_AERO_FLEET_COUNTS, fleet_profile="dex_aero",
    )
    inst2.chargers = {
        "CH_TYUNGYULYU": _make_swap_charger(inst2, "TYUNGYULYU"),
        "CH_MAYA": _make_swap_charger(inst2, "MAYA"),
    }
    alns2 = ALNSSolver(iterations=100, seed=42).solve(inst2)

    omap = inst0.order_map()

    def _pack(sol: Any, is_naive: bool = False) -> dict[str, Any]:
        polylines = []
        for r in sol.routes:
            p3d = build_route_3d(r.stops, cam, is_naive=is_naive)
            p3d["feasible"] = r.feasible
            polylines.append(p3d)
        served_nodes = {omap[oid].node_id for r in sol.routes for oid in r.served_order_ids}
        failed_nodes = {omap[oid].node_id for r in sol.routes if not r.feasible for oid in r.served_order_ids}
        m = sol.metrics
        net_val = m.planned_net_benefit_rub if is_naive else m.net_benefit_rub
        return {
            "polylines": polylines,
            "served_nodes": served_nodes,
            "failed_nodes": failed_nodes,
            "metrics": {
                "flights": m.total_routes,
                "fails": m.total_routes - m.feasible_routes,
                "villages": len(served_nodes),
                "kg": m.total_moved_kg,
                "lf": m.load_factor_pct,
                "net_k": net_val / 1000.0,
            },
        }

    naive_d = _pack(naive, is_naive=True)
    alns0_d = _pack(alns0, is_naive=False)
    alns2_d = _pack(alns2, is_naive=False)
    alns2_d["new_nodes"] = alns2_d["served_nodes"] - alns0_d["served_nodes"]
    return inst0, kg_by_node, naive_d, alns0_d, alns2_d


def main() -> None:
    cam = Camera3D(
        lon_c=130.55,
        lat_c=62.00,
        cam_dist=620_000.0,
        pitch_deg=44.0,
        bearing_deg=8.0,
        fov_y_deg=38.0,
        w_px=MAP_W_PX,
        h_px=MAP_H_PX,
    )
    inst, kg_by_node, naive_d, alns0_d, alns2_d = prepare_scene_data(cam)
    print("Naive:", naive_d["metrics"])
    print("ALNS (0 ЗС):", alns0_d["metrics"])
    print("ALNS (+2 ЗС):", alns2_d["metrics"], "new:", sorted(alns2_d["new_nodes"]))

    lon_w, lon_e, lat_s, lat_n = cam.ground_bbox(pad_deg=0.20)
    stitched, tile_extent = fetch_osm_stitched(lon_w, lon_e, lat_s, lat_n, zoom=8, cache_dir=TILE_CACHE_DIR)
    warped_base = cam.warp_ground_image(stitched, tile_extent)
    base_rgb = cam.apply_horizon_haze(np.asarray(warped_base, dtype=np.uint8), frac=0.11, max_alpha=0.22).astype(np.float32)
    heat_rgba = cam.build_warped_heatmap_rgba(inst, tile_extent, sigma_broad=52_000.0, sigma_core=22_000.0)

    # Sort customer nodes back-to-front (ascending screen v) for 3D painter's occlusion
    sorted_customers = []
    for nid, nd in inst.nodes.items():
        if nd.node_type == "DEPOT":
            continue
        u_pt, v_pt = cam.project(nd.lon, nd.lat, 0.0)
        sorted_customers.append((nid, nd, u_pt, v_pt))
    sorted_customers.sort(key=lambda item: item[3])

    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    if TMP_FRAMES_DIR.exists():
        shutil.rmtree(TMP_FRAMES_DIR)
    TMP_FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    _WORKER_CTX.update(
        {
            "tmp_dir": TMP_FRAMES_DIR,
            "cam": cam,
            "base_rgb": base_rgb,
            "heat_rgba": heat_rgba,
            "inst": inst,
            "kg_by_node": kg_by_node,
            "sorted_customers": sorted_customers,
            "naive_d": naive_d,
            "alns0_d": alns0_d,
            "alns2_d": alns2_d,
        }
    )

    # Deduplicate exact static hold frames for speed & compact GIF size
    static_copies = [
        (20, range(21, 40)),
        (72, range(73, 105)),
        (144, range(145, 170)),
        (212, range(213, 238)),
    ]
    skip_set = {f for _, rng in static_copies for f in rng}
    unique_frames = [f for f in range(TOTAL_FRAMES) if f not in skip_set]

    n_workers = min(8, os.cpu_count() or 4)
    mp_ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as pool:
        list(pool.map(_worker_render, unique_frames, chunksize=8))

    for src_f, rng in static_copies:
        src_p = TMP_FRAMES_DIR / f"frame_{src_f:04d}.png"
        for f in rng:
            shutil.copyfile(src_p, TMP_FRAMES_DIR / f"frame_{f:04d}.png")

    previews = {
        26: PREVIEW_DIR / "01_demand.png",
        86: PREVIEW_DIR / "02_baseline.png",
        152: PREVIEW_DIR / "03_alns_no_zs.png",
        222: PREVIEW_DIR / "04_alns_with_zs.png",
    }
    for f_idx, dst in previews.items():
        shutil.copyfile(TMP_FRAMES_DIR / f"frame_{f_idx:04d}.png", dst)

    palette_path = TMP_FRAMES_DIR / "palette.png"
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", str(FPS),
            "-i", str(TMP_FRAMES_DIR / "frame_%04d.png"),
            "-vf", "palettegen=max_colors=256:stats_mode=diff",
            str(palette_path),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", str(FPS),
            "-i", str(TMP_FRAMES_DIR / "frame_%04d.png"),
            "-i", str(palette_path),
            "-lavfi", "paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle",
            "-loop", "0", str(GIF_PATH),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", str(FPS),
            "-i", str(TMP_FRAMES_DIR / "frame_%04d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
            str(MP4_PATH),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    shutil.rmtree(TMP_FRAMES_DIR, ignore_errors=True)
    print(f"Saved {GIF_PATH} ({GIF_PATH.stat().st_size / 1e6:.2f} MB)")
    print(f"Saved {MP4_PATH} ({MP4_PATH.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
