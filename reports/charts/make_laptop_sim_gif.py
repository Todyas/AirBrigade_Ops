"""Generate a Full HD (1920x1080, 25 FPS, 18.0 s) laptop-mockup simulation GIF & MP4.

Features a crisp vector replica of the dark web-app control sidebar + top telemetry bar
alongside a true 3D tilted OSM map where an airborne UAV flies 1 week of real Yakutsk-hub
routes: slow point-to-point baseline (16 sorties, 2 battery fails, Mon-Sun) -> mode switch ->
fast 3-chain ALNS + 2 swap stations (11-village chain, 0 fails, finished by Tuesday).
"""

from __future__ import annotations

import math
import multiprocessing
import os
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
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
PREVIEW_DIR = OUT_DIR / "demo_laptop_preview"
TMP_FRAMES_DIR = OUT_DIR / ".tmp_laptop_gif_frames"

GIF_PATH = OUT_DIR / "demo_laptop_week_sim.gif"
MP4_PATH = OUT_DIR / "demo_laptop_week_sim.mp4"

# Dark web-app UI palette matching demo_server.py
BG_DARK = "#0B1120"
PANEL_DARK = "#0F172A"
GROUP_DARK = "#162235"
CARD_DARK = "#1E293B"
BORDER_DARK = "#334155"
TEXT_LIGHT = "#E2E8F0"
TEXT_MUTED = "#94A3B8"
SKY = "#38BDF8"
BTN_BLUE = "#0284C7"
BTN_ELRP = "#4C0519"
BTN_ELRP_HOT = "#9F1239"
TEAL_ACTIVE = "#0F766E"
TEAL_BORDER = "#14B8A6"

NAVY = "#103569"
GOLD = "#F59E0B"
RED = "#EF4444"
RED_DARK = "#B91C1C"
BLUE = "#0284C7"
GREEN = "#10B981"
GREEN_DARK = "#059669"
STATION_RED = "#E11D48"

# Canvas: 1920x1080 (16:9 Full HD, exact even dimensions for H.264)
FIG_W, FIG_H, DPI = 11.2, 6.3, 1200 / 7
SIDEBAR_RECT = [0.000, 0.000, 0.215, 1.000]
TOP_RECT = [0.215, 0.905, 0.785, 0.095]
MAP_RECT = [0.215, 0.000, 0.785, 0.905]

MAP_W_PX = int(round(MAP_RECT[2] * 1920))  # 1507
MAP_H_PX = int(round(MAP_RECT[3] * 1080))  # 977

FPS = 25
TOTAL_FRAMES = 450  # 18.00 s seamless loop
DAYS_RU = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]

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


def fmt_dec1_ru(val: float) -> str:
    return f"{val:.1f}".replace(".", ",")


def fmt_fails_ru(n: int) -> str:
    n_abs = abs(int(n))
    mod100 = n_abs % 100
    mod10 = n_abs % 10
    if mod100 in (11, 12, 13, 14):
        word = "срывов"
    elif mod10 == 1:
        word = "срыв"
    elif mod10 in (2, 3, 4):
        word = "срыва"
    else:
        word = "срывов"
    return f"{n_abs} {word}"


def build_naive_3d(stops: list[Any], feasible: bool, cam: Camera3D) -> dict[str, Any]:
    """Build 3D parabolic outbound + return arcs & ground shadows (truncated on battery fail)."""
    d_nd, v_nd = stops[0], stops[1]
    ou, ov, osu, osv = cam.arc_3d_leg(d_nd.lon, d_nd.lat, v_nd.lon, v_nd.lat, bend=0.0, steps=24)
    ru, rv, rsu, rsv = cam.arc_3d_leg(v_nd.lon, v_nd.lat, d_nd.lon, d_nd.lat, bend=0.055, steps=24)
    if not feasible:
        keep = max(4, int(round(len(ru) * 0.70)))
        ru, rv, rsu, rsv = ru[:keep], rv[:keep], rsu[:keep], rsv[:keep]

    au = np.concatenate([ou, ru[1:]])
    av = np.concatenate([ov, rv[1:]])
    su = np.concatenate([osu, rsu[1:]])
    sv = np.concatenate([osv, rsv[1:]])
    seg_len = np.hypot(np.diff(au), np.diff(av))
    cum = np.concatenate(([0.0], np.cumsum(seg_len)))
    total = max(1e-6, float(cum[-1]))
    out_len = float(np.sum(np.hypot(np.diff(ou), np.diff(ov))))
    visit_frac = min(0.95, max(0.35, out_len / total))
    return {
        "arc_u": au,
        "arc_v": av,
        "shad_u": su,
        "shad_v": sv,
        "cum": cum,
        "total": total,
        "visit_frac": visit_frac,
        "feasible": feasible,
        "node_id": v_nd.node_id,
    }


def build_alns_chain_3d(stops: list[Any], cam: Camera3D) -> dict[str, Any]:
    """Build multi-stop soaring 3D parabolic chain + ground shadows + exact stop_frac milestones."""
    aus, avs, sus, svs = [], [], [], []
    cum_len = 0.0
    stop_lens = [0.0]

    for idx in range(len(stops) - 1):
        s1, s2 = stops[idx], stops[idx + 1]
        bend = 0.06 if idx % 2 == 0 else -0.05
        au, av, su, sv = cam.arc_3d_leg(s1.lon, s1.lat, s2.lon, s2.lat, bend=bend, steps=34)
        leg_len = float(np.sum(np.hypot(np.diff(au), np.diff(av))))
        cum_len += leg_len
        stop_lens.append(cum_len)
        if idx > 0:
            au, av, su, sv = au[1:], av[1:], su[1:], sv[1:]
        aus.append(au)
        avs.append(av)
        sus.append(su)
        svs.append(sv)

    au_cat = np.concatenate(aus)
    av_cat = np.concatenate(avs)
    su_cat = np.concatenate(sus)
    sv_cat = np.concatenate(svs)
    seg_len = np.hypot(np.diff(au_cat), np.diff(av_cat))
    cum = np.concatenate(([0.0], np.cumsum(seg_len)))
    total = max(1e-6, float(cum[-1]))

    stop_events = []
    for idx in range(1, len(stops) - 1):
        st = stops[idx]
        stop_events.append(
            {
                "node_id": st.node_id,
                "node_type": st.node_type,
                "frac": min(0.99, max(0.01, stop_lens[idx] / total)),
                "lon": st.lon,
                "lat": st.lat,
            }
        )

    return {
        "arc_u": au_cat,
        "arc_v": av_cat,
        "shad_u": su_cat,
        "shad_v": sv_cat,
        "cum": cum,
        "total": total,
        "stop_events": stop_events,
    }


def slice_3d_with_heading(
    poly: dict[str, Any], frac: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Slice 3D polyline & ground shadow at normalized arc-length fraction, returning heading_uv."""
    if frac <= 0.0 or len(poly["arc_u"]) < 2:
        empty = np.array([])
        return empty, empty, empty, empty, 0.0
    if frac >= 1.0:
        heading = math.atan2(poly["arc_v"][-1] - poly["arc_v"][-2], poly["arc_u"][-1] - poly["arc_u"][-2])
        return poly["arc_u"], poly["arc_v"], poly["shad_u"], poly["shad_v"], heading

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
    heading = math.atan2(poly["arc_v"][idx + 1] - poly["arc_v"][idx], poly["arc_u"][idx + 1] - poly["arc_u"][idx])
    return (
        np.append(poly["arc_u"][: idx + 1], hu),
        np.append(poly["arc_v"][: idx + 1], hv),
        np.append(poly["shad_u"][: idx + 1], hsu),
        np.append(poly["shad_v"][: idx + 1], hsv),
        heading,
    )


def prepare_scene_data(cam: Camera3D) -> dict[str, Any]:
    """Run live Naive and ALNS (+2 ELRP swap stations) solvers on the Yakutsk hub (16 villages)."""
    inst_full = generate_yakutia_instance(
        seed=42, season_mode="offseason_ice_drift", num_chargers=0,
        fleet_counts=DEX_AERO_FLEET_COUNTS, fleet_profile="dex_aero",
    )
    inst_full.chargers = {
        "CH_TYUNGYULYU": _make_swap_charger(inst_full, "TYUNGYULYU"),
        "CH_MAYA": _make_swap_charger(inst_full, "MAYA"),
    }
    alns_full = ALNSSolver(iterations=100, seed=42).solve(inst_full)
    yk_oids = {oid for r in alns_full.routes if r.depot_id == "YAKUTSK" for oid in r.served_order_ids}

    inst_naive = generate_yakutia_instance(
        seed=42, season_mode="offseason_ice_drift", num_chargers=0,
        fleet_counts=DEX_AERO_FLEET_COUNTS, fleet_profile="dex_aero",
    )
    inst_naive.depots = {"YAKUTSK": inst_naive.depots["YAKUTSK"]}
    inst_naive.orders = [o for o in inst_naive.orders if o.order_id in yk_oids]
    naive_res = NaivePointToPointSolver().solve(inst_naive)

    inst_alns = generate_yakutia_instance(
        seed=42, season_mode="offseason_ice_drift", num_chargers=0,
        fleet_counts=DEX_AERO_FLEET_COUNTS, fleet_profile="dex_aero",
    )
    inst_alns.depots = {"YAKUTSK": inst_alns.depots["YAKUTSK"]}
    inst_alns.orders = [o for o in inst_alns.orders if o.order_id in yk_oids]
    inst_alns.chargers = {
        "CH_TYUNGYULYU": _make_swap_charger(inst_alns, "TYUNGYULYU"),
        "CH_MAYA": _make_swap_charger(inst_alns, "MAYA"),
    }
    alns_res = ALNSSolver(iterations=100, seed=42).solve(inst_alns)

    omap = inst_naive.order_map()
    yak_node = inst_naive.nodes["YAKUTSK"]

    feasible_routes = []
    failed_map = {}
    for r in naive_res.routes:
        nid = omap[r.served_order_ids[0]].node_id
        if r.feasible:
            nd = inst_naive.nodes[nid]
            ang = math.atan2(nd.lat - yak_node.lat, nd.lon - yak_node.lon)
            feasible_routes.append((ang, r))
        else:
            failed_map[nid] = r
    feasible_routes.sort(key=lambda item: item[0])
    ordered_naive = [item[1] for item in feasible_routes]
    if "MAYAGAS" in failed_map:
        ordered_naive.insert(min(7, len(ordered_naive)), failed_map["MAYAGAS"])
    if "BOROGONTSY" in failed_map:
        ordered_naive.insert(min(13, len(ordered_naive)), failed_map["BOROGONTSY"])

    naive_sorties = []
    raw_weights = [max(42.0, r.total_dist_km) for r in ordered_naive]
    total_w = sum(raw_weights)
    acc_w = 0.0
    for idx, r in enumerate(ordered_naive):
        p3d = build_naive_3d(r.stops, r.feasible, cam)
        w = raw_weights[idx] / total_w
        p_start = acc_w
        acc_w += w
        p_end = 1.0 if idx == len(ordered_naive) - 1 else acc_w
        nid = p3d["node_id"]
        naive_sorties.append(
            {
                **p3d,
                "idx": idx,
                "name": inst_naive.nodes[nid].name.split(" (")[0],
                "km": r.total_dist_km,
                "time_min": r.total_time_min,
                "p_start": p_start,
                "p_end": p_end,
            }
        )

    def _chain_rank(r: Any) -> int:
        nids = {s.node_id for s in r.stops}
        if len(r.served_order_ids) >= 8:
            return 0
        if "BOROGONTSY" in nids:
            return 1
        return 2

    ordered_alns = sorted(alns_res.routes, key=_chain_rank)
    alns_windows = [(255, 308), (309, 336), (337, 364)]
    alns_chains = []
    for idx, r in enumerate(ordered_alns):
        ch = build_alns_chain_3d(r.stops, cam)
        f0, f1 = alns_windows[idx]
        alns_chains.append(
            {
                **ch,
                "idx": idx,
                "f0": f0,
                "f1": f1,
                "n_orders": len(r.served_order_ids),
                "km": r.total_dist_km,
                "time_min": r.total_time_min,
            }
        )

    kg_by_node = {o.node_id: float(o.delivery_kg + o.backhaul_kg) for o in inst_naive.orders}
    m_n, m_a = naive_res.metrics, alns_res.metrics
    return {
        "inst": inst_naive,
        "kg_by_node": kg_by_node,
        "naive_sorties": naive_sorties,
        "alns_chains": alns_chains,
        "naive_metrics": {
            "flights": m_n.total_routes,
            "fails": m_n.total_routes - m_n.feasible_routes,
            "km": m_n.total_km,
            "time_h": sum(r.total_time_min for r in ordered_naive) / 60.0,
            "lf": m_n.load_factor_pct,
            "net_k": m_n.planned_net_benefit_rub / 1000.0,
            "cost_per_kg": m_n.cost_per_kg,
        },
        "alns_metrics": {
            "flights": m_a.total_routes,
            "fails": m_a.total_routes - m_a.feasible_routes,
            "km": m_a.total_km,
            "time_h": sum(r.total_time_min for r in ordered_alns) / 60.0,
            "lf": m_a.load_factor_pct,
            "net_k": m_a.net_benefit_rub / 1000.0,
            "cost_per_kg": m_a.cost_per_kg,
        },
    }


def compute_frame_state(frame_idx: int, scene: dict[str, Any]) -> dict[str, Any]:
    """Compute exact deterministic animation state for frame [0..449]."""
    nm, am = scene["naive_metrics"], scene["alns_metrics"]
    sorties, chains = scene["naive_sorties"], scene["alns_chains"]

    if frame_idx <= 224:
        p = min(1.0, frame_idx / 189.0)
        holding = frame_idx >= 190
        active_sortie = None
        completed_sorties = []
        visited_ok: dict[str, float] = {}
        failed_nodes: dict[str, float] = {}
        flights_done = 0
        km_done = 0.0
        time_done_h = 0.0
        delivered_count = 0

        for s in sorties:
            if p >= s["p_end"]:
                completed_sorties.append(s)
                flights_done += 1
                km_done += s["km"]
                time_done_h += s["time_min"] / 60.0
                if s["feasible"]:
                    visited_ok[s["node_id"]] = 999.0
                    delivered_count += 1
                else:
                    age_p = (p - s["p_end"]) * 189.0 + (
                        (s["p_end"] - s["p_start"]) * 189.0 * (1.0 - s["visit_frac"])
                    )
                    failed_nodes[s["node_id"]] = age_p
            elif s["p_start"] <= p < s["p_end"]:
                local_p = (p - s["p_start"]) / max(1e-6, s["p_end"] - s["p_start"])
                active_sortie = (s, local_p)
                flights_done = s["idx"] + 1
                km_done += s["km"] * local_p
                time_done_h += (s["time_min"] / 60.0) * local_p
                if local_p >= s["visit_frac"]:
                    if s["feasible"]:
                        visited_ok[s["node_id"]] = (local_p - s["visit_frac"]) * ((s["p_end"] - s["p_start"]) * 189.0)
                        delivered_count += 1
                    else:
                        failed_nodes[s["node_id"]] = (local_p - s["visit_frac"]) * ((s["p_end"] - s["p_start"]) * 189.0)

        drone_pos = None
        if active_sortie is not None and not holding:
            s_cur, lp_cur = active_sortie
            au, av, su, sv, heading = slice_3d_with_heading(s_cur, lp_cur)
            if len(au) > 0:
                drone_pos = (float(au[-1]), float(av[-1]), float(su[-1]), float(sv[-1]), heading, RED)

        if holding:
            flights_v, km_v, time_v, fails_v = float(nm["flights"]), nm["km"], nm["time_h"], float(nm["fails"])
            lf_v, net_k_v, week_frac = nm["lf"], nm["net_k"], 1.0
            status_text, status_bg = f"Итог недели ДО: {nm['flights']} вылетов · 2 срыва АКБ", RED_DARK
        else:
            flights_v, km_v, time_v, fails_v = float(max(1, flights_done)), km_done, time_done_h, float(len(failed_nodes))
            lf_v = nm["lf"] * ease_out(p / 0.30)
            net_k_v = nm["net_k"] * p
            week_frac = p
            if active_sortie is not None:
                s_cur, lp_cur = active_sortie
                if not s_cur["feasible"] and lp_cur >= s_cur["visit_frac"]:
                    status_text, status_bg = f"⚠ Срыв АКБ · {s_cur['name']} (превышен запас)", RED_DARK
                else:
                    status_text, status_bg = f"Вылет {s_cur['idx'] + 1}/16 · Якутск ↔ {s_cur['name']}", RED
            else:
                status_text, status_bg = "Маятники · прямые вылеты туда-обратно", RED

        return {
            "phase": "naive", "loop_out_t": 0.0, "toggle_t": 0.0, "accent": RED,
            "btn_run_pulse": 0.0, "btn_elrp_pulse": 0.0,
            "naive_alpha": 1.0, "naive_completed": completed_sorties, "naive_active": active_sortie,
            "naive_visited": visited_ok, "naive_failed": failed_nodes,
            "alns_alpha": 0.0, "alns_completed": [], "alns_active": None, "alns_visited": {},
            "station_alpha": 0.0, "station_pop": 0.0, "station_flashes": {}, "drone": drone_pos,
            "flights_v": flights_v, "km_v": km_v, "time_v": time_v, "fails_v": fails_v,
            "lf_v": lf_v, "net_k_v": net_k_v, "week_frac": week_frac,
            "show_after_deltas": False, "delta_alpha": 0.0,
            "status_text": status_text, "status_bg": status_bg, "delivered_v": delivered_count,
        }

    elif frame_idx <= 254:
        local_f = frame_idx - 225
        t_sw = ease_in_out(local_f / 29.0)
        fade_out = 1.0 - ease_in_out(local_f / 16.0)
        st_pop = ease_out_back(max(0.0, (local_f - 8) / 16.0)) if local_f >= 8 else 0.0
        st_alpha = ease_out(max(0.0, (local_f - 6) / 12.0)) if local_f >= 6 else 0.0
        accent = lerp_hex(RED, GREEN, t_sw)
        btn_run_pulse = math.sin(min(1.0, local_f / 18.0) * math.pi) if local_f <= 18 else 0.0
        btn_elrp_pulse = math.sin(min(1.0, max(0.0, local_f - 6) / 18.0) * math.pi) if 6 <= local_f <= 24 else 0.0

        return {
            "phase": "switch", "loop_out_t": 0.0, "toggle_t": t_sw, "accent": accent,
            "btn_run_pulse": btn_run_pulse, "btn_elrp_pulse": btn_elrp_pulse,
            "naive_alpha": fade_out, "naive_completed": sorties, "naive_active": None,
            "naive_visited": {s["node_id"]: 999.0 for s in sorties if s["feasible"]},
            "naive_failed": {s["node_id"]: 999.0 for s in sorties if not s["feasible"]},
            "alns_alpha": 0.0, "alns_completed": [], "alns_active": None, "alns_visited": {},
            "station_alpha": st_alpha, "station_pop": st_pop, "station_flashes": {}, "drone": None,
            "flights_v": nm["flights"] * fade_out, "km_v": nm["km"] * fade_out,
            "time_v": nm["time_h"] * fade_out, "fails_v": nm["fails"] * fade_out,
            "lf_v": nm["lf"] * fade_out, "net_k_v": nm["net_k"] * fade_out,
            "week_frac": 1.0 - ease_in_out(local_f / 22.0),
            "show_after_deltas": False, "delta_alpha": 0.0,
            "status_text": "Переключаем на наш алгоритм + 2 станции АКБ",
            "status_bg": lerp_hex(RED_DARK, GREEN_DARK, t_sw), "delivered_v": int(round(14 * fade_out)),
        }

    else:
        loop_out_t = ease_in_out((frame_idx - 435) / 14.0) if frame_idx >= 435 else 0.0
        toggle_t = 1.0 - loop_out_t
        accent = lerp_hex(GREEN, RED, loop_out_t)
        alns_alpha = 1.0 - loop_out_t

        alns_completed = []
        alns_active = None
        alns_visited: dict[str, float] = {}
        station_flashes: dict[str, float] = {}
        flights_done = 0
        km_done = 0.0
        time_done_h = 0.0
        delivered_count = 0

        for ch in chains:
            if frame_idx > ch["f1"]:
                alns_completed.append(ch)
                flights_done += 1
                km_done += ch["km"]
                time_done_h += ch["time_min"] / 60.0
                for ev in ch["stop_events"]:
                    age = (frame_idx - ch["f1"]) + (1.0 - ev["frac"]) * (ch["f1"] - ch["f0"])
                    if ev["node_type"] == "CUSTOMER":
                        alns_visited[ev["node_id"]] = age
                        delivered_count += 1
                    elif ev["node_type"] == "CHARGER":
                        station_flashes[ev["node_id"].removeprefix("CH_")] = age
            elif ch["f0"] <= frame_idx <= ch["f1"]:
                lp = (frame_idx - ch["f0"]) / max(1, ch["f1"] - ch["f0"])
                lp = ease_in_out(lp) if ch["idx"] > 0 else lp
                alns_active = (ch, lp)
                flights_done = ch["idx"] + 1
                km_done += ch["km"] * lp
                time_done_h += (ch["time_min"] / 60.0) * lp
                for ev in ch["stop_events"]:
                    if lp >= ev["frac"]:
                        age = (lp - ev["frac"]) * (ch["f1"] - ch["f0"])
                        if ev["node_type"] == "CUSTOMER":
                            alns_visited[ev["node_id"]] = age
                            delivered_count += 1
                        elif ev["node_type"] == "CHARGER":
                            station_flashes[ev["node_id"].removeprefix("CH_")] = age

        drone_pos = None
        if alns_active is not None:
            ch_cur, lp_cur = alns_active
            au, av, su, sv, heading = slice_3d_with_heading(ch_cur, lp_cur)
            if len(au) > 0:
                drone_pos = (float(au[-1]), float(av[-1]), float(su[-1]), float(sv[-1]), heading, GREEN)

        settled = frame_idx >= 365
        if settled:
            flights_v, km_v, time_v, lf_v, net_k_v = float(am["flights"]), am["km"], am["time_h"], am["lf"], am["net_k"]
            delivered_count = 16
            week_frac = (2.0 / 7.0) * (1.0 - loop_out_t)
            delta_alpha = ease_out((frame_idx - 365) / 12.0) * (1.0 - loop_out_t)
            status_text = "Готово ко вторнику · 3 цепочки · 0 срывов · −5 дней"
        else:
            prog_overall = (frame_idx - 255) / 109.0
            flights_v, km_v, time_v = float(max(1, flights_done)), km_done, time_done_h
            lf_v = am["lf"] * ease_out(prog_overall / 0.45)
            net_k_v = am["net_k"] * min(1.0, prog_overall * 1.05)
            week_frac = (time_done_h / max(1e-6, am["time_h"])) * (2.0 / 7.0)
            delta_alpha = 0.0
            if alns_active is not None:
                cidx = alns_active[0]["idx"]
                if cidx == 0:
                    status_text = "Цепочка 1/3 · 11 сёл за 1 вылет через ЗС Майя"
                elif cidx == 1:
                    status_text = "Цепочка 2/3 · Борогонцы через ЗС Тюнгюлю"
                else:
                    status_text = "Цепочка 3/3 · Маягас через ЗС Тюнгюлю"
            else:
                status_text = "Наш алгоритм · сборные цепочки + 2 ЗС"

        if loop_out_t > 0.0:
            flights_v = flights_v * (1.0 - loop_out_t) + 1.0 * loop_out_t
            km_v *= 1.0 - loop_out_t
            time_v *= 1.0 - loop_out_t
            lf_v *= 1.0 - loop_out_t
            net_k_v *= 1.0 - loop_out_t

        return {
            "phase": "alns", "loop_out_t": loop_out_t, "toggle_t": toggle_t, "accent": accent,
            "btn_run_pulse": 0.0, "btn_elrp_pulse": 0.0,
            "naive_alpha": 0.0, "naive_completed": [], "naive_active": None,
            "naive_visited": {}, "naive_failed": {},
            "alns_alpha": alns_alpha, "alns_completed": alns_completed,
            "alns_active": alns_active, "alns_visited": alns_visited,
            "station_alpha": 1.0 - loop_out_t, "station_pop": 1.0,
            "station_flashes": station_flashes, "drone": drone_pos,
            "flights_v": flights_v, "km_v": km_v, "time_v": time_v, "fails_v": 0.0,
            "lf_v": lf_v, "net_k_v": net_k_v, "week_frac": week_frac,
            "show_after_deltas": settled, "delta_alpha": delta_alpha,
            "status_text": status_text, "status_bg": lerp_hex(GREEN_DARK, RED, loop_out_t),
            "delivered_v": delivered_count,
        }


def draw_dark_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str,
    ec: str = BORDER_DARK,
    lw: float = 0.9,
    r: float = 0.014,
    alpha: float = 1.0,
    zorder: int = 2,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}",
            facecolor=fc, edgecolor=ec, linewidth=lw, alpha=alpha,
            transform=ax.transAxes, zorder=zorder,
        )
    )


def draw_sidebar(ax: plt.Axes, st: dict[str, Any]) -> None:
    """Draw crisp Full HD vector replica of the dark web-app left control sidebar."""
    ax.set_facecolor(PANEL_DARK)
    # Right separator border
    ax.plot([0.996, 0.996], [0.0, 1.0], color=BORDER_DARK, lw=1.4, transform=ax.transAxes, zorder=10)

    # Title
    ax.text(0.065, 0.962, "Саха (Якутия) · БПЛА", transform=ax.transAxes, va="center", ha="left", fontsize=11.4, fontweight="bold", color=SKY)
    ax.text(0.065, 0.934, "Маршрутизация и станции АКБ", transform=ax.transAxes, va="center", ha="left", fontsize=7.6, color=TEXT_MUTED)

    # 1. ИСТОЧНИК ДАННЫХ
    draw_dark_box(ax, 0.055, 0.768, 0.890, 0.138, fc=GROUP_DARK, ec=BORDER_DARK, r=0.016)
    ax.text(0.095, 0.886, "1. ИСТОЧНИК ДАННЫХ (КГ / НЕД)", transform=ax.transAxes, va="center", fontsize=6.9, fontweight="bold", color=TEXT_MUTED)
    draw_dark_box(ax, 0.090, 0.822, 0.820, 0.044, fc=PANEL_DARK, ec=BORDER_DARK, r=0.010, zorder=3)
    ax.text(0.115, 0.844, "Якутский хаб (16 сёл · 130 кг)", transform=ax.transAxes, va="center", fontsize=7.5, color=TEXT_LIGHT, zorder=4)
    ax.text(0.875, 0.844, "▾", transform=ax.transAxes, va="center", ha="right", fontsize=8.0, color=TEXT_MUTED, zorder=4)
    if st["toggle_t"] < 0.5:
        st_lbl = f"Маятники: вылет {int(round(st['flights_v']))}/16"
        st_col = "#FCA5A5"
    else:
        st_lbl = f"Готово: 3 цепочки · {st['delivered_v']}/16 сёл" if st["show_after_deltas"] else f"Цепочка: доставлено {st['delivered_v']}/16 сёл"
        st_col = "#6EE7B7"
    ax.text(0.095, 0.790, st_lbl, transform=ax.transAxes, va="center", fontsize=7.3, fontweight="bold", color=st_col, zorder=4)

    # 2. ПОГОДА И ТЕМПЕРАТУРА
    draw_dark_box(ax, 0.055, 0.606, 0.890, 0.146, fc=GROUP_DARK, ec=BORDER_DARK, r=0.016)
    ax.text(0.095, 0.732, "2. ПОГОДА И ТЕМПЕРАТУРА (°C)", transform=ax.transAxes, va="center", fontsize=6.9, fontweight="bold", color=TEXT_MUTED)
    draw_dark_box(ax, 0.090, 0.672, 0.820, 0.044, fc=PANEL_DARK, ec=BORDER_DARK, r=0.010, zorder=3)
    ax.text(0.115, 0.694, "Межсезонье / Ледоход", transform=ax.transAxes, va="center", fontsize=7.5, color=TEXT_LIGHT, zorder=4)
    ax.text(0.875, 0.694, "▾", transform=ax.transAxes, va="center", ha="right", fontsize=8.0, color=TEXT_MUTED, zorder=4)
    ax.text(0.095, 0.646, "Температура борта:", transform=ax.transAxes, va="center", fontsize=7.3, color=TEXT_MUTED, zorder=4)
    ax.text(0.905, 0.646, "−10 °C", transform=ax.transAxes, va="center", ha="right", fontsize=8.0, fontweight="bold", color=SKY, zorder=4)
    # Slider
    ax.plot([0.10, 0.90], [0.622, 0.622], color="#334155", lw=3.0, solid_capstyle="round", transform=ax.transAxes, zorder=3)
    ax.plot([0.10, 0.42], [0.622, 0.622], color=SKY, lw=3.0, solid_capstyle="round", transform=ax.transAxes, zorder=4)
    ax.plot(0.42, 0.622, marker="o", ms=7.2, mfc=SKY, mec="#FFFFFF", mew=1.2, transform=ax.transAxes, zorder=5)

    # 3. ИНФРАСТРУКТУРА И ФЛОТ
    draw_dark_box(ax, 0.055, 0.388, 0.890, 0.202, fc=GROUP_DARK, ec=BORDER_DARK, r=0.016)
    ax.text(0.095, 0.570, "3. ИНФРАСТРУКТУРА И ФЛОТ", transform=ax.transAxes, va="center", fontsize=6.9, fontweight="bold", color=TEXT_MUTED)
    is_algo = st["toggle_t"] >= 0.5
    st_ec = TEAL_BORDER if is_algo else "#991B1B"
    st_txt = "2 станции АКБ (Тюнгюлю, Майя)" if is_algo else "Без станций (точка-точка)"
    st_fg = "#6EE7B7" if is_algo else "#FCA5A5"
    draw_dark_box(ax, 0.090, 0.514, 0.820, 0.042, fc=PANEL_DARK, ec=st_ec, lw=1.1, r=0.010, zorder=3)
    ax.text(0.115, 0.535, st_txt, transform=ax.transAxes, va="center", fontsize=7.3, fontweight="bold", color=st_fg, zorder=4)

    draw_dark_box(ax, 0.090, 0.458, 0.820, 0.042, fc=PANEL_DARK, ec=BORDER_DARK, r=0.010, zorder=3)
    ax.text(0.115, 0.479, "Парк оператора (20 бортов)", transform=ax.transAxes, va="center", fontsize=7.4, color=TEXT_LIGHT, zorder=4)

    draw_dark_box(ax, 0.090, 0.402, 0.820, 0.042, fc=PANEL_DARK, ec=BORDER_DARK, r=0.010, zorder=3)
    ax.text(0.115, 0.423, "База: Якутск (хаб)", transform=ax.transAxes, va="center", fontsize=7.4, color=TEXT_LIGHT, zorder=4)

    # Action Buttons (pulse cleanly during Phase 2 switch!)
    run_fc = lerp_hex(BTN_BLUE, SKY, st["btn_run_pulse"] * 0.7)
    draw_dark_box(ax, 0.055, 0.330, 0.890, 0.044, fc=run_fc, ec=SKY, lw=1.1, r=0.012, zorder=3)
    ax.text(0.50, 0.352, "Пересчитать маршруты", transform=ax.transAxes, va="center", ha="center", fontsize=8.3, fontweight="bold", color="#FFFFFF", zorder=4)

    elrp_fc = lerp_hex(BTN_ELRP, BTN_ELRP_HOT, st["btn_elrp_pulse"] * 0.9 + (0.25 if is_algo else 0.0))
    draw_dark_box(ax, 0.055, 0.276, 0.890, 0.044, fc=elrp_fc, ec="#F43F5E", lw=1.0, r=0.012, zorder=3)
    ax.text(0.50, 0.298, "Подобрать ЗС (ELRP)", transform=ax.transAxes, va="center", ha="center", fontsize=8.0, fontweight="bold", color="#FECDD3", zorder=4)

    # 4. СЛОИ КАРТЫ И РЕЖИМ
    draw_dark_box(ax, 0.055, 0.022, 0.890, 0.240, fc=GROUP_DARK, ec=BORDER_DARK, r=0.016)
    ax.text(0.095, 0.242, "4. СЛОИ КАРТЫ И РЕЖИМ", transform=ax.transAxes, va="center", fontsize=6.9, fontweight="bold", color=TEXT_MUTED)
    layers = [
        (0.210, "Плотность спроса (кг)"),
        (0.178, "3D дуги маршрутов"),
        (0.146, "База и станции АКБ"),
        (0.114, "Точки сёл (16 НП)"),
    ]
    for ly, llbl in layers:
        draw_dark_box(ax, 0.095, ly - 0.011, 0.062, 0.022, fc=BTN_BLUE, ec=SKY, lw=0.7, r=0.005, zorder=3)
        ax.text(0.126, ly, "✓", transform=ax.transAxes, va="center", ha="center", fontsize=7.0, fontweight="bold", color="#FFFFFF", zorder=4)
        ax.text(0.180, ly, llbl, transform=ax.transAxes, va="center", fontsize=7.4, color=TEXT_LIGHT, zorder=4)

    # Bottom Mode Switcher inside sidebar
    l_fc = lerp_hex("#B91C1C", CARD_DARK, st["toggle_t"])
    l_ec = lerp_hex("#F87171", BORDER_DARK, st["toggle_t"])
    r_fc = lerp_hex(CARD_DARK, TEAL_ACTIVE, st["toggle_t"])
    r_ec = lerp_hex(BORDER_DARK, TEAL_BORDER, st["toggle_t"])
    draw_dark_box(ax, 0.088, 0.036, 0.395, 0.052, fc=l_fc, ec=l_ec, lw=1.1, r=0.012, zorder=3)
    ax.text(0.285, 0.062, "ДО · Маятники", transform=ax.transAxes, va="center", ha="center", fontsize=7.3, fontweight="bold", color="#FFFFFF" if not is_algo else TEXT_MUTED, zorder=4)

    draw_dark_box(ax, 0.512, 0.036, 0.395, 0.052, fc=r_fc, ec=r_ec, lw=1.1, r=0.012, zorder=3)
    ax.text(0.710, 0.062, "Алгоритм + ЗС", transform=ax.transAxes, va="center", ha="center", fontsize=7.3, fontweight="bold", color="#FFFFFF" if is_algo else TEXT_MUTED, zorder=4)


def draw_top_bar(ax: plt.Axes, st: dict[str, Any], scene: dict[str, Any]) -> None:
    """Draw dark web-app top KPI telemetry bar + 7-day week progress clock."""
    ax.set_facecolor(PANEL_DARK)
    ax.plot([0.0, 1.0], [0.008, 0.008], color=BORDER_DARK, lw=1.4, transform=ax.transAxes, zorder=10)

    nm, am = scene["naive_metrics"], scene["alns_metrics"]
    is_algo = st["toggle_t"] >= 0.5
    val_col = lerp_hex("#F87171", "#34D399", st["toggle_t"])
    fails_int = int(round(st["fails_v"]))
    sign_p = "+" if st["net_k_v"] >= 0.5 else ""

    kpis = [
        (
            "ВЫЛЕТОВ / НЕД",
            f"{int(round(st['flights_v']))}",
            f"в 5,3× меньше (из {nm['flights']})" if st["show_after_deltas"] else ("16 маятников" if not is_algo else f"цепочки · {st['delivered_v']}/16"),
        ),
        (
            "ПРОБЕГ · ВРЕМЯ",
            f"{fmt_int_ru(st['km_v'])} км · {fmt_dec1_ru(st['time_v'])} ч",
            f"−63% (было {fmt_int_ru(nm['km'])})" if st["show_after_deltas"] else ("пустой возврат" if not is_algo else "короткие плечи"),
        ),
        (
            "СРЫВЫ АКБ",
            fmt_fails_ru(fails_int),
            f"было {nm['fails']} срыва" if st["show_after_deltas"] else ("запас на пределе" if fails_int > 0 else "смена АКБ на ЗС"),
        ),
        (
            "ЗАГРУЗКА БОРТА",
            f"{int(round(st['lf_v']))}%",
            "×2,4 к маятникам" if st["show_after_deltas"] else "порог 26%",
        ),
        (
            "ВЫГОДА / НЕД",
            f"{sign_p}{fmt_int_ru(st['net_k_v'])} тыс. ₽",
            f"×2,3 (было +{fmt_int_ru(nm['net_k'])}k)" if st["show_after_deltas"] else (f"{fmt_int_ru(nm['cost_per_kg'])} ₽/кг" if not is_algo else f"{fmt_int_ru(am['cost_per_kg'])} ₽/кг"),
        ),
    ]

    x_cur = 0.012
    card_w = 0.138
    gap = 0.009
    for idx, (lbl, val, sub) in enumerate(kpis):
        w_i = 0.158 if idx == 1 else card_w
        draw_dark_box(ax, x_cur, 0.14, w_i, 0.72, fc=CARD_DARK, ec=BORDER_DARK, lw=0.9, r=0.012, zorder=2)
        ax.text(x_cur + 0.009, 0.73, lbl, transform=ax.transAxes, va="center", fontsize=6.6, fontweight="bold", color=TEXT_MUTED, zorder=3)
        fs_v = 9.4 if idx == 1 else (10.8 if idx == 4 else 11.4)
        ax.text(x_cur + 0.009, 0.47, val, transform=ax.transAxes, va="center", fontsize=fs_v, fontweight="bold", color=val_col, zorder=3)
        sub_c = "#6EE7B7" if st["show_after_deltas"] else TEXT_MUTED
        ax.text(x_cur + 0.009, 0.24, sub, transform=ax.transAxes, va="center", fontsize=6.4, fontweight="bold" if st["show_after_deltas"] else "normal", color=sub_c, zorder=3)
        x_cur += w_i + gap

    # Right: 7-Day Week Progress Bar (Пн .. Вс)
    wk_x, wk_y, wk_w, wk_h = 0.768, 0.19, 0.218, 0.30
    ax.text(wk_x, 0.72, "НЕДЕЛЯ", transform=ax.transAxes, va="center", ha="left", fontsize=7.0, fontweight="bold", color=TEXT_MUTED, zorder=3)
    wk_badge = (
        "ко ВТ (−5 дней)"
        if (st["show_after_deltas"] and st["loop_out_t"] < 0.5)
        else (f"{fmt_dec1_ru(st['time_v'])} ч" if st["time_v"] > 0.1 else "старт Пн")
    )
    ax.text(wk_x + wk_w, 0.72, wk_badge, transform=ax.transAxes, va="center", ha="right", fontsize=7.8, fontweight="bold", color=val_col, zorder=3)

    draw_dark_box(ax, wk_x, wk_y, wk_w, wk_h, fc=CARD_DARK, ec=BORDER_DARK, lw=0.8, r=0.008, zorder=2)
    if st["week_frac"] > 0.01:
        fill_w = max(0.010, wk_w * min(1.0, st["week_frac"]))
        draw_dark_box(ax, wk_x, wk_y, fill_w, wk_h, fc=st["accent"], ec="none", lw=0.0, r=0.008, zorder=3)

    for d_i, d_lbl in enumerate(DAYS_RU):
        dx = wk_x + (d_i + 0.5) * (wk_w / 7.0)
        covered = st["week_frac"] >= (d_i + 0.35) / 7.0
        ax.text(
            dx, wk_y + wk_h * 0.48, d_lbl, transform=ax.transAxes, va="center", ha="center",
            fontsize=7.2, fontweight="bold" if covered else "normal",
            color="#FFFFFF" if covered else TEXT_MUTED, zorder=4
        )


def render_frame(
    frame_idx: int,
    out_path: Path,
    cam: Camera3D,
    bg_map: np.ndarray,
    scene: dict[str, Any],
) -> None:
    """Render one Full HD 1920x1080 dark web-app + 3D map frame."""
    st = compute_frame_state(frame_idx, scene)
    inst = scene["inst"]
    kg_by_node = scene["kg_by_node"]

    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor=BG_DARK)
    ax_side = fig.add_axes(SIDEBAR_RECT, facecolor=PANEL_DARK)
    ax_top = fig.add_axes(TOP_RECT, facecolor=PANEL_DARK)
    ax_map = fig.add_axes(MAP_RECT, facecolor="#E8F1F6")
    ax_side.set_axis_off()
    ax_top.set_axis_off()

    # 1. Left Web-App Control Sidebar + Top KPI Telemetry Bar
    draw_sidebar(ax_side, st)
    draw_top_bar(ax_top, st, scene)

    # 2. Main 3D Perspective OSM Map
    ax_map.set_xlim(0, cam.w_px)
    ax_map.set_ylim(cam.h_px, 0)
    ax_map.set_xticks([])
    ax_map.set_yticks([])
    for sp in ax_map.spines.values():
        sp.set_visible(False)

    ax_map.imshow(bg_map, extent=(0, cam.w_px, cam.h_px, 0), origin="upper", interpolation="nearest", zorder=0)

    # Village tilted 3D discs
    for nid, node in inst.nodes.items():
        if node.node_type == "DEPOT":
            continue
        u_pt, v_pt = cam.project(node.lon, node.lat, 0.0)
        kg = kg_by_node.get(nid, 6.0)
        rad_m = 4_200.0 + math.sqrt(max(1.0, kg)) * 850.0

        if nid in st["naive_failed"]:
            age = st["naive_failed"][nid]
            cam.draw_disc_3d(ax_map, node.lon, node.lat, rad_m, mfc="#FCA5A5", mec="#1E293B", mew=1.0, alpha=0.85 * st["naive_alpha"] + 0.45 * (1.0 - st["naive_alpha"]), zorder=4)
            pop_t = ease_out_back(min(1.0, age / 8.0))
            if 0.0 <= age <= 14.0 and st["naive_alpha"] > 0.3:
                w = age / 14.0
                cam.draw_ring_3d(ax_map, node.lon, node.lat, rad_m + 22_000.0 * ease_out(w), color=RED_DARK, lw=2.5, alpha=0.88 * (1.0 - w), zorder=7)
            ax_map.plot(u_pt, v_pt, marker="X", ms=12.2 * max(0.05, pop_t), mfc="#DC2626", mec="#FFFFFF", mew=1.3, alpha=st["naive_alpha"], zorder=12)
        elif nid in st["naive_visited"] and st["naive_alpha"] > 0.01:
            age = st["naive_visited"][nid]
            col = lerp_hex("#F59E0B", "#F87171", ease_out(min(1.0, age / 6.0)))
            cam.draw_disc_3d(ax_map, node.lon, node.lat, rad_m, mfc=col, mec="#FFFFFF", mew=1.2, alpha=0.92, zorder=5)
        elif nid in st["alns_visited"] and st["alns_alpha"] > 0.01:
            age = st["alns_visited"][nid]
            t_g = ease_out(min(1.0, age / 7.0))
            col = lerp_hex("#94A3B8", GREEN, t_g)
            if st["loop_out_t"] > 0.0:
                col = lerp_hex(col, "#F59E0B", st["loop_out_t"])
            if 0.0 <= age <= 11.0 and st["loop_out_t"] < 0.1:
                w = age / 11.0
                cam.draw_ring_3d(ax_map, node.lon, node.lat, rad_m + 20_000.0 * ease_out(w), color=GREEN, lw=2.4, alpha=0.90 * (1.0 - w), zorder=7)
            cam.draw_disc_3d(ax_map, node.lon, node.lat, rad_m * (1.0 + 0.10 * t_g), mfc=col, mec="#FFFFFF", mew=1.3, alpha=0.96, zorder=6)
        else:
            idle_col = lerp_hex("#F59E0B", "#94A3B8", st["toggle_t"])
            idle_mec = lerp_hex("#FFFFFF", "#334155", st["toggle_t"])
            cam.draw_disc_3d(ax_map, node.lon, node.lat, rad_m * 0.90, mfc=idle_col, mec=idle_mec, mew=1.0, alpha=0.86, zorder=4)

    # Naive 3D parabolic arcs + ground shadows
    if st["naive_alpha"] > 0.01:
        na = st["naive_alpha"]
        for s in st["naive_completed"]:
            ax_map.plot(s["shad_u"], s["shad_v"], color="#0F172A", lw=1.2, alpha=0.14 * na, zorder=5)
            if s["feasible"]:
                ax_map.plot(s["arc_u"], s["arc_v"], color=RED, lw=1.75, alpha=0.52 * na, solid_capstyle="round", zorder=7)
            else:
                ax_map.plot(s["arc_u"], s["arc_v"], color=RED_DARK, lw=2.2, linestyle="--", alpha=0.78 * na, zorder=8)
                ax_map.plot(s["arc_u"][-1], s["arc_v"][-1], marker="o", ms=5.8, mfc=RED_DARK, mec="#FFFFFF", mew=1.0, alpha=0.85 * na, zorder=10)
        if st["naive_active"] is not None:
            s_cur, lp_cur = st["naive_active"]
            au, av, su, sv, _ = slice_3d_with_heading(s_cur, lp_cur)
            if len(au) >= 2:
                col_a = RED_DARK if not s_cur["feasible"] else RED
                ls_a = "--" if (not s_cur["feasible"] and lp_cur >= s_cur["visit_frac"]) else "-"
                ax_map.plot(su, sv, color="#0F172A", lw=1.8, alpha=0.22 * na, solid_capstyle="round", zorder=6)
                ax_map.plot(au, av, color="#FFFFFF", lw=4.5, alpha=0.85 * na, solid_capstyle="round", zorder=8)
                ax_map.plot(au, av, color=col_a, lw=2.8, linestyle=ls_a, alpha=0.98 * na, solid_capstyle="round", zorder=9)

    # ALNS 3D emerald soaring chains + ground shadows
    if st["alns_alpha"] > 0.01:
        aa = st["alns_alpha"]
        for ch in st["alns_completed"]:
            ax_map.plot(ch["shad_u"], ch["shad_v"], color="#0F172A", lw=2.2, alpha=0.20 * aa, solid_capstyle="round", zorder=6)
            ax_map.plot(ch["arc_u"], ch["arc_v"], color="#FFFFFF", lw=5.5, alpha=0.90 * aa, solid_capstyle="round", zorder=8)
            ax_map.plot(ch["arc_u"], ch["arc_v"], color=GREEN_DARK, lw=3.2, alpha=0.96 * aa, solid_capstyle="round", zorder=9)
        if st["alns_active"] is not None:
            ch_cur, lp_cur = st["alns_active"]
            au, av, su, sv, _ = slice_3d_with_heading(ch_cur, lp_cur)
            if len(au) >= 2:
                ax_map.plot(su, sv, color="#0F172A", lw=2.4, alpha=0.24 * aa, solid_capstyle="round", zorder=6)
                ax_map.plot(au, av, color="#FFFFFF", lw=6.0, alpha=0.92 * aa, solid_capstyle="round", zorder=8)
                ax_map.plot(au, av, color=GREEN, lw=3.6, alpha=0.98 * aa, solid_capstyle="round", zorder=9)

    # 3D Swap Stations (#1 Тюнгюлю, #2 Майя)
    if st["station_alpha"] > 0.01:
        sa = st["station_alpha"]
        spop = max(0.05, st["station_pop"])
        for rank, nid in enumerate(["TYUNGYULYU", "MAYA"], start=1):
            nd = inst.nodes[nid]
            su_pt, sv_pt = cam.project(nd.lon, nd.lat, 0.0)
            if nid in st["station_flashes"]:
                age = st["station_flashes"][nid]
                if 0.0 <= age <= 16.0 and st["loop_out_t"] < 0.1:
                    w = age / 16.0
                    cam.draw_ring_3d(ax_map, nd.lon, nd.lat, 11_000.0 + 26_000.0 * ease_out(w), color=GOLD, lw=2.8, alpha=0.92 * (1.0 - w), zorder=11)
                if 0.0 <= age <= 18.0 and frame_idx < 375 and st["loop_out_t"] < 0.1:
                    badge_a = 1.0 if age <= 12.0 else max(0.0, 1.0 - (age - 12.0) / 6.0)
                    ax_map.annotate(
                        "⚡ Смена АКБ", (su_pt, sv_pt), xytext=(12, 14), textcoords="offset points",
                        ha="left", va="center", fontsize=8.8, fontweight="bold", color="#FFFFFF",
                        bbox=dict(boxstyle="round,pad=0.26", fc=GOLD, ec="#FFFFFF", lw=1.0, alpha=0.96 * badge_a),
                        alpha=badge_a, zorder=17,
                    )
            cam.draw_ring_3d(ax_map, nd.lon, nd.lat, 13_500.0 * spop, color=STATION_RED, lw=1.8, alpha=0.30 * sa, zorder=10)
            cam.draw_disc_3d(ax_map, nd.lon, nd.lat, 9_500.0 * spop, mfc=STATION_RED, mec="#FFFFFF", mew=2.2, alpha=sa, zorder=12)
            ax_map.text(su_pt, sv_pt, f"#{rank}", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#FFFFFF", alpha=sa, zorder=13)

    # Airborne 3D Drone + Tracking Ground Shadow
    if st["drone"] is not None:
        du, dv, dsu, dsv, heading, dcol = st["drone"]
        cam.draw_drone_3d(ax_map, du, dv, dsu, dsv, heading, dcol, scale_px=15.0, zorder=16)

    # Yakutsk 3D Blue Depot Pad + 6 Crisp Landmarks
    yk_nd = inst.nodes["YAKUTSK"]
    yu, yv = cam.project(yk_nd.lon, yk_nd.lat, 0.0)
    cam.draw_disc_3d(ax_map, yk_nd.lon, yk_nd.lat, 10_000.0, mfc=BLUE, mec="#FFFFFF", mew=2.3, zorder=13)
    ax_map.text(yu, yv, "Б", ha="center", va="center", fontsize=8.6, fontweight="bold", color="#FFFFFF", zorder=14)
    ax_map.annotate(
        "Якутск", (yu, yv), xytext=(-14, 6), textcoords="offset points", ha="right", va="center",
        fontsize=11.0, fontweight="bold", color=NAVY,
        path_effects=[pe.withStroke(linewidth=3.2, foreground="#FFFFFF")], zorder=14,
    )

    show_zs = st["station_alpha"] > 0.5
    landmarks = [
        ("NIZHNY_BESTYAKH", "Н. Бестях", (11, -5), "left", 8.4),
        ("TYUNGYULYU", "ЗС Тюнгюлю" if show_zs else "Тюнгюлю", (12, -8), "left", 9.3),
        ("MAYA", "ЗС Майя" if show_zs else "Майя", (12, -8), "left", 9.3),
        ("BOROGONTSY", "Борогонцы", (11, 5), "left", 9.3),
        ("MAYAGAS", "Маягас", (-11, 9), "right", 9.0),
        ("BYUTEYDYAKH", "Бютейдях", (10, -8), "left", 8.7),
    ]
    for nid, lbl, off, ha, fs in landmarks:
        nd = inst.nodes[nid]
        lu, lv = cam.project(nd.lon, nd.lat, 0.0)
        if show_zs and nid in ("TYUNGYULYU", "MAYA"):
            col = STATION_RED
        elif nid in st["naive_failed"] and st["naive_alpha"] > 0.4:
            col = RED_DARK
        elif nid in st["alns_visited"] and st["alns_alpha"] > 0.4:
            col = GREEN_DARK
        else:
            col = "#1E293B"
        ax_map.annotate(
            lbl, (lu, lv), xytext=off, textcoords="offset points", ha=ha, va="center",
            fontsize=fs, fontweight="bold", color=col,
            path_effects=[pe.withStroke(linewidth=3.0, foreground="#FFFFFF")], zorder=14,
        )

    # Top-left live floating status pill inside map
    w_pill = min(0.56, max(0.28, 0.0115 * len(st["status_text"]) + 0.032))
    draw_dark_box(ax_map, 0.018, 0.928, w_pill, 0.050, fc=st["status_bg"], ec="#FFFFFF", lw=1.0, r=0.012, alpha=0.94, zorder=15)
    ax_map.text(0.018 + w_pill * 0.5, 0.953, st["status_text"], transform=ax_map.transAxes, va="center", ha="center", fontsize=9.0, fontweight="bold", color="#FFFFFF", zorder=16)

    # Top-right dark-glass WebGL mode selector matching real demo_server.py screenshot
    draw_dark_box(ax_map, 0.725, 0.926, 0.258, 0.054, fc=PANEL_DARK, ec=BORDER_DARK, lw=1.0, r=0.012, alpha=0.92, zorder=15)
    draw_dark_box(ax_map, 0.733, 0.935, 0.068, 0.036, fc=CARD_DARK, ec=BORDER_DARK, lw=0.7, r=0.008, zorder=16)
    ax_map.text(0.767, 0.953, "2D Карта", transform=ax_map.transAxes, va="center", ha="center", fontsize=7.2, color=TEXT_MUTED, zorder=17)
    draw_dark_box(ax_map, 0.806, 0.935, 0.072, 0.036, fc=TEAL_ACTIVE, ec=TEAL_BORDER, lw=0.9, r=0.008, zorder=16)
    ax_map.text(0.842, 0.953, "3D WebGL", transform=ax_map.transAxes, va="center", ha="center", fontsize=7.3, fontweight="bold", color="#FFFFFF", zorder=17)
    draw_dark_box(ax_map, 0.883, 0.935, 0.092, 0.036, fc=CARD_DARK, ec=BORDER_DARK, lw=0.7, r=0.008, zorder=16)
    ax_map.text(0.929, 0.953, "OSM (Рус)", transform=ax_map.transAxes, va="center", ha="center", fontsize=7.2, color=TEXT_LIGHT, zorder=17)

    # Bottom-left dark-glass legend matching real demo_server.py screenshot
    draw_dark_box(ax_map, 0.018, 0.022, 0.395, 0.088, fc=PANEL_DARK, ec=BORDER_DARK, lw=1.0, r=0.014, alpha=0.92, zorder=15)
    ax_map.plot(0.038, 0.084, transform=ax_map.transAxes, marker="o", ms=7.2, mfc=SKY, mec="#FFFFFF", mew=0.8, zorder=16)
    ax_map.text(0.052, 0.084, "База (Якутск)", transform=ax_map.transAxes, va="center", fontsize=7.8, color=TEXT_LIGHT, fontweight="bold", zorder=16)
    ax_map.plot(0.228, 0.084, transform=ax_map.transAxes, marker="o", ms=7.2, mfc=STATION_RED, mec="#FFFFFF", mew=0.8, zorder=16)
    ax_map.text(0.242, 0.084, "ЗС АКБ (ELRP)", transform=ax_map.transAxes, va="center", fontsize=7.8, color=TEXT_LIGHT, fontweight="bold", zorder=16)

    ax_map.plot(0.038, 0.044, transform=ax_map.transAxes, marker="o", ms=7.2, mfc=GREEN, mec="#FFFFFF", mew=0.8, zorder=16)
    ax_map.text(0.052, 0.044, "Доставлено БПЛА", transform=ax_map.transAxes, va="center", fontsize=7.8, color=TEXT_LIGHT, fontweight="bold", zorder=16)
    ax_map.plot(0.228, 0.044, transform=ax_map.transAxes, marker="X", ms=7.5, mfc=RED, mec="#FFFFFF", mew=0.7, zorder=16)
    ax_map.text(0.242, 0.044, "Срыв АКБ", transform=ax_map.transAxes, va="center", fontsize=7.8, color=TEXT_LIGHT, fontweight="bold", zorder=16)

    fig.savefig(out_path, dpi=DPI, facecolor=BG_DARK, pil_kwargs={"compress_level": 1})
    plt.close(fig)


def _worker_render(frame_idx: int) -> int:
    ctx = _WORKER_CTX
    render_frame(
        frame_idx,
        ctx["tmp_dir"] / f"frame_{frame_idx:04d}.png",
        ctx["cam"],
        ctx["bg_map"],
        ctx["scene"],
    )
    return frame_idx


def main() -> None:
    cam = Camera3D(
        lon_c=130.35,
        lat_c=62.04,
        cam_dist=465_000.0,
        pitch_deg=44.0,
        bearing_deg=8.0,
        fov_y_deg=38.0,
        w_px=MAP_W_PX,
        h_px=MAP_H_PX,
    )
    scene = prepare_scene_data(cam)
    print("Yakutsk Naive (16 villages):", scene["naive_metrics"])
    print("Yakutsk ALNS (+2 ЗС):", scene["alns_metrics"])

    lon_w, lon_e, lat_s, lat_n = cam.ground_bbox(pad_deg=0.20)
    stitched, tile_extent = fetch_osm_stitched(lon_w, lon_e, lat_s, lat_n, zoom=8, cache_dir=TILE_CACHE_DIR)
    warped_base = cam.warp_ground_image(stitched, tile_extent)
    base_rgb = cam.apply_horizon_haze(np.asarray(warped_base, dtype=np.uint8), frac=0.10, max_alpha=0.18).astype(np.float32)

    # Pre-blend soft 3D KDE demand glow once for instant rendering
    heat_rgba = cam.build_warped_heatmap_rgba(scene["inst"], tile_extent, sigma_broad=36_000.0, sigma_core=15_000.0)
    a_mask = (heat_rgba[:, :, 3:4] / 255.0) * 0.24
    bg_map = np.clip(base_rgb * (1.0 - a_mask) + heat_rgba[:, :, :3] * a_mask, 0, 255).astype(np.uint8)

    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    if TMP_FRAMES_DIR.exists():
        shutil.rmtree(TMP_FRAMES_DIR)
    TMP_FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    _WORKER_CTX.update(
        {
            "tmp_dir": TMP_FRAMES_DIR,
            "cam": cam,
            "bg_map": bg_map,
            "scene": scene,
        }
    )

    unique_frames = [
        f for f in range(TOTAL_FRAMES)
        if not (191 <= f <= 224) and not (378 <= f <= 434)
    ]

    n_workers = min(8, os.cpu_count() or 4)
    mp_ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as pool:
        list(pool.map(_worker_render, unique_frames, chunksize=8))

    for f in range(191, 225):
        shutil.copyfile(TMP_FRAMES_DIR / "frame_0190.png", TMP_FRAMES_DIR / f"frame_{f:04d}.png")
    for f in range(378, 435):
        shutil.copyfile(TMP_FRAMES_DIR / "frame_0377.png", TMP_FRAMES_DIR / f"frame_{f:04d}.png")

    previews = {
        95: PREVIEW_DIR / "01_naive_mid.png",
        190: PREVIEW_DIR / "02_naive_end.png",
        290: PREVIEW_DIR / "03_alns_chain.png",
        385: PREVIEW_DIR / "04_alns_done.png",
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
