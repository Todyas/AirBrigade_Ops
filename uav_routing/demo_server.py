"""Zero-dependency interactive local web demo for AirBridge Ops (Sakha / Yakutia UAV logistics)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from .charger_placement import _make_swap_charger, optimize_charger_placement
from .data_loader import (
    build_service_dataframes,
    load_weekly_csv,
    load_weekly_csv_text,
)
from .kepler_export import (
    _build_demand_df,
    _build_stations_df,
    _routes_to_arcs_df,
    _select_pilot_3routes,
)
from .models import Charger, ProblemInstance, RoutePlan, UAVClass
from .physics import GeoCache
from .solver_alns import ALNSSolver
from .synthetic_data import generate_yakutia_instance

REPORTS_DIR = Path("reports")
CHARTS_DIR = REPORTS_DIR / "charts"
KEPLER_DIR = REPORTS_DIR / "kepler"
ELRP_JSON_PATH = REPORTS_DIR / "charger_placement_results.json"
SAMPLE_CSV_PATH = Path("data/sample_team_weekly_orders.csv")


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace NaN/Inf floats with None for strict RFC 8259 JSON compliance."""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _safe_int(val: Any, default: int) -> int:
    """Parse integer values defensively, falling back to `default` on None/empty/non-numeric."""
    if val is None or val == "":
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _load_elrp_ranks(elrp_path: Path = ELRP_JSON_PATH) -> dict[str, int]:
    if not elrp_path.exists():
        return {}
    data = json.loads(elrp_path.read_text(encoding="utf-8"))
    return {
        f"CH_{s['node_id']}": int(s["rank"])
        for s in data.get("recommended_stations", [])
    }


def _apply_elrp_chargers_if_requested(inst: ProblemInstance, num_chargers: int) -> dict[str, int]:
    ranks = _load_elrp_ranks()
    if num_chargers != 3 or not ranks:
        return {}
    elrp_data = json.loads(ELRP_JSON_PATH.read_text(encoding="utf-8"))
    rec = elrp_data.get("recommended_stations", [])
    applied: dict[str, int] = {}
    new_chargers = {}
    for s in rec:
        nid = s["node_id"]
        if nid in inst.nodes:
            cid = f"CH_{nid}"
            new_chargers[cid] = _make_swap_charger(inst, nid)
            applied[cid] = int(s["rank"])
    if new_chargers:
        inst.chargers = new_chargers
    return applied


def _apply_custom_stations(
    inst: ProblemInstance, custom_stations: list[dict[str, Any]]
) -> dict[str, int]:
    applied: dict[str, int] = {}
    new_chargers: dict[str, Charger] = {}
    for idx, s in enumerate(custom_stations, start=1):
        raw_nid = str(s.get("node_id") or f"CUSTOM_{idx}")
        nid = raw_nid[3:] if raw_nid.startswith("CH_") else raw_nid
        cid = f"CH_{nid}"
        lat_val = s.get("lat")
        lon_val = s.get("lon")
        name_val = s.get("name")
        if (lat_val is None or lon_val is None) and nid in inst.nodes:
            node = inst.nodes[nid]
            lat_val = node.lat
            lon_val = node.lon
            name_val = name_val or node.name
        if lat_val is None or lon_val is None:
            continue
        rank = int(s.get("rank") or idx)
        new_chargers[cid] = Charger(
            node_id=cid,
            name=f"ЗС {name_val or nid} (Swap)",
            lat=float(lat_val),
            lon=float(lon_val),
            mode="swap",
            turnaround_min=10.0,
            charge_cost_rub=1000.0,
            capacity_slots=4,
            has_lte_sync=True,
            enabled=True,
        )
        applied[cid] = rank
    if new_chargers:
        inst.chargers = new_chargers
    return applied


def _build_offline_simulation(routes: list[RoutePlan]) -> dict[str, Any]:
    """Build deterministic Store-and-Forward telemetry trace for the primary offline-crossing route."""
    if not routes:
        return {"route_id": None, "events": [], "total_buffered_packets": 0}

    def _score(r: RoutePlan) -> tuple[int, float]:
        blind_cnt = sum(1 for s in r.stops if s.link_state == "BLIND_OFFLINE")
        return (blind_cnt, r.total_dist_km)

    target = max(routes, key=_score)
    events: list[dict[str, Any]] = []
    buffered = 0
    elapsed_min = 0.0

    for idx, stop in enumerate(target.stops):
        elapsed_min += stop.leg_flight_min
        raw_payload = (
            f"{target.route_id}|{idx}|{stop.node_id}|"
            f"{stop.battery_pct_after:.2f}|{stop.cargo_onboard_kg:.2f}|{elapsed_min:.1f}"
        )
        pkt_hash = hashlib.sha256(raw_payload.encode("utf-8")).hexdigest()[:12]

        if stop.link_state == "BLIND_OFFLINE":
            buffered += 1
            action = "BUFFER_LOCAL (No LTE -> Edge SHA-256 + Drone ID broadcast)"
        elif buffered > 0:
            action = f"SYNC_BURST (LTE OK -> Flushed {buffered} buffered packets to Cloud/ERA)"
            buffered = 0
        else:
            action = "STREAM_ONLINE (LTE OK -> Real-time telemetry)"

        events.append(
            {
                "seq_idx": idx,
                "t_min": round(elapsed_min, 1),
                "node_id": stop.node_id,
                "node_type": stop.node_type,
                "link_state": stop.link_state,
                "battery_pct": round(stop.battery_pct_after, 1),
                "cargo_kg": round(stop.cargo_onboard_kg, 2),
                "sha256_packet": pkt_hash,
                "action": action,
            }
        )
        elapsed_min += stop.service_or_charge_min

    return {
        "route_id": target.route_id,
        "uav_class": target.uav_class,
        "total_dist_km": round(target.total_dist_km, 2),
        "blind_stops": sum(1 for s in target.stops if s.link_state == "BLIND_OFFLINE"),
        "events": events,
    }


def _resolve_fleet_config(fleet_mode: str) -> tuple[dict[UAVClass, int], str]:
    """Return (fleet_counts, fleet_profile) for the requested demo fleet preset."""
    if fleet_mode == "single_drone":
        return {"S": 0, "M": 0, "L": 1}, "dex_aero"
    if fleet_mode == "single_drone_m":
        return {"S": 0, "M": 1, "L": 0}, "dex_aero"
    if fleet_mode == "dex_aero":
        return {"S": 0, "M": 18, "L": 2}, "dex_aero"
    if fleet_mode == "full_sml":
        return {"S": 6, "M": 6, "L": 3}, "default"
    return {"S": 6, "M": 6, "L": 0}, "default"


def solve_demo_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute ALNS optimization and return full visualization + KPI payload for the web demo."""
    source = str(payload.get("source") or "builtin_pilot")
    season_mode = str(payload.get("season_mode") or "offseason_ice_drift")
    temp_raw = payload.get("temp_c")
    temp_c = float(temp_raw) if temp_raw is not None and str(temp_raw) != "" else None
    num_chargers = _safe_int(payload.get("num_chargers", 3), 3)
    fleet_mode = str(payload.get("fleet_mode") or "pilot_sm")
    depots_mode = str(payload.get("depots_mode") or "pilot_2_depots")
    era_mode = str(payload.get("era_mode") or "all_active")
    iterations = max(20, min(200, _safe_int(payload.get("iterations", 80), 80)))

    fleet_counts, fleet_profile = _resolve_fleet_config(fleet_mode)
    era_active_classes: tuple[UAVClass, ...] = (
        ("S", "L") if era_mode == "block_m" else ("S", "M", "L")
    )

    meta: dict[str, Any] = {"source": source}
    if source == "uploaded_csv" and payload.get("csv_text"):
        inst, csv_meta = load_weekly_csv_text(
            str(payload["csv_text"]),
            week=payload.get("week") or None,
            season_mode=season_mode,
            temp_override_c=temp_c,
            num_chargers=num_chargers,
            use_elrp_stations=True,
            fleet_counts=fleet_counts,
            depots_mode="yakutsk_only" if depots_mode == "yakutsk_only" else "pilot_2_depots",
            era_active_classes=era_active_classes,
            fleet_profile=fleet_profile,
        )
        meta.update(csv_meta)
    elif source == "sample_team_csv" and SAMPLE_CSV_PATH.exists():
        inst, csv_meta = load_weekly_csv(
            SAMPLE_CSV_PATH,
            week=payload.get("week") or None,
            season_mode=season_mode,
            temp_override_c=temp_c,
            num_chargers=num_chargers,
            use_elrp_stations=True,
            fleet_counts=fleet_counts,
            depots_mode="yakutsk_only" if depots_mode == "yakutsk_only" else "pilot_2_depots",
            era_active_classes=era_active_classes,
            fleet_profile=fleet_profile,
        )
        meta.update(csv_meta)
    else:
        inst = generate_yakutia_instance(
            seed=42,
            season_mode=season_mode,
            num_chargers=num_chargers,
            temp_override_c=temp_c,
            fleet_counts=fleet_counts,
            era_active_classes=era_active_classes,
            fleet_profile=fleet_profile,
        )
        if depots_mode == "yakutsk_only" and "YAKUTSK" in inst.depots:
            inst.depots = {"YAKUTSK": inst.depots["YAKUTSK"]}

    custom_stations = payload.get("custom_stations") or []
    if custom_stations and num_chargers != 0:
        elrp_ranks = _apply_custom_stations(inst, custom_stations)
        allow_chargers = bool(elrp_ranks)
    else:
        elrp_ranks = _apply_elrp_chargers_if_requested(inst, num_chargers)
        allow_chargers = num_chargers > 0

    geo = GeoCache(inst)
    res = ALNSSolver(
        seed=42,
        iterations=iterations,
        allow_chargers=allow_chargers,
    ).solve(inst, geo=geo)

    demand_df = _build_demand_df(inst, res)
    arcs_df = _routes_to_arcs_df(res.routes, inst)
    stations_df = _build_stations_df(inst, elrp_ranks=elrp_ranks)
    pilot_routes, pilot_labels = _select_pilot_3routes(res.routes, inst=inst)
    pilot_df = _routes_to_arcs_df(pilot_routes, inst, pilot_labels=pilot_labels)
    routes_df, decisions_df = build_service_dataframes(res)
    order_map = inst.order_map()
    decision_records = []
    for d in res.decisions:
        rec = d.to_dict()
        rec["category"] = order_map[d.order_id].category if d.order_id in order_map else ""
        decision_records.append(rec)

    return _sanitize_json(
        {
            "meta": meta,
            "weather": res.weather.to_dict(),
            "kpis": res.metrics.to_dict(),
            "demand": demand_df.to_dict(orient="records"),
            "arcs_all": arcs_df.to_dict(orient="records"),
            "arcs_pilot": pilot_df.to_dict(orient="records"),
            "stations": stations_df.to_dict(orient="records"),
            "routes": routes_df.to_dict(orient="records"),
            "decisions": decision_records,
            "offline_simulation": _build_offline_simulation(res.routes),
            "csv_exports": {
                "routes_csv": routes_df.to_csv(index=False, encoding="utf-8"),
                "decisions_csv": decisions_df.to_csv(index=False, encoding="utf-8"),
            },
        }
    )


def run_elrp_demo_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Run ELRP optimal swap-charger selection on the active demo dataset."""
    source = str(payload.get("source") or "builtin_pilot")
    fleet_mode = str(payload.get("fleet_mode") or "pilot_sm")
    depots_mode = str(payload.get("depots_mode") or "pilot_2_depots")
    week = payload.get("week") or None
    max_stations = max(1, min(4, _safe_int(payload.get("max_stations", 3), 3)))
    top_m = max(3, min(10, _safe_int(payload.get("top_m", 6), 6)))
    search_iterations = max(15, min(60, _safe_int(payload.get("search_iterations", 25), 25)))
    verify_iterations = max(30, min(120, _safe_int(payload.get("verify_iterations", 50), 50)))

    fleet_counts, fleet_profile = _resolve_fleet_config(fleet_mode)
    dep_mode = "yakutsk_only" if depots_mode == "yakutsk_only" else "pilot_2_depots"

    csv_path: Path | None = None
    csv_text: str | None = None
    if source == "uploaded_csv" and payload.get("csv_text"):
        csv_text = str(payload["csv_text"])
    elif source == "sample_team_csv" and SAMPLE_CSV_PATH.exists():
        csv_path = SAMPLE_CSV_PATH

    res = optimize_charger_placement(
        seed=42,
        max_stations=max_stations,
        top_m=top_m,
        search_iterations=search_iterations,
        verify_iterations=verify_iterations,
        fleet_counts=fleet_counts,
        csv_path=csv_path,
        csv_text=csv_text,
        week=week,
        depots_mode=dep_mode,
        fleet_profile=fleet_profile,
    )
    return _sanitize_json(res)


def get_demo_meta() -> dict[str, Any]:
    """Return initial server metadata: sample CSV weeks, ELRP stations, and chart files."""
    import pandas as pd

    weeks: list[Any] = []
    if SAMPLE_CSV_PATH.exists():
        df = pd.read_csv(SAMPLE_CSV_PATH, usecols=lambda c: c in {"week", "week_start", "week_end"})
        if "week" in df.columns:
            for w, grp in df.groupby("week", sort=False):
                ws = str(grp["week_start"].iloc[0]) if "week_start" in grp.columns else ""
                we = str(grp["week_end"].iloc[0]) if "week_end" in grp.columns else ""
                weeks.append({"week": int(w), "label": f"Неделя {w} ({ws} .. {we})"})

    charts = []
    if CHARTS_DIR.exists():
        for p in sorted(CHARTS_DIR.glob("*.html")):
            charts.append({"filename": p.name, "title": p.stem.replace("_", " ")})

    elrp_stations = []
    if ELRP_JSON_PATH.exists():
        elrp_data = json.loads(ELRP_JSON_PATH.read_text(encoding="utf-8"))
        elrp_stations = elrp_data.get("recommended_stations", [])

    return {
        "has_sample_csv": SAMPLE_CSV_PATH.exists(),
        "sample_weeks": weeks,
        "elrp_stations": elrp_stations,
        "charts": charts,
    }


def _render_demo_html() -> str:
    return """<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="utf-8" />
  <title>AirBridge Ops · Live Demo (Sakha UAV Logistics)</title>
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <link href="https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.css" rel="stylesheet" />
  <script src="https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/deck.gl@8.9.35/dist.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/maplibre-gl@3.6.2/dist/maplibre-gl.js"></script>
  <link href="https://cdn.jsdelivr.net/npm/maplibre-gl@3.6.2/dist/maplibre-gl.css" rel="stylesheet" />
  <style>
    * { box-sizing: border-box; font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
    html, body { margin: 0; padding: 0; height: 100%; background: #0b1120; color: #e2e8f0; overflow: hidden; }
    .layout { display: grid; grid-template-columns: 335px 1fr; height: 100vh; }
    .sidebar {
      background: #0f172a; border-right: 1px solid #1e293b; padding: 14px 16px;
      overflow-y: auto; display: flex; flex-direction: column; gap: 10px;
    }
    .brand h1 { font-size: 16px; margin: 0; color: #38bdf8; }
    .brand p { font-size: 11.5px; margin: 3px 0 0 0; color: #94a3b8; }
    .group { background: #1e293b80; border: 1px solid #33415580; border-radius: 10px; padding: 10px 12px; display: flex; flex-direction: column; gap: 7px; }
    .group label.title { font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: #94a3b8; font-weight: 600; }
    select, input[type="range"], input[type="file"] { width: 100%; background: #0f172a; color: #e2e8f0; border: 1px solid #334155; border-radius: 6px; padding: 6px 8px; font-size: 12.5px; }
    .chk { display: flex; align-items: center; gap: 7px; font-size: 12px; cursor: pointer; }
    .btn-primary {
      background: #0284c7; color: #fff; border: 1px solid #38bdf8; border-radius: 8px;
      padding: 9px 12px; font-weight: 700; font-size: 13px; cursor: pointer;
    }
    .btn-primary:disabled, .btn-elrp:disabled { opacity: 0.55; cursor: wait; }
    .btn-elrp {
      background: #4c0519; color: #fecdd3; border: 1px solid #f43f5e; border-radius: 8px;
      padding: 8px 10px; font-weight: 600; font-size: 12px; cursor: pointer;
    }
    .btn-elrp:hover { background: #881337; }
    .btn-row { display: flex; gap: 6px; }
    .btn-sec {
      flex: 1; background: #1e293b; color: #cbd5e1; border: 1px solid #334155;
      border-radius: 7px; padding: 6px 8px; font-size: 11.5px; font-weight: 600; cursor: pointer;
    }
    .btn-sec.active { background: #0f766e; border-color: #14b8a6; color: #fff; }
    .main { display: flex; flex-direction: column; height: 100vh; min-width: 0; }
    .topbar {
      background: #0f172a; border-bottom: 1px solid #1e293b; padding: 10px 16px;
      display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
    }
    .kpis { display: flex; gap: 10px; flex-wrap: wrap; }
    .kpi { background: #1e293b; border-radius: 8px; padding: 6px 12px; min-width: 112px; }
    .kpi .v { font-size: 15px; font-weight: 700; color: #10b981; }
    .kpi .v.warn { color: #f59e0b; }
    .kpi .l { font-size: 10.5px; color: #94a3b8; }
    .tabs { display: flex; gap: 6px; }
    .tab {
      background: #1e293b; color: #cbd5e1; border: 1px solid #334155; border-radius: 7px;
      padding: 7px 12px; font-size: 12.5px; font-weight: 600; cursor: pointer;
    }
    .tab.active { background: #0284c7; border-color: #38bdf8; color: #fff; }
    .content { flex: 1; position: relative; min-height: 0; overflow: hidden; }
    .pane { position: absolute; inset: 0; display: none; overflow: auto; }
    .pane.active { display: block; }
    .map-surface { position: absolute; inset: 0; width: 100%; height: 100%; background: #0f172a; }
    .leaflet-container { background: #0f172a; font-family: Inter, sans-serif; }
    .leaflet-popup-content-wrapper, .leaflet-popup-tip {
      background: #0f172a; color: #e2e8f0; border: 1px solid #334155; box-shadow: 0 8px 24px rgba(0,0,0,0.5);
    }
    .leaflet-tooltip {
      background: rgba(15, 23, 42, 0.94); color: #e2e8f0; border: 1px solid #334155; font-size: 11.5px;
    }
    .map-mode-bar {
      position: absolute; top: 12px; right: 14px; z-index: 500;
      background: rgba(15, 23, 42, 0.9); border: 1px solid #334155; border-radius: 9px;
      padding: 5px 8px; display: flex; align-items: center; gap: 6px; backdrop-filter: blur(6px);
    }
    .map-mode-bar .pill { font-size: 11px; color: #94a3b8; padding-left: 4px; }
    .map-legend {
      position: absolute; left: 14px; bottom: 16px; z-index: 500;
      background: rgba(15, 23, 42, 0.9); border: 1px solid #334155; border-radius: 9px;
      padding: 8px 11px; font-size: 11px; line-height: 1.55; color: #cbd5e1;
      backdrop-filter: blur(6px); pointer-events: none;
    }
    .leg-dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 6px; vertical-align: middle; }
    .leg-line { display: inline-block; width: 16px; height: 3px; margin-right: 6px; vertical-align: middle; border-radius: 2px; }
    .st-depot {
      background: #0284c7; color: #fff; border: 2px solid #e0f2fe; border-radius: 6px;
      font-size: 11px; font-weight: 800; display: flex; align-items: center; justify-content: center;
      box-shadow: 0 0 12px rgba(56, 189, 248, 0.7);
    }
    .st-charger {
      background: #e11d48; color: #fff; border: 2px solid #ffe4e6; border-radius: 50%;
      font-size: 10px; font-weight: 800; display: flex; align-items: center; justify-content: center;
      box-shadow: 0 0 12px rgba(244, 63, 94, 0.75);
    }
    .offline-drawer {
      position: absolute; right: 16px; bottom: 16px; width: 450px; max-height: 48%;
      background: rgba(15, 23, 42, 0.95); border: 1px solid #334155; border-radius: 10px;
      padding: 12px; overflow-y: auto; z-index: 600; font-size: 11.5px; display: none;
      box-shadow: 0 12px 30px rgba(0, 0, 0, 0.55);
    }
    .offline-drawer.open { display: block; }
    table { width: 100%; border-collapse: collapse; font-size: 12px; }
    th, td { padding: 7px 9px; border-bottom: 1px solid #1e293b; text-align: left; }
    th { background: #0f172a; color: #38bdf8; position: sticky; top: 0; }
    .badge { padding: 2px 6px; border-radius: 4px; font-size: 10.5px; font-weight: 700; }
    .b-ok { background: #065f46; color: #6ee7b7; }
    .b-warn { background: #78350f; color: #fcd34d; }
    .b-bad { background: #7f1d1d; color: #fca5a5; }
    .table-wrap { padding: 16px; }
    .charts-wrap { padding: 16px; height: 100%; display: flex; flex-direction: column; gap: 10px; }
    .chart-frame { flex: 1; width: 100%; border: 1px solid #334155; border-radius: 8px; background: #fff; }
    .status-line { font-size: 11px; color: #94a3b8; }
  </style>
</head>
<body>
<div class="layout">
  <aside class="sidebar">
    <div class="brand">
      <h1>AirBridge Ops · Саха (Якутия)</h1>
      <p>ELRP (Swap-ЗС) + HF-EVRP-PC-L (ALNS)</p>
    </div>

    <div class="group">
      <label class="title">1. Источник данных (кг / неделя)</label>
      <select id="srcSelect" autocomplete="off">
        <option value="builtin_pilot">Ядро пилота (38 сёл, S+M/L, seed=42)</option>
        <option value="sample_team_csv">CSV команды (недели 16 / 28 / 45)</option>
        <option value="uploaded_csv">Загруженный CSV файл</option>
      </select>
      <select id="weekSelect" style="display:none;"></select>
      <input type="file" id="csvUpload" accept=".csv,.txt" />
      <div class="status-line" id="csvStatus">Готов к расчёту</div>
    </div>

    <div class="group">
      <label class="title">2. Погода и температура (°C)</label>
      <select id="seasonSelect">
        <option value="offseason_ice_drift">Межсезонье / Ледоход (-10°C)</option>
        <option value="winter_cold">Зимник / Мороз (-20°C)</option>
        <option value="summer">Лето (+16°C)</option>
      </select>
      <div style="display:flex; justify-content:space-between; font-size:12px;">
        <span>Температура борта:</span><b id="tempLabel">-10 °C</b>
      </div>
      <input type="range" id="tempSlider" min="-40" max="20" step="5" value="-10" />
    </div>

    <div class="group">
      <label class="title">3. Инфраструктура, флот и ЭРА-ГЛОНАСС</label>
      <select id="chargerSelect" autocomplete="off">
        <option value="3">3 оптимальные ELRP-станции (Тюнгюлю, Майя, Кердём)</option>
        <option value="0">0 станций (Baseline без зарядок)</option>
        <option value="5">5 станций (расширенная сеть)</option>
        <option value="elrp_live" id="optElrpLive" style="display:none;">Подобранные ELRP (текущий CSV)</option>
      </select>
      <select id="fleetSelect" autocomplete="off">
        <option value="pilot_sm">Парк пилота 2027 (S=6, M=6, L=0)</option>
        <option value="full_sml">Полный парк (S=6, M=6, L=3)</option>
        <option value="dex_aero">DEX AERO (18×TFM-15-8E [18к/ч] + 2×T-300-8E [45к/ч])</option>
        <option value="single_drone">Тест: 1 дрон (1×T-300-8E, 100 кг — чистая карта)</option>
        <option value="single_drone_m">Тест: 1 дрон (1×TFM-15-8E, 15 кг)</option>
      </select>
      <select id="depotsSelect">
        <option value="pilot_2_depots">2 базы: Якутск + Покровск (ЦРБ)</option>
        <option value="yakutsk_only">Только Якутск</option>
      </select>
      <select id="eraSelect">
        <option value="all_active">ЭРА-ГЛОНАСС (ПП №83): Все ЛК активны</option>
        <option value="block_m">Симуляция блокировки ЛК у класса M (ФПЛ блок)</option>
      </select>
    </div>

    <button class="btn-primary" id="runBtn">Пересчитать ALNS</button>
    <button class="btn-elrp" id="elrpBtn">Подобрать вышки (ELRP) по этим данным</button>

    <div class="group">
      <label class="title">4. Слои карты и демо-сценарии</label>
      <label class="chk"><input type="checkbox" id="chkHex" checked /> Плотность спроса (кг)</label>
      <label class="chk"><input type="checkbox" id="chkArcs" checked /> Дуги маршрутов (LTE / Offline)</label>
      <label class="chk"><input type="checkbox" id="chkStations" checked /> Базы (DEPOT) и ЗС (CHARGER)</label>
      <label class="chk"><input type="checkbox" id="chkNodes" checked /> Точки сёл</label>
      <div class="btn-row">
        <button class="btn-sec active" id="btnAll">Все маршруты</button>
        <button class="btn-sec" id="btnPilot">3 пилотных</button>
        <button class="btn-sec" id="btnSingle">1 маршрут</button>
      </div>
      <button class="btn-sec" id="btnOffline">Лог потери связи (Store-and-Forward)</button>
    </div>
  </aside>

  <section class="main">
    <header class="topbar">
      <div class="kpis">
        <div class="kpi"><div class="v" id="kCost">—</div><div class="l">Себестоимость ₽/кг</div></div>
        <div class="kpi"><div class="v" id="kNet">—</div><div class="l">Маржа / нед (%)</div></div>
        <div class="kpi"><div class="v" id="kServed">—</div><div class="l">Охват заказов</div></div>
        <div class="kpi"><div class="v" id="kFeas">—</div><div class="l">Выполнимость АКБ</div></div>
        <div class="kpi"><div class="v" id="kRoutes">—</div><div class="l">Рейсы / Смены АКБ</div></div>
        <div class="kpi"><div class="v" id="kTime">—</div><div class="l">Расчёт ALNS</div></div>
      </div>
      <div class="tabs">
        <button class="tab active" data-pane="paneMap">Карта Сахи</button>
        <button class="tab" data-pane="paneTables">Маршруты и Решения</button>
        <button class="tab" data-pane="paneCharts">Аналитика (6 графиков)</button>
      </div>
    </header>

    <div class="content">
      <div id="paneMap" class="pane active">
        <div id="map2d" class="map-surface"></div>
        <div id="map3d" class="map-surface" style="display:none;"></div>

        <div class="map-mode-bar" id="mapModeBar">
          <button class="btn-sec active" id="btnMode2d" style="padding:3px 9px;">2D Карта</button>
          <button class="btn-sec" id="btnMode3d" style="padding:3px 9px;">3D WebGL</button>
          <select id="basemapSelect" autocomplete="off" style="width:auto; padding:3px 7px; font-size:11.5px; border-color:#475569;">
            <option value="topo" selected>Рельеф (Topo)</option>
            <option value="satellite">Спутник</option>
            <option value="osm">OSM (Рус)</option>
            <option value="voyager">Светлая (Voyager)</option>
            <option value="dark">Тёмная</option>
          </select>
          <span class="pill" id="mapModePill">Leaflet 2D</span>
        </div>

        <div class="map-legend">
          <div><span class="leg-dot" style="background:#38bdf8;"></span>База (DEPOT) &nbsp; <span class="leg-dot" style="background:#f43f5e;"></span>Swap-станция (ELRP)</div>
          <div><span class="leg-dot" style="background:#10b981;"></span>Село (обслужено БПЛА) &nbsp; <span class="leg-dot" style="background:#64748b;"></span>Наземка / отказ</div>
          <div><span class="leg-line" style="background:#10b981;"></span>LTE Online &nbsp; <span class="leg-line" style="background:#f59e0b;"></span>Offline (Store-and-Forward)</div>
        </div>

        <div id="elrpDrawer" class="offline-drawer" style="left:14px; right:auto; bottom:92px; width:600px; max-width:calc(100% - 28px);"></div>
        <div id="offlineDrawer" class="offline-drawer"></div>
      </div>

      <div id="paneTables" class="pane">
        <div class="table-wrap">
          <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
            <h3 style="margin:0; color:#38bdf8;">Маршруты БПЛА (результат ALNS)</h3>
            <div style="display:flex; gap:8px;">
              <button class="btn-sec" id="dlRoutes">Скачать routes_executed.csv</button>
              <button class="btn-sec" id="dlDecisions">Скачать order_decisions.csv</button>
            </div>
          </div>
          <div id="routesTable"></div>
          <h3 style="margin:18px 0 8px 0; color:#38bdf8;">Решения по каждому заказу (вкл. объяснимые отказы)</h3>
          <div id="decisionsTable"></div>
        </div>
      </div>

      <div id="paneCharts" class="pane">
        <div class="charts-wrap">
          <div style="display:flex; align-items:center; gap:10px;">
            <label style="font-size:13px; color:#94a3b8;">График бенчмарка:</label>
            <select id="chartSelect" style="max-width:460px;"></select>
          </div>
          <iframe id="chartFrame" class="chart-frame" src=""></iframe>
        </div>
      </div>
    </div>
  </section>
</div>

<script>
let STATE = null;
let ROUTE_VIEW = 'all'; // 'all' | 'pilot' | 'single'
let UPLOADED_CSV_TEXT = null;

function getVisibleArcs() {
  if (!STATE) return [];
  if (ROUTE_VIEW === 'pilot') return STATE.arcs_pilot || [];
  if (ROUTE_VIEW === 'single') {
    const targetRouteId =
      (STATE.offline_simulation && STATE.offline_simulation.route_id) ||
      (STATE.arcs_pilot && STATE.arcs_pilot[0] && STATE.arcs_pilot[0].route_id) ||
      (STATE.arcs_all && STATE.arcs_all[0] && STATE.arcs_all[0].route_id);
    return targetRouteId ? (STATE.arcs_all || []).filter(a => a.route_id === targetRouteId) : [];
  }
  return STATE.arcs_all || [];
}
let CUSTOM_ELRP_STATIONS = null;
let deckgl = null;
let leafletMap = null;
let leafletLayers = null;
let leafletTileLayer = null;
let lastFitSignature = null;
let CURRENT_BASEMAP = 'topo';

const BASEMAPS = {
  topo: {
    tiles: ['https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}'],
    attribution: 'Tiles &copy; Esri &mdash; World Topo Map'
  },
  satellite: {
    tiles: ['https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'],
    attribution: 'Tiles &copy; Esri &mdash; World Imagery'
  },
  osm: {
    tiles: ['https://tile.openstreetmap.org/{z}/{x}/{y}.png'],
    attribution: '&copy; OpenStreetMap contributors'
  },
  voyager: {
    tiles: ['https://a.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}.png'],
    attribution: '&copy; OpenStreetMap &copy; CARTO'
  },
  dark: {
    tiles: ['https://a.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}.png'],
    attribution: '&copy; OpenStreetMap &copy; CARTO'
  }
};

function makeRasterMapStyle(key) {
  const cfg = BASEMAPS[key] || BASEMAPS.topo;
  return {
    version: 8,
    sources: {
      basemap: {
        type: 'raster',
        tiles: cfg.tiles,
        tileSize: 256,
        attribution: cfg.attribution
      }
    },
    layers: [
      { id: 'basemap', type: 'raster', source: 'basemap', minzoom: 0, maxzoom: 19 }
    ]
  };
}

function applyBasemap(key) {
  CURRENT_BASEMAP = BASEMAPS[key] ? key : 'topo';
  const cfg = BASEMAPS[CURRENT_BASEMAP];
  if (leafletMap) {
    if (leafletTileLayer) {
      leafletMap.removeLayer(leafletTileLayer);
    }
    leafletTileLayer = L.tileLayer(cfg.tiles[0], {
      attribution: cfg.attribution,
      maxZoom: 18
    }).addTo(leafletMap);
  }
  if (deckgl) {
    deckgl.setProps({ mapStyle: makeRasterMapStyle(CURRENT_BASEMAP) });
  }
}

function detectWebGL() {
  try {
    const c = document.createElement('canvas');
    return !!(window.WebGLRenderingContext && (c.getContext('webgl2') || c.getContext('webgl') || c.getContext('experimental-webgl')));
  } catch (e) {
    return false;
  }
}

const HAS_WEBGL = detectWebGL();
let MAP_MODE = (HAS_WEBGL && typeof deck !== 'undefined') ? '3d' : '2d';

function setStatus(msg, isError = false) {
  const el = document.getElementById('csvStatus');
  el.textContent = msg;
  el.style.color = isError ? '#f87171' : '#94a3b8';
}

function updateMapModeUi(note) {
  const m2 = document.getElementById('map2d');
  const m3 = document.getElementById('map3d');
  const b2 = document.getElementById('btnMode2d');
  const b3 = document.getElementById('btnMode3d');
  const pill = document.getElementById('mapModePill');
  m2.style.display = MAP_MODE === '2d' ? 'block' : 'none';
  m3.style.display = MAP_MODE === '3d' ? 'block' : 'none';
  b2.classList.toggle('active', MAP_MODE === '2d');
  b3.classList.toggle('active', MAP_MODE === '3d');
  if (!HAS_WEBGL) {
    b3.title = 'WebGL отключён в настройках браузера';
    pill.textContent = note || '2D Leaflet (WebGL отключён)';
  } else {
    pill.textContent = note || (MAP_MODE === '3d' ? 'Deck.gl 3D' : 'Leaflet 2D');
  }
}

function heatColor(kg) {
  if (kg >= 80) return '#b01729';
  if (kg >= 45) return '#e15759';
  if (kg >= 25) return '#f28e2b';
  if (kg >= 12) return '#f5d061';
  if (kg >= 5) return '#5dbb9f';
  return '#12939a';
}

function curvedArcLatLngs(lat1, lon1, lat2, lon2, bend) {
  const pts = [];
  const dLat = lat2 - lat1;
  const dLon = lon2 - lon1;
  const norm = Math.hypot(dLat, dLon) || 1e-6;
  const midLat = (lat1 + lat2) * 0.5 + (-dLon / norm) * norm * bend;
  const midLon = (lon1 + lon2) * 0.5 + (dLat / norm) * norm * bend;
  const steps = 14;
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const inv = 1 - t;
    pts.push([
      inv * inv * lat1 + 2 * inv * t * midLat + t * t * lat2,
      inv * inv * lon1 + 2 * inv * t * midLon + t * t * lon2
    ]);
  }
  return pts;
}

function renderSvgFallbackMap() {
  if (!STATE) return;
  const box = document.getElementById('map2d');
  const coords = [];
  (STATE.demand || []).forEach(d => coords.push([d.lat, d.lon]));
  (STATE.stations || []).forEach(s => coords.push([s.lat, s.lon]));
  if (!coords.length) { box.innerHTML = ''; return; }
  const lats = coords.map(c => c[0]), lons = coords.map(c => c[1]);
  const minLat = Math.min(...lats) - 0.15, maxLat = Math.max(...lats) + 0.15;
  const minLon = Math.min(...lons) - 0.25, maxLon = Math.max(...lons) + 0.25;
  const W = 1000, H = 640, pad = 40;
  const px = lon => pad + ((lon - minLon) / Math.max(1e-6, maxLon - minLon)) * (W - 2 * pad);
  const py = lat => H - pad - ((lat - minLat) / Math.max(1e-6, maxLat - minLat)) * (H - 2 * pad);

  const showHex = document.getElementById('chkHex').checked;
  const showArcs = document.getElementById('chkArcs').checked;
  const showStations = document.getElementById('chkStations').checked;
  const showNodes = document.getElementById('chkNodes').checked;
  const arcs = getVisibleArcs();
  let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:100%;background:#0b1120;">`;
  if (showHex) {
    (STATE.demand || []).forEach(d => {
      const r = 8 + Math.sqrt(d.total_kg || 1) * 2.2;
      svg += `<circle cx="${px(d.lon)}" cy="${py(d.lat)}" r="${r}" fill="${heatColor(d.total_kg || 0)}" fill-opacity="0.25"/>`;
    });
  }
  if (showArcs) {
    (arcs || []).forEach(a => {
      const col = a.link_state === 'BLIND_OFFLINE' ? '#f59e0b' : (a.uses_charger ? '#38bdf8' : '#10b981');
      const dash = a.link_state === 'BLIND_OFFLINE' ? 'stroke-dasharray="6,5"' : '';
      svg += `<line x1="${px(a.start_lon)}" y1="${py(a.start_lat)}" x2="${px(a.end_lon)}" y2="${py(a.end_lat)}" stroke="${col}" stroke-width="2.4" ${dash}/>`;
    });
  }
  if (showNodes) {
    (STATE.demand || []).forEach(d => {
      const col = d.service_status === 'SERVED' ? '#10b981' : '#64748b';
      svg += `<circle cx="${px(d.lon)}" cy="${py(d.lat)}" r="5" fill="${col}" stroke="#0f172a" stroke-width="1.2"><title>${d.settlement_name}: ${d.total_kg} кг (${d.service_status})</title></circle>`;
    });
  }
  if (showStations) {
    (STATE.stations || []).filter(s => s.enabled).forEach(s => {
      const col = s.station_type === 'DEPOT' ? '#38bdf8' : '#f43f5e';
      svg += `<circle cx="${px(s.lon)}" cy="${py(s.lat)}" r="9" fill="${col}" stroke="#fff" stroke-width="2"/><text x="${px(s.lon)+11}" y="${py(s.lat)+4}" fill="#e2e8f0" font-size="11">${s.name}</text>`;
    });
  }
  svg += `</svg>`;
  box.innerHTML = svg;
  updateMapModeUi('SVG режим (офлайн)');
}

function ensureLeaflet() {
  if (leafletMap) return leafletMap;
  if (typeof L === 'undefined') return null;
  leafletMap = L.map('map2d', { center: [61.82, 130.15], zoom: 8, zoomControl: true });
  const cfg = BASEMAPS[CURRENT_BASEMAP] || BASEMAPS.topo;
  leafletTileLayer = L.tileLayer(cfg.tiles[0], {
    attribution: cfg.attribution,
    maxZoom: 18
  }).addTo(leafletMap);
  leafletLayers = {
    demand: L.layerGroup().addTo(leafletMap),
    arcs: L.layerGroup().addTo(leafletMap),
    nodes: L.layerGroup().addTo(leafletMap),
    stations: L.layerGroup().addTo(leafletMap)
  };
  return leafletMap;
}

function renderLeafletMap() {
  if (!STATE) return;
  const map = ensureLeaflet();
  if (!map || !leafletLayers) {
    renderSvgFallbackMap();
    return;
  }
  updateMapModeUi();
  leafletLayers.demand.clearLayers();
  leafletLayers.arcs.clearLayers();
  leafletLayers.nodes.clearLayers();
  leafletLayers.stations.clearLayers();

  const showHex = document.getElementById('chkHex').checked;
  const showArcs = document.getElementById('chkArcs').checked;
  const showStations = document.getElementById('chkStations').checked;
  const showNodes = document.getElementById('chkNodes').checked;
  const arcs = getVisibleArcs();
  const boundsPts = [];

  if (showHex) {
    (STATE.demand || []).forEach(d => {
      const kg = Number(d.total_kg || 0);
      const col = heatColor(kg);
      L.circle([d.lat, d.lon], {
        radius: 2200 + Math.sqrt(Math.max(1, kg)) * 950,
        color: col,
        weight: 1,
        opacity: 0.45,
        fillColor: col,
        fillOpacity: 0.22
      }).bindTooltip(`<b>Спрос: ${d.settlement_name}</b><br/>Масса: <b>${kg.toFixed(1)} кг</b><br/>Статус: ${d.service_status}`)
        .addTo(leafletLayers.demand);
    });
  }

  if (showArcs) {
    arcs.forEach((a, idx) => {
      const isOffline = a.link_state === 'BLIND_OFFLINE';
      const col = isOffline ? '#f59e0b' : (a.uses_charger ? '#38bdf8' : '#10b981');
      const bend = (idx % 2 === 0 ? 1 : -1) * 0.14;
      const pts = curvedArcLatLngs(a.start_lat, a.start_lon, a.end_lat, a.end_lon, bend);
      L.polyline(pts, {
        color: col,
        weight: ROUTE_VIEW === 'single' ? 5.0 : (ROUTE_VIEW === 'pilot' ? 4.5 : 3.0),
        opacity: 0.9,
        dashArray: isOffline ? '8 6' : null
      }).bindTooltip(
        `<b>${a.pilot_label || a.route_id}</b> (класс ${a.uav_class})<br/>${a.from_id} → ${a.to_id}<br/>${a.leg_dist_km} км · <b>${a.link_state}</b> · АКБ ${a.battery_pct_after}%`
      ).bindPopup(
        `<b>Рейс ${a.route_id}</b> (${a.uav_class})<br/>Плечо: ${a.from_id} → ${a.to_id}<br/>Дистанция: ${a.leg_dist_km} км<br/>Груз на борту: ${a.cargo_onboard_kg} кг<br/>АКБ после плеча: ${a.battery_pct_after}%<br/>Связь: <b>${a.link_state}</b>`
      ).addTo(leafletLayers.arcs);
    });
  }

  if (showNodes) {
    (STATE.demand || []).forEach(d => {
      boundsPts.push([d.lat, d.lon]);
      const col = d.service_status === 'SERVED' ? '#10b981' : (d.service_status === 'GROUND_ONLY' ? '#64748b' : '#ef4444');
      const r = Math.min(11, Math.max(5, 4 + Math.sqrt(Math.max(100, d.population || 500)) * 0.06));
      L.circleMarker([d.lat, d.lon], {
        radius: r,
        color: '#0f172a',
        weight: 1.5,
        fillColor: col,
        fillOpacity: 0.92
      }).bindTooltip(`<b>${d.settlement_name}</b> (${d.district})<br/>${d.service_status} · ${d.total_kg} кг`)
        .bindPopup(
          `<b>${d.settlement_name}</b> (${d.district})<br/>Доступ: ${d.access_type} · LTE: ${d.has_lte ? 'Да' : 'Нет'}<br/>Спрос: <b>${d.total_kg} кг</b><br/>Статус: <b>${d.service_status}</b><br/><small>${d.decision_reason}</small>`
        ).addTo(leafletLayers.nodes);
    });
  }

  if (showStations) {
    (STATE.stations || []).filter(s => s.enabled).forEach(s => {
      boundsPts.push([s.lat, s.lon]);
      const isDepot = s.station_type === 'DEPOT';
      const labelTxt = isDepot ? 'Б' : (s.elrp_rank ? `#${s.elrp_rank}` : 'ЗС');
      const icon = L.divIcon({
        className: isDepot ? 'st-depot' : 'st-charger',
        html: labelTxt,
        iconSize: isDepot ? [24, 24] : [26, 26],
        iconAnchor: isDepot ? [12, 12] : [13, 13]
      });
      L.marker([s.lat, s.lon], { icon })
        .bindTooltip(`<b>${s.name}</b> (${s.station_type})`, { direction: 'top', offset: [0, -10] })
        .bindPopup(
          `<b>${s.name}</b><br/>Тип: ${s.station_type} (${s.mode})<br/>CAPEX: ${(Number(s.capex_rub || 0) / 1e6).toFixed(1)}M ₽ · OPEX: ${(Number(s.opex_month_rub || 0) / 1e3).toFixed(0)}k ₽/мес`
        ).addTo(leafletLayers.stations);
    });
  }

  const sig = `${(STATE.meta || {}).source || ''}_${boundsPts.length}`;
  if (boundsPts.length >= 2 && sig !== lastFitSignature) {
    lastFitSignature = sig;
    map.fitBounds(boundsPts, { padding: [36, 36], maxZoom: 10 });
  }
  setTimeout(() => map.invalidateSize(), 40);
}

function ensureDeck() {
  if (deckgl) return deckgl;
  if (!HAS_WEBGL || typeof deck === 'undefined') {
    return null;
  }
  try {
    deckgl = new deck.DeckGL({
      container: 'map3d',
      mapStyle: makeRasterMapStyle(CURRENT_BASEMAP),
      initialViewState: { longitude: 130.05, latitude: 61.82, zoom: 7.6, pitch: 42, bearing: 10 },
      controller: true,
      getTooltip: ({object, layer}) => {
        if (!object) return null;
        if (layer.id === 'hexbin') {
          const pts = object.points || [];
          const sumKg = pts.reduce((a, p) => a + (p.source ? p.source.total_kg : p.total_kg || 0), 0);
          return {html: `<b>Кластер спроса (Hexbin)</b><br/>Заказов: ${pts.length}<br/>Суммарный спрос: <b>${sumKg.toFixed(1)} кг</b>`};
        }
        if (layer.id === 'arcs') {
          return {html: `<b>${object.pilot_label || object.route_id}</b> (класс ${object.uav_class})<br/>${object.from_id} → ${object.to_id}<br/>${object.leg_dist_km} км · <b>${object.link_state}</b> · АКБ ${object.battery_pct_after}%`};
        }
        if (layer.id === 'stations') {
          return {html: `<b>${object.name}</b><br/>Тип: ${object.station_type} (${object.mode})<br/>CAPEX: ${(object.capex_rub/1e6).toFixed(1)}M ₽`};
        }
        if (layer.id === 'nodes') {
          return {html: `<b>${object.settlement_name}</b> (${object.district})<br/>Статус: <b>${object.service_status}</b> · ${object.total_kg} кг<br/>${object.decision_reason}`};
        }
        return null;
      }
    });
  } catch (err) {
    deckgl = null;
    MAP_MODE = '2d';
    updateMapModeUi('2D Leaflet (WebGL ошибка)');
  }
  return deckgl;
}

function renderDeck3dMap() {
  if (!STATE) return;
  const gl = ensureDeck();
  if (!gl) {
    MAP_MODE = '2d';
    updateMapModeUi();
    renderLeafletMap();
    return;
  }
  updateMapModeUi();
  const showHex = document.getElementById('chkHex').checked;
  const showArcs = document.getElementById('chkArcs').checked;
  const showStations = document.getElementById('chkStations').checked;
  const showNodes = document.getElementById('chkNodes').checked;
  const arcs = getVisibleArcs();
  const layers = [];

  if (showHex) {
    layers.push(new deck.HexagonLayer({
      id: 'hexbin',
      data: STATE.demand,
      pickable: true,
      extruded: true,
      radius: 6500,
      coverage: 0.82,
      elevationScale: 38,
      opacity: 0.72,
      getPosition: d => [d.lon, d.lat],
      getColorWeight: d => d.total_kg,
      getElevationWeight: d => d.total_kg,
      colorAggregation: 'SUM',
      elevationAggregation: 'SUM',
      colorRange: [[18,147,154],[93,187,159],[245,208,97],[242,142,43],[225,87,89],[176,23,41]]
    }));
  }
  if (showArcs) {
    layers.push(new deck.ArcLayer({
      id: 'arcs',
      data: arcs,
      pickable: true,
      getHeight: 0.45,
      getWidth: d => ROUTE_VIEW === 'single' ? 7 : (ROUTE_VIEW === 'pilot' ? 6 : 3.8),
      getSourcePosition: d => [d.start_lon, d.start_lat],
      getTargetPosition: d => [d.end_lon, d.end_lat],
      getSourceColor: d => d.link_state === 'BLIND_OFFLINE' ? [217,119,6,245] : [5,150,105,245],
      getTargetColor: d => d.link_state === 'BLIND_OFFLINE' ? [245,158,11,245] : (d.uses_charger ? [2,132,199,245] : [16,185,129,245])
    }));
  }
  if (showNodes) {
    layers.push(new deck.ScatterplotLayer({
      id: 'nodes',
      data: STATE.demand,
      pickable: true,
      stroked: true,
      lineWidthMinPixels: 1.5,
      getLineColor: [15,23,42,220],
      radiusMinPixels: 5,
      radiusMaxPixels: 14,
      getPosition: d => [d.lon, d.lat],
      getRadius: d => Math.max(1500, Math.sqrt(Math.max(100, d.population || 100)) * 45),
      getFillColor: d => d.service_status === 'SERVED' ? [16,185,129,235] : [100,116,139,210]
    }));
  }
  if (showStations) {
    layers.push(new deck.ScatterplotLayer({
      id: 'stations',
      data: STATE.stations.filter(s => s.enabled),
      pickable: true,
      radiusMinPixels: 9,
      radiusMaxPixels: 18,
      getPosition: d => [d.lon, d.lat],
      getRadius: d => d.station_type === 'DEPOT' ? 5000 : 4000,
      getFillColor: d => d.station_type === 'DEPOT' ? [56,189,248,255] : [244,63,94,255],
      lineWidthMinPixels: 2,
      stroked: true,
      getLineColor: [255,255,255,230]
    }));
  }
  gl.setProps({layers});
}

function renderMap() {
  if (!STATE) return;
  if (MAP_MODE === '3d') {
    renderDeck3dMap();
  } else {
    renderLeafletMap();
  }
}

function renderTables() {
  if (!STATE) return;
  const rRows = STATE.routes.map(r => `
    <tr>
      <td><b>${r.route_id}</b> (${r.uav_class})</td>
      <td>${r.depot_id}</td>
      <td>${r.stops_sequence}</td>
      <td>${r.total_dist_km} км</td>
      <td>${r.charges_count}</td>
      <td>${r.min_battery_pct}%</td>
      <td><b>${r.cost_per_kg_rub} ₽</b></td>
      <td>${r.net_benefit_rub.toLocaleString('ru-RU')} ₽</td>
      <td><span class="badge ${r.fpl_status==='READY'?'b-ok':'b-bad'}">${r.fpl_status}</span></td>
    </tr>`).join('');
  document.getElementById('routesTable').innerHTML = `<table><thead><tr>
    <th>Рейс</th><th>База</th><th>Последовательность</th><th>Дист.</th><th>ЗС</th><th>Мин АКБ</th><th>₽/кг</th><th>Выгода</th><th>ФПЛ / ЭРА</th>
  </tr></thead><tbody>${rRows || '<tr><td colspan="9">Нет выполнимых рейсов при текущих ограничениях</td></tr>'}</tbody></table>`;

  const dRows = STATE.decisions.map(d => {
    const cls = d.status === 'SERVED' ? 'b-ok' : (d.status === 'GROUND_ONLY' ? 'b-warn' : 'b-bad');
    return `<tr>
      <td>${d.order_id}</td><td>${d.node_id}</td><td>${d.category || '—'}</td>
      <td>${d.weight_kg} / ${d.backhaul_kg} кг</td>
      <td><span class="badge ${cls}">${d.status}</span></td>
      <td>${d.route_id || '—'}</td>
      <td>${Number(d.cost_per_kg_rub || 0).toFixed(0)} ₽/кг</td>
      <td>${d.decision_reason}</td>
    </tr>`;
  }).join('');
  document.getElementById('decisionsTable').innerHTML = `<table><thead><tr>
    <th>Заказ</th><th>НП</th><th>Категория</th><th>Туда / Обратно</th><th>Статус</th><th>Рейс</th><th>Тариф</th><th>Объяснение алгоритма</th>
  </tr></thead><tbody>${dRows}</tbody></table>`;
}

function renderOfflineDrawer() {
  if (!STATE) return;
  const sim = STATE.offline_simulation;
  const rows = (sim.events || []).map(e => `
    <tr>
      <td>${e.t_min} м</td><td><b>${e.node_id}</b></td>
      <td><span class="badge ${e.link_state==='BLIND_OFFLINE'?'b-warn':'b-ok'}">${e.link_state}</span></td>
      <td><code>${e.sha256_packet}</code></td><td>${e.action}</td>
    </tr>`).join('');
  document.getElementById('offlineDrawer').innerHTML = `
    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
      <b style="color:#f59e0b;">Store-and-Forward: рейс ${sim.route_id || '—'} (${sim.blind_stops || 0} слепых участков)</b>
      <button class="btn-sec" style="flex:0; padding:2px 8px;" onclick="document.getElementById('offlineDrawer').classList.remove('open')">×</button>
    </div>
    <table><thead><tr><th>t</th><th>Точка</th><th>Связь</th><th>SHA-256</th><th>Действие Edge-агента</th></tr></thead><tbody>${rows}</tbody></table>`;
}

function renderElrpDrawer(elrp) {
  const rec = (elrp.recommended_stations || []).map(s => `#${s.rank} <b>${s.name}</b>`).join(', ');
  const hist = elrp.selection_history || [];
  const histRows = hist.map(h => {
    const mg = h.marginal_weekly_gain_rub || 0;
    let deltaCell = '—';
    if (h.k > 0) {
      const sign = mg >= 0 ? '+' : '';
      const cls = mg > 0 ? 'color:#34d399;' : 'color:#94a3b8;';
      deltaCell = `<span style="${cls}">${sign}${(mg / 1000).toFixed(1)}k ₽</span>`;
    }
    let statusCell = `${h.capex_mln_rub}M / ниже OPEX`;
    if (h.k === 0) {
      statusCell = '0M / старт без ЗС';
    } else if (h.incremental_payback_months != null) {
      statusCell = `${h.capex_mln_rub}M / ${h.incremental_payback_months} мес`;
    } else if (mg <= 0) {
      statusCell = `${h.capex_mln_rub}M / нет прироста (+0 ₽)`;
    } else if (h.opex_breakeven_scale_x != null) {
      statusCell = `${h.capex_mln_rub}M / выгодно от ${h.opex_breakeven_scale_x}×`;
    }
    return `
    <tr>
      <td>${h.k}</td>
      <td>${h.added_name}</td>
      <td>${(h.weighted_net_benefit_rub / 1000).toFixed(1)}k ₽</td>
      <td>${deltaCell}</td>
      <td>${h.weighted_served_pct.toFixed(1)}%</td>
      <td>${statusCell}</td>
    </tr>`;
  }).join('');

  const optRow = hist.find(h => h.k === elrp.recommended_k);
  const investK = elrp.invest_now_k || 0;
  let summaryLine = '';
  if (investK === 0 && (elrp.recommended_k || 0) > 0) {
    summaryLine = `<div style="margin-top:6px; font-size:11px; color:#cbd5e1; line-height:1.35;">
      <b>Вывод (1× спрос):</b> старт на чистом софте (K=0, CAPEX 0M); точки ${rec} перекрывают OPEX от <b>${optRow?.opex_breakeven_scale_x ?? '—'}×</b> спроса (общ. окуп. сети: ${optRow?.cum_payback_months ?? '—'} мес).
    </div>`;
  } else if (investK > 0) {
    summaryLine = `<div style="margin-top:6px; font-size:11px; color:#34d399; line-height:1.35;">
      <b>Вывод:</b> выгодно строить K=${investK} (${rec}) — инкрементальный эффект перекрывает OPEX.
    </div>`;
  }

  const drawer = document.getElementById('elrpDrawer');
  drawer.innerHTML = `
    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
      <b style="color:#fda4af;">ELRP Оптимум (K* = ${elrp.recommended_k}): ${rec || '—'}</b>
      <button class="btn-sec" style="flex:0; padding:2px 8px;" onclick="document.getElementById('elrpDrawer').classList.remove('open')">×</button>
    </div>
    <table><thead><tr><th>K</th><th>Станция</th><th>Выгода/нед</th><th>Δ от ЗС/нед</th><th>Охват</th><th>CAPEX / Инкрем. статус</th></tr></thead><tbody>${histRows}</tbody></table>${summaryLine}`;
  drawer.classList.add('open');
}

async function runSolve() {
  const btn = document.getElementById('runBtn');
  btn.disabled = true;
  btn.textContent = 'Считаю ALNS...';
  setStatus('Выполняется расчёт маршрутов...');
  try {
    const srcSel = document.getElementById('srcSelect');
    const chSel = document.getElementById('chargerSelect');
    if (srcSel.value === 'uploaded_csv' && !UPLOADED_CSV_TEXT) {
      srcSel.value = 'builtin_pilot';
    }
    const src = srcSel.value;
    let chVal = chSel.value;
    const useCustom = chVal === 'elrp_live' && CUSTOM_ELRP_STATIONS && CUSTOM_ELRP_STATIONS.length > 0;
    if (chVal === 'elrp_live' && !useCustom) {
      chSel.value = '3';
      document.getElementById('optElrpLive').style.display = 'none';
      chVal = '3';
    }
    const parsedChargers = parseInt(chVal, 10);
    const numChargers = useCustom ? CUSTOM_ELRP_STATIONS.length : (Number.isFinite(parsedChargers) ? parsedChargers : 3);
    const payload = {
      source: src,
      week: document.getElementById('weekSelect').value || null,
      csv_text: src === 'uploaded_csv' ? UPLOADED_CSV_TEXT : null,
      season_mode: document.getElementById('seasonSelect').value,
      temp_c: parseFloat(document.getElementById('tempSlider').value),
      num_chargers: numChargers,
      custom_stations: useCustom ? CUSTOM_ELRP_STATIONS : null,
      fleet_mode: document.getElementById('fleetSelect').value,
      depots_mode: document.getElementById('depotsSelect').value,
      era_mode: document.getElementById('eraSelect').value,
      iterations: 80
    };
    const resp = await fetch('/api/solve', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)
    });
    const data = await resp.json();
    if (!resp.ok || data.error) {
      throw new Error(data.error || `HTTP ${resp.status}`);
    }
    STATE = data;
    const k = STATE.kpis;
    document.getElementById('kCost').textContent = k.cost_per_kg ? `${k.cost_per_kg.toFixed(0)} ₽` : '—';
    const marginPct = k.gross_value_rub > 0 ? (k.net_benefit_rub / k.gross_value_rub * 100.0) : 0.0;
    document.getElementById('kNet').textContent = `${(k.net_benefit_rub/1000).toFixed(1)}k ₽ (${marginPct.toFixed(0)}%)`;
    document.getElementById('kServed').textContent = `${k.served_orders_pct.toFixed(1)}% (${k.served_orders}/${k.total_orders})`;
    document.getElementById('kFeas').textContent = `${k.energy_feasible_pct.toFixed(0)}%`;
    document.getElementById('kRoutes').textContent = `${k.total_routes} / ${k.total_charges}`;
    document.getElementById('kTime').textContent = `${k.runtime_ms.toFixed(0)} мс`;
    document.getElementById('kFeas').className = k.energy_feasible_pct >= 99.9 ? 'v' : 'v warn';
    setStatus(`Расчёт готов (${k.total_routes} рейсов, ${k.runtime_ms.toFixed(0)} мс)`);
    renderMap();
    renderTables();
    renderOfflineDrawer();
  } catch (err) {
    setStatus(`Ошибка: ${err.message}`, true);
    console.error(err);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Пересчитать ALNS';
  }
}

async function runElrpPlacement() {
  const btn = document.getElementById('elrpBtn');
  btn.disabled = true;
  btn.textContent = 'Ищу оптимальные вышки (ELRP)...';
  setStatus('ELRP перебирает LTE-кандидаты (-10°C / -20°C)...');
  try {
    const src = document.getElementById('srcSelect').value;
    const payload = {
      source: src,
      week: document.getElementById('weekSelect').value || null,
      csv_text: src === 'uploaded_csv' ? UPLOADED_CSV_TEXT : null,
      fleet_mode: document.getElementById('fleetSelect').value,
      depots_mode: document.getElementById('depotsSelect').value,
      max_stations: 3,
      top_m: 6,
      search_iterations: 25,
      verify_iterations: 50
    };
    const resp = await fetch('/api/elrp', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)
    });
    const elrp = await resp.json();
    if (!resp.ok || elrp.error) {
      throw new Error(elrp.error || `HTTP ${resp.status}`);
    }
    CUSTOM_ELRP_STATIONS = elrp.recommended_stations || [];
    const opt = document.getElementById('optElrpLive');
    opt.style.display = 'block';
    opt.textContent = `${CUSTOM_ELRP_STATIONS.length} ELRP-станции (${CUSTOM_ELRP_STATIONS.map(s => s.name).join(', ')})`;
    document.getElementById('chargerSelect').value = 'elrp_live';
    renderElrpDrawer(elrp);
    await runSolve();
  } catch (err) {
    setStatus(`Ошибка ELRP: ${err.message}`, true);
    console.error(err);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Подобрать вышки (ELRP) по этим данным';
  }
}

function clearCustomElrp() {
  CUSTOM_ELRP_STATIONS = null;
  document.getElementById('optElrpLive').style.display = 'none';
  if (document.getElementById('chargerSelect').value === 'elrp_live') {
    document.getElementById('chargerSelect').value = '3';
  }
  document.getElementById('elrpDrawer').classList.remove('open');
}

function downloadCsv(filename, text) {
  const blob = new Blob([text], {type: 'text/csv;charset=utf-8;'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
}

document.getElementById('seasonSelect').addEventListener('change', e => {
  const map = {summer: 15, offseason_ice_drift: -10, winter_cold: -20};
  const v = map[e.target.value] ?? -10;
  document.getElementById('tempSlider').value = v;
  document.getElementById('tempLabel').textContent = `${v} °C`;
});
document.getElementById('tempSlider').addEventListener('input', e => {
  document.getElementById('tempLabel').textContent = `${e.target.value} °C`;
});
document.getElementById('srcSelect').addEventListener('change', e => {
  document.getElementById('weekSelect').style.display = e.target.value === 'sample_team_csv' ? 'block' : 'none';
  clearCustomElrp();
});
document.getElementById('csvUpload').addEventListener('change', async e => {
  const f = e.target.files[0];
  if (!f) return;
  UPLOADED_CSV_TEXT = await f.text();
  document.getElementById('srcSelect').value = 'uploaded_csv';
  document.getElementById('weekSelect').style.display = 'none';
  clearCustomElrp();
  document.getElementById('csvStatus').textContent = `Загружен: ${f.name} (${UPLOADED_CSV_TEXT.length} Б)`;
  runSolve();
});
document.getElementById('runBtn').addEventListener('click', runSolve);
document.getElementById('elrpBtn').addEventListener('click', runElrpPlacement);
['chkHex','chkArcs','chkStations','chkNodes'].forEach(id => document.getElementById(id).addEventListener('change', renderMap));
function setRouteView(mode) {
  ROUTE_VIEW = mode;
  document.getElementById('btnAll').classList.toggle('active', mode === 'all');
  document.getElementById('btnPilot').classList.toggle('active', mode === 'pilot');
  document.getElementById('btnSingle').classList.toggle('active', mode === 'single');
  renderMap();
}
document.getElementById('btnAll').addEventListener('click', () => setRouteView('all'));
document.getElementById('btnPilot').addEventListener('click', () => setRouteView('pilot'));
document.getElementById('btnSingle').addEventListener('click', () => setRouteView('single'));
document.getElementById('btnOffline').addEventListener('click', () => {
  document.getElementById('offlineDrawer').classList.toggle('open');
});
document.getElementById('btnMode2d').addEventListener('click', () => {
  MAP_MODE = '2d';
  updateMapModeUi();
  renderMap();
});
document.getElementById('btnMode3d').addEventListener('click', () => {
  if (!HAS_WEBGL || typeof deck === 'undefined') {
    updateMapModeUi('WebGL отключён → работаем в 2D');
    return;
  }
  MAP_MODE = '3d';
  updateMapModeUi();
  renderMap();
});
document.getElementById('basemapSelect').addEventListener('change', e => {
  applyBasemap(e.target.value);
});
document.getElementById('dlRoutes').addEventListener('click', () => STATE && downloadCsv('routes_executed.csv', STATE.csv_exports.routes_csv));
document.getElementById('dlDecisions').addEventListener('click', () => STATE && downloadCsv('order_decisions.csv', STATE.csv_exports.decisions_csv));

document.querySelectorAll('.tab').forEach(btn => btn.addEventListener('click', () => {
  document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
  document.querySelectorAll('.pane').forEach(p => p.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById(btn.dataset.pane).classList.add('active');
  if (btn.dataset.pane === 'paneMap' && leafletMap && MAP_MODE === '2d') {
    setTimeout(() => leafletMap.invalidateSize(), 50);
  }
}));
document.getElementById('chartSelect').addEventListener('change', e => {
  document.getElementById('chartFrame').src = `/charts/${e.target.value}`;
});

(async function init() {
  const srcSel = document.getElementById('srcSelect');
  const chSel = document.getElementById('chargerSelect');
  if (chSel.value === 'elrp_live' && !CUSTOM_ELRP_STATIONS) {
    chSel.value = '3';
    document.getElementById('optElrpLive').style.display = 'none';
  }
  if (srcSel.value === 'uploaded_csv' && !UPLOADED_CSV_TEXT) {
    srcSel.value = 'builtin_pilot';
  }
  const bmSel = document.getElementById('basemapSelect');
  if (bmSel && BASEMAPS[bmSel.value]) {
    CURRENT_BASEMAP = bmSel.value;
  }
  updateMapModeUi();
  const meta = await (await fetch('/api/meta')).json();
  const wSel = document.getElementById('weekSelect');
  (meta.sample_weeks || []).forEach(w => {
    const o = document.createElement('option'); o.value = w.week; o.textContent = w.label; wSel.appendChild(o);
  });
  const cSel = document.getElementById('chartSelect');
  (meta.charts || []).forEach((c, idx) => {
    const o = document.createElement('option'); o.value = c.filename; o.textContent = c.title; cSel.appendChild(o);
    if (idx === 0) document.getElementById('chartFrame').src = `/charts/${c.filename}`;
  });
  runSolve();
})();
</script>
</body>
</html>"""


class DemoRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler serving the live interactive AirBridge Ops demo and JSON API."""

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_bytes(self, code: int, content_type: str, data: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, code: int, obj: Any) -> None:
        raw = json.dumps(_sanitize_json(obj), ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send_bytes(code, "application/json; charset=utf-8", raw)

    def _serve_safe_file(self, base_dir: Path, rel_name: str) -> None:
        clean_name = Path(unquote(rel_name)).name
        target = (base_dir / clean_name).resolve()
        if not target.is_file() or target.parent != base_dir.resolve():
            self._send_json(404, {"error": f"File not found: {clean_name}"})
            return
        ctype, _ = mimetypes.guess_type(str(target))
        self._send_bytes(200, ctype or "application/octet-stream", target.read_bytes())

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in {"/", "/index.html"}:
            self._send_bytes(200, "text/html; charset=utf-8", _render_demo_html().encode("utf-8"))
        elif path == "/api/meta":
            self._send_json(200, get_demo_meta())
        elif path.startswith("/charts/"):
            self._serve_safe_file(CHARTS_DIR, path[len("/charts/") :])
        elif path.startswith("/kepler/"):
            self._serve_safe_file(KEPLER_DIR, path[len("/kepler/") :])
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path not in {"/api/solve", "/api/elrp"}:
            self._send_json(404, {"error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8"))
            if path == "/api/elrp":
                res = run_elrp_demo_request(payload)
            else:
                res = solve_demo_request(payload)
            self._send_json(200, res)
        except Exception as exc:
            self._send_json(400, {"error": str(exc)})


def start_demo_server(host: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    """Create and return a configured ThreadingHTTPServer for AirBridge Ops."""
    return ThreadingHTTPServer((host, port), DemoRequestHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AirBridge Ops interactive web demo")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    server = start_demo_server(host=args.host, port=args.port)
    print(f"AirBridge Ops Live Demo running at http://{args.host}:{args.port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping AirBridge Ops demo server.")
        server.server_close()


if __name__ == "__main__":
    main()
