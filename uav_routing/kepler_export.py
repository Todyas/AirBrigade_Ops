"""Kepler.gl dataset bundle and standalone 3D Deck.gl/MapLibre map exporter for Sakha (Yakutia)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .charger_placement import _make_swap_charger
from .models import ProblemInstance, RoutePlan, SolverResult
from .physics import GeoCache
from .solver_alns import ALNSSolver
from .synthetic_data import generate_yakutia_instance

DEFAULT_KEPLER_DIR = Path("reports/kepler")
DEFAULT_ELRP_JSON = Path("reports/charger_placement_results.json")

_CAPEX_PER_STATION_RUB = 4_000_000
_OPEX_PER_STATION_MONTH_RUB = 150_000


def _build_demand_df(inst: ProblemInstance, res: SolverResult) -> pd.DataFrame:
    """Build Hexbin-ready per-settlement demand & service outcome table."""
    dec_by_node = {d.node_id: d for d in res.decisions}
    rows: list[dict[str, Any]] = []
    for o in inst.orders:
        node = inst.nodes[o.node_id]
        dec = dec_by_node[o.order_id] if o.order_id in dec_by_node else None
        if dec is None:
            for d in res.decisions:
                if d.order_id == o.order_id:
                    dec = d
                    break
        rows.append(
            {
                "order_id": o.order_id,
                "node_id": node.node_id,
                "settlement_name": node.name,
                "district": node.district,
                "lat": round(node.lat, 6),
                "lon": round(node.lon, 6),
                "population": node.population,
                "children": node.children,
                "access_type": node.access_type,
                "has_lte": node.has_lte,
                "category": o.category,
                "priority": o.priority,
                "delivery_kg": round(o.delivery_kg, 2),
                "backhaul_kg": round(o.backhaul_kg, 2),
                "total_kg": round(o.total_mass_kg, 2),
                "alt_value_rub": round(o.effective_value_rub(True), 2),
                "service_status": dec.status if dec else "UNKNOWN",
                "route_id": dec.route_id if (dec and dec.route_id) else "",
                "cost_per_kg_rub": round(dec.cost_per_kg_rub, 2) if dec else 0.0,
                "decision_reason": dec.decision_reason if dec else "",
            }
        )
    return pd.DataFrame(rows)


def _routes_to_arcs_df(
    routes: list[RoutePlan],
    inst: ProblemInstance,
    pilot_labels: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Flatten RoutePlan stops into Kepler.gl Arc/Line segments."""
    rows: list[dict[str, Any]] = []
    for r in routes:
        pilot_tag = pilot_labels.get(r.route_id, "") if pilot_labels else ""
        for idx in range(len(r.stops) - 1):
            s0 = r.stops[idx]
            s1 = r.stops[idx + 1]
            rows.append(
                {
                    "route_id": r.route_id,
                    "pilot_label": pilot_tag,
                    "depot_id": r.depot_id,
                    "uav_class": r.uav_class,
                    "leg_idx": idx + 1,
                    "from_id": s0.node_id,
                    "to_id": s1.node_id,
                    "from_type": s0.node_type,
                    "to_type": s1.node_type,
                    "start_lat": round(s0.lat, 6),
                    "start_lon": round(s0.lon, 6),
                    "end_lat": round(s1.lat, 6),
                    "end_lon": round(s1.lon, 6),
                    "leg_dist_km": round(s1.leg_dist_km, 2),
                    "leg_flight_min": round(s1.leg_flight_min, 2),
                    "leg_energy_kwh": round(s1.leg_energy_kwh, 4),
                    "cargo_onboard_kg": round(s0.cargo_onboard_kg, 2),
                    "battery_pct_after": round(s1.battery_pct_after, 2),
                    "link_state": s1.link_state,
                    "uses_charger": int(r.charges_count > 0),
                    "charges_count": r.charges_count,
                    "route_total_km": round(r.total_dist_km, 2),
                    "route_cost_per_kg_rub": round(r.cost_per_kg_rub, 2),
                    "route_net_benefit_rub": round(r.net_benefit_rub, 2),
                    "fpl_status": r.fpl_status,
                }
            )
    return pd.DataFrame(rows)


def _build_stations_df(
    inst: ProblemInstance,
    elrp_ranks: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Export depots and swap/fast-charging hubs with CAPEX/OPEX and ELRP rank metadata."""
    ranks = elrp_ranks or {}
    rows: list[dict[str, Any]] = []
    for d in inst.depots.values():
        rows.append(
            {
                "station_id": d.node_id,
                "name": d.name,
                "station_type": "DEPOT",
                "mode": "base_hub",
                "lat": round(d.lat, 6),
                "lon": round(d.lon, 6),
                "enabled": True,
                "turnaround_min": 15.0,
                "capex_rub": 0,
                "opex_rub_month": 0,
                "has_lte_sync": d.has_lte,
                "elrp_rank": 0,
                "selected_by": "DEPOT",
            }
        )
    for ch in inst.chargers.values():
        rank = ranks.get(ch.node_id, 0)
        rows.append(
            {
                "station_id": ch.node_id,
                "name": ch.name,
                "station_type": "CHARGER",
                "mode": ch.mode,
                "lat": round(ch.lat, 6),
                "lon": round(ch.lon, 6),
                "enabled": ch.enabled,
                "turnaround_min": ch.turnaround_min,
                "capex_rub": _CAPEX_PER_STATION_RUB if ch.enabled else 0,
                "opex_rub_month": _OPEX_PER_STATION_MONTH_RUB if ch.enabled else 0,
                "has_lte_sync": ch.has_lte_sync,
                "elrp_rank": rank,
                "selected_by": "ELRP_OPTIMIZER" if rank > 0 else "PRESET",
            }
        )
    return pd.DataFrame(rows)


def _select_pilot_3routes(
    routes: list[RoutePlan],
    inst: ProblemInstance | None = None,
) -> tuple[list[RoutePlan], dict[str, str]]:
    """Select 3 showcase routes from the actual ALNS output for checkpoint & pilot plan."""
    selected: list[RoutePlan] = []
    labels: dict[str, str] = {}

    med_route = next((r for r in routes if r.depot_id == "POKROVSK"), None)
    if med_route is not None:
        selected.append(med_route)
        labels[med_route.route_id] = "1. Медкольцо ЦРБ (Покровск -> 4 села)"

    crossing_route = next(
        (r for r in routes if "NIZHNY_BESTYAKH" in [s.node_id for s in r.stops] and r.charges_count == 0),
        None,
    )
    if crossing_route is not None and crossing_route not in selected:
        selected.append(crossing_route)
        labels[crossing_route.route_id] = "2. Переправа WB/Сбер (Якутск -> НБ -> Майя)"

    charger_route = next((r for r in routes if r.charges_count > 0), None)
    if charger_route is not None and charger_route not in selected:
        selected.append(charger_route)
        used_ch_ids = sorted({s.node_id for s in charger_route.stops if s.node_type == "CHARGER"})
        if inst is not None and used_ch_ids:
            ch_names = ", ".join(inst.chargers[cid].name.replace(" (Swap)", "") for cid in used_ch_ids if cid in inst.chargers)
        else:
            ch_names = ", ".join(used_ch_ids) or "Swap-ЗС"
        labels[charger_route.route_id] = f"3. Дальнее Заречье со Swap-зарядкой ({ch_names})"

    for r in routes:
        if len(selected) >= 3:
            break
        if r not in selected:
            selected.append(r)
            labels[r.route_id] = f"{len(selected)}. Пилотный маршрут {r.route_id}"

    return selected, labels


def _build_kepler_config() -> dict[str, Any]:
    """Return valid Kepler.gl v1 config for Hexbin demand + Route arcs + Stations."""
    return {
        "version": "v1",
        "config": {
            "visState": {
                "filters": [],
                "layers": [
                    {
                        "id": "demand_hexbin",
                        "type": "hexagon",
                        "config": {
                            "dataId": "sakha_demand",
                            "label": "Demand Hexbin (kg)",
                            "color": [255, 153, 31],
                            "columns": {"lat": "lat", "lng": "lon"},
                            "isVisible": True,
                            "visConfig": {
                                "opacity": 0.72,
                                "worldUnitSize": 10,
                                "resolution": 8,
                                "colorRange": {
                                    "name": "Uber Viz Sequential 6",
                                    "type": "sequential",
                                    "category": "Uber",
                                    "colors": ["#12939A", "#5DBB9F", "#F5D061", "#F28E2B", "#E15759", "#B01729"],
                                },
                                "coverage": 0.88,
                                "enable3d": True,
                                "sizeRange": [0, 600],
                                "elevationScale": 18,
                                "colorAggregation": "sum",
                                "sizeAggregation": "sum",
                            },
                            "colorField": {"name": "total_kg", "type": "real"},
                            "sizeField": {"name": "total_kg", "type": "real"},
                        },
                    },
                    {
                        "id": "routes_arcs",
                        "type": "arc",
                        "config": {
                            "dataId": "sakha_routes",
                            "label": "ALNS UAV Routes",
                            "color": [16, 185, 129],
                            "columns": {
                                "lat0": "start_lat",
                                "lng0": "start_lon",
                                "lat1": "end_lat",
                                "lng1": "end_lon",
                            },
                            "isVisible": True,
                            "visConfig": {
                                "opacity": 0.9,
                                "thickness": 3.5,
                                "colorRange": {
                                    "name": "Global Warming",
                                    "type": "sequential",
                                    "category": "Uber",
                                    "colors": ["#10B981", "#38BDF8", "#F59E0B"],
                                },
                                "targetColor": [56, 189, 248],
                            },
                        },
                    },
                    {
                        "id": "stations_points",
                        "type": "point",
                        "config": {
                            "dataId": "sakha_stations",
                            "label": "Depots & Swap Chargers",
                            "color": [244, 63, 94],
                            "columns": {"lat": "lat", "lng": "lon"},
                            "isVisible": True,
                            "visConfig": {
                                "radius": 18,
                                "fixedRadius": False,
                                "opacity": 0.95,
                                "outline": True,
                                "thickness": 2,
                                "colorRange": {
                                    "name": "Custom",
                                    "type": "qualitative",
                                    "category": "Uber",
                                    "colors": ["#38BDF8", "#F43F5E"],
                                },
                            },
                            "colorField": {"name": "station_type", "type": "string"},
                        },
                    },
                ],
                "interactionConfig": {
                    "tooltip": {
                        "fieldsToShow": {
                            "sakha_demand": ["settlement_name", "category", "total_kg", "service_status", "cost_per_kg_rub"],
                            "sakha_routes": ["route_id", "uav_class", "from_id", "to_id", "leg_dist_km", "battery_pct_after", "link_state"],
                            "sakha_stations": ["station_id", "name", "station_type", "mode", "capex_rub"],
                        },
                        "enabled": True,
                    }
                },
            },
            "mapState": {
                "bearing": 12,
                "latitude": 61.85,
                "longitude": 130.1,
                "pitch": 42,
                "zoom": 7.6,
            },
            "mapStyle": {"styleType": "dark"},
        },
    }


def _build_standalone_html(
    demand_df: pd.DataFrame,
    arcs_df: pd.DataFrame,
    pilot3_df: pd.DataFrame,
    stations_df: pd.DataFrame,
    res: SolverResult,
) -> str:
    """Render an interactive standalone Deck.gl + MapLibre GL 3D map (no Mapbox token required)."""
    demand_json = json.dumps(demand_df.to_dict(orient="records"), ensure_ascii=False).replace("</", "<\\/")
    arcs_json = json.dumps(arcs_df.to_dict(orient="records"), ensure_ascii=False).replace("</", "<\\/")
    pilot_json = json.dumps(pilot3_df.to_dict(orient="records"), ensure_ascii=False).replace("</", "<\\/")
    stations_json = json.dumps(stations_df.to_dict(orient="records"), ensure_ascii=False).replace("</", "<\\/")
    m = res.metrics

    return f"""<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="utf-8" />
  <title>AirBridge Ops — Sakha (Yakutia) Kepler/Deck.gl Map</title>
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <script src="https://unpkg.com/deck.gl@8.9.35/dist.min.js"></script>
  <script src="https://unpkg.com/maplibre-gl@3.6.2/dist/maplibre-gl.js"></script>
  <link href="https://unpkg.com/maplibre-gl@3.6.2/dist/maplibre-gl.css" rel="stylesheet" />
  <style>
    * {{ box-sizing: border-box; font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
    html, body, #map {{ margin: 0; padding: 0; width: 100%; height: 100%; background: #0b1120; color: #e2e8f0; overflow: hidden; }}
    .hud {{
      position: absolute; top: 16px; left: 16px; z-index: 10; width: 350px;
      background: rgba(15, 23, 42, 0.90); backdrop-filter: blur(8px);
      border: 1px solid rgba(148, 163, 184, 0.25); border-radius: 12px; padding: 14px 16px;
      box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45);
    }}
    .hud h1 {{ font-size: 15px; margin: 0 0 4px 0; color: #38bdf8; }}
    .hud p {{ font-size: 12px; margin: 0 0 10px 0; color: #94a3b8; }}
    .kpis {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 12px; }}
    .kpi {{ background: rgba(30, 41, 59, 0.85); border-radius: 8px; padding: 7px 9px; }}
    .kpi .val {{ font-size: 15px; font-weight: 700; color: #10b981; }}
    .kpi .lbl {{ font-size: 10.5px; color: #94a3b8; }}
    .controls {{ display: flex; flex-direction: column; gap: 6px; font-size: 12.5px; }}
    .controls label {{ display: flex; align-items: center; gap: 8px; cursor: pointer; }}
    .mode-row {{ display: flex; gap: 6px; margin-top: 8px; }}
    .btn {{
      flex: 1; padding: 6px 8px; border-radius: 7px; border: 1px solid #334155;
      background: #1e293b; color: #cbd5e1; font-size: 11.5px; font-weight: 600; cursor: pointer;
    }}
    .btn.active {{ background: #0284c7; border-color: #38bdf8; color: #ffffff; }}
    .legend {{ margin-top: 10px; padding-top: 8px; border-top: 1px solid rgba(148, 163, 184, 0.2); font-size: 11px; color: #cbd5e1; }}
    .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 5px; }}
  </style>
</head>
<body>
<div id="map"></div>
<div class="hud">
  <h1>AirBridge Ops · Республика Саха (Якутия)</h1>
  <p>3D Hexbin спроса + маршруты ALNS (S+M парк, 3 ЗС, -10°C)</p>
  <div class="kpis">
    <div class="kpi"><div class="val">{m.cost_per_kg:.0f} ₽/кг</div><div class="lbl">Себестоимость ALNS</div></div>
    <div class="kpi"><div class="val">{m.net_benefit_rub/1000:.1f}k ₽</div><div class="lbl">Чистая выгода / нед</div></div>
    <div class="kpi"><div class="val">{m.served_orders_pct:.1f}%</div><div class="lbl">Охват заказов (S+M)</div></div>
    <div class="kpi"><div class="val">{m.energy_feasible_pct:.0f}%</div><div class="lbl">Выполнимость АКБ</div></div>
  </div>
  <div class="controls">
    <label><input type="checkbox" id="chkHex" checked /> Слой 1: Hexbin 3D плотность спроса (кг)</label>
    <label><input type="checkbox" id="chkArcs" checked /> Слой 2: Дуги маршрутов БПЛА (LTE / Offline)</label>
    <label><input type="checkbox" id="chkStations" checked /> Слой 3: Базы (DEPOT) и ЗС (CHARGER)</label>
    <label><input type="checkbox" id="chkNodes" checked /> Слой 4: Точки сёл (зелёные = БПЛА, серые = наземка)</label>
  </div>
  <div class="mode-row">
    <button class="btn active" id="btnAll">Все маршруты ALNS ({len(res.routes)})</button>
    <button class="btn" id="btnPilot">3 маршрута пилота 2027</button>
  </div>
  <div class="legend">
    <div><span class="dot" style="background:#38bdf8"></span>База (DEPOT) &nbsp;<span class="dot" style="background:#f43f5e"></span>Swap/Fast Зарядка (вкл)</div>
    <div><span class="dot" style="background:#10b981"></span>Сегмент в зоне 4G &nbsp;<span class="dot" style="background:#f59e0b"></span>Слепая зона (Store-and-Forward)</div>
  </div>
</div>

<script>
const DEMAND_DATA = {demand_json};
const ARCS_ALL = {arcs_json};
const ARCS_PILOT = {pilot_json};
const STATIONS_DATA = {stations_json};

let showPilotOnly = false;

const deckgl = new deck.DeckGL({{
  container: 'map',
  mapStyle: 'https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json',
  initialViewState: {{
    longitude: 130.15,
    latitude: 61.82,
    zoom: 7.4,
    pitch: 45,
    bearing: 12
  }},
  controller: true,
  getTooltip: ({{object, layer}}) => {{
    if (!object) return null;
    if (layer.id === 'hexbin') {{
      const pts = object.points || [];
      const sumKg = pts.reduce((a, p) => a + (p.source ? p.source.total_kg : p.total_kg || 0), 0);
      return {{html: `<b>Кластер спроса (Hexbin)</b><br/>Сёл в гексагоне: ${{pts.length}}<br/>Суммарный спрос: <b>${{sumKg.toFixed(1)}} кг</b>`}};
    }}
    if (layer.id === 'arcs') {{
      return {{html: `<b>${{object.pilot_label || object.route_id}}</b> (класс ${{object.uav_class}})<br/>${{object.from_id}} → ${{object.to_id}} (${{object.leg_dist_km}} км)<br/>На борту: ${{object.cargo_onboard_kg}} кг · АКБ после: <b>${{object.battery_pct_after}}%</b><br/>Связь: ${{object.link_state}} · Тариф рейса: ${{object.route_cost_per_kg_rub}} ₽/кг`}};
    }}
    if (layer.id === 'stations') {{
      const rankLine = object.elrp_rank > 0 ? `<br/>Выбор алгоритма ELRP: <b>#${{object.elrp_rank}}</b>` : '';
      return {{html: `<b>${{object.name}}</b> [${{object.station_type}}]<br/>Режим: ${{object.mode}} · Вкл: ${{object.enabled}}${{rankLine}}<br/>CAPEX: ${{(object.capex_rub/1e6).toFixed(1)}} млн ₽`}};
    }}
    if (layer.id === 'nodes') {{
      return {{html: `<b>${{object.settlement_name}}</b> (${{object.district}})<br/>Статус: <b>${{object.service_status}}</b> · Груз: ${{object.total_kg}} кг<br/>Причина: ${{object.decision_reason}}`}};
    }}
    return null;
  }}
}});

function renderLayers() {{
  const showHex = document.getElementById('chkHex').checked;
  const showArcs = document.getElementById('chkArcs').checked;
  const showStations = document.getElementById('chkStations').checked;
  const showNodes = document.getElementById('chkNodes').checked;
  const arcsData = showPilotOnly ? ARCS_PILOT : ARCS_ALL;

  const layers = [
    showHex && new deck.HexagonLayer({{
      id: 'hexbin',
      data: DEMAND_DATA,
      pickable: true,
      extruded: true,
      radius: 14000,
      elevationScale: 120,
      coverage: 0.85,
      getPosition: d => [d.lon, d.lat],
      getColorWeight: d => d.total_kg,
      getElevationWeight: d => d.total_kg,
      colorAggregation: 'SUM',
      elevationAggregation: 'SUM',
      opacity: 0.55
    }}),
    showNodes && new deck.ScatterplotLayer({{
      id: 'nodes',
      data: DEMAND_DATA,
      pickable: true,
      radiusMinPixels: 4,
      radiusMaxPixels: 10,
      getPosition: d => [d.lon, d.lat],
      getRadius: d => Math.max(1500, Math.sqrt(d.population) * 50),
      getFillColor: d => d.service_status === 'SERVED' ? [16, 185, 129, 210] : [148, 163, 184, 150]
    }}),
    showArcs && new deck.ArcLayer({{
      id: 'arcs',
      data: arcsData,
      pickable: true,
      getWidth: d => showPilotOnly ? 4.5 : 3.0,
      getSourcePosition: d => [d.start_lon, d.start_lat],
      getTargetPosition: d => [d.end_lon, d.end_lat],
      getSourceColor: d => d.link_state === 'BLIND_OFFLINE' ? [245, 158, 11, 235] : [16, 185, 129, 235],
      getTargetColor: d => d.uses_charger ? [56, 189, 248, 235] : [16, 185, 129, 235]
    }}),
    showStations && new deck.ScatterplotLayer({{
      id: 'stations',
      data: STATIONS_DATA,
      pickable: true,
      stroked: true,
      lineWidthMinPixels: 2,
      radiusMinPixels: 7,
      radiusMaxPixels: 16,
      getPosition: d => [d.lon, d.lat],
      getRadius: d => d.station_type === 'DEPOT' ? 5000 : 3800,
      getFillColor: d => d.station_type === 'DEPOT' ? [56, 189, 248, 240] : (d.enabled ? [244, 63, 94, 240] : [100, 116, 139, 140]),
      getLineColor: [255, 255, 255, 220]
    }})
  ].filter(Boolean);

  deckgl.setProps({{ layers }});
}}

['chkHex', 'chkArcs', 'chkStations', 'chkNodes'].forEach(id =>
  document.getElementById(id).addEventListener('change', renderLayers)
);
document.getElementById('btnAll').addEventListener('click', () => {{
  showPilotOnly = false;
  document.getElementById('btnAll').classList.add('active');
  document.getElementById('btnPilot').classList.remove('active');
  renderLayers();
}});
document.getElementById('btnPilot').addEventListener('click', () => {{
  showPilotOnly = true;
  document.getElementById('btnPilot').classList.add('active');
  document.getElementById('btnAll').classList.remove('active');
  renderLayers();
}});

renderLayers();
</script>
</body>
</html>
"""


def export_kepler_bundle(
    seed: int = 42,
    output_dir: Path = DEFAULT_KEPLER_DIR,
    use_elrp_stations: bool = True,
    elrp_json_path: Path = DEFAULT_ELRP_JSON,
) -> dict[str, Path]:
    """Solve the 2027 Sakha S+M pilot instance and export Kepler.gl CSVs, config, and HTML map."""
    output_dir.mkdir(parents=True, exist_ok=True)
    inst = generate_yakutia_instance(
        seed=seed,
        season_mode="offseason_ice_drift",
        num_chargers=3,
        fleet_counts={"S": 6, "M": 6, "L": 0},
    )
    elrp_ranks: dict[str, int] = {}
    if use_elrp_stations and elrp_json_path.exists():
        elrp_data = json.loads(elrp_json_path.read_text(encoding="utf-8"))
        rec_stations = elrp_data.get("recommended_stations", [])
        if rec_stations:
            inst.chargers = {}
            for s in rec_stations:
                cid = f"CH_{s['node_id']}"
                inst.chargers[cid] = _make_swap_charger(inst, s["node_id"])
                elrp_ranks[cid] = int(s["rank"])

    geo = GeoCache(inst)
    res = ALNSSolver(seed=seed, iterations=120, allow_chargers=True).solve(inst, geo=geo)

    demand_df = _build_demand_df(inst, res)
    arcs_df = _routes_to_arcs_df(res.routes, inst)
    stations_df = _build_stations_df(inst, elrp_ranks=elrp_ranks)
    pilot_routes, pilot_labels = _select_pilot_3routes(res.routes, inst=inst)
    pilot3_df = _routes_to_arcs_df(pilot_routes, inst, pilot_labels=pilot_labels)

    paths = {
        "demand_hexbin_csv": output_dir / "kepler_demand_hexbin.csv",
        "routes_arcs_csv": output_dir / "kepler_routes_arcs.csv",
        "stations_csv": output_dir / "kepler_stations.csv",
        "pilot_3routes_csv": output_dir / "kepler_pilot_3routes.csv",
        "kepler_config_json": output_dir / "kepler_config.json",
        "html_map": output_dir / "sakha_kepler_map.html",
        "readme_md": output_dir / "README_KEPLER.md",
    }

    demand_df.to_csv(paths["demand_hexbin_csv"], index=False, encoding="utf-8")
    arcs_df.to_csv(paths["routes_arcs_csv"], index=False, encoding="utf-8")
    stations_df.to_csv(paths["stations_csv"], index=False, encoding="utf-8")
    pilot3_df.to_csv(paths["pilot_3routes_csv"], index=False, encoding="utf-8")
    paths["kepler_config_json"].write_text(
        json.dumps(_build_kepler_config(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    paths["html_map"].write_text(
        _build_standalone_html(demand_df, arcs_df, pilot3_df, stations_df, res),
        encoding="utf-8",
    )

    readme_lines = [
        "# Kepler.gl & 3D Map Export (Sakha / Yakutia Pilot)",
        "",
        "## Быстрый просмотр (1 клик)",
        f"- Откройте в браузере автономную 3D-карту: `{paths['html_map'].name}` (работает без Mapbox-токена: Deck.gl + CARTO Dark Matter + 3D Hexbin + тумблер «Все маршруты ALNS / 3 маршрута пилота 2027»).",
        "",
        "## Импорт в официальный Kepler.gl (https://kepler.gl/demo)",
        "1. Перетащите 3 файла в окно `Add Data` на https://kepler.gl/demo:",
        "   - `kepler_demand_hexbin.csv` (датасет `sakha_demand` -> слой **Hexbin** по полю `total_kg`);",
        "   - `kepler_routes_arcs.csv` (или `kepler_pilot_3routes.csv` для 3 пилотных маршрутов -> слой **Arc** `start_lat/lon -> end_lat/lon`);",
        "   - `kepler_stations.csv` (датасет `sakha_stations` -> слой **Point** с цветом по `station_type`).",
        "2. Либо загрузите преднастроенный конфиг `kepler_config.json`.",
        "",
        "## Выделенные 3 маршрута пилота 2027 (из фактического расчёта ALNS)",
    ]
    for r in pilot_routes:
        seq_str = " -> ".join(s.node_id for s in r.stops)
        readme_lines.append(
            f"- **{pilot_labels[r.route_id]}** (`{r.uav_class}`, {r.total_dist_km:.1f} км, "
            f"зарядок: {r.charges_count}, тариф: {r.cost_per_kg_rub:.0f} ₽/кг): `{seq_str}`"
        )
    paths["readme_md"].write_text("\n".join(readme_lines) + "\n", encoding="utf-8")

    return paths


def main() -> None:
    paths = export_kepler_bundle(seed=42)
    print("Exported Kepler bundle:")
    for k, p in paths.items():
        print(f"  {k}: {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
