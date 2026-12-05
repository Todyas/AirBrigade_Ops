"""Unit tests for the weekly CSV data adapter and live demo server."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

from uav_routing.data_loader import (
    export_sample_team_csv,
    export_service_datasets,
    infer_season_from_date,
    load_weekly_csv,
    load_weekly_csv_text,
)
from uav_routing.demo_server import solve_demo_request, start_demo_server
from uav_routing.solver_alns import ALNSSolver


def test_season_inference_from_week_start() -> None:
    assert infer_season_from_date("2027-04-19") == "offseason_ice_drift"
    assert infer_season_from_date("2027-11-08") == "offseason_ice_drift"
    assert infer_season_from_date("2027-07-12") == "summer"
    assert infer_season_from_date("2027-01-18") == "winter_cold"


def test_wide_csv_expansion_autosplit_and_enrichment() -> None:
    csv_text = "\n".join(
        [
            "settlement,latitude,longitude,week,week_start,week_end,delivery_parcels,delivery_medical,delivery_valuables,return_parcels,return_medical,return_valuables",
            "Майя,61.7372,130.2811,16,2027-04-19,2027-04-25,65.0,6.0,8.0,15.0,2.0,3.0",
            "Новое Таёжное,62.1000,130.5000,16,2027-04-19,2027-04-25,10.0,0.0,0.0,2.0,0.0,0.0",
        ]
    )
    inst, meta = load_weekly_csv_text(csv_text, max_chunk_kg=20.0)
    assert meta["inferred_season"] == "offseason_ice_drift"
    assert meta["split_heavy_categories"] == 1

    # Known settlement Maya gets enriched access_type & population automatically
    assert inst.nodes["MAYA"].access_type == "FERRY_ICE"
    assert inst.nodes["MAYA"].population == 7212
    assert inst.nodes["MAYA"].has_lte is True

    # Unknown right-bank settlement falls back cleanly to FERRY_ICE
    unknown = [n for nid, n in inst.nodes.items() if n.name == "Новое Таёжное"][0]
    assert unknown.access_type == "FERRY_ICE"

    # 65 kg parcels in Maya split into 4 chunks <= 20 kg each
    maya_ecom = [o for o in inst.orders if o.node_id == "MAYA" and o.category == "ecom"]
    assert len(maya_ecom) == 4
    assert all(o.delivery_kg <= 20.0 for o in maya_ecom)
    assert abs(sum(o.delivery_kg for o in maya_ecom) - 65.0) < 0.05

    # Valuables become bank_cash with exclusive_compartment=True
    maya_cash = [o for o in inst.orders if o.node_id == "MAYA" and o.category == "bank_cash"]
    assert len(maya_cash) == 1
    assert maya_cash[0].exclusive_compartment is True


def test_sample_csv_end_to_end_alns_and_service_export(tmp_path: Path) -> None:
    sample_path = export_sample_team_csv(tmp_path / "team_weekly.csv", seed=42)
    inst, meta = load_weekly_csv(sample_path, week=16, fleet_counts={"S": 6, "M": 6, "L": 0})
    assert meta["selected_week"] == 16
    assert meta["orders_generated"] > 50

    res = ALNSSolver(seed=42, iterations=60, allow_chargers=True).solve(inst)
    assert res.metrics.energy_feasible_pct == 100.0
    assert res.metrics.net_benefit_rub > 0.0
    assert res.metrics.total_routes >= 3

    out = export_service_datasets(res, out_dir=tmp_path / "svc")
    assert out["routes_executed_csv"].stat().st_size > 100
    assert out["order_decisions_csv"].stat().st_size > 200


def test_solve_demo_request_and_http_roundtrip() -> None:
    # 1. Standard builtin pilot run + Store-and-Forward telemetry
    ok_res = solve_demo_request(
        {
            "source": "builtin_pilot",
            "season_mode": "offseason_ice_drift",
            "temp_c": -10,
            "num_chargers": 3,
            "fleet_mode": "pilot_sm",
            "era_mode": "all_active",
            "iterations": 40,
        }
    )
    assert ok_res["kpis"]["energy_feasible_pct"] == 100.0
    assert ok_res["kpis"]["total_routes"] >= 3
    assert len(ok_res["offline_simulation"]["events"]) >= 2
    assert len(ok_res["offline_simulation"]["events"][0]["sha256_packet"]) == 12
    assert ok_res["decisions"][0]["category"] in {"med", "ecom", "bank_cash", "spare_parts"}
    assert json.dumps(ok_res, ensure_ascii=False, allow_nan=False)

    # 2. Blocking M class via ERA-GLONASS reduces fleet capacity and flags BLOCKED_ERA
    blocked_res = solve_demo_request(
        {
            "source": "builtin_pilot",
            "season_mode": "offseason_ice_drift",
            "temp_c": -10,
            "num_chargers": 3,
            "fleet_mode": "pilot_sm",
            "era_mode": "block_m",
            "iterations": 40,
        }
    )
    assert blocked_res["kpis"]["served_orders"] < ok_res["kpis"]["served_orders"]

    # 2b. Defensive handling when browser sends None for numeric fields (e.g. select restore)
    null_res = solve_demo_request(
        {
            "source": "builtin_pilot",
            "num_chargers": None,
            "iterations": None,
        }
    )
    assert null_res["kpis"]["total_routes"] >= 1
    assert json.dumps(null_res, ensure_ascii=False, allow_nan=False)

    # 3. Live HTTP server loopback GET / & GET /api/meta & POST /api/solve
    server = start_demo_server(host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as r:
            assert r.status == 200
            html = r.read().decode("utf-8")
            assert "AirBridge Ops" in html
            assert "leaflet@1.9.4" in html
            assert "renderLeafletMap" in html
            assert "detectWebGL" in html
            assert "/api/elrp" in html
            assert "basemapSelect" in html
            assert "World_Topo_Map" in html

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/meta") as r:
            assert r.status == 200
            meta = json.loads(r.read().decode("utf-8"))
            assert "charts" in meta

        elrp_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/elrp",
            data=json.dumps(
                {
                    "source": "sample_team_csv",
                    "max_stations": 2,
                    "top_m": 4,
                    "search_iterations": 15,
                    "verify_iterations": 25,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(elrp_req) as r:
            assert r.status == 200
            elrp_raw = r.read()
            assert b"NaN" not in elrp_raw
            assert b"Infinity" not in elrp_raw
            elrp_payload = json.loads(elrp_raw.decode("utf-8"))
            assert elrp_payload["data_source"]["type"] == "team_csv"
            assert len(elrp_payload["recommended_stations"]) >= 1
            assert len(elrp_payload["selection_history"]) == 3

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/solve",
            data=json.dumps(
                {
                    "source": "sample_team_csv",
                    "num_chargers": len(elrp_payload["recommended_stations"]),
                    "custom_stations": elrp_payload["recommended_stations"],
                    "iterations": 25,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            assert r.status == 200
            raw_bytes = r.read()
            assert b"NaN" not in raw_bytes
            assert b"Infinity" not in raw_bytes
            payload = json.loads(raw_bytes.decode("utf-8"))
            assert payload["kpis"]["total_routes"] >= 1
            rec_ch_ids = {f"CH_{s['node_id']}" for s in elrp_payload["recommended_stations"]}
            served_station_ids = {s["station_id"] for s in payload["stations"] if s["enabled"]}
            assert rec_ch_ids.issubset(served_station_ids)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_dex_aero_fleet_preset_and_kg_column_aliases() -> None:
    """DEX AERO fleet preset solves cleanly and *_kg CSV column suffixes are normalized."""
    sm_res = solve_demo_request(
        {
            "source": "builtin_pilot",
            "fleet_mode": "pilot_sm",
            "num_chargers": 3,
            "iterations": 30,
        }
    )
    dex_res = solve_demo_request(
        {
            "source": "builtin_pilot",
            "fleet_mode": "dex_aero",
            "num_chargers": 3,
            "iterations": 30,
        }
    )
    assert dex_res["kpis"]["energy_feasible_pct"] == 100.0
    assert dex_res["kpis"]["total_routes"] >= 3
    assert dex_res["kpis"]["cost_per_kg"] > 0.0
    assert dex_res["kpis"]["net_benefit_rub"] > 0.0
    assert json.dumps(dex_res, ensure_ascii=False, allow_nan=False)

    csv_kg_text = "\n".join(
        [
            "settlement,latitude,longitude,week,week_start,week_end,delivery_parcels_kg,delivery_medical_kg,delivery_valuables_kg,return_parcels_kg,return_medical_kg,return_valuables_kg",
            "Майя,61.7372,130.2811,16,2027-04-19,2027-04-25,18.0,4.0,0.0,5.0,1.0,2.0",
        ]
    )
    inst, _ = load_weekly_csv_text(csv_kg_text, fleet_profile="dex_aero")
    assert inst.fleet["M"].name == "TFM-15-8E (DEX AERO)"
    assert inst.fleet["M"].cost_per_hour_rub == 18000.0
    assert inst.fleet["L"].cost_per_hour_rub == 45000.0
    assert abs(sum(o.delivery_kg for o in inst.orders) - 22.0) < 0.05
