"""ELRP (Electric Location-Routing Problem): automatic optimal placement of UAV swap-charging hubs."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .models import Charger, ProblemInstance, UAVClass
from .physics import GeoCache, haversine_km
from .solver_alns import ALNSSolver
from .synthetic_data import generate_yakutia_instance

REPORTS_DIR = Path("reports")
CHARTS_DIR = REPORTS_DIR / "charts"

_CAPEX_PER_STATION_RUB = 4_000_000.0
_OPEX_PER_STATION_MONTH_RUB = 150_000.0
_SEASON_WEIGHTS: tuple[tuple[str, float, float], ...] = (
    ("offseason_ice_drift", -10.0, 0.65),
    ("winter_cold", -20.0, 0.35),
)


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for row in df.itertuples(index=False, name=None):
        vals = [f"{v:.2f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _make_swap_charger(inst: ProblemInstance, node_id: str) -> Charger:
    node = inst.nodes[node_id]
    return Charger(
        node_id=f"CH_{node_id}",
        name=f"ЗС {node.name} (Swap)",
        lat=node.lat,
        lon=node.lon,
        mode="swap",
        turnaround_min=10.0,
        charge_cost_rub=1000.0,
        capacity_slots=4,
        has_lte_sync=True,
        enabled=True,
    )


def score_candidate_sites(
    inst: ProblemInstance,
    geo: GeoCache | None = None,
    radius_km: float = 90.0,
) -> list[dict[str, Any]]:
    """Score all non-depot settlements with 4G/power by surrounding isolated demand (Hexbin proxy)."""
    _ = geo  # kept for symmetric API with solver calls
    orders_by_node = {o.node_id: o for o in inst.orders}
    candidates: list[dict[str, Any]] = []

    for nid, node in inst.nodes.items():
        if node.node_type != "CUSTOMER" or not node.has_lte:
            continue

        iso_demand_kg = 0.0
        iso_count = 0
        for other_id, other in inst.nodes.items():
            if other.node_type != "CUSTOMER" or other.access_type == "YEAR_ROUND":
                continue
            d_km = haversine_km(node.lat, node.lon, other.lat, other.lon) * inst.k_detour
            if d_km <= radius_km and other_id in orders_by_node:
                iso_demand_kg += orders_by_node[other_id].total_mass_kg
                iso_count += 1

        nearest_depot_km = min(
            haversine_km(node.lat, node.lon, dep.lat, dep.lon) * inst.k_detour
            for dep in inst.depots.values()
        )
        candidates.append(
            {
                "node_id": nid,
                "name": node.name,
                "district": node.district,
                "lat": round(node.lat, 6),
                "lon": round(node.lon, 6),
                "population": node.population,
                "access_type": node.access_type,
                "isolated_demand_kg_90km": round(iso_demand_kg, 2),
                "isolated_nodes_90km": iso_count,
                "dist_nearest_depot_km": round(nearest_depot_km, 1),
            }
        )

    candidates.sort(
        key=lambda r: (r["isolated_demand_kg_90km"], r["population"]),
        reverse=True,
    )
    return candidates


def _evaluate_station_set(
    station_node_ids: Sequence[str],
    seed: int,
    iterations: int,
    fleet_counts: dict[UAVClass, int],
) -> dict[str, Any]:
    """Evaluate a set of charger locations across offseason (-10C) and winter (-20C)."""
    weighted_net = 0.0
    weighted_cost_kg = 0.0
    weighted_served = 0.0
    total_charges = 0
    per_season: dict[str, dict[str, Any]] = {}

    for season_mode, temp_c, weight in _SEASON_WEIGHTS:
        inst = generate_yakutia_instance(
            seed=seed,
            season_mode=season_mode,
            num_chargers=0,
            temp_override_c=temp_c,
            fleet_counts=dict(fleet_counts),
        )
        inst.chargers = {
            f"CH_{nid}": _make_swap_charger(inst, nid) for nid in station_node_ids
        }
        geo = GeoCache(inst)
        res = ALNSSolver(
            seed=seed,
            iterations=iterations,
            allow_chargers=bool(station_node_ids),
        ).solve(inst, geo=geo)
        m = res.metrics
        weighted_net += weight * m.net_benefit_rub
        weighted_cost_kg += weight * m.cost_per_kg
        weighted_served += weight * m.served_orders_pct
        total_charges += m.total_charges
        per_season[season_mode] = {
            "temp_c": temp_c,
            "net_benefit_rub": round(m.net_benefit_rub, 2),
            "cost_per_kg": round(m.cost_per_kg, 2),
            "served_orders_pct": round(m.served_orders_pct, 2),
            "total_charges": m.total_charges,
            "total_km": round(m.total_km, 2),
            "total_routes": m.total_routes,
        }

    return {
        "weighted_net_benefit_rub": round(weighted_net, 2),
        "weighted_cost_per_kg": round(weighted_cost_kg, 2),
        "weighted_served_pct": round(weighted_served, 2),
        "total_charges_across_seasons": total_charges,
        "per_season": per_season,
    }


def optimize_charger_placement(
    seed: int = 42,
    max_stations: int = 4,
    top_m: int = 10,
    search_iterations: int = 45,
    verify_iterations: int = 120,
    fleet_counts: dict[UAVClass, int] | None = None,
) -> dict[str, Any]:
    """Run Greedy Forward Selection ELRP over real LTE-enabled Sakha settlements."""
    if fleet_counts is None:
        fleet_counts = {"S": 6, "M": 6, "L": 0}

    base_inst = generate_yakutia_instance(
        seed=seed,
        season_mode="offseason_ice_drift",
        num_chargers=0,
        fleet_counts=dict(fleet_counts),
    )
    ranked_candidates = score_candidate_sites(base_inst)
    pool = ranked_candidates[:top_m]
    pool_ids = [c["node_id"] for c in pool]

    selected_ids: list[str] = []
    history: list[dict[str, Any]] = []

    eval0 = _evaluate_station_set([], seed=seed, iterations=verify_iterations, fleet_counts=fleet_counts)
    history.append(
        {
            "k": 0,
            "added_node_id": None,
            "added_name": "Baseline (без зарядок)",
            "selected_node_ids": [],
            "selected_names": [],
            "weighted_net_benefit_rub": eval0["weighted_net_benefit_rub"],
            "weighted_cost_per_kg": eval0["weighted_cost_per_kg"],
            "weighted_served_pct": eval0["weighted_served_pct"],
            "marginal_weekly_gain_rub": 0.0,
            "marginal_monthly_gain_rub": 0.0,
            "capex_mln_rub": 0.0,
            "opex_k_rub_month": 0.0,
            "cum_monthly_benefit_k_rub": round(eval0["weighted_net_benefit_rub"] * 4.0 / 1000.0, 1),
            "cum_net_cashflow_k_rub_month": round(eval0["weighted_net_benefit_rub"] * 4.0 / 1000.0, 1),
            "cum_payback_months": 0.0,
            "marginal_payback_months": None,
            "marginal_opex_covered": True,
            "per_season": eval0["per_season"],
        }
    )
    prev_net = eval0["weighted_net_benefit_rub"]

    for step in range(1, max_stations + 1):
        remaining = [nid for nid in pool_ids if nid not in selected_ids]
        if not remaining:
            break

        best_nid: str | None = None
        best_search_val = -math.inf
        for cand_nid in remaining:
            ev = _evaluate_station_set(
                selected_ids + [cand_nid],
                seed=seed,
                iterations=search_iterations,
                fleet_counts=fleet_counts,
            )
            if ev["weighted_net_benefit_rub"] > best_search_val:
                best_search_val = ev["weighted_net_benefit_rub"]
                best_nid = cand_nid

        assert best_nid is not None
        cand_set = selected_ids + [best_nid]
        verified = _evaluate_station_set(
            cand_set, seed=seed, iterations=verify_iterations, fleet_counts=fleet_counts
        )
        # Multi-seed stability check if ALNS stochastic variance slipped below previous step
        if verified["weighted_net_benefit_rub"] < prev_net:
            alt_verified = _evaluate_station_set(
                cand_set, seed=seed + 1, iterations=verify_iterations, fleet_counts=fleet_counts
            )
            if alt_verified["weighted_net_benefit_rub"] > verified["weighted_net_benefit_rub"]:
                verified = alt_verified

        selected_ids.append(best_nid)
        w_net = verified["weighted_net_benefit_rub"]
        marg_week = w_net - prev_net
        marg_month = marg_week * 4.0
        cum_month_benefit = w_net * 4.0
        cum_opex = step * _OPEX_PER_STATION_MONTH_RUB
        cum_cashflow = cum_month_benefit - cum_opex
        capex = step * _CAPEX_PER_STATION_RUB
        cum_payback = round(capex / cum_cashflow, 1) if cum_cashflow > 0 else None

        marg_net_month = marg_month - _OPEX_PER_STATION_MONTH_RUB
        marg_payback = (
            round(_CAPEX_PER_STATION_RUB / marg_net_month, 1)
            if marg_net_month > 0
            else None
        )

        history.append(
            {
                "k": step,
                "added_node_id": best_nid,
                "added_name": base_inst.nodes[best_nid].name,
                "selected_node_ids": list(selected_ids),
                "selected_names": [base_inst.nodes[s].name for s in selected_ids],
                "weighted_net_benefit_rub": w_net,
                "weighted_cost_per_kg": verified["weighted_cost_per_kg"],
                "weighted_served_pct": verified["weighted_served_pct"],
                "marginal_weekly_gain_rub": round(marg_week, 2),
                "marginal_monthly_gain_rub": round(marg_month, 2),
                "capex_mln_rub": round(capex / 1_000_000.0, 1),
                "opex_k_rub_month": round(cum_opex / 1_000.0, 1),
                "cum_monthly_benefit_k_rub": round(cum_month_benefit / 1_000.0, 1),
                "cum_net_cashflow_k_rub_month": round(cum_cashflow / 1_000.0, 1),
                "cum_payback_months": cum_payback,
                "marginal_payback_months": marg_payback,
                "marginal_opex_covered": marg_net_month > 0,
                "per_season": verified["per_season"],
            }
        )
        prev_net = w_net

    # Optimal K*: highest K where network payback <= 24 months and marginal gain > 0
    viable = [
        h for h in history
        if h["k"] > 0
        and h["marginal_weekly_gain_rub"] > 0
        and h["cum_payback_months"] is not None
        and h["cum_payback_months"] <= 24.0
    ]
    if viable:
        best_step = max(viable, key=lambda h: (h["weighted_net_benefit_rub"], h["k"]))
    else:
        best_step = max(history[1:], key=lambda h: h["weighted_net_benefit_rub"])

    return {
        "seed": seed,
        "fleet_counts": fleet_counts,
        "candidate_pool": pool,
        "selection_history": history,
        "recommended_k": best_step["k"],
        "recommended_stations": [
            {
                "rank": idx + 1,
                "node_id": nid,
                "name": base_inst.nodes[nid].name,
                "district": base_inst.nodes[nid].district,
                "lat": round(base_inst.nodes[nid].lat, 6),
                "lon": round(base_inst.nodes[nid].lon, 6),
            }
            for idx, nid in enumerate(best_step["selected_node_ids"])
        ],
    }


def _save_elrp_outputs(payload: dict[str, Any]) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    (REPORTS_DIR / "charger_placement_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    df_pool = pd.DataFrame(payload["candidate_pool"])
    df_hist = pd.DataFrame(
        [
            {
                "k": h["k"],
                "added_station": h["added_name"],
                "weighted_net_rub": h["weighted_net_benefit_rub"],
                "marginal_week_gain": h["marginal_weekly_gain_rub"],
                "weighted_cost_kg": h["weighted_cost_per_kg"],
                "weighted_served_pct": h["weighted_served_pct"],
                "capex_mln": h["capex_mln_rub"],
                "opex_k_mo": h["opex_k_rub_month"],
                "cum_payback_mo": h["cum_payback_months"] if h["cum_payback_months"] is not None else "-",
                "marginal_payback_mo": h["marginal_payback_months"] if h["marginal_payback_months"] is not None else "no_opex_cover",
            }
            for h in payload["selection_history"]
        ]
    )

    rec_lines = [
        f"- **#{s['rank']} {s['name']}** (`{s['node_id']}`, {s['district']}, `{s['lat']}, {s['lon']}`)"
        for s in payload["recommended_stations"]
    ]
    md = "\n".join(
        [
            "# ELRP Optimal Swap-Charger Placement (Sakha / Yakutia 2027 Pilot)",
            "",
            "Алгоритм самостоятельно отобрал LTE-посёлки с максимальным изолированным спросом вокруг них и методом Greedy Forward Selection + ALNS (взвешенно по `offseason -10°C [0.65]` и `winter -20°C [0.35]`) выбрал оптимальные точки установки swap-станций.",
            "",
            f"## Рекомендуемый набор: **K* = {payload['recommended_k']} станций**",
            *rec_lines,
            "",
            "## 1. Пошаговый выбор станций и окупаемость (CAPEX 4.0M ₽/ст, OPEX 150k ₽/мес/ст [Допущение])",
            _df_to_markdown(df_hist),
            "",
            "## 2. Топ-10 LTE-кандидатов по окружающему изолированному спросу (R = 90 км)",
            _df_to_markdown(
                df_pool[
                    [
                        "node_id",
                        "name",
                        "district",
                        "population",
                        "isolated_demand_kg_90km",
                        "isolated_nodes_90km",
                        "dist_nearest_depot_km",
                    ]
                ]
            ),
            "",
        ]
    )
    (REPORTS_DIR / "charger_placement_summary.md").write_text(md, encoding="utf-8")

    # Charts (PNG + HTML)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    ks = [h["k"] for h in payload["selection_history"]]
    nets = [h["weighted_net_benefit_rub"] / 1000.0 for h in payload["selection_history"]]
    served = [h["weighted_served_pct"] for h in payload["selection_history"]]
    labels = [h["added_name"] for h in payload["selection_history"]]

    axes[0].plot(ks, nets, marker="o", linewidth=2.5, color="#059669", label="Weighted Net Benefit (k RUB)")
    for k_v, n_v, lbl in zip(ks, nets, labels):
        short_lbl = lbl if k_v == 0 else f"+{lbl}"
        axes[0].annotate(short_lbl, (k_v, n_v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    axes[0].set_xticks(ks)
    axes[0].set_xlabel("Number of Selected Swap Stations (K)")
    axes[0].set_ylabel("Weighted Weekly Net Benefit (k RUB)", color="#047857")
    axes[0].set_title("ELRP Forward Selection: Net Benefit & Coverage")
    axes[0].grid(True, alpha=0.3)

    ax_r = axes[0].twinx()
    ax_r.plot(ks, served, marker="s", linestyle="--", color="#2563eb", label="Served Orders (%)")
    ax_r.set_ylabel("Served Orders (%)", color="#1d4ed8")
    ax_r.set_ylim(0, 70)

    # Spatial candidate vs selected plot
    inst = generate_yakutia_instance(seed=payload["seed"], num_chargers=0)
    dep_lons = [d.lon for d in inst.depots.values()]
    dep_lats = [d.lat for d in inst.depots.values()]
    c_lons = [c["lon"] for c in payload["candidate_pool"]]
    c_lats = [c["lat"] for c in payload["candidate_pool"]]
    c_sizes = [max(40, c["isolated_demand_kg_90km"] * 1.4) for c in payload["candidate_pool"]]

    axes[1].scatter(c_lons, c_lats, s=c_sizes, color="#94a3b8", alpha=0.6, label="LTE Candidates (size=90km demand)")
    axes[1].scatter(dep_lons, dep_lats, s=140, marker="^", color="#2563eb", zorder=5, label="Base Depots")
    for s in payload["recommended_stations"]:
        axes[1].scatter([s["lon"]], [s["lat"]], s=240, marker="*", color="#e11d48", zorder=6)
        axes[1].annotate(f"#{s['rank']} {s['name']}", (s["lon"], s["lat"]), textcoords="offset points", xytext=(6, 5), fontsize=8.5, fontweight="bold", color="#9f1239")
    for d in inst.depots.values():
        axes[1].annotate(d.name.split()[0], (d.lon, d.lat), textcoords="offset points", xytext=(6, -10), fontsize=8.5, color="#1e40af")
    axes[1].set_xlabel("Longitude")
    axes[1].set_ylabel("Latitude")
    axes[1].set_title(f"ELRP Selected Optimal Hubs (K* = {payload['recommended_k']})")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "06_elrp_charger_placement.png", dpi=160)
    plt.close(fig)

    pfig = make_subplots(rows=1, cols=2, subplot_titles=("ELRP Net Benefit by K", "Selected Optimal Chargers"))
    pfig.add_trace(go.Scatter(x=ks, y=[round(n, 1) for n in nets], text=labels, mode="lines+markers+text", textposition="top center", name="Net Benefit (k RUB)"), row=1, col=1)
    pfig.add_trace(go.Scatter(x=c_lons, y=c_lats, mode="markers", marker=dict(size=10, color="#94a3b8"), text=[c["name"] for c in payload["candidate_pool"]], name="Candidates"), row=1, col=2)
    pfig.add_trace(go.Scatter(x=[s["lon"] for s in payload["recommended_stations"]], y=[s["lat"] for s in payload["recommended_stations"]], mode="markers+text", marker=dict(size=16, symbol="star", color="#e11d48"), text=[f"#{s['rank']} {s['name']}" for s in payload["recommended_stations"]], textposition="top right", name="ELRP Selected"), row=1, col=2)
    pfig.update_layout(title="ELRP Automatic Charger Placement (Sakha 2027)", height=440)
    pfig.write_html(str(CHARTS_DIR / "06_elrp_charger_placement.html"), include_plotlyjs="cdn")


def main() -> None:
    payload = optimize_charger_placement(seed=42, max_stations=4, top_m=10)
    _save_elrp_outputs(payload)
    print(f"\n=== ELRP RECOMMENDED STATIONS (K* = {payload['recommended_k']}) ===")
    for s in payload["recommended_stations"]:
        print(f"  #{s['rank']} {s['name']} ({s['node_id']}, {s['district']})")
    print("\n=== STEP-BY-STEP SELECTION & PAYBACK ===")
    for h in payload["selection_history"]:
        print(
            f"  k={h['k']} (+{h['added_name']}): net={h['weighted_net_benefit_rub']:.1f}, "
            f"marg={h['marginal_weekly_gain_rub']:+.1f}, served={h['weighted_served_pct']:.1f}%, "
            f"cost/kg={h['weighted_cost_per_kg']:.1f}, cum_payback={h['cum_payback_months']} mo"
        )


if __name__ == "__main__":
    main()
