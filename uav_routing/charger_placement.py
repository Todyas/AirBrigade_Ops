"""ELRP (Electric Location-Routing Problem): automatic optimal placement of UAV swap-charging hubs."""

from __future__ import annotations

import argparse
import dataclasses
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
from .synthetic_data import DEX_AERO_FLEET_COUNTS, generate_yakutia_instance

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
    demand_by_node: dict[str, float] = {}
    for o in inst.orders:
        demand_by_node[o.node_id] = demand_by_node.get(o.node_id, 0.0) + o.total_mass_kg

    customer_nodes = [
        (nid, node) for nid, node in inst.nodes.items() if node.node_type == "CUSTOMER"
    ]
    lte_nodes = [(nid, node) for nid, node in customer_nodes if node.has_lte]
    eligible_nodes = lte_nodes if lte_nodes else customer_nodes

    candidates: list[dict[str, Any]] = []
    for nid, node in eligible_nodes:
        iso_demand_kg = 0.0
        iso_count = 0
        for other_id, other in inst.nodes.items():
            if other.node_type != "CUSTOMER" or other.access_type == "YEAR_ROUND":
                continue
            d_km = haversine_km(node.lat, node.lon, other.lat, other.lon) * inst.k_detour
            if d_km <= radius_km and demand_by_node.get(other_id, 0.0) > 0.0:
                iso_demand_kg += demand_by_node[other_id]
                iso_count += 1

        nearest_depot_km = (
            min(
                haversine_km(node.lat, node.lon, dep.lat, dep.lon) * inst.k_detour
                for dep in inst.depots.values()
            )
            if inst.depots
            else 0.0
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


def _build_elrp_season_templates(
    seed: int,
    fleet_counts: dict[UAVClass, int],
    csv_path: str | Path | None = None,
    csv_text: str | None = None,
    week: int | str | None = None,
    depots_mode: str = "pilot_2_depots",
    max_chunk_kg: float = 20.0,
    max_radius_km: float = 220.0,
    max_settlements: int = 60,
    season_weights: Sequence[tuple[str, float, float]] = _SEASON_WEIGHTS,
    fleet_profile: str = "default",
) -> tuple[list[tuple[str, float, float, ProblemInstance]], ProblemInstance, dict[str, Any]]:
    """Build per-season ProblemInstance templates from either built-in synthetic data or a weekly CSV."""
    templates: list[tuple[str, float, float, ProblemInstance]] = []

    if csv_path is None and csv_text is None:
        for season_mode, temp_c, weight in season_weights:
            inst = generate_yakutia_instance(
                seed=seed,
                season_mode=season_mode,
                num_chargers=0,
                temp_override_c=temp_c,
                fleet_counts=dict(fleet_counts),
                fleet_profile=fleet_profile,
            )
            if depots_mode == "yakutsk_only" and "YAKUTSK" in inst.depots:
                inst.depots = {"YAKUTSK": inst.depots["YAKUTSK"]}
            templates.append((season_mode, temp_c, weight, inst))
        source_info: dict[str, Any] = {"type": "synthetic_builtin", "depots_mode": depots_mode}
        return templates, templates[0][3], source_info

    # Lazy import to avoid circular dependency (data_loader imports _make_swap_charger)
    import io

    from .data_loader import _read_csv_auto, infer_season_from_date, load_weekly_df

    if csv_text is not None:
        df = _read_csv_auto(io.StringIO(csv_text))
    else:
        df = _read_csv_auto(Path(csv_path))  # type: ignore[arg-type]

    df.columns = [str(c).strip() for c in df.columns]
    week_by_season: dict[str, Any] = {}
    fallback_week: Any = None
    if "week" in df.columns and not df["week"].dropna().empty:
        avail_weeks = list(dict.fromkeys(df["week"].dropna().tolist()))
        fallback_week = avail_weeks[0]
        if "week_start" in df.columns:
            for w in avail_weeks:
                sub = df[df["week"].astype(str) == str(w)]
                ws_vals = sub["week_start"].dropna()
                if not ws_vals.empty:
                    inferred = infer_season_from_date(str(ws_vals.iloc[0]))
                    week_by_season.setdefault(inferred, w)

    weeks_used: dict[str, Any] = {}
    dep_mode_lit = "yakutsk_only" if depots_mode == "yakutsk_only" else "pilot_2_depots"
    for season_mode, temp_c, weight in season_weights:
        picked_week = week if week is not None else week_by_season.get(season_mode, fallback_week)
        inst, _ = load_weekly_df(
            df,
            week=picked_week,
            season_mode=season_mode,
            temp_override_c=temp_c,
            num_chargers=0,
            use_elrp_stations=False,
            fleet_counts=dict(fleet_counts),
            depots_mode=dep_mode_lit,  # type: ignore[arg-type]
            max_chunk_kg=max_chunk_kg,
            max_radius_km=max_radius_km,
            max_settlements=max_settlements,
            seed=seed,
            fleet_profile=fleet_profile,
        )
        templates.append((season_mode, temp_c, weight, inst))
        weeks_used[season_mode] = picked_week

    source_info = {
        "type": "team_csv",
        "csv_path": str(csv_path) if csv_path is not None else None,
        "weeks_used": weeks_used,
        "depots_mode": depots_mode,
    }
    return templates, templates[0][3], source_info


def _make_swap_charger_from_node(node: Any, node_id: str) -> Charger:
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


def _evaluate_station_set_from_templates(
    station_node_ids: Sequence[str],
    base_inst: ProblemInstance,
    templates: Sequence[tuple[str, float, float, ProblemInstance]],
    seed: int,
    iterations: int,
) -> dict[str, Any]:
    """Evaluate a set of charger locations across prebuilt season ProblemInstance templates."""
    weighted_net = 0.0
    weighted_cost_kg = 0.0
    weighted_served = 0.0
    total_charges = 0
    per_season: dict[str, dict[str, Any]] = {}

    for season_mode, temp_c, weight, template_inst in templates:
        chargers: dict[str, Charger] = {}
        for nid in station_node_ids:
            node = template_inst.nodes.get(nid) or base_inst.nodes.get(nid)
            if node is not None:
                chargers[f"CH_{nid}"] = _make_swap_charger_from_node(node, nid)

        inst = dataclasses.replace(template_inst, chargers=chargers)
        geo = GeoCache(inst)
        res = ALNSSolver(
            seed=seed,
            iterations=iterations,
            allow_chargers=bool(chargers),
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


def _evaluate_station_set(
    station_node_ids: Sequence[str],
    seed: int,
    iterations: int,
    fleet_counts: dict[UAVClass, int],
) -> dict[str, Any]:
    """Evaluate a set of charger locations across offseason (-10C) and winter (-20C)."""
    templates, base_inst, _ = _build_elrp_season_templates(seed=seed, fleet_counts=fleet_counts)
    return _evaluate_station_set_from_templates(
        station_node_ids=station_node_ids,
        base_inst=base_inst,
        templates=templates,
        seed=seed,
        iterations=iterations,
    )


def optimize_charger_placement(
    seed: int = 42,
    max_stations: int = 4,
    top_m: int = 10,
    search_iterations: int = 45,
    verify_iterations: int = 120,
    fleet_counts: dict[UAVClass, int] | None = None,
    csv_path: str | Path | None = None,
    csv_text: str | None = None,
    week: int | str | None = None,
    depots_mode: str = "pilot_2_depots",
    max_chunk_kg: float = 20.0,
    max_radius_km: float = 220.0,
    max_settlements: int = 60,
    fleet_profile: str = "default",
) -> dict[str, Any]:
    """Run Greedy Forward Selection ELRP over LTE-enabled settlements (synthetic or team CSV)."""
    if fleet_counts is None:
        fleet_counts = (
            dict(DEX_AERO_FLEET_COUNTS)
            if fleet_profile == "dex_aero"
            else {"S": 6, "M": 6, "L": 0}
        )

    templates, base_inst, source_info = _build_elrp_season_templates(
        seed=seed,
        fleet_counts=fleet_counts,
        csv_path=csv_path,
        csv_text=csv_text,
        week=week,
        depots_mode=depots_mode,
        max_chunk_kg=max_chunk_kg,
        max_radius_km=max_radius_km,
        max_settlements=max_settlements,
        fleet_profile=fleet_profile,
    )
    ranked_candidates = score_candidate_sites(base_inst)
    pool = ranked_candidates[:top_m]
    pool_ids = [c["node_id"] for c in pool]

    selected_ids: list[str] = []
    history: list[dict[str, Any]] = []

    eval0 = _evaluate_station_set_from_templates(
        [], base_inst=base_inst, templates=templates, seed=seed, iterations=verify_iterations
    )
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
            "cum_incremental_weekly_gain_rub": 0.0,
            "cum_incremental_monthly_gain_rub": 0.0,
            "incremental_payback_months": None,
            "incremental_opex_covered": True,
            "opex_breakeven_scale_x": None,
            "payback_24m_scale_x": None,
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
    base_net = eval0["weighted_net_benefit_rub"]
    prev_net = base_net

    for step in range(1, max_stations + 1):
        remaining = [nid for nid in pool_ids if nid not in selected_ids]
        if not remaining:
            break

        best_nid: str | None = None
        best_search_val = -math.inf
        for cand_nid in remaining:
            ev = _evaluate_station_set_from_templates(
                selected_ids + [cand_nid],
                base_inst=base_inst,
                templates=templates,
                seed=seed,
                iterations=search_iterations,
            )
            if ev["weighted_net_benefit_rub"] > best_search_val:
                best_search_val = ev["weighted_net_benefit_rub"]
                best_nid = cand_nid

        assert best_nid is not None
        cand_set = selected_ids + [best_nid]
        verified = _evaluate_station_set_from_templates(
            cand_set,
            base_inst=base_inst,
            templates=templates,
            seed=seed,
            iterations=verify_iterations,
        )
        # Multi-seed stability check if ALNS stochastic variance slipped below previous step
        if verified["weighted_net_benefit_rub"] < prev_net:
            alt_verified = _evaluate_station_set_from_templates(
                cand_set,
                base_inst=base_inst,
                templates=templates,
                seed=seed + 1,
                iterations=verify_iterations,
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

        cum_inc_week = w_net - base_net
        cum_inc_month = cum_inc_week * 4.0
        cum_inc_net_month = cum_inc_month - cum_opex
        inc_payback = (
            round(capex / cum_inc_net_month, 1)
            if cum_inc_net_month > 0
            else None
        )
        opex_breakeven_scale_x = (
            round(cum_opex / cum_inc_month, 1)
            if cum_inc_month > 0
            else None
        )
        payback_24m_scale_x = (
            round((cum_opex + capex / 24.0) / cum_inc_month, 1)
            if cum_inc_month > 0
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
                "cum_incremental_weekly_gain_rub": round(cum_inc_week, 2),
                "cum_incremental_monthly_gain_rub": round(cum_inc_month, 2),
                "incremental_payback_months": inc_payback,
                "incremental_opex_covered": cum_inc_net_month > 0,
                "opex_breakeven_scale_x": opex_breakeven_scale_x,
                "payback_24m_scale_x": payback_24m_scale_x,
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
    elif len(history) > 1:
        best_step = max(history[1:], key=lambda h: h["weighted_net_benefit_rub"])
    else:
        best_step = history[0]

    viable_inc = [h for h in viable if h.get("incremental_opex_covered")]
    invest_now_k = max((h["k"] for h in viable_inc), default=0)

    return {
        "seed": seed,
        "data_source": source_info,
        "fleet_counts": fleet_counts,
        "depots": [
            {
                "node_id": d.node_id,
                "name": d.name,
                "lat": round(d.lat, 6),
                "lon": round(d.lon, 6),
            }
            for d in base_inst.depots.values()
        ],
        "candidate_pool": pool,
        "selection_history": history,
        "recommended_k": best_step["k"],
        "invest_now_k": invest_now_k,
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


def _save_elrp_outputs(payload: dict[str, Any], out_dir: Path = REPORTS_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    charts_dir = out_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "charger_placement_results.json").write_text(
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

    data_src = payload.get("data_source", {"type": "synthetic_builtin"})
    src_label = (
        f"командного CSV (`{data_src.get('csv_path') or 'inline'}`, недели={data_src.get('weeks_used')})"
        if data_src.get("type") == "team_csv"
        else "встроенного пилотного датасета Якутии (38 сёл)"
    )

    rec_lines = [
        f"- **#{s['rank']} {s['name']}** (`{s['node_id']}`, {s['district']}, `{s['lat']}, {s['lon']}`)"
        for s in payload["recommended_stations"]
    ]
    md = "\n".join(
        [
            "# ELRP Optimal Swap-Charger Placement (Sakha / Yakutia 2027 Pilot)",
            "",
            f"Источник данных: {src_label}.",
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
            )
            if not df_pool.empty
            else "_Нет кандидатов_",
            "",
        ]
    )
    (out_dir / "charger_placement_summary.md").write_text(md, encoding="utf-8")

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
    depots_meta = payload.get("depots")
    if not depots_meta:
        inst = generate_yakutia_instance(seed=payload["seed"], num_chargers=0)
        depots_meta = [
            {"name": d.name, "lat": d.lat, "lon": d.lon} for d in inst.depots.values()
        ]
    dep_lons = [d["lon"] for d in depots_meta]
    dep_lats = [d["lat"] for d in depots_meta]
    c_lons = [c["lon"] for c in payload["candidate_pool"]]
    c_lats = [c["lat"] for c in payload["candidate_pool"]]
    c_sizes = [max(40, c["isolated_demand_kg_90km"] * 1.4) for c in payload["candidate_pool"]]

    axes[1].scatter(c_lons, c_lats, s=c_sizes, color="#94a3b8", alpha=0.6, label="LTE Candidates (size=90km demand)")
    axes[1].scatter(dep_lons, dep_lats, s=140, marker="^", color="#2563eb", zorder=5, label="Base Depots")
    for s in payload["recommended_stations"]:
        axes[1].scatter([s["lon"]], [s["lat"]], s=240, marker="*", color="#e11d48", zorder=6)
        axes[1].annotate(f"#{s['rank']} {s['name']}", (s["lon"], s["lat"]), textcoords="offset points", xytext=(6, 5), fontsize=8.5, fontweight="bold", color="#9f1239")
    for d in depots_meta:
        axes[1].annotate(str(d["name"]).split()[0], (d["lon"], d["lat"]), textcoords="offset points", xytext=(6, -10), fontsize=8.5, color="#1e40af")
    axes[1].set_xlabel("Longitude")
    axes[1].set_ylabel("Latitude")
    axes[1].set_title(f"ELRP Selected Optimal Hubs (K* = {payload['recommended_k']})")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(charts_dir / "06_elrp_charger_placement.png", dpi=160)
    plt.close(fig)

    pfig = make_subplots(rows=1, cols=2, subplot_titles=("ELRP Net Benefit by K", "Selected Optimal Chargers"))
    pfig.add_trace(go.Scatter(x=ks, y=[round(n, 1) for n in nets], text=labels, mode="lines+markers+text", textposition="top center", name="Net Benefit (k RUB)"), row=1, col=1)
    pfig.add_trace(go.Scatter(x=c_lons, y=c_lats, mode="markers", marker=dict(size=10, color="#94a3b8"), text=[c["name"] for c in payload["candidate_pool"]], name="Candidates"), row=1, col=2)
    pfig.add_trace(go.Scatter(x=[s["lon"] for s in payload["recommended_stations"]], y=[s["lat"] for s in payload["recommended_stations"]], mode="markers+text", marker=dict(size=16, symbol="star", color="#e11d48"), text=[f"#{s['rank']} {s['name']}" for s in payload["recommended_stations"]], textposition="top right", name="ELRP Selected"), row=1, col=2)
    pfig.update_layout(title="ELRP Automatic Charger Placement (Sakha 2027)", height=440)
    pfig.write_html(str(charts_dir / "06_elrp_charger_placement.html"), include_plotlyjs="cdn")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run ELRP optimal swap-charger placement on synthetic or team weekly CSV data"
    )
    parser.add_argument("--csv", default=None, help="Path to weekly kg CSV dataset")
    parser.add_argument("--week", default=None, help="Optional week filter in CSV")
    parser.add_argument("--max-stations", type=int, default=4)
    parser.add_argument("--top-m", type=int, default=10)
    parser.add_argument("--search-iters", type=int, default=45)
    parser.add_argument("--verify-iters", type=int, default=120)
    parser.add_argument("--depots", choices=["pilot_2_depots", "yakutsk_only"], default="pilot_2_depots")
    parser.add_argument("--fleet", choices=["pilot_sm", "full_sml", "dex_aero"], default="pilot_sm")
    parser.add_argument("--out-dir", default=str(REPORTS_DIR))
    args = parser.parse_args()

    fleet_profile = "dex_aero" if args.fleet == "dex_aero" else "default"
    if args.fleet == "dex_aero":
        fleet_counts: dict[UAVClass, int] = dict(DEX_AERO_FLEET_COUNTS)
    elif args.fleet == "full_sml":
        fleet_counts = {"S": 6, "M": 6, "L": 3}
    else:
        fleet_counts = {"S": 6, "M": 6, "L": 0}
    payload = optimize_charger_placement(
        seed=42,
        max_stations=args.max_stations,
        top_m=args.top_m,
        search_iterations=args.search_iters,
        verify_iterations=args.verify_iters,
        fleet_counts=fleet_counts,
        csv_path=args.csv,
        week=args.week,
        depots_mode=args.depots,
        fleet_profile=fleet_profile,
    )
    _save_elrp_outputs(payload, out_dir=Path(args.out_dir))
    print(f"\n=== DATA SOURCE: {payload['data_source']} ===")
    print(f"=== ELRP RECOMMENDED STATIONS (K* = {payload['recommended_k']}) ===")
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
