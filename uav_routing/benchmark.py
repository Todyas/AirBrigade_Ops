"""Benchmark suite for HF-EVRP-PC-L:
1) 4-Solver comparison (Naive, Greedy, Classic Distance VRP, ALNS)
2) Exact vs ALNS Optimality Gap on Hangalassky 8-node cluster
3) 5-step Ablation Study
4) Temperature & Charger-count Sensitivity Analysis

Outputs JSON, Markdown summary, Matplotlib PNGs, and interactive Plotly HTML charts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .physics import GeoCache
from .solver_alns import ALNSSolver, ExactBranchAndBoundSolver
from .solver_baselines import (
    ClassicDistanceVRPSolver,
    GreedyStackingSolver,
    NaivePointToPointSolver,
)
from .synthetic_data import generate_hangalassky_cluster, generate_yakutia_instance

REPORTS_DIR = Path("reports")
CHARTS_DIR = REPORTS_DIR / "charts"


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Format a DataFrame as a GFM pipe table without external tabulate dependency."""
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for row in df.itertuples(index=False, name=None):
        vals = [f"{v:.2f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def run_solver_comparison(seed: int = 42) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compare all 4 solvers on the 38-settlement Yakutia offseason ice-drift instance."""
    instance = generate_yakutia_instance(
        seed=seed, season_mode="offseason_ice_drift", num_chargers=3
    )
    geo = GeoCache(instance)

    solvers = [
        NaivePointToPointSolver(),
        GreedyStackingSolver(),
        ClassicDistanceVRPSolver(),
        ALNSSolver(seed=seed, iterations=120),
    ]

    rows: list[dict[str, Any]] = []
    alns_json: dict[str, Any] = {}
    for solver in solvers:
        res = solver.solve(instance, geo=geo)
        m = res.metrics
        rows.append(
            {
                "solver": m.solver_name,
                "cost_per_kg": m.cost_per_kg,
                "total_km": m.total_km,
                "load_factor_pct": m.load_factor_pct,
                "backhaul_pct": m.backhaul_pct,
                "net_benefit_rub": m.net_benefit_rub,
                "planned_net_benefit_rub": m.planned_net_benefit_rub,
                "served_orders_pct": m.served_orders_pct,
                "energy_feasible_pct": m.energy_feasible_pct,
                "runtime_ms": m.runtime_ms,
                "total_routes": m.total_routes,
                "total_charges": m.total_charges,
            }
        )
        if isinstance(solver, ALNSSolver):
            alns_json = res.to_json_dict()

    return rows, alns_json


def run_optimality_gap(seed: int = 42) -> dict[str, Any]:
    """Measure Optimality Gap % of ALNS vs Exact Branch-and-Bound on an 8-node cluster."""
    cluster = generate_hangalassky_cluster(
        seed=seed, season_mode="offseason_ice_drift", num_customers=8
    )
    geo = GeoCache(cluster)

    exact_res = ExactBranchAndBoundSolver(allow_chargers=True).solve(cluster, geo=geo)
    alns_res = ALNSSolver(seed=seed, iterations=150).solve(cluster, geo=geo)

    exact_val = exact_res.metrics.net_benefit_rub
    alns_val = alns_res.metrics.net_benefit_rub
    gap_pct = (
        max(0.0, (exact_val - alns_val) / exact_val * 100.0) if exact_val > 1e-6 else 0.0
    )

    return {
        "cluster_orders": len(cluster.orders),
        "exact_net_benefit_rub": round(exact_val, 2),
        "alns_net_benefit_rub": round(alns_val, 2),
        "optimality_gap_pct": round(gap_pct, 3),
        "exact_cost_per_kg": exact_res.metrics.cost_per_kg,
        "alns_cost_per_kg": alns_res.metrics.cost_per_kg,
        "exact_runtime_ms": exact_res.metrics.runtime_ms,
        "alns_runtime_ms": alns_res.metrics.runtime_ms,
        "exact_routes": exact_res.metrics.total_routes,
        "alns_routes": alns_res.metrics.total_routes,
    }


def run_ablation_study(seed: int = 42) -> list[dict[str, Any]]:
    """5-step Ablation Study isolating each algorithmic mechanism."""
    instance = generate_yakutia_instance(
        seed=seed, season_mode="offseason_ice_drift", num_chargers=3
    )
    geo = GeoCache(instance)

    # Step 1: Pendulums (no stacking, no chargers, no backhaul, no filter)
    inst_no_bh = generate_yakutia_instance(
        seed=seed, season_mode="offseason_ice_drift", num_chargers=3
    )
    inst_no_bh.allow_backhaul = False
    r1 = NaivePointToPointSolver().solve(inst_no_bh, geo=GeoCache(inst_no_bh))

    # Step 2: + Stacking (greedy stacking without weight ordering, chargers, backhaul, or filter)
    r2 = GreedyStackingSolver().solve(inst_no_bh, geo=GeoCache(inst_no_bh))

    # Step 3: + Rings & Weight-Order (ALNS rings + weight-first local search, no chargers/backhaul/filter)
    r3 = ALNSSolver(
        seed=seed,
        iterations=120,
        allow_chargers=False,
        allow_backhaul=False,
        enable_economic_filter=False,
        enable_weight_order=True,
        name="3. + Rings & Weight-Order",
    ).solve(instance, geo=geo)

    # Step 4: + Chargers & Backhaul (no economic filter)
    r4 = ALNSSolver(
        seed=seed,
        iterations=120,
        allow_chargers=True,
        allow_backhaul=True,
        enable_economic_filter=False,
        enable_weight_order=True,
        name="4. + Chargers & Backhaul",
    ).solve(instance, geo=geo)

    # Step 5: + Economic Filter (Full HF-EVRP-PC-L)
    r5 = ALNSSolver(
        seed=seed,
        iterations=120,
        allow_chargers=True,
        allow_backhaul=True,
        enable_economic_filter=True,
        enable_weight_order=True,
        name="5. + Economic Filter (Full)",
    ).solve(instance, geo=geo)

    steps = [
        ("1. Pendulums", r1.metrics),
        ("2. + Stacking", r2.metrics),
        ("3. + Rings & Weight-Order", r3.metrics),
        ("4. + Chargers & Backhaul", r4.metrics),
        ("5. + Economic Filter (Full)", r5.metrics),
    ]
    rows: list[dict[str, Any]] = []
    for label, m in steps:
        rows.append(
            {
                "stage": label,
                "cost_per_kg": m.cost_per_kg,
                "net_benefit_rub": m.net_benefit_rub,
                "load_factor_pct": m.load_factor_pct,
                "backhaul_pct": m.backhaul_pct,
                "total_km": m.total_km,
                "served_orders_pct": m.served_orders_pct,
                "energy_feasible_pct": m.energy_feasible_pct,
            }
        )
    return rows


def run_sensitivity_analysis(seed: int = 42) -> dict[str, list[dict[str, Any]]]:
    """Sensitivity sweeps across temperatures (+15..-35C) and charger counts (1, 3, 5)."""
    temps = [15, 0, -15, -25, -35]
    temp_rows: list[dict[str, Any]] = []
    for t in temps:
        season = "summer" if t >= 0 else ("offseason_ice_drift" if t >= -15 else "winter_cold")
        inst = generate_yakutia_instance(
            seed=seed, season_mode=season, num_chargers=3, temp_override_c=float(t)
        )
        geo = GeoCache(inst)
        alns = ALNSSolver(seed=seed, iterations=120).solve(inst, geo=geo).metrics
        classic = ClassicDistanceVRPSolver().solve(inst, geo=geo).metrics
        temp_rows.append(
            {
                "temp_c": t,
                "alns_cost_per_kg": alns.cost_per_kg,
                "alns_net_benefit_rub": alns.net_benefit_rub,
                "alns_served_pct": alns.served_orders_pct,
                "alns_energy_feasible_pct": alns.energy_feasible_pct,
                "alns_charges": alns.total_charges,
                "classic_energy_feasible_pct": classic.energy_feasible_pct,
            }
        )

    charger_counts = [0, 1, 3, 5]
    charger_rows: list[dict[str, Any]] = []
    for n_ch in charger_counts:
        inst = generate_yakutia_instance(
            seed=seed, season_mode="winter_cold", num_chargers=n_ch, temp_override_c=-20.0
        )
        geo = GeoCache(inst)
        m = ALNSSolver(
            seed=seed, iterations=120, allow_chargers=(n_ch > 0)
        ).solve(inst, geo=geo).metrics
        charger_rows.append(
            {
                "num_chargers": n_ch,
                "cost_per_kg": m.cost_per_kg,
                "net_benefit_rub": m.net_benefit_rub,
                "served_orders_pct": m.served_orders_pct,
                "total_charges": m.total_charges,
                "total_km": m.total_km,
            }
        )

    # Realistic 2027 pilot fleet (S=6, M=6, L=0 — no heavy 150 kg drones yet): 0 vs 1 vs 3 vs 5 chargers
    pilot_sm_rows: list[dict[str, Any]] = []
    for season, temp in [("offseason_ice_drift", -10.0), ("winter_cold", -20.0)]:
        for n_ch in charger_counts:
            inst = generate_yakutia_instance(
                seed=seed,
                season_mode=season,
                num_chargers=n_ch,
                temp_override_c=temp,
                fleet_counts={"S": 6, "M": 6, "L": 0},
            )
            geo = GeoCache(inst)
            m = ALNSSolver(
                seed=seed, iterations=120, allow_chargers=(n_ch > 0)
            ).solve(inst, geo=geo).metrics
            pilot_sm_rows.append(
                {
                    "season": season,
                    "temp_c": temp,
                    "num_chargers": n_ch,
                    "cost_per_kg": m.cost_per_kg,
                    "net_benefit_rub": m.net_benefit_rub,
                    "served_orders_pct": m.served_orders_pct,
                    "total_charges": m.total_charges,
                    "total_km": m.total_km,
                    "total_routes": m.total_routes,
                }
            )

    return {
        "temperature": temp_rows,
        "chargers": charger_rows,
        "chargers_pilot_sm": pilot_sm_rows,
    }


def compute_station_economics(pilot_sm_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute CAPEX, OPEX, and payback for 0 / 1 / 3 / 5 swap-charging stations [Assumption]."""
    capex_per_station_rub = 4_000_000.0
    opex_per_station_month_rub = 150_000.0
    offseason_rows = {
        int(r["num_chargers"]): r
        for r in pilot_sm_rows
        if r["season"] == "offseason_ice_drift"
    }
    econ_rows: list[dict[str, Any]] = []
    for n_ch in (0, 1, 3, 5):
        r = offseason_rows[n_ch]
        weekly_net = float(r["net_benefit_rub"])
        monthly_gross_benefit = weekly_net * 4.0
        monthly_opex = n_ch * opex_per_station_month_rub
        monthly_net_cashflow = monthly_gross_benefit - monthly_opex
        capex = n_ch * capex_per_station_rub
        payback_months = (
            round(capex / monthly_net_cashflow, 1)
            if (capex > 0 and monthly_net_cashflow > 0)
            else 0.0
        )
        payback_2x_months = (
            round(capex / (monthly_gross_benefit * 2.0 - monthly_opex), 1)
            if (capex > 0 and (monthly_gross_benefit * 2.0 - monthly_opex) > 0)
            else 0.0
        )
        econ_rows.append(
            {
                "num_chargers": n_ch,
                "capex_mln_rub": round(capex / 1_000_000.0, 1),
                "opex_k_rub_month": round(monthly_opex / 1_000.0, 1),
                "pilot_benefit_k_rub_month": round(monthly_gross_benefit / 1_000.0, 1),
                "net_cashflow_k_rub_month": round(monthly_net_cashflow / 1_000.0, 1),
                "payback_pilot_months": payback_months,
                "payback_2x_scale_months": payback_2x_months,
                "served_orders_pct": r["served_orders_pct"],
                "cost_per_kg": r["cost_per_kg"],
            }
        )
    return econ_rows


def _save_charts(
    comp_rows: list[dict[str, Any]],
    gap_info: dict[str, Any],
    ablation_rows: list[dict[str, Any]],
    sens_info: dict[str, list[dict[str, Any]]],
) -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    # 1. Solver Comparison PNG + Plotly
    df_c = pd.DataFrame(comp_rows)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    colors = ["#94a3b8", "#64748b", "#f59e0b", "#059669"]

    axes[0].bar(df_c["solver"], df_c["cost_per_kg"], color=colors)
    axes[0].set_title("Unit Delivery Cost (RUB/kg)")
    axes[0].tick_params(axis="x", rotation=20)
    for i, v in enumerate(df_c["cost_per_kg"]):
        axes[0].text(i, v + 30, f"{v:.0f}", ha="center", fontweight="bold")

    axes[1].bar(df_c["solver"], df_c["net_benefit_rub"] / 1000.0, color=colors)
    axes[1].set_title("Feasible Net Benefit (k RUB)")
    axes[1].tick_params(axis="x", rotation=20)
    for i, v in enumerate(df_c["net_benefit_rub"] / 1000.0):
        axes[1].text(i, v + 5, f"{v:.1f}k", ha="center", fontweight="bold")

    axes[2].bar(df_c["solver"], df_c["energy_feasible_pct"], color=colors)
    axes[2].set_ylim(0, 115)
    axes[2].set_title("Real-Physics Energy Feasibility (%)")
    axes[2].tick_params(axis="x", rotation=20)
    for i, v in enumerate(df_c["energy_feasible_pct"]):
        axes[2].text(i, v + 2, f"{v:.1f}%", ha="center", fontweight="bold")

    fig.suptitle("HF-EVRP-PC-L vs Baselines (Yakutia, Offseason -10C, seed=42)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "01_solver_comparison.png", dpi=160)
    plt.close(fig)

    pfig1 = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=("Unit Cost (RUB/kg)", "Net Benefit (RUB)", "Energy Feasibility (%)"),
    )
    pfig1.add_trace(go.Bar(x=df_c["solver"], y=df_c["cost_per_kg"], marker_color=colors, name="RUB/kg"), row=1, col=1)
    pfig1.add_trace(go.Bar(x=df_c["solver"], y=df_c["net_benefit_rub"], marker_color=colors, name="Net Benefit"), row=1, col=2)
    pfig1.add_trace(go.Bar(x=df_c["solver"], y=df_c["energy_feasible_pct"], marker_color=colors, name="Feasible %"), row=1, col=3)
    pfig1.update_layout(title="4-Solver Comparison (Yakutia, seed=42)", showlegend=False, height=420)
    pfig1.write_html(str(CHARTS_DIR / "01_solver_comparison.html"), include_plotlyjs="cdn")

    # 2. Optimality Gap PNG + Plotly
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    labels = ["Exact Branch-and-Bound", "HF-EVRP-PC-L (ALNS)"]
    vals = [gap_info["exact_net_benefit_rub"], gap_info["alns_net_benefit_rub"]]
    bars = ax.bar(labels, vals, color=["#2563eb", "#059669"], width=0.5)
    for b, v, rt in zip(bars, vals, [gap_info["exact_runtime_ms"], gap_info["alns_runtime_ms"]]):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            v * 1.02,
            f"{v:,.0f} RUB\n({rt:.1f} ms)",
            ha="center",
            fontweight="bold",
        )
    ax.set_ylim(0, max(vals) * 1.22 if max(vals) > 0 else 1.0)
    ax.set_ylabel("Net Benefit (RUB)")
    ax.set_title(
        f"Optimality Gap on 8-Node Hangalassky Cluster: {gap_info['optimality_gap_pct']:.2f}%",
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "02_optimality_gap.png", dpi=160)
    plt.close(fig)

    pfig2 = go.Figure(
        go.Bar(x=labels, y=vals, marker_color=["#2563eb", "#059669"], text=[f"{v:,.0f} RUB" for v in vals], textposition="outside")
    )
    pfig2.update_layout(
        title=f"ALNS vs Exact Optimality Gap ({gap_info['optimality_gap_pct']:.2f}%)",
        yaxis_title="Net Benefit (RUB)",
        height=400,
    )
    pfig2.write_html(str(CHARTS_DIR / "02_optimality_gap.html"), include_plotlyjs="cdn")

    # 3. Ablation Study PNG + Plotly
    df_a = pd.DataFrame(ablation_rows)
    fig, ax1 = plt.subplots(figsize=(10.5, 4.8))
    x = range(len(df_a))
    ax1.bar(x, df_a["cost_per_kg"], color="#3b82f6", alpha=0.82, width=0.55, label="Cost per kg (RUB/kg)")
    ax1.set_ylabel("Cost per kg (RUB/kg)", color="#1d4ed8")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(df_a["stage"], rotation=15, ha="right")

    ax2 = ax1.twinx()
    ax2.plot(list(x), df_a["net_benefit_rub"] / 1000.0, color="#059669", marker="o", linewidth=2.5, label="Net Benefit (k RUB)")
    ax2.set_ylabel("Net Benefit (k RUB)", color="#047857")
    ax1.set_title("Ablation Study: Marginal Impact of Each Algorithmic Component", fontweight="bold")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "03_ablation_study.png", dpi=160)
    plt.close(fig)

    pfig3 = make_subplots(specs=[[{"secondary_y": True}]])
    pfig3.add_trace(go.Bar(x=df_a["stage"], y=df_a["cost_per_kg"], name="Cost/kg (RUB)"), secondary_y=False)
    pfig3.add_trace(go.Scatter(x=df_a["stage"], y=df_a["net_benefit_rub"], name="Net Benefit (RUB)", mode="lines+markers"), secondary_y=True)
    pfig3.update_layout(title="Ablation Study (Yakutia, seed=42)", height=420)
    pfig3.write_html(str(CHARTS_DIR / "03_ablation_study.html"), include_plotlyjs="cdn")

    # 4. Sensitivity Analysis PNG + Plotly
    df_t = pd.DataFrame(sens_info["temperature"])
    df_ch = pd.DataFrame(sens_info["chargers"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

    axes[0].plot(df_t["temp_c"], df_t["alns_net_benefit_rub"] / 1000.0, marker="o", linewidth=2.3, color="#059669", label="ALNS Net Benefit (k RUB)")
    axes[0].set_xlabel("Ambient Temperature (C)")
    axes[0].set_ylabel("ALNS Net Benefit (k RUB)", color="#047857")
    axes[0].set_title("Temperature Sensitivity (+15C to -35C)")
    ax_t2 = axes[0].twinx()
    ax_t2.plot(df_t["temp_c"], df_t["alns_energy_feasible_pct"], marker="s", linestyle="--", color="#2563eb", label="ALNS Energy Feasible %")
    ax_t2.plot(df_t["temp_c"], df_t["classic_energy_feasible_pct"], marker="^", linestyle=":", color="#ef4444", label="Classic VRP Feasible %")
    ax_t2.set_ylabel("Energy Feasibility (%)")
    ax_t2.set_ylim(0, 112)
    ax_t2.legend(loc="lower left", fontsize=8)

    axes[1].bar([str(n) for n in df_ch["num_chargers"]], df_ch["served_orders_pct"], color="#0284c7", width=0.45)
    axes[1].set_xlabel("Enabled Chargers")
    axes[1].set_ylabel("Served Orders (%)")
    axes[1].set_ylim(0, 105)
    axes[1].set_title("Charger Infrastructure Sensitivity (-20C, 0 vs 1 vs 3 vs 5)")
    for i, (s, nb) in enumerate(zip(df_ch["served_orders_pct"], df_ch["net_benefit_rub"])):
        axes[1].text(i, s + 2.5, f"{s:.1f}%\n({nb/1000:.0f}k RUB)", ha="center", fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "04_sensitivity_analysis.png", dpi=160)
    plt.close(fig)

    pfig4 = make_subplots(rows=1, cols=2, subplot_titles=("Temperature Sensitivity", "Chargers Sensitivity (0 vs 1 vs 3 vs 5)"))
    pfig4.add_trace(go.Scatter(x=df_t["temp_c"], y=df_t["alns_energy_feasible_pct"], name="ALNS Feasible %", mode="lines+markers"), row=1, col=1)
    pfig4.add_trace(go.Scatter(x=df_t["temp_c"], y=df_t["classic_energy_feasible_pct"], name="Classic VRP Feasible %", mode="lines+markers"), row=1, col=1)
    pfig4.add_trace(go.Bar(x=[f"{n} chargers" for n in df_ch["num_chargers"]], y=df_ch["served_orders_pct"], name="Served %"), row=1, col=2)
    pfig4.update_layout(title="Sensitivity Analysis (Temperature & Chargers)", height=420)
    pfig4.write_html(str(CHARTS_DIR / "04_sensitivity_analysis.html"), include_plotlyjs="cdn")

    # 5. Direct Comparison: With vs Without Chargers (2027 S+M Pilot Fleet)
    df_sm = pd.DataFrame(sens_info["chargers_pilot_sm"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for season_label, color in [("offseason_ice_drift", "#059669"), ("winter_cold", "#2563eb")]:
        sub = df_sm[df_sm["season"] == season_label]
        axes[0].plot(sub["num_chargers"], sub["served_orders_pct"], marker="o", linewidth=2.3, color=color, label=season_label)
        axes[1].plot(sub["num_chargers"], sub["net_benefit_rub"] / 1000.0, marker="s", linewidth=2.3, color=color, label=season_label)
    axes[0].set_xticks([0, 1, 3, 5])
    axes[0].set_xlabel("Enabled Chargers")
    axes[0].set_ylabel("Served Orders (%)")
    axes[0].set_ylim(0, 70)
    axes[0].set_title("2027 S+M Pilot Fleet: Order Coverage (0 vs 1 vs 3 vs 5 Chargers)")
    axes[0].legend()
    axes[1].set_xticks([0, 1, 3, 5])
    axes[1].set_xlabel("Enabled Chargers")
    axes[1].set_ylabel("Weekly Net Benefit (k RUB)")
    axes[1].set_title("2027 S+M Pilot Fleet: Net Benefit (0 vs 1 vs 3 vs 5 Chargers)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "05_chargers_vs_no_chargers.png", dpi=160)
    plt.close(fig)

    pfig5 = make_subplots(rows=1, cols=2, subplot_titles=("Served Orders % (S+M Fleet)", "Weekly Net Benefit RUB (S+M Fleet)"))
    for season_label, color in [("offseason_ice_drift", "#059669"), ("winter_cold", "#2563eb")]:
        sub = df_sm[df_sm["season"] == season_label]
        pfig5.add_trace(go.Scatter(x=sub["num_chargers"], y=sub["served_orders_pct"], name=f"{season_label} served%", mode="lines+markers", line=dict(color=color)), row=1, col=1)
        pfig5.add_trace(go.Scatter(x=sub["num_chargers"], y=sub["net_benefit_rub"], name=f"{season_label} net", mode="lines+markers", line=dict(color=color)), row=1, col=2)
    pfig5.update_layout(title="With vs Without Chargers (2027 S+M Pilot Fleet)", height=420)
    pfig5.write_html(str(CHARTS_DIR / "05_chargers_vs_no_chargers.html"), include_plotlyjs="cdn")


def run_all_benchmarks(seed: int = 42) -> dict[str, Any]:
    """Run all 4 benchmark suites + station economics, save JSON/Markdown/PNG/HTML artifacts, and return payload."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    comp_rows, alns_json = run_solver_comparison(seed=seed)
    gap_info = run_optimality_gap(seed=seed)
    ablation_rows = run_ablation_study(seed=seed)
    sens_info = run_sensitivity_analysis(seed=seed)
    station_econ = compute_station_economics(sens_info["chargers_pilot_sm"])

    _save_charts(comp_rows, gap_info, ablation_rows, sens_info)

    payload: dict[str, Any] = {
        "seed": seed,
        "solver_comparison": comp_rows,
        "optimality_gap": gap_info,
        "ablation_study": ablation_rows,
        "sensitivity_analysis": sens_info,
        "station_economics_assumptions": station_econ,
        "alns_sample_output": alns_json,
    }

    json_path = REPORTS_DIR / "benchmark_results.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown report for quick review & pitch slides
    df_comp = pd.DataFrame(comp_rows)
    df_abl = pd.DataFrame(ablation_rows)
    df_temp = pd.DataFrame(sens_info["temperature"])
    df_ch = pd.DataFrame(sens_info["chargers"])
    df_sm = pd.DataFrame(sens_info["chargers_pilot_sm"])
    df_econ = pd.DataFrame(station_econ)

    md_lines = [
        "# HF-EVRP-PC-L Benchmark Results (Yakutia Pilot, seed=42)",
        "",
        "## 1. 4-Solver Comparison",
        _df_to_markdown(df_comp),
        "",
        "## 2. Optimality Gap (ALNS vs Exact Branch-and-Bound, 8-Node Hangalassky Cluster)",
        f"- Exact Net Benefit: **{gap_info['exact_net_benefit_rub']:,.2f} RUB** ({gap_info['exact_runtime_ms']:.2f} ms)",
        f"- ALNS Net Benefit: **{gap_info['alns_net_benefit_rub']:,.2f} RUB** ({gap_info['alns_runtime_ms']:.2f} ms)",
        f"- **Optimality Gap: {gap_info['optimality_gap_pct']:.3f}%**",
        "",
        "## 3. Ablation Study",
        _df_to_markdown(df_abl),
        "",
        "## 4. Sensitivity Analysis — Ambient Temperature",
        _df_to_markdown(df_temp),
        "",
        "## 5. Sensitivity Analysis — Number of Enabled Chargers (-20C, S+M+L Fleet)",
        _df_to_markdown(df_ch),
        "",
        "## 6. Direct Comparison: With vs Without Chargers (2027 S+M Pilot Fleet)",
        _df_to_markdown(df_sm),
        "",
        "## 7. Station Unit Economics (CAPEX 4.0M RUB/station, OPEX 150k RUB/mo/station [Assumption])",
        _df_to_markdown(df_econ),
        "",
    ]
    (REPORTS_DIR / "benchmark_summary.md").write_text("\n".join(md_lines), encoding="utf-8")

    return payload


def main() -> None:
    payload = run_all_benchmarks(seed=42)
    print("\n=== 1. 4-SOLVER COMPARISON (Yakutia, offseason -10C, seed=42) ===")
    print(pd.DataFrame(payload["solver_comparison"]).to_string(index=False))
    print("\n=== 2. OPTIMALITY GAP (ALNS vs Exact, 8-node cluster) ===")
    print(json.dumps(payload["optimality_gap"], indent=2))
    print("\n=== 3. ABLATION STUDY ===")
    print(pd.DataFrame(payload["ablation_study"]).to_string(index=False))
    print("\n=== 4. TEMPERATURE SENSITIVITY ===")
    print(pd.DataFrame(payload["sensitivity_analysis"]["temperature"]).to_string(index=False))
    print("\n=== 5. CHARGER SENSITIVITY (-20C) ===")
    print(pd.DataFrame(payload["sensitivity_analysis"]["chargers"]).to_string(index=False))


if __name__ == "__main__":
    main()
