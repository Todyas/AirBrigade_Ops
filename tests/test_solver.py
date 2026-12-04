"""Unit tests for physical model, hard constraints, pruning, optimality gap, and solver quality."""

from __future__ import annotations

import math

import pytest

from uav_routing import (
    ALNSSolver,
    Charger,
    ExactBranchAndBoundSolver,
    GeoCache,
    GreedyStackingSolver,
    NaivePointToPointSolver,
    Node,
    Order,
    ProblemInstance,
    WeatherConditions,
    available_battery_kwh,
    build_default_fleet,
    generate_hangalassky_cluster,
    generate_yakutia_instance,
    insert_best_charger,
    simulate_route_energy,
    temp_degradation_factor,
)


def test_heavy_cargo_dropped_first_saves_energy() -> None:
    """Dropping the heavier cargo first on a symmetric ring with zero wind uses strictly less energy."""
    depot = Node("DEPOT", "Base", "DEPOT", 62.0000, 129.7000)
    # Equilateral-symmetric layout around depot
    node_a = Node("A", "Village A (Heavy)", "CUSTOMER", 62.2000, 129.7000)
    node_b = Node("B", "Village B (Light)", "CUSTOMER", 62.1000, 130.0800)

    inst = ProblemInstance(
        nodes={"DEPOT": depot, "A": node_a, "B": node_b},
        depots={"DEPOT": depot},
        chargers={},
        fleet=build_default_fleet(),
        fleet_counts={"S": 2, "M": 2, "L": 1},
        orders=[
            Order("O_HEAVY", "A", delivery_kg=16.0, backhaul_kg=0.0, volume_l=20.0, alt_cost_rub=30000.0),
            Order("O_LIGHT", "B", delivery_kg=2.0, backhaul_kg=0.0, volume_l=5.0, alt_cost_rub=12000.0),
        ],
        weather=WeatherConditions(temp_c=5.0, wind_speed_ms=0.0, gusts_ms=0.0),
        allow_backhaul=False,
    )
    geo = GeoCache(inst)
    uav = inst.fleet["M"]

    heavy_first = simulate_route_energy(
        ["DEPOT", "A", "B", "DEPOT"], inst.orders, uav, inst.weather, inst, geo=geo
    )
    light_first = simulate_route_energy(
        ["DEPOT", "B", "A", "DEPOT"], inst.orders, uav, inst.weather, inst, geo=geo
    )

    assert heavy_first.feasible and light_first.feasible
    assert math.isclose(heavy_first.total_dist_km, light_first.total_dist_km, rel_tol=1e-6)
    assert heavy_first.total_energy_kwh < light_first.total_energy_kwh
    assert heavy_first.min_battery_pct > light_first.min_battery_pct


def test_temperature_degradation_and_min_temp() -> None:
    """Verify linear cold degradation (1.0 >=0C, 0.8 at -20C, 0.6 at -40C) and min_temp_c grounding."""
    fleet = build_default_fleet()
    s_uav = fleet["S"]  # min_temp_c = -20
    l_uav = fleet["L"]  # min_temp_c = -40

    assert temp_degradation_factor(s_uav, 10.0) == 1.0
    assert temp_degradation_factor(s_uav, 0.0) == 1.0
    assert math.isclose(temp_degradation_factor(s_uav, -20.0), 0.80, abs_tol=1e-9)
    assert temp_degradation_factor(s_uav, -21.0) == 0.0

    assert math.isclose(temp_degradation_factor(l_uav, -20.0), 0.80, abs_tol=1e-9)
    assert math.isclose(temp_degradation_factor(l_uav, -40.0), 0.60, abs_tol=1e-9)
    assert math.isclose(
        available_battery_kwh(l_uav, -40.0, reserve_ratio=0.20),
        40.0 * 0.60 * 0.80,
        abs_tol=1e-9,
    )


def test_fast_eval_matches_full_simulation() -> None:
    """Ensure fast_evaluate_route agrees exactly with simulate_route_energy with & without chargers."""
    from uav_routing import fast_evaluate_route

    inst = generate_yakutia_instance(seed=42, season_mode="offseason_ice_drift", num_chargers=5)
    geo = GeoCache(inst)
    # Compatible right-bank medical/commercial orders using swap + fast_charge stations
    orders = [o for o in inst.orders if o.node_id in {"KERDEM", "TIT_EBYA", "KACHIKATTSY"}]
    uav = inst.fleet["S"]

    for seq in (
        ["POKROVSK", "TIT_EBYA", "KERDEM", "KACHIKATTSY", "POKROVSK"],
        ["POKROVSK", "TIT_EBYA", "CH_OKTEMTSY", "KACHIKATTSY", "POKROVSK"],
    ):
        fast_res = fast_evaluate_route(seq, orders, uav, inst.weather, inst, geo)
        full_res = simulate_route_energy(seq, orders, uav, inst.weather, inst, geo=geo)

        assert fast_res[0] == full_res.feasible
        if full_res.feasible:
            assert math.isclose(fast_res[1], full_res.net_benefit_rub, abs_tol=1e-4)
            assert math.isclose(fast_res[2], full_res.cost_total_rub, abs_tol=1e-4)
            assert math.isclose(fast_res[3], full_res.min_battery_pct, abs_tol=1e-2)
            assert math.isclose(fast_res[4], full_res.total_energy_kwh, abs_tol=1e-4)
            assert fast_res[5] == full_res.charges_count


def test_charger_insertion_rescues_long_route() -> None:
    """A route that violates 20% reserve directly is rescued by insert_best_charger."""
    depot = Node("DEPOT", "Yakutsk", "DEPOT", 62.0392, 129.7358)
    # ~32.5 km one-way (~65 km round trip) exceeds S-class 20% reserve (~34 km),
    # while midpoint swap charger splits into ~20 km + ~13 km legs.
    mid_charger = Charger(
        "CH_MID", "Midway Swap", 62.1800, 129.9800, mode="swap", turnaround_min=10.0, charge_cost_rub=800.0
    )
    far_node = Node("FAR", "Far Village", "CUSTOMER", 62.2600, 130.1100)
    inst = ProblemInstance(
        nodes={"DEPOT": depot, "FAR": far_node},
        depots={"DEPOT": depot},
        chargers={"CH_MID": mid_charger},
        fleet=build_default_fleet(),
        fleet_counts={"S": 2, "M": 0, "L": 0},
        orders=[Order("O_FAR", "FAR", delivery_kg=5.0, backhaul_kg=2.0, volume_l=12.0, alt_cost_rub=25000.0)],
        weather=WeatherConditions(temp_c=-15.0, wind_speed_ms=3.0),
    )
    geo = GeoCache(inst)
    s_uav = inst.fleet["S"]

    direct = simulate_route_energy(["DEPOT", "FAR", "DEPOT"], inst.orders, s_uav, inst.weather, inst, geo=geo)
    assert not direct.energy_feasible

    rescued = insert_best_charger("DEPOT", ["FAR"], inst.orders, s_uav, inst, geo)
    assert rescued is not None
    seq_c, ev_c = rescued
    assert "CH_MID" in seq_c
    assert ev_c[0] is True
    assert ev_c[3] >= 20.0

    plan = simulate_route_energy(seq_c, inst.orders, s_uav, inst.weather, inst, geo=geo)
    assert plan.feasible
    assert plan.charges_count >= 1
    assert plan.min_battery_pct >= 20.0


@pytest.mark.parametrize("season", ["summer", "offseason_ice_drift", "winter_cold"])
def test_alns_respects_all_hard_constraints(season: str) -> None:
    """No ALNS route may violate 20% battery reserve, payload/volume, temp limit, ERA gate, or profitability."""
    inst = generate_yakutia_instance(seed=42, season_mode=season, num_chargers=3)
    res = ALNSSolver(seed=42, iterations=120).solve(inst)

    assert len(res.routes) > 0
    for r in res.routes:
        uav = inst.fleet[r.uav_class]
        assert r.feasible, f"Route {r.route_id} infeasible: {r.violation_reasons}"
        assert r.energy_feasible
        assert r.weather_feasible
        assert r.era_feasible
        assert r.capacity_feasible
        assert r.min_battery_pct >= 20.0 - 1e-6
        assert r.peak_cargo_kg <= uav.max_payload_kg + 1e-6
        assert r.peak_volume_l <= uav.max_volume_l + 1e-6
        assert inst.weather.temp_c >= uav.min_temp_c
        assert uav.era_lk_active and uav.drone_id_enabled
        assert r.net_benefit_rub > 0.0

    assert len(res.decisions) == len(inst.orders)
    for d in res.decisions:
        assert d.decision_reason.strip() != ""


def test_era_glonass_blocking() -> None:
    """When ERA-GLONASS LK is inactive for all UAVs, 0 routes launch and orders report ERA block."""
    inst = generate_yakutia_instance(seed=42, era_active_classes=())
    res = ALNSSolver(seed=42, iterations=60).solve(inst)

    assert len(res.routes) == 0
    assert res.metrics.served_orders == 0
    assert all(d.status == "DEFERRED" for d in res.decisions)
    assert all("ERA-GLONASS" in d.decision_reason for d in res.decisions)


def test_unprofitable_isolated_order_rejected() -> None:
    """An isolated small-weight order with low alternative value must go to GROUND_ONLY/DEFERRED."""
    inst = generate_yakutia_instance(seed=42, season_mode="summer")
    # Keep only one small year-round village with tiny alt value
    inst.orders = [
        Order(
            order_id="ORD_LOSS",
            node_id="MAGARAS",
            delivery_kg=1.0,
            backhaul_kg=0.0,
            volume_l=2.5,
            category="ecom",
            priority="standard",
            alt_cost_rub=450.0,
            backhaul_alt_value_rub=0.0,
            urgency_value_rub=0.0,
        )
    ]
    res = ALNSSolver(seed=42, iterations=40).solve(inst)

    assert len(res.routes) == 0
    assert res.metrics.served_orders == 0
    assert len(res.decisions) == 1
    d = res.decisions[0]
    assert d.status in {"GROUND_ONLY", "DEFERRED"}
    assert "rub/kg" in d.decision_reason


def test_alns_beats_naive_and_greedy_seed42() -> None:
    """ALNS strictly outperforms Naive and Greedy on net_benefit_rub and cost_per_kg in < 3s."""
    inst = generate_yakutia_instance(seed=42, season_mode="offseason_ice_drift", num_chargers=3)
    geo = GeoCache(inst)

    naive = NaivePointToPointSolver().solve(inst, geo=geo).metrics
    greedy = GreedyStackingSolver().solve(inst, geo=geo).metrics
    alns = ALNSSolver(seed=42, iterations=200).solve(inst, geo=geo).metrics

    assert alns.energy_feasible_pct == 100.0
    assert alns.all_constraints_feasible_pct == 100.0
    assert alns.net_benefit_rub > naive.net_benefit_rub
    assert alns.net_benefit_rub > greedy.net_benefit_rub
    assert alns.cost_per_kg < naive.cost_per_kg
    assert alns.cost_per_kg < greedy.cost_per_kg
    assert alns.runtime_ms < 3000.0


def test_determinism_same_seed() -> None:
    """Repeated ALNS runs with the same seed produce identical solutions."""
    inst = generate_yakutia_instance(seed=42, season_mode="offseason_ice_drift", num_chargers=3)
    r1 = ALNSSolver(seed=42, iterations=150).solve(inst)
    r2 = ALNSSolver(seed=42, iterations=150).solve(inst)

    assert r1.metrics.net_benefit_rub == r2.metrics.net_benefit_rub
    assert r1.metrics.cost_per_kg == r2.metrics.cost_per_kg
    assert r1.metrics.total_km == r2.metrics.total_km
    assert [rt.served_order_ids for rt in r1.routes] == [rt.served_order_ids for rt in r2.routes]


def test_exact_vs_alns_optimality_gap() -> None:
    """On the 8-node Hangalassky cluster, ALNS is within <= 5% of the proven Exact optimum."""
    cluster = generate_hangalassky_cluster(seed=42, season_mode="offseason_ice_drift", num_customers=8)
    geo = GeoCache(cluster)

    exact_res = ExactBranchAndBoundSolver(allow_chargers=True).solve(cluster, geo=geo)
    alns_res = ALNSSolver(seed=42, iterations=200).solve(cluster, geo=geo)

    exact_val = exact_res.metrics.net_benefit_rub
    alns_val = alns_res.metrics.net_benefit_rub
    assert exact_val > 0.0
    assert alns_val <= exact_val + 1e-4
    gap_pct = (exact_val - alns_val) / exact_val * 100.0
    assert 0.0 <= gap_pct <= 5.0
