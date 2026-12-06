"""Unit tests for AntColonyVRPSolver (MMAS-ACO comparison baseline)."""

from uav_routing.physics import GeoCache
from uav_routing.solver_aco import AntColonyVRPSolver
from uav_routing.synthetic_data import generate_yakutia_instance


def test_aco_solver_feasible_and_deterministic() -> None:
    inst = generate_yakutia_instance(
        seed=42, season_mode="offseason_ice_drift", num_chargers=0, fleet_profile="dex_aero"
    )
    geo = GeoCache(inst)
    r1 = AntColonyVRPSolver(seed=42, n_ants=14, iterations=30, allow_chargers=False).solve(
        inst, geo=geo
    )
    r2 = AntColonyVRPSolver(seed=42, n_ants=14, iterations=30, allow_chargers=False).solve(
        inst, geo=geo
    )
    assert r1.metrics.energy_feasible_pct == 100.0
    assert r1.metrics.all_constraints_feasible_pct == 100.0
    assert r1.metrics.net_benefit_rub > 0.0
    assert r1.metrics.net_benefit_rub == r2.metrics.net_benefit_rub
    assert [rt.served_order_ids for rt in r1.routes] == [rt.served_order_ids for rt in r2.routes]
