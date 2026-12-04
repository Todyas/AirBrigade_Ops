"""Three honest baseline solvers evaluated against real physical route simulation."""

from __future__ import annotations

import time
from typing import Sequence

from .models import (
    Order,
    OrderDecision,
    ProblemInstance,
    RoutePlan,
    SolverResult,
    UAVClass,
    UAVType,
)
from .physics import (
    GeoCache,
    build_solution_metrics,
    check_uav_eligibility,
    orders_compatible,
    simulate_route_energy,
)


def _eligible_uavs(instance: ProblemInstance) -> list[UAVType]:
    order_classes: tuple[UAVClass, ...] = ("S", "M", "L")
    res: list[UAVType] = []
    for cls in order_classes:
        uav = instance.fleet.get(cls)
        if uav is None or instance.fleet_counts.get(cls, 0) <= 0:
            continue
        ok, _, _, _, _ = check_uav_eligibility(
            uav, instance.weather, instance.era_check_required
        )
        if ok:
            res.append(uav)
    return res


def _nominal_catalog_range_km(uav: UAVType) -> float:
    """Optimistic catalog range ignoring cargo weight, cold battery loss, wind, and 20% reserve."""
    empty_power = uav.base_power_kw + uav.mass_power_coeff * uav.empty_mass_kg
    return (uav.battery_kwh / empty_power) * uav.cruise_speed_kmh * 0.96


def _finalize_baseline_decisions(
    instance: ProblemInstance,
    routes: Sequence[RoutePlan],
    unassigned_reasons: dict[str, str],
) -> list[OrderDecision]:
    order_to_route: dict[str, RoutePlan] = {}
    for r in routes:
        for oid in r.served_order_ids:
            order_to_route[oid] = r

    decisions: list[OrderDecision] = []
    for o in instance.orders:
        r = order_to_route.get(o.order_id)
        if r is not None:
            r_orders_mass = max(1e-6, r.total_moved_kg)
            o_mass = o.delivery_kg + (o.backhaul_kg if instance.allow_backhaul else 0.0)
            alloc_cost = r.cost_total_rub * (o_mass / r_orders_mass)
            alloc_cpk = alloc_cost / max(1e-6, o_mass)
            if r.feasible:
                reason = (
                    f"Baseline route {r.route_id} ({r.uav_class}, {r.total_dist_km:.1f} km); "
                    f"cost {alloc_cpk:.0f} rub/kg vs alt {o.effective_value_rub(instance.allow_backhaul)/max(1e-6, o_mass):.0f} rub/kg"
                )
            else:
                reason = (
                    f"Planned in {r.route_id} ({r.uav_class}) BUT physics check FAILED: "
                    + "; ".join(r.violation_reasons[:2])
                )
            decisions.append(
                OrderDecision(
                    order_id=o.order_id,
                    node_id=o.node_id,
                    weight_kg=o.delivery_kg,
                    backhaul_kg=o.backhaul_kg if instance.allow_backhaul else 0.0,
                    status="SERVED",
                    route_id=r.route_id,
                    allocated_cost_rub=round(alloc_cost, 2),
                    cost_per_kg_rub=round(alloc_cpk, 2),
                    alt_value_rub=round(o.effective_value_rub(instance.allow_backhaul), 2),
                    decision_reason=reason,
                )
            )
        else:
            reason = unassigned_reasons.get(
                o.order_id,
                "Deferred by baseline capacity/range rules",
            )
            decisions.append(
                OrderDecision(
                    order_id=o.order_id,
                    node_id=o.node_id,
                    weight_kg=o.delivery_kg,
                    backhaul_kg=o.backhaul_kg if instance.allow_backhaul else 0.0,
                    status="DEFERRED",
                    route_id=None,
                    allocated_cost_rub=0.0,
                    cost_per_kg_rub=0.0,
                    alt_value_rub=round(o.effective_value_rub(instance.allow_backhaul), 2),
                    decision_reason=reason,
                )
            )
    return decisions


class NaivePointToPointSolver:
    """Baseline 1: 1 order = 1 pendulum round-trip, no stacking, no chargers, no filter."""

    name = "Naive Point-to-Point"

    def solve(self, instance: ProblemInstance, geo: GeoCache | None = None) -> SolverResult:
        t0 = time.perf_counter()
        if geo is None:
            geo = GeoCache(instance)

        eligible = _eligible_uavs(instance)
        routes: list[RoutePlan] = []
        unassigned_reasons: dict[str, str] = {}

        for idx, order in enumerate(instance.orders, start=1):
            depot_id = geo.nearest_depot(order.node_id)
            chosen_uav: UAVType | None = None
            peak_kg = max(
                order.delivery_kg,
                order.backhaul_kg if instance.allow_backhaul else 0.0,
            )
            peak_vol = max(
                order.volume_l,
                order.backhaul_volume_l if instance.allow_backhaul else 0.0,
            )
            pendulum_dist = 2.0 * geo.dist[(depot_id, order.node_id)]
            fit_cap = [
                uav
                for uav in eligible
                if peak_kg <= uav.max_payload_kg and peak_vol <= uav.max_volume_l
            ]
            if fit_cap:
                for uav in fit_cap:
                    if pendulum_dist <= _nominal_catalog_range_km(uav):
                        chosen_uav = uav
                        break
                if chosen_uav is None:
                    chosen_uav = fit_cap[-1]

            if chosen_uav is None:
                unassigned_reasons[order.order_id] = (
                    "No weather/ERA-eligible UAV can carry order payload/volume"
                )
                continue

            seq = [depot_id, order.node_id, depot_id]
            plan = simulate_route_energy(
                node_sequence=seq,
                orders=[order],
                uav=chosen_uav,
                weather=instance.weather,
                instance=instance,
                route_id=f"NAIVE_{idx:02d}",
                geo=geo,
            )
            routes.append(plan)

        decisions = _finalize_baseline_decisions(instance, routes, unassigned_reasons)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        metrics = build_solution_metrics(self.name, instance, routes, decisions, elapsed_ms)
        return SolverResult(
            metrics=metrics, routes=routes, decisions=decisions, weather=instance.weather
        )


class GreedyStackingSolver:
    """Baseline 2: greedy nearest-neighbor stacking by payload & static range, no chargers/filter."""

    name = "Greedy Stacking"

    def solve(self, instance: ProblemInstance, geo: GeoCache | None = None) -> SolverResult:
        t0 = time.perf_counter()
        if geo is None:
            geo = GeoCache(instance)

        eligible = _eligible_uavs(instance)
        routes: list[RoutePlan] = []
        unassigned_reasons: dict[str, str] = {}

        if not eligible:
            for o in instance.orders:
                unassigned_reasons[o.order_id] = "All UAV classes grounded by weather/ERA"
            decisions = _finalize_baseline_decisions(instance, routes, unassigned_reasons)
            metrics = build_solution_metrics(
                self.name, instance, routes, decisions, (time.perf_counter() - t0) * 1000.0
            )
            return SolverResult(
                metrics=metrics, routes=routes, decisions=decisions, weather=instance.weather
            )

        # Primary stacking target: M-class if available (or largest eligible),
        # reserving L-class fallback only for orders exceeding M's capacity/range.
        primary_uav = next((u for u in eligible if u.uav_class == "M"), eligible[-1])
        largest_uav = eligible[-1]

        by_depot: dict[str, list[Order]] = {d: [] for d in instance.depots}
        for o in instance.orders:
            by_depot[geo.nearest_depot(o.node_id)].append(o)

        route_idx = 0
        for depot_id, depot_orders in by_depot.items():
            remaining = sorted(
                depot_orders, key=lambda o: geo.dist[(depot_id, o.node_id)]
            )
            while remaining:
                seed_order = remaining.pop(0)
                cur_orders = [seed_order]
                cur_seq = [seed_order.node_id]
                cur_deliv = seed_order.delivery_kg
                cur_vol = seed_order.volume_l
                cur_bh = seed_order.backhaul_kg if instance.allow_backhaul else 0.0
                cur_bh_vol = seed_order.backhaul_volume_l if instance.allow_backhaul else 0.0

                seed_dist = 2.0 * geo.dist[(depot_id, seed_order.node_id)]
                needs_heavy = (
                    max(cur_deliv, cur_bh) > primary_uav.max_payload_kg
                    or max(cur_vol, cur_bh_vol) > primary_uav.max_volume_l
                    or seed_dist > _nominal_catalog_range_km(primary_uav)
                )
                cap_uav = largest_uav if needs_heavy else primary_uav
                static_range_km = _nominal_catalog_range_km(cap_uav)

                while remaining:
                    last_node = cur_seq[-1]
                    best_pos = -1
                    best_dist = float("inf")
                    for i, cand in enumerate(remaining):
                        if not orders_compatible(cur_orders + [cand]):
                            continue
                        new_deliv = cur_deliv + cand.delivery_kg
                        new_vol = cur_vol + cand.volume_l
                        new_bh = cur_bh + (cand.backhaul_kg if instance.allow_backhaul else 0.0)
                        new_bh_vol = cur_bh_vol + (
                            cand.backhaul_volume_l if instance.allow_backhaul else 0.0
                        )
                        if max(new_deliv, new_bh) > cap_uav.max_payload_kg:
                            continue
                        if max(new_vol, new_bh_vol) > cap_uav.max_volume_l:
                            continue
                        # Crude greedy distance cap
                        cand_seq = [depot_id] + cur_seq + [cand.node_id, depot_id]
                        tot_d = sum(
                            geo.dist[(cand_seq[k], cand_seq[k + 1])]
                            for k in range(len(cand_seq) - 1)
                        )
                        if tot_d > static_range_km * 0.90:
                            continue
                        step_d = geo.dist[(last_node, cand.node_id)]
                        if step_d < best_dist:
                            best_dist = step_d
                            best_pos = i
                    if best_pos < 0:
                        break
                    chosen = remaining.pop(best_pos)
                    cur_orders.append(chosen)
                    cur_seq.append(chosen.node_id)
                    cur_deliv += chosen.delivery_kg
                    cur_vol += chosen.volume_l
                    if instance.allow_backhaul:
                        cur_bh += chosen.backhaul_kg
                        cur_bh_vol += chosen.backhaul_volume_l

                # Pick smallest UAV whose payload/volume and static catalog range fit
                full_seq = [depot_id] + cur_seq + [depot_id]
                tot_dist = sum(
                    geo.dist[(full_seq[k], full_seq[k + 1])]
                    for k in range(len(full_seq) - 1)
                )
                peak_w = max(cur_deliv, cur_bh)
                peak_v = max(cur_vol, cur_bh_vol)
                chosen_uav = largest_uav
                for uav in eligible:
                    if (
                        peak_w <= uav.max_payload_kg
                        and peak_v <= uav.max_volume_l
                        and tot_dist <= _nominal_catalog_range_km(uav)
                    ):
                        chosen_uav = uav
                        break

                route_idx += 1
                plan = simulate_route_energy(
                    node_sequence=full_seq,
                    orders=cur_orders,
                    uav=chosen_uav,
                    weather=instance.weather,
                    instance=instance,
                    route_id=f"GREEDY_{route_idx:02d}",
                    geo=geo,
                )
                routes.append(plan)

        decisions = _finalize_baseline_decisions(instance, routes, unassigned_reasons)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        metrics = build_solution_metrics(self.name, instance, routes, decisions, elapsed_ms)
        return SolverResult(
            metrics=metrics, routes=routes, decisions=decisions, weather=instance.weather
        )


def _route_dist(depot_id: str, node_seq: Sequence[str], geo: GeoCache) -> float:
    full = [depot_id] + list(node_seq) + [depot_id]
    return sum(geo.dist[(full[i], full[i + 1])] for i in range(len(full) - 1))


def _two_opt_distance(depot_id: str, node_seq: list[str], geo: GeoCache) -> list[str]:
    if len(node_seq) < 3:
        return node_seq
    best = list(node_seq)
    best_d = _route_dist(depot_id, best, geo)
    improved = True
    while improved:
        improved = False
        for i in range(len(best) - 1):
            for j in range(i + 1, len(best)):
                cand = best[:i] + list(reversed(best[i : j + 1])) + best[j + 1 :]
                cand_d = _route_dist(depot_id, cand, geo)
                if cand_d + 1e-6 < best_d:
                    best = cand
                    best_d = cand_d
                    improved = True
    return best


class ClassicDistanceVRPSolver:
    """Baseline 3: classic distance-only VRP (Clarke-Wright + 2-opt on catalog range).

    Intentionally ignores weight-dependent power, cold battery degradation, wind,
    safety reserve 20%, chargers, and economic pruning — then evaluates every planned
    route against real physics `simulate_route_energy` to expose failure rates.
    """

    name = "Classic Distance VRP"

    def solve(self, instance: ProblemInstance, geo: GeoCache | None = None) -> SolverResult:
        t0 = time.perf_counter()
        if geo is None:
            geo = GeoCache(instance)

        eligible = _eligible_uavs(instance)
        routes: list[RoutePlan] = []
        unassigned_reasons: dict[str, str] = {}

        if not eligible:
            for o in instance.orders:
                unassigned_reasons[o.order_id] = "All UAV classes grounded by weather/ERA"
            decisions = _finalize_baseline_decisions(instance, routes, unassigned_reasons)
            metrics = build_solution_metrics(
                self.name, instance, routes, decisions, (time.perf_counter() - t0) * 1000.0
            )
            return SolverResult(
                metrics=metrics, routes=routes, decisions=decisions, weather=instance.weather
            )

        # Classic VRP plans using catalog payload & nominal catalog range (ignoring cold & mass physics).
        # Target M-class for standard clusters; reserve L-class only for orders exceeding M's limits.
        primary_uav = next((u for u in eligible if u.uav_class == "M"), eligible[-1])
        largest_uav = max(eligible, key=lambda u: _nominal_catalog_range_km(u))
        m_range = _nominal_catalog_range_km(primary_uav)
        l_range = _nominal_catalog_range_km(largest_uav)

        # Partition orders by nearest depot, exclusive compatibility, and M vs L tier
        buckets: dict[tuple[str, str, str], list[Order]] = {}
        for o in instance.orders:
            d_id = geo.nearest_depot(o.node_id)
            pend_d = _route_dist(d_id, [o.node_id], geo)
            peak_o_w = max(o.delivery_kg, o.backhaul_kg if instance.allow_backhaul else 0.0)
            peak_o_v = max(o.volume_l, o.backhaul_volume_l if instance.allow_backhaul else 0.0)
            tier = (
                "M"
                if (
                    peak_o_w <= primary_uav.max_payload_kg
                    and peak_o_v <= primary_uav.max_volume_l
                    and pend_d <= m_range
                )
                else "L"
            )
            key = (d_id, o.category if o.exclusive_compartment else "_GENERAL", tier)
            buckets.setdefault(key, []).append(o)

        route_idx = 0
        for (depot_id, _, tier), b_orders in buckets.items():
            cap_uav = primary_uav if tier == "M" else largest_uav
            ref_range = m_range if tier == "M" else l_range
            # Start with one route per order
            sub_routes: list[list[Order]] = []
            for o in b_orders:
                if _route_dist(depot_id, [o.node_id], geo) <= ref_range:
                    sub_routes.append([o])
                else:
                    unassigned_reasons[o.order_id] = (
                        f"Exceeds max UAV catalog range ({l_range:.0f} km)"
                    )

            # Compute Clarke-Wright distance savings
            merged = True
            while merged and len(sub_routes) > 1:
                merged = False
                best_gain = 1e-6
                best_pair: tuple[int, int, list[Order]] | None = None

                for i in range(len(sub_routes)):
                    for j in range(i + 1, len(sub_routes)):
                        r_i = sub_routes[i]
                        r_j = sub_routes[j]
                        if not orders_compatible(r_i + r_j):
                            continue
                        tot_deliv = sum(o.delivery_kg for o in r_i) + sum(
                            o.delivery_kg for o in r_j
                        )
                        tot_vol = sum(o.volume_l for o in r_i) + sum(o.volume_l for o in r_j)
                        tot_bh = sum(
                            o.backhaul_kg if instance.allow_backhaul else 0.0
                            for o in (r_i + r_j)
                        )
                        if (
                            max(tot_deliv, tot_bh) > cap_uav.max_payload_kg
                            or tot_vol > cap_uav.max_volume_l
                        ):
                            continue

                        d_i = _route_dist(depot_id, [o.node_id for o in r_i], geo)
                        d_j = _route_dist(depot_id, [o.node_id for o in r_j], geo)
                        cand_nodes = _two_opt_distance(
                            depot_id, [o.node_id for o in (r_i + r_j)], geo
                        )
                        d_ij = _route_dist(depot_id, cand_nodes, geo)
                        if d_ij > ref_range:
                            continue
                        gain = (d_i + d_j) - d_ij
                        if gain > best_gain:
                            best_gain = gain
                            order_by_node = {o.node_id: o for o in (r_i + r_j)}
                            best_pair = (i, j, [order_by_node[n] for n in cand_nodes])

                if best_pair is not None:
                    i, j, merged_orders = best_pair
                    sub_routes[i] = merged_orders
                    sub_routes.pop(j)
                    merged = True

            for r_orders in sub_routes:
                seq_nodes = _two_opt_distance(
                    depot_id, [o.node_id for o in r_orders], geo
                )
                dist_km = _route_dist(depot_id, seq_nodes, geo)
                peak_w = max(
                    sum(o.delivery_kg for o in r_orders),
                    sum(o.backhaul_kg for o in r_orders) if instance.allow_backhaul else 0.0,
                )
                peak_v = max(
                    sum(o.volume_l for o in r_orders),
                    sum(o.backhaul_volume_l for o in r_orders)
                    if instance.allow_backhaul
                    else 0.0,
                )
                # Distance-only solver picks smallest UAV whose optimistic catalog range covers dist_km!
                chosen_uav = largest_uav
                for uav in eligible:
                    if (
                        peak_w <= uav.max_payload_kg
                        and peak_v <= uav.max_volume_l
                        and dist_km <= _nominal_catalog_range_km(uav)
                    ):
                        chosen_uav = uav
                        break

                route_idx += 1
                plan = simulate_route_energy(
                    node_sequence=[depot_id] + seq_nodes + [depot_id],
                    orders=r_orders,
                    uav=chosen_uav,
                    weather=instance.weather,
                    instance=instance,
                    route_id=f"DISTVRP_{route_idx:02d}",
                    geo=geo,
                )
                routes.append(plan)

        decisions = _finalize_baseline_decisions(instance, routes, unassigned_reasons)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        metrics = build_solution_metrics(self.name, instance, routes, decisions, elapsed_ms)
        return SolverResult(
            metrics=metrics, routes=routes, decisions=decisions, weather=instance.weather
        )
