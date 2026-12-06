"""Max-Min Ant Colony Optimization (MMAS-ACO) solver for HF-EVRP-PC-L comparison."""

from __future__ import annotations

import random
import time
from typing import Sequence

from .models import Order, ProblemInstance, RoutePlan, SolverResult, UAVClass
from .physics import GeoCache, check_uav_eligibility, orders_compatible, simulate_route_energy
from .solver_alns import _build_explainable_decisions, select_best_uav_and_chargers


class AntColonyVRPSolver:
    """Swarm-intelligence baseline using Max-Min Ant System (ACO) on the same physics engine."""

    def __init__(
        self,
        seed: int = 42,
        n_ants: int = 16,
        iterations: int = 40,
        alpha: float = 1.0,
        beta: float = 2.5,
        evaporation: float = 0.25,
        allow_chargers: bool = True,
        allow_backhaul: bool | None = None,
        enable_economic_filter: bool = True,
        max_chargers_per_route: int = 2,
        max_stops: int = 8,
        name: str = "Ant Colony (ACO)",
    ) -> None:
        self.seed = seed
        self.n_ants = n_ants
        self.iterations = iterations
        self.alpha = alpha
        self.beta = beta
        self.evaporation = evaporation
        self.allow_chargers = allow_chargers
        self.allow_backhaul = allow_backhaul
        self.enable_economic_filter = enable_economic_filter
        self.max_chargers_per_route = max_chargers_per_route
        self.max_stops = max_stops
        self.name = name

    @staticmethod
    def _enforce_shift_budget(
        routes: list[tuple[UAVClass, list[str], list[Order], float, float]],
        instance: ProblemInstance,
    ) -> list[tuple[UAVClass, list[str], list[Order], float, float]]:
        max_mins = {
            cls: instance.fleet_counts.get(cls, 0) * instance.max_shift_hours * 60.0
            for cls in ("S", "M", "L")
        }
        used_mins = {"S": 0.0, "M": 0.0, "L": 0.0}
        kept: list[tuple[UAVClass, list[str], list[Order], float, float]] = []
        for item in sorted(routes, key=lambda x: x[3] / max(1.0, x[4]), reverse=True):
            cls = item[0]
            if used_mins[cls] + item[4] <= max_mins[cls] + 1e-6:
                used_mins[cls] += item[4]
                kept.append(item)
        return kept

    def solve(
        self, instance: ProblemInstance, geo: GeoCache | None = None
    ) -> SolverResult:
        t0 = time.perf_counter()
        if geo is None:
            geo = GeoCache(instance)

        use_bh = instance.allow_backhaul if self.allow_backhaul is None else self.allow_backhaul
        orders = list(instance.orders)
        n = len(orders)

        eligible_classes: tuple[UAVClass, ...] = tuple(
            cls
            for cls in ("S", "M", "L")
            if (u := instance.fleet.get(cls)) is not None
            and instance.fleet_counts.get(cls, 0) > 0
            and check_uav_eligibility(u, instance.weather, instance.era_check_required)[0]
        )

        if n == 0 or not eligible_classes:
            decisions = _build_explainable_decisions(
                instance, [], {}, geo, self.allow_chargers, use_bh
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            from .physics import build_solution_metrics

            metrics = build_solution_metrics(self.name, instance, [], decisions, elapsed_ms)
            return SolverResult(
                metrics=metrics, routes=[], decisions=decisions, weather=instance.weather
            )

        max_p = max(instance.fleet[c].max_payload_kg for c in eligible_classes)
        max_v = max(instance.fleet[c].max_volume_l for c in eligible_classes)
        order_idx = {o.order_id: idx for idx, o in enumerate(orders)}

        # Precompute heuristic desirability eta[u][v] where 0 = depot, 1..n = order indices + 1
        val_per_kg = [
            o.effective_value_rub(use_bh)
            / max(1.0, o.delivery_kg + (o.backhaul_kg if use_bh else 0.0))
            for o in orders
        ]
        eta: list[list[float]] = [[0.0] * (n + 1) for _ in range(n + 1)]
        for j, o in enumerate(orders):
            dep = geo.nearest_depot(o.node_id)
            d_dep = geo.dist[(dep, o.node_id)]
            eta[0][j + 1] = (val_per_kg[j] / (d_dep + 5.0)) ** self.beta
            for i, oi in enumerate(orders):
                if i == j:
                    continue
                d_ij = geo.dist[(oi.node_id, o.node_id)]
                eta[i + 1][j + 1] = (val_per_kg[j] / (d_ij + 5.0)) ** self.beta

        tau_min = 0.05
        tau_max = 6.0
        tau: list[list[float]] = [[1.0] * (n + 1) for _ in range(n + 1)]
        rng = random.Random(self.seed)

        # (uav_class, full_seq, orders_list, net_benefit, time_min)
        global_best_routes: list[tuple[UAVClass, list[str], list[Order], float, float]] = []
        global_best_profit = -1e18

        def _roulette_pick(weights: list[tuple[int, float]]) -> int:
            total = sum(w for _, w in weights)
            if total <= 0.0:
                return weights[0][0]
            r = rng.random() * total
            acc = 0.0
            for idx, w in weights:
                acc += w
                if acc >= r:
                    return idx
            return weights[-1][0]

        for _ in range(self.iterations):
            iter_best_routes: list[tuple[UAVClass, list[str], list[Order], float, float]] = []
            iter_best_profit = -1e18

            for _ant in range(self.n_ants):
                unvisited = set(range(n))
                ant_routes: list[tuple[UAVClass, list[str], list[Order], float, float]] = []

                while unvisited:
                    seed_weights = [
                        (j, (tau[0][j + 1] ** self.alpha) * eta[0][j + 1])
                        for j in unvisited
                    ]
                    start_j = _roulette_pick(seed_weights)
                    unvisited.remove(start_j)
                    o0 = orders[start_j]
                    dep0 = geo.nearest_depot(o0.node_id)

                    sel0 = select_best_uav_and_chargers(
                        dep0,
                        [o0.node_id],
                        [o0],
                        instance,
                        geo,
                        allow_chargers=self.allow_chargers,
                        allow_backhaul=use_bh,
                        allowed_classes=eligible_classes,
                        max_chargers=self.max_chargers_per_route,
                    )
                    if sel0 is None:
                        continue

                    cur_cls, cur_full_seq, cur_ev = sel0
                    cur_cust_seq = [o0.node_id]
                    cur_orders = [o0]
                    cur_deliv = o0.delivery_kg
                    cur_vol = o0.volume_l
                    last_idx = start_j

                    while unvisited and len(cur_cust_seq) < self.max_stops:
                        cands: list[tuple[int, float]] = []
                        for j in unvisited:
                            oj = orders[j]
                            if cur_deliv + oj.delivery_kg > max_p + 1e-9:
                                continue
                            if cur_vol + oj.volume_l > max_v + 1e-9:
                                continue
                            if not orders_compatible(cur_orders + [oj]):
                                continue
                            w_ij = (tau[last_idx + 1][j + 1] ** self.alpha) * eta[last_idx + 1][j + 1]
                            cands.append((j, w_ij))

                        if not cands:
                            break

                        # Keep top-8 candidate edges to preserve fast swarm construction
                        if len(cands) > 8:
                            cands.sort(key=lambda x: x[1], reverse=True)
                            cands = cands[:8]

                        added = False
                        pool = list(cands)
                        for _probe in range(min(2, len(pool))):
                            j_pick = _roulette_pick(pool)
                            pool = [x for x in pool if x[0] != j_pick]
                            oj = orders[j_pick]
                            cand_cust = (
                                cur_cust_seq
                                if cur_cust_seq[-1] == oj.node_id
                                else cur_cust_seq + [oj.node_id]
                            )
                            cand_orders = cur_orders + [oj]
                            sel = select_best_uav_and_chargers(
                                dep0,
                                cand_cust,
                                cand_orders,
                                instance,
                                geo,
                                allow_chargers=self.allow_chargers,
                                allow_backhaul=use_bh,
                                allowed_classes=eligible_classes,
                                max_chargers=self.max_chargers_per_route,
                            )
                            if sel is None:
                                continue
                            n_cls, n_full, n_ev = sel
                            if not self.enable_economic_filter or n_ev[1] > cur_ev[1] + 1e-6:
                                cur_cls, cur_full_seq, cur_ev = n_cls, n_full, n_ev
                                cur_cust_seq = cand_cust
                                cur_orders = cand_orders
                                cur_deliv += oj.delivery_kg
                                cur_vol += oj.volume_l
                                unvisited.remove(j_pick)
                                last_idx = j_pick
                                added = True
                                break

                        if not added:
                            break

                    if not self.enable_economic_filter or cur_ev[1] > 0.0:
                        ant_routes.append(
                            (cur_cls, cur_full_seq, cur_orders, cur_ev[1], cur_ev[6])
                        )

                ant_routes = self._enforce_shift_budget(ant_routes, instance)
                ant_profit = sum(r[3] for r in ant_routes)
                if ant_profit > iter_best_profit:
                    iter_best_profit = ant_profit
                    iter_best_routes = ant_routes

            if iter_best_profit > global_best_profit:
                global_best_profit = iter_best_profit
                global_best_routes = iter_best_routes

            # MMAS pheromone evaporation & elite reinforcement
            keep = 1.0 - self.evaporation
            for u in range(n + 1):
                row = tau[u]
                for v in range(n + 1):
                    row[v] = max(tau_min, row[v] * keep)

            for deposit, elite_routes in (
                (0.6, iter_best_routes),
                (1.2, global_best_routes),
            ):
                for _cls, _seq, r_orders, _net, _tmin in elite_routes:
                    prev_node = 0
                    for ro in r_orders:
                        cur_node = order_idx[ro.order_id] + 1
                        tau[prev_node][cur_node] = min(
                            tau_max, tau[prev_node][cur_node] + deposit
                        )
                        prev_node = cur_node

        final_routes: list[RoutePlan] = []
        order_to_route: dict[str, RoutePlan] = {}
        for idx, (cls, full_seq, r_orders, _net, _tmin) in enumerate(
            global_best_routes, start=1
        ):
            plan = simulate_route_energy(
                node_sequence=full_seq,
                orders=r_orders,
                uav=instance.fleet[cls],
                weather=instance.weather,
                instance=instance,
                route_id=f"ACO_{idx:02d}_{cls}",
                geo=geo,
                allow_backhaul=use_bh,
            )
            final_routes.append(plan)
            for oid in plan.served_order_ids:
                order_to_route[oid] = plan

        decisions = _build_explainable_decisions(
            instance, final_routes, order_to_route, geo, self.allow_chargers, use_bh
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        from .physics import build_solution_metrics

        metrics = build_solution_metrics(
            self.name, instance, final_routes, decisions, elapsed_ms
        )
        return SolverResult(
            metrics=metrics,
            routes=final_routes,
            decisions=decisions,
            weather=instance.weather,
        )
