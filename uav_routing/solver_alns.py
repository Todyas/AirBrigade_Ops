"""Main HF-EVRP-PC-L solver (ALNS + Weight-Aware Local Search + Charger Insertion + Economic Pruning)
and exact Branch-and-Bound reference solver for optimality gap verification."""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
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
    available_battery_kwh,
    build_solution_metrics,
    check_uav_eligibility,
    edge_flight_stats,
    effective_battery_kwh,
    fast_evaluate_route,
    orders_compatible,
    simulate_route_energy,
)

EvalTuple = tuple[bool, float, float, float, float, int, float]
# (feasible, net_benefit_rub, cost_total_rub, min_battery_pct, total_energy_kwh, charges_count, total_time_min)


def _obj_key(ev: EvalTuple) -> tuple[float, float]:
    """Lexicographic maximization key: higher net_benefit_rub, then lower energy."""
    return (ev[1], -ev[4])


def _find_first_reserve_breach_leg(
    node_sequence: Sequence[str],
    orders: Sequence[Order],
    uav: UAVType,
    instance: ProblemInstance,
    geo: GeoCache,
    allow_backhaul: bool | None,
) -> int | None:
    """Return index `idx` of the first leg `(idx -> idx+1)` where battery drops below 20% reserve."""
    use_bh = instance.allow_backhaul if allow_backhaul is None else allow_backhaul
    eff_cap = effective_battery_kwh(uav, instance.weather.temp_c)
    if eff_cap <= 0.0:
        return 0
    reserve_floor = eff_cap * instance.reserve_ratio

    orders_by_node: dict[str, list[Order]] = {}
    for o in orders:
        orders_by_node.setdefault(o.node_id, []).append(o)

    bat = eff_cap
    cur_cargo = sum(o.delivery_kg for o in orders)
    hours_map = geo.get_edge_hours_map(uav, instance.weather)
    base_p = uav.base_power_kw + uav.mass_power_coeff * uav.empty_mass_kg
    alpha = uav.mass_power_coeff
    for idx in range(len(node_sequence) - 1):
        u = node_sequence[idx]
        v = node_sequence[idx + 1]
        e_kwh = (base_p + alpha * cur_cargo) * hours_map[(u, v)]
        bat -= e_kwh
        if bat < reserve_floor - 1e-9:
            return idx
        nxt = idx + 1
        if nxt < len(node_sequence) - 1:
            if v in instance.chargers and instance.chargers[v].enabled:
                bat = eff_cap
            elif v in orders_by_node:
                deliv = sum(o.delivery_kg for o in orders_by_node[v])
                bh = sum(o.backhaul_kg for o in orders_by_node[v]) if use_bh else 0.0
                cur_cargo = max(0.0, cur_cargo - deliv) + bh
    return None


def insert_best_charger(
    depot_id: str,
    cust_seq: Sequence[str],
    orders: Sequence[Order],
    uav: UAVType,
    instance: ProblemInstance,
    geo: GeoCache,
    max_chargers: int = 2,
    allow_backhaul: bool | None = None,
) -> tuple[list[str], EvalTuple] | None:
    """Evaluate direct sequence first; if battery reserve fails, insert optimal enabled charger(s)."""
    base_seq = [depot_id] + list(cust_seq) + [depot_id]
    ev = fast_evaluate_route(
        base_seq, orders, uav, instance.weather, instance, geo, allow_backhaul
    )
    if ev[0]:
        return base_seq, ev

    enabled_chargers = [cid for cid, ch in instance.chargers.items() if ch.enabled]
    if not enabled_chargers or max_chargers <= 0:
        return None

    # Quick payload, volume, compatibility, and energy lower-bound checks
    use_bh = instance.allow_backhaul if allow_backhaul is None else allow_backhaul
    if not orders_compatible(orders):
        return None
    if sum(o.delivery_kg for o in orders) > uav.max_payload_kg + 1e-9:
        return None
    if sum(o.volume_l for o in orders) > uav.max_volume_l + 1e-9:
        return None

    eligible, _, _, _, _ = check_uav_eligibility(
        uav, instance.weather, instance.era_check_required
    )
    if not eligible:
        return None

    eff_cap = effective_battery_kwh(uav, instance.weather.temp_c)
    usable_cap = eff_cap * (1.0 - instance.reserve_ratio)
    if usable_cap <= 0.0:
        return None
    min_power = uav.base_power_kw + uav.mass_power_coeff * uav.empty_mass_kg
    hours_map = geo.get_edge_hours_map(uav, instance.weather)
    min_energy_base = sum(
        min_power * hours_map[(base_seq[k], base_seq[k + 1])]
        for k in range(len(base_seq) - 1)
    )
    if min_energy_base > (max_chargers + 1) * usable_cap * 1.02:
        return None

    def _search(seq: list[str], depth: int) -> tuple[list[str], EvalTuple] | None:
        breach_leg = _find_first_reserve_breach_leg(
            seq, orders, uav, instance, geo, use_bh
        )
        if breach_leg is None:
            e = fast_evaluate_route(
                seq, orders, uav, instance.weather, instance, geo, use_bh
            )
            return (seq, e) if e[0] else None

        if depth >= max_chargers:
            return None

        eff_cap = effective_battery_kwh(uav, instance.weather.temp_c)
        usable_cap = eff_cap * (1.0 - instance.reserve_ratio)
        # Quick theoretical bound: each charger gives at most `usable_cap`
        base_dist = sum(geo.dist[(seq[k], seq[k + 1])] for k in range(len(seq) - 1))
        min_power = uav.base_power_kw + uav.mass_power_coeff * uav.empty_mass_kg
        max_ground_speed = uav.cruise_speed_kmh + instance.weather.wind_speed_kmh
        min_energy_lb = min_power * (base_dist / max_ground_speed)
        if min_energy_lb > (max_chargers + 1 - depth) * usable_cap * 1.05:
            return None

        best_res: tuple[list[str], EvalTuple] | None = None
        # Generate candidate (detour_km, pos, cid) sorted by minimal detour
        cands: list[tuple[float, int, str]] = []
        max_pos = min(len(seq) - 1, breach_leg + 1)
        for pos in range(1, max_pos + 1):
            prev_node = seq[pos - 1]
            next_node = seq[pos]
            if prev_node in instance.chargers or next_node in instance.chargers:
                continue
            orig_d = geo.dist[(prev_node, next_node)]
            for cid in enabled_chargers:
                d1 = geo.dist[(prev_node, cid)]
                d2 = geo.dist[(cid, next_node)]
                # Prune if leg to charger itself exceeds empty-UAV max single-leg range
                e1_lb = min_power * (d1 / max_ground_speed)
                if e1_lb > usable_cap:
                    continue
                detour = d1 + d2 - orig_d
                cands.append((detour, pos, cid))

        cands.sort(key=lambda x: x[0])
        depth2_candidates: list[list[str]] = []

        for _, pos, cid in cands[:4]:
            cand = seq[:pos] + [cid] + seq[pos:]
            e_cand = fast_evaluate_route(
                cand, orders, uav, instance.weather, instance, geo, use_bh
            )
            if e_cand[0]:
                if best_res is None or _obj_key(e_cand) > _obj_key(best_res[1]):
                    best_res = (cand, e_cand)
            elif depth + 1 < max_chargers:
                # Only recurse if this insertion pushed breach strictly past pos
                new_breach = _find_first_reserve_breach_leg(
                    cand, orders, uav, instance, geo, use_bh
                )
                if new_breach is not None and new_breach > pos:
                    depth2_candidates.append(cand)

        if best_res is None and depth + 1 < max_chargers:
            for cand in depth2_candidates[:2]:
                sub = _search(cand, depth + 1)
                if sub is not None:
                    if best_res is None or _obj_key(sub[1]) > _obj_key(best_res[1]):
                        best_res = sub
        return best_res

    return _search(base_seq, 0)


def select_best_uav_and_chargers(
    depot_id: str,
    cust_seq: Sequence[str],
    orders: Sequence[Order],
    instance: ProblemInstance,
    geo: GeoCache,
    allow_chargers: bool = True,
    allow_backhaul: bool | None = None,
    allowed_classes: Sequence[UAVClass] | None = None,
    max_chargers: int = 2,
) -> tuple[UAVClass, list[str], EvalTuple] | None:
    """Select the most profitable feasible UAV class (S/M/L) and optimal charger stops."""
    if not cust_seq or not orders or not orders_compatible(orders):
        return None

    classes = allowed_classes if allowed_classes is not None else ("S", "M", "L")
    deliv_tot = sum(o.delivery_kg for o in orders)
    vol_tot = sum(o.volume_l for o in orders)

    best_choice: tuple[UAVClass, list[str], EvalTuple] | None = None
    direct_ok_classes: list[UAVClass] = []

    # Evaluate direct routes first across all eligible classes
    for cls in classes:
        uav = instance.fleet.get(cls)
        if uav is None or instance.fleet_counts.get(cls, 0) <= 0:
            continue
        if deliv_tot > uav.max_payload_kg + 1e-9 or vol_tot > uav.max_volume_l + 1e-9:
            continue
        eligible, _, _, _, _ = check_uav_eligibility(
            uav, instance.weather, instance.era_check_required
        )
        if not eligible:
            continue

        direct_seq = [depot_id] + list(cust_seq) + [depot_id]
        ev_direct = fast_evaluate_route(
            direct_seq, orders, uav, instance.weather, instance, geo, allow_backhaul
        )
        if ev_direct[0]:
            direct_ok_classes.append(cls)
            if best_choice is None or _obj_key(ev_direct) > _obj_key(best_choice[2]):
                best_choice = (cls, direct_seq, ev_direct)

    # Try charger insertion only for classes that failed direct flight (and skip if smaller class already succeeded directly)
    if allow_chargers and max_chargers > 0:
        for cls in classes:
            if cls in direct_ok_classes:
                continue
            # If a smaller/cheaper class already flies direct without charger fees, charger on larger class rarely helps;
            # conversely, if M flies direct, only try charger on S if S has smaller hourly cost.
            uav = instance.fleet.get(cls)
            if uav is None or instance.fleet_counts.get(cls, 0) <= 0:
                continue
            if deliv_tot > uav.max_payload_kg + 1e-9 or vol_tot > uav.max_volume_l + 1e-9:
                continue
            eligible, _, _, _, _ = check_uav_eligibility(
                uav, instance.weather, instance.era_check_required
            )
            if not eligible:
                continue
            if best_choice is not None and cls == "L" and "M" in direct_ok_classes:
                continue
            res = insert_best_charger(
                depot_id,
                cust_seq,
                orders,
                uav,
                instance,
                geo,
                max_chargers=max_chargers,
                allow_backhaul=allow_backhaul,
            )
            if res is not None:
                c_seq, ev_c = res
                if best_choice is None or _obj_key(ev_c) > _obj_key(best_choice[2]):
                    best_choice = (cls, c_seq, ev_c)

    return best_choice


@dataclass(slots=True)
class _RouteState:
    depot_id: str
    cust_seq: list[str]
    orders: list[Order]
    uav_class: UAVClass
    full_seq: list[str]
    eval_res: EvalTuple

    @property
    def net_benefit(self) -> float:
        return self.eval_res[1]

    @property
    def cost(self) -> float:
        return self.eval_res[2]

    @property
    def energy(self) -> float:
        return self.eval_res[4]

    @property
    def time_min(self) -> float:
        return self.eval_res[6]


def _group_orders_by_stop(
    cust_seq: Sequence[str],
    orders: Sequence[Order],
) -> list[tuple[str, list[Order]]]:
    by_node: dict[str, list[Order]] = {}
    for o in orders:
        by_node.setdefault(o.node_id, []).append(o)
    seen: set[str] = set()
    groups: list[tuple[str, list[Order]]] = []
    for nid in cust_seq:
        if nid not in seen and nid in by_node:
            seen.add(nid)
            groups.append((nid, by_node[nid]))
    return groups


def optimize_route_sequence(
    depot_id: str,
    cust_seq: Sequence[str],
    orders: Sequence[Order],
    instance: ProblemInstance,
    geo: GeoCache,
    allow_chargers: bool = True,
    allow_backhaul: bool | None = None,
    enable_weight_order: bool = True,
    max_chargers: int = 2,
) -> _RouteState | None:
    """Intra-route local search: reversal, 2-opt, relocate, and heavy-cargo-first ordering."""
    groups = _group_orders_by_stop(cust_seq, orders)
    if not groups:
        return None
    unique_seq = [nid for nid, _ in groups]

    best = select_best_uav_and_chargers(
        depot_id,
        unique_seq,
        orders,
        instance,
        geo,
        allow_chargers=allow_chargers,
        allow_backhaul=allow_backhaul,
        max_chargers=max_chargers,
    )
    if best is None:
        return None

    cur_seq = list(unique_seq)
    cur_best = best

    if len(cur_seq) == 1:
        return _RouteState(
            depot_id=depot_id,
            cust_seq=cur_seq,
            orders=list(orders),
            uav_class=cur_best[0],
            full_seq=cur_best[1],
            eval_res=cur_best[2],
        )

    # Try heavy-delivery-first seed ordering when weight ordering is enabled
    if enable_weight_order and len(cur_seq) >= 2:
        by_node = dict(groups)
        heavy_seq = sorted(
            cur_seq,
            key=lambda nid: (
                sum(o.delivery_kg for o in by_node[nid])
                - (
                    sum(o.backhaul_kg for o in by_node[nid])
                    if (instance.allow_backhaul if allow_backhaul is None else allow_backhaul)
                    else 0.0
                )
            ),
            reverse=True,
        )
        cand = select_best_uav_and_chargers(
            depot_id,
            heavy_seq,
            orders,
            instance,
            geo,
            allow_chargers=allow_chargers,
            allow_backhaul=allow_backhaul,
            max_chargers=max_chargers,
        )
        if cand is not None and _obj_key(cand[2]) > _obj_key(cur_best[2]):
            cur_seq = heavy_seq
            cur_best = cand

    # Hill-climbing over reversal, 2-opt, relocate, and pairwise heavy-first swaps
    improved = True
    rounds = 0
    while improved and rounds < 8:
        improved = False
        rounds += 1
        candidates: list[list[str]] = []

        # Full reversal (tests heavy-first direction & wind asymmetry on identical distance)
        rev = list(reversed(cur_seq))
        if rev != cur_seq:
            candidates.append(rev)

        n = len(cur_seq)
        # 2-opt reversals
        for i in range(n - 1):
            for j in range(i + 1, n):
                if i == 0 and j == n - 1:
                    continue
                cand = cur_seq[:i] + list(reversed(cur_seq[i : j + 1])) + cur_seq[j + 1 :]
                candidates.append(cand)

        # Relocate single stop
        for i in range(n):
            node = cur_seq[i]
            rem = cur_seq[:i] + cur_seq[i + 1 :]
            for j in range(len(rem) + 1):
                if j == i:
                    continue
                candidates.append(rem[:j] + [node] + rem[j:])

        # Pairwise swaps (captures heavy-first swaps when 2-opt would invert interior)
        if enable_weight_order and n >= 3:
            for i in range(n - 1):
                for j in range(i + 1, n):
                    sw = list(cur_seq)
                    sw[i], sw[j] = sw[j], sw[i]
                    candidates.append(sw)

        # Evaluate direct sequences cheaply first; only run charger insertion on top-4 proxy sequences
        scored_proxy: list[tuple[float, list[str]]] = []
        by_node = dict(groups)
        use_bh_flag = instance.allow_backhaul if allow_backhaul is None else allow_backhaul

        for cand_seq in candidates:
            # Fast direct-only UAV scan (microseconds)
            found_direct = False
            for cls in ("S", "M", "L"):
                uav = instance.fleet.get(cls)
                if uav is None or instance.fleet_counts.get(cls, 0) <= 0:
                    continue
                d_seq = [depot_id] + cand_seq + [depot_id]
                ev_d = fast_evaluate_route(
                    d_seq, orders, uav, instance.weather, instance, geo, allow_backhaul
                )
                if ev_d[0]:
                    found_direct = True
                    if ev_d[1] > cur_best[2][1] + 1e-6 or (
                        abs(ev_d[1] - cur_best[2][1]) <= 1e-6
                        and ev_d[4] + 1e-6 < cur_best[2][4]
                    ):
                        cur_seq = cand_seq
                        cur_best = (cls, d_seq, ev_d)
                        improved = True
                        break
            if improved:
                break
            if not found_direct and allow_chargers:
                # Distance + cargo-weighted energy proxy for charger-needed candidates
                full = [depot_id] + cand_seq + [depot_id]
                w_rem = sum(o.delivery_kg for o in orders)
                proxy = 0.0
                for k in range(len(full) - 1):
                    d_k = geo.dist[(full[k], full[k + 1])]
                    proxy += d_k * (1.0 + 0.03 * w_rem)
                    if 0 < k + 1 < len(full) - 1:
                        olist = by_node.get(full[k + 1], [])
                        w_rem = max(0.0, w_rem - sum(o.delivery_kg for o in olist)) + (
                            sum(o.backhaul_kg for o in olist) if use_bh_flag else 0.0
                        )
                scored_proxy.append((proxy, cand_seq))

        if not improved and allow_chargers and scored_proxy:
            scored_proxy.sort(key=lambda x: x[0])
            for _, cand_seq in scored_proxy[:4]:
                cand_res = select_best_uav_and_chargers(
                    depot_id,
                    cand_seq,
                    orders,
                    instance,
                    geo,
                    allow_chargers=True,
                    allow_backhaul=allow_backhaul,
                    max_chargers=max_chargers,
                )
                if cand_res is not None and (
                    cand_res[2][1] > cur_best[2][1] + 1e-6
                    or (
                        abs(cand_res[2][1] - cur_best[2][1]) <= 1e-6
                        and cand_res[2][4] + 1e-6 < cur_best[2][4]
                    )
                ):
                    cur_seq = cand_seq
                    cur_best = cand_res
                    improved = True
                    break

    return _RouteState(
        depot_id=depot_id,
        cust_seq=cur_seq,
        orders=list(orders),
        uav_class=cur_best[0],
        full_seq=cur_best[1],
        eval_res=cur_best[2],
    )


def _merge_cust_seq(seq_a: Sequence[str], o_a: Sequence[Order], seq_b: Sequence[str], o_b: Sequence[Order]) -> list[str]:
    res = list(seq_a)
    existing = set(res)
    for nid in seq_b:
        if nid not in existing:
            res.append(nid)
            existing.add(nid)
    return res


def _build_cw_initial_routes(
    orders: Sequence[Order],
    instance: ProblemInstance,
    geo: GeoCache,
    allow_chargers: bool,
    allow_backhaul: bool,
    enable_weight_order: bool,
    max_chargers: int,
) -> tuple[list[_RouteState], list[Order]]:
    """Stage 1: Modified Clarke-Wright Savings with heterogeneous UAV & charger selection."""
    routes: list[_RouteState] = []
    unserved: list[Order] = []

    for o in orders:
        best_r: _RouteState | None = None
        for depot_id in instance.depots:
            r = optimize_route_sequence(
                depot_id=depot_id,
                cust_seq=[o.node_id],
                orders=[o],
                instance=instance,
                geo=geo,
                allow_chargers=allow_chargers,
                allow_backhaul=allow_backhaul,
                enable_weight_order=enable_weight_order,
                max_chargers=max_chargers,
            )
            if r is not None and (best_r is None or _obj_key(r.eval_res) > _obj_key(best_r.eval_res)):
                best_r = r
        if best_r is not None:
            routes.append(best_r)
        else:
            unserved.append(o)

    # Greedily merge route pairs ranked by Clarke-Wright geometric distance savings
    max_p = max(
        (
            u.max_payload_kg
            for c, u in instance.fleet.items()
            if instance.fleet_counts.get(c, 0) > 0
        ),
        default=0.0,
    )
    max_v = max(
        (
            u.max_volume_l
            for c, u in instance.fleet.items()
            if instance.fleet_counts.get(c, 0) > 0
        ),
        default=0.0,
    )

    def _seq_dist(dep: str, cseq: Sequence[str]) -> float:
        d = geo.dist[(dep, cseq[0])] + geo.dist[(cseq[-1], dep)]
        for k in range(len(cseq) - 1):
            d += geo.dist[(cseq[k], cseq[k + 1])]
        return d

    merged = True
    while merged and len(routes) > 1:
        merged = False
        # Pre-score all compatible pairs by geometric saving
        pair_scores: list[tuple[float, int, int, str, list[str]]] = []
        r_dists = [_seq_dist(r.depot_id, r.cust_seq) for r in routes]
        r_delivs = [sum(o.delivery_kg for o in r.orders) for r in routes]
        r_vols = [sum(o.volume_l for o in r.orders) for r in routes]

        for i in range(len(routes)):
            for j in range(i + 1, len(routes)):
                if r_delivs[i] + r_delivs[j] > max_p + 1e-9:
                    continue
                if r_vols[i] + r_vols[j] > max_v + 1e-9:
                    continue
                ri = routes[i]
                rj = routes[j]
                if not orders_compatible(ri.orders + rj.orders):
                    continue
                dep = ri.depot_id if len(ri.orders) >= len(rj.orders) else rj.depot_id
                s1 = _merge_cust_seq(ri.cust_seq, ri.orders, rj.cust_seq, rj.orders)
                s2 = _merge_cust_seq(rj.cust_seq, rj.orders, ri.cust_seq, ri.orders)
                d1 = _seq_dist(dep, s1)
                d2 = _seq_dist(dep, s2)
                best_s, best_d = (s1, d1) if d1 <= d2 else (s2, d2)
                dist_saving = (r_dists[i] + r_dists[j]) - best_d
                pair_scores.append((dist_saving, i, j, dep, best_s))

        pair_scores.sort(key=lambda x: x[0], reverse=True)
        best_gain = 1e-6
        best_merge: tuple[int, int, _RouteState] | None = None

        for _, i, j, dep, seq_pair in pair_scores[:25]:
            ri = routes[i]
            rj = routes[j]
            comb_orders = ri.orders + rj.orders
            cand = select_best_uav_and_chargers(
                dep,
                seq_pair,
                comb_orders,
                instance,
                geo,
                allow_chargers=allow_chargers,
                allow_backhaul=allow_backhaul,
                max_chargers=max_chargers,
            )
            if cand is None:
                continue
            gain = cand[2][1] - (ri.net_benefit + rj.net_benefit)
            if gain > best_gain:
                best_gain = gain
                best_merge = (
                    i,
                    j,
                    _RouteState(
                        depot_id=dep,
                        cust_seq=seq_pair,
                        orders=comb_orders,
                        uav_class=cand[0],
                        full_seq=cand[1],
                        eval_res=cand[2],
                    ),
                )

        if best_merge is not None:
            i, j, new_r = best_merge
            opt_r = optimize_route_sequence(
                new_r.depot_id,
                new_r.cust_seq,
                new_r.orders,
                instance,
                geo,
                allow_chargers=allow_chargers,
                allow_backhaul=allow_backhaul,
                enable_weight_order=enable_weight_order,
                max_chargers=max_chargers,
            )
            routes[i] = opt_r if opt_r is not None else new_r
            routes.pop(j)
            merged = True

    return routes, unserved


def _clone_routes(routes: Sequence[_RouteState]) -> list[_RouteState]:
    return [
        _RouteState(
            depot_id=r.depot_id,
            cust_seq=list(r.cust_seq),
            orders=list(r.orders),
            uav_class=r.uav_class,
            full_seq=list(r.full_seq),
            eval_res=r.eval_res,
        )
        for r in routes
    ]


def _rebuild_route(
    depot_id: str,
    cust_seq: Sequence[str],
    orders: Sequence[Order],
    instance: ProblemInstance,
    geo: GeoCache,
    allow_chargers: bool,
    allow_backhaul: bool,
    max_chargers: int,
) -> _RouteState | None:
    groups = _group_orders_by_stop(cust_seq, orders)
    clean_seq = [nid for nid, _ in groups]
    if not clean_seq:
        return None
    res = select_best_uav_and_chargers(
        depot_id,
        clean_seq,
        orders,
        instance,
        geo,
        allow_chargers=allow_chargers,
        allow_backhaul=allow_backhaul,
        max_chargers=max_chargers,
    )
    if res is None:
        return None
    return _RouteState(
        depot_id=depot_id,
        cust_seq=clean_seq,
        orders=list(orders),
        uav_class=res[0],
        full_seq=res[1],
        eval_res=res[2],
    )


def _solution_objective(
    routes: Sequence[_RouteState],
    instance: ProblemInstance,
    enable_economic_filter: bool,
) -> float:
    """Total profit objective (counting positive-profit routes if pruning is active)."""
    if enable_economic_filter:
        return sum(max(0.0, r.net_benefit) for r in routes)
    return sum(r.net_benefit for r in routes)


def _merge_routes_pass(
    routes: list[_RouteState],
    instance: ProblemInstance,
    geo: GeoCache,
    allow_chargers: bool,
    use_bh: bool,
    enable_weight_order: bool,
    max_chargers: int,
) -> list[_RouteState]:
    """Post-ALNS inter-route merge pass consolidating split clusters into profitable rings."""
    cur = list(routes)
    max_p = max(
        (
            u.max_payload_kg
            for c, u in instance.fleet.items()
            if instance.fleet_counts.get(c, 0) > 0
        ),
        default=0.0,
    )
    max_v = max(
        (
            u.max_volume_l
            for c, u in instance.fleet.items()
            if instance.fleet_counts.get(c, 0) > 0
        ),
        default=0.0,
    )

    merged = True
    while merged and len(cur) > 1:
        merged = False
        best_gain = 1e-6
        best_pair: tuple[int, int, _RouteState] | None = None

        # Check compatible pairs sorted by centroid proximity
        pair_cands: list[tuple[float, int, int]] = []
        for i in range(len(cur)):
            for j in range(i + 1, len(cur)):
                ri, rj = cur[i], cur[j]
                comb = ri.orders + rj.orders
                if not orders_compatible(comb):
                    continue
                if sum(o.delivery_kg for o in comb) > max_p + 1e-9:
                    continue
                if sum(o.volume_l for o in comb) > max_v + 1e-9:
                    continue
                d_ij = min(geo.dist[(u, v)] for u in ri.cust_seq for v in rj.cust_seq)
                pair_cands.append((d_ij, i, j))
        pair_cands.sort(key=lambda x: x[0])

        for _, i, j in pair_cands[:18]:
            ri, rj = cur[i], cur[j]
            comb = ri.orders + rj.orders
            dep = ri.depot_id if len(ri.orders) >= len(rj.orders) else rj.depot_id
            seq_a = _merge_cust_seq(ri.cust_seq, ri.orders, rj.cust_seq, rj.orders)
            opt = optimize_route_sequence(
                dep,
                seq_a,
                comb,
                instance,
                geo,
                allow_chargers=allow_chargers,
                allow_backhaul=use_bh,
                enable_weight_order=enable_weight_order,
                max_chargers=max_chargers,
            )
            if opt is not None:
                gain = opt.net_benefit - (ri.net_benefit + rj.net_benefit)
                if gain > best_gain:
                    best_gain = gain
                    best_pair = (i, j, opt)

        if best_pair is not None:
            i, j, opt = best_pair
            cur[i] = opt
            cur.pop(j)
            merged = True

    return cur


class ALNSSolver:
    """HF-EVRP-PC-L solver: Clarke-Wright + ALNS + Weight-Order + Charger Insertion + Economic Pruning."""

    def __init__(
        self,
        seed: int | None = None,
        iterations: int = 120,
        allow_chargers: bool = True,
        allow_backhaul: bool | None = None,
        enable_economic_filter: bool = True,
        enable_weight_order: bool = True,
        enable_alns: bool = True,
        max_chargers_per_route: int = 2,
        name: str = "HF-EVRP-PC-L (ALNS)",
    ) -> None:
        self.seed = seed
        self.iterations = iterations
        self.allow_chargers = allow_chargers
        self.allow_backhaul = allow_backhaul
        self.enable_economic_filter = enable_economic_filter
        self.enable_weight_order = enable_weight_order
        self.enable_alns = enable_alns
        self.max_chargers_per_route = max_chargers_per_route
        self.name = name

    def _effective_backhaul(self, instance: ProblemInstance) -> bool:
        return instance.allow_backhaul if self.allow_backhaul is None else self.allow_backhaul

    def _best_insertion_for_order(
        self,
        order: Order,
        routes: list[_RouteState],
        instance: ProblemInstance,
        geo: GeoCache,
        use_bh: bool,
        require_charger_only: bool = False,
    ) -> tuple[float, int | None, _RouteState | None]:
        """Find best (delta_profit, route_index_or_None, new_route_state) for inserting `order`."""
        best_delta = -1e12
        best_idx: int | None = None
        best_state: _RouteState | None = None

        # Option A: insert into top-5 nearest compatible routes
        max_p = max(
            (
                u.max_payload_kg
                for c, u in instance.fleet.items()
                if instance.fleet_counts.get(c, 0) > 0
            ),
            default=0.0,
        )
        max_v = max(
            (
                u.max_volume_l
                for c, u in instance.fleet.items()
                if instance.fleet_counts.get(c, 0) > 0
            ),
            default=0.0,
        )
        route_cands: list[tuple[float, int, list[int]]] = []
        for r_idx, r in enumerate(routes):
            comb_orders = r.orders + [order]
            if not orders_compatible(comb_orders):
                continue
            if sum(o.delivery_kg for o in comb_orders) > max_p + 1e-9:
                continue
            if sum(o.volume_l for o in comb_orders) > max_v + 1e-9:
                continue
            if order.node_id in r.cust_seq:
                route_cands.append((-1.0, r_idx, [0]))
                continue
            pos_detours: list[tuple[float, int]] = []
            for pos in range(len(r.cust_seq) + 1):
                prev_n = r.depot_id if pos == 0 else r.cust_seq[pos - 1]
                next_n = r.depot_id if pos == len(r.cust_seq) else r.cust_seq[pos]
                detour = (
                    geo.dist[(prev_n, order.node_id)]
                    + geo.dist[(order.node_id, next_n)]
                    - geo.dist[(prev_n, next_n)]
                )
                pos_detours.append((detour, pos))
            pos_detours.sort(key=lambda x: x[0])
            route_cands.append((pos_detours[0][0], r_idx, [p for _, p in pos_detours[:2]]))

        route_cands.sort(key=lambda x: x[0])
        ch_lim = self.max_chargers_per_route if require_charger_only else 0

        for _, r_idx, cand_positions in route_cands[:3]:
            r = routes[r_idx]
            comb_orders = r.orders + [order]
            if order.node_id in r.cust_seq:
                cand = _rebuild_route(
                    r.depot_id,
                    r.cust_seq,
                    comb_orders,
                    instance,
                    geo,
                    self.allow_chargers,
                    use_bh,
                    ch_lim,
                )
                if cand is not None:
                    delta = cand.net_benefit - r.net_benefit
                    if delta > best_delta:
                        best_delta = delta
                        best_idx = r_idx
                        best_state = cand
                continue

            for pos in cand_positions:
                cand_seq = r.cust_seq[:pos] + [order.node_id] + r.cust_seq[pos:]
                cand = _rebuild_route(
                    r.depot_id,
                    cand_seq,
                    comb_orders,
                    instance,
                    geo,
                    self.allow_chargers,
                    use_bh,
                    ch_lim,
                )
                if cand is not None:
                    delta = cand.net_benefit - r.net_benefit
                    if delta > best_delta:
                        best_delta = delta
                        best_idx = r_idx
                        best_state = cand

        # Option B: open a new standalone route from nearest/best depot
        nearest_dep = geo.nearest_depot(order.node_id)
        for dep in [nearest_dep] + [d for d in instance.depots if d != nearest_dep][:1]:
            cand_new = _rebuild_route(
                dep,
                [order.node_id],
                [order],
                instance,
                geo,
                self.allow_chargers,
                use_bh,
                1 if not require_charger_only else self.max_chargers_per_route,
            )
            if cand_new is not None:
                delta = cand_new.net_benefit
                if delta > best_delta:
                    best_delta = delta
                    best_idx = None
                    best_state = cand_new

        return best_delta, best_idx, best_state

    def _second_best_insertion_for_order(
        self,
        order: Order,
        routes: list[_RouteState],
        instance: ProblemInstance,
        geo: GeoCache,
        use_bh: bool,
    ) -> tuple[float, int | None, _RouteState | None, float]:
        """Return (best_delta, best_idx, best_state, regret_2)."""
        options: list[tuple[float, int | None, _RouteState]] = []
        max_p = max(
            (
                u.max_payload_kg
                for c, u in instance.fleet.items()
                if instance.fleet_counts.get(c, 0) > 0
            ),
            default=0.0,
        )
        max_v = max(
            (
                u.max_volume_l
                for c, u in instance.fleet.items()
                if instance.fleet_counts.get(c, 0) > 0
            ),
            default=0.0,
        )
        route_cands: list[tuple[float, int, list[int]]] = []
        for r_idx, r in enumerate(routes):
            comb_orders = r.orders + [order]
            if not orders_compatible(comb_orders):
                continue
            if sum(o.delivery_kg for o in comb_orders) > max_p + 1e-9:
                continue
            if sum(o.volume_l for o in comb_orders) > max_v + 1e-9:
                continue
            if order.node_id in r.cust_seq:
                route_cands.append((-1.0, r_idx, [0]))
            else:
                pos_detours = []
                for pos in range(len(r.cust_seq) + 1):
                    prev_n = r.depot_id if pos == 0 else r.cust_seq[pos - 1]
                    next_n = r.depot_id if pos == len(r.cust_seq) else r.cust_seq[pos]
                    det = (
                        geo.dist[(prev_n, order.node_id)]
                        + geo.dist[(order.node_id, next_n)]
                        - geo.dist[(prev_n, next_n)]
                    )
                    pos_detours.append((det, pos))
                pos_detours.sort(key=lambda x: x[0])
                route_cands.append((pos_detours[0][0], r_idx, [p for _, p in pos_detours[:2]]))

        route_cands.sort(key=lambda x: x[0])
        for _, r_idx, cand_positions in route_cands[:3]:
            r = routes[r_idx]
            comb_orders = r.orders + [order]
            best_r_delta = -1e12
            best_r_state: _RouteState | None = None
            for pos in cand_positions[:1]:
                cand_seq = (
                    r.cust_seq
                    if order.node_id in r.cust_seq
                    else r.cust_seq[:pos] + [order.node_id] + r.cust_seq[pos:]
                )
                cand = _rebuild_route(
                    r.depot_id,
                    cand_seq,
                    comb_orders,
                    instance,
                    geo,
                    self.allow_chargers,
                    use_bh,
                    0,
                )
                if cand is not None:
                    delta = cand.net_benefit - r.net_benefit
                    if delta > best_r_delta:
                        best_r_delta = delta
                        best_r_state = cand
            if best_r_state is not None:
                options.append((best_r_delta, r_idx, best_r_state))

        nearest_dep = geo.nearest_depot(order.node_id)
        cand_new = _rebuild_route(
            nearest_dep,
            [order.node_id],
            [order],
            instance,
            geo,
            self.allow_chargers,
            use_bh,
            1,
        )
        if cand_new is not None:
            options.append((cand_new.net_benefit, None, cand_new))

        if not options:
            return -1e12, None, None, 0.0
        options.sort(key=lambda x: x[0], reverse=True)
        best_d, best_i, best_s = options[0]
        second_d = options[1][0] if len(options) > 1 else best_d - 5000.0
        regret = best_d - second_d
        return best_d, best_i, best_s, regret

    def _destroy_solution(
        self,
        op_idx: int,
        routes: list[_RouteState],
        pool: list[Order],
        instance: ProblemInstance,
        geo: GeoCache,
        use_bh: bool,
        rng: random.Random,
    ) -> tuple[list[_RouteState], list[Order]]:
        """Apply one of 3 Destroy operators:
        0: worst_cost_removal
        1: related_geo_removal
        2: underloaded_route_removal
        """
        new_routes = _clone_routes(routes)
        removed: list[Order] = list(pool)

        total_assigned = sum(len(r.orders) for r in new_routes)
        if total_assigned == 0:
            return new_routes, removed

        q = max(2, min(8, int(round(total_assigned * rng.uniform(0.15, 0.30)))))

        if op_idx == 2 and new_routes:
            # Remove entire underloaded or low-profit routes
            scored = sorted(
                range(len(new_routes)),
                key=lambda idx: (
                    new_routes[idx].net_benefit,
                    new_routes[idx].eval_res[5],
                ),
            )
            to_drop: set[int] = set()
            count_removed = 0
            for idx in scored:
                to_drop.add(idx)
                count_removed += len(new_routes[idx].orders)
                if count_removed >= q or len(to_drop) >= max(1, len(new_routes) // 2):
                    break
            kept: list[_RouteState] = []
            for idx, r in enumerate(new_routes):
                if idx in to_drop:
                    removed.extend(r.orders)
                else:
                    kept.append(r)
            return kept, removed

        # Collect order removal candidates with score
        order_refs: list[tuple[float, int, Order]] = []
        if op_idx == 0:
            # worst_cost_removal: orders with worst marginal net-benefit contribution
            for r_idx, r in enumerate(new_routes):
                for o in r.orders:
                    rem_orders = [x for x in r.orders if x.order_id != o.order_id]
                    if not rem_orders:
                        marginal = r.net_benefit
                    else:
                        rem_seq = [
                            nid
                            for nid in r.cust_seq
                            if any(x.node_id == nid for x in rem_orders)
                        ]
                        sub = _rebuild_route(
                            r.depot_id,
                            rem_seq,
                            rem_orders,
                            instance,
                            geo,
                            self.allow_chargers,
                            use_bh,
                            self.max_chargers_per_route,
                        )
                        marginal = (
                            r.net_benefit - sub.net_benefit
                            if sub is not None
                            else r.net_benefit
                        )
                    # Lower marginal value => worse order to keep => remove first
                    order_refs.append((marginal + rng.uniform(-150.0, 150.0), r_idx, o))
            order_refs.sort(key=lambda x: x[0])
        else:
            # related_geo_removal: Shaw-style geographic + weight relatedness
            all_pairs = [(r_idx, o) for r_idx, r in enumerate(new_routes) for o in r.orders]
            seed_r, seed_o = rng.choice(all_pairs)
            for r_idx, r in enumerate(new_routes):
                for o in r.orders:
                    d_geo = geo.dist[(seed_o.node_id, o.node_id)]
                    dw = abs(seed_o.delivery_kg - o.delivery_kg)
                    score = d_geo + 2.5 * dw + rng.uniform(0.0, 4.0)
                    order_refs.append((score, r_idx, o))
            order_refs.sort(key=lambda x: x[0])

        chosen_ids: set[str] = set()
        for _, _, o in order_refs[:q]:
            chosen_ids.add(o.order_id)

        final_routes: list[_RouteState] = []
        for r in new_routes:
            kept_o = [o for o in r.orders if o.order_id not in chosen_ids]
            for o in r.orders:
                if o.order_id in chosen_ids:
                    removed.append(o)
            if kept_o:
                kept_seq = [
                    nid for nid in r.cust_seq if any(o.node_id == nid for o in kept_o)
                ]
                rebuilt = _rebuild_route(
                    r.depot_id,
                    kept_seq,
                    kept_o,
                    instance,
                    geo,
                    self.allow_chargers,
                    use_bh,
                    self.max_chargers_per_route,
                )
                if rebuilt is not None:
                    final_routes.append(rebuilt)
                else:
                    removed.extend(kept_o)
        return final_routes, removed

    def _repair_solution(
        self,
        op_idx: int,
        routes: list[_RouteState],
        pool: list[Order],
        instance: ProblemInstance,
        geo: GeoCache,
        use_bh: bool,
        rng: random.Random,
    ) -> tuple[list[_RouteState], list[Order]]:
        """Apply one of 3 Repair operators:
        0: greedy_profit_insertion
        1: regret2_insertion
        2: charger_aware_insertion (prioritizes high-value/distant orders and tries charger-bridged routes)
        """
        cur_routes = _clone_routes(routes)
        remaining = list(pool)
        unassigned: list[Order] = []

        if op_idx == 0:
            rng.shuffle(remaining)
            remaining.sort(
                key=lambda o: o.effective_value_rub(use_bh), reverse=True
            )
            for o in remaining:
                delta, r_idx, state = self._best_insertion_for_order(
                    o, cur_routes, instance, geo, use_bh
                )
                if state is not None and (
                    not self.enable_economic_filter or delta > 0.0 or r_idx is not None
                ):
                    if r_idx is not None:
                        cur_routes[r_idx] = state
                    else:
                        cur_routes.append(state)
                else:
                    unassigned.append(o)
        elif op_idx == 1:
            # Regret-2 insertion with cached evaluation table (only recompute affected route!)
            cached_eval: dict[str, tuple[float, int | None, _RouteState | None, float]] = {}
            while remaining:
                best_choice: tuple[float, float, int, int | None, _RouteState] | None = None
                no_feasible: set[int] = set()
                for idx, o in enumerate(remaining):
                    if o.order_id not in cached_eval:
                        cached_eval[o.order_id] = self._second_best_insertion_for_order(
                            o, cur_routes, instance, geo, use_bh
                        )
                    delta, r_idx, state, regret = cached_eval[o.order_id]
                    if state is None:
                        no_feasible.add(idx)
                        continue
                    score = regret + 0.35 * delta
                    if best_choice is None or score > best_choice[0]:
                        best_choice = (score, delta, idx, r_idx, state)

                if best_choice is None:
                    unassigned.extend(remaining)
                    break

                _, delta, best_idx, r_idx, state = best_choice
                chosen_order = remaining[best_idx]
                for idx in no_feasible:
                    unassigned.append(remaining[idx])
                remaining = [
                    o
                    for idx, o in enumerate(remaining)
                    if idx != best_idx and idx not in no_feasible
                ]

                if not self.enable_economic_filter or delta > 0.0 or r_idx is not None:
                    changed_r_idx = r_idx if r_idx is not None else len(cur_routes)
                    if r_idx is not None:
                        cur_routes[r_idx] = state
                    else:
                        cur_routes.append(state)
                    # Only invalidate entries whose best route was the modified one or close to it
                    for o in remaining:
                        ent = cached_eval.get(o.order_id)
                        if ent is not None and (ent[1] == changed_r_idx or ent[1] is None):
                            del cached_eval[o.order_id]
                else:
                    unassigned.append(chosen_order)
        else:
            # charger_aware_insertion: sort by value/distance and actively bridge via nearest charger
            remaining.sort(
                key=lambda o: (
                    o.effective_value_rub(use_bh)
                    / max(5.0, geo.dist[(geo.nearest_depot(o.node_id), o.node_id)]),
                ),
                reverse=True,
            )
            for o in remaining:
                delta, r_idx, state = self._best_insertion_for_order(
                    o, cur_routes, instance, geo, use_bh, require_charger_only=True
                )
                if state is not None and (
                    not self.enable_economic_filter or delta > -1500.0
                ):
                    if r_idx is not None:
                        cur_routes[r_idx] = state
                    else:
                        cur_routes.append(state)
                else:
                    unassigned.append(o)

        return cur_routes, unassigned

    def _enforce_fleet_shift_budget(
        self,
        routes: list[_RouteState],
        instance: ProblemInstance,
    ) -> tuple[list[_RouteState], list[Order]]:
        """Ensure total flight+turnaround hours per UAV class fit available fleet shift capacity."""
        max_mins = {
            cls: instance.fleet_counts.get(cls, 0) * instance.max_shift_hours * 60.0
            for cls in ("S", "M", "L")
        }
        used_mins = {"S": 0.0, "M": 0.0, "L": 0.0}
        kept: list[_RouteState] = []
        dropped_orders: list[Order] = []

        # Keep highest profit-per-minute routes first
        for r in sorted(routes, key=lambda x: x.net_benefit / max(1.0, x.time_min), reverse=True):
            cls = r.uav_class
            if used_mins[cls] + r.time_min <= max_mins[cls] + 1e-6:
                used_mins[cls] += r.time_min
                kept.append(r)
            else:
                # Try upgrading/downgrading UAV class if another class has spare shift budget
                dropped_orders.extend(r.orders)

        return kept, dropped_orders

    def _economic_prune(
        self,
        routes: list[_RouteState],
        instance: ProblemInstance,
        geo: GeoCache,
        use_bh: bool,
    ) -> tuple[list[_RouteState], list[Order]]:
        """Remove value-destroying orders from routes and prune any route with net_benefit <= 0."""
        pruned_routes: list[_RouteState] = []
        rejected: list[Order] = []

        for r in routes:
            cur = r
            changed = True
            while changed and len(cur.orders) > 1:
                changed = False
                best_sub: _RouteState | None = None
                dropped_o: Order | None = None
                for o in cur.orders:
                    rem_o = [x for x in cur.orders if x.order_id != o.order_id]
                    rem_seq = [
                        nid
                        for nid in cur.cust_seq
                        if any(x.node_id == nid for x in rem_o)
                    ]
                    sub = optimize_route_sequence(
                        cur.depot_id,
                        rem_seq,
                        rem_o,
                        instance,
                        geo,
                        allow_chargers=self.allow_chargers,
                        allow_backhaul=use_bh,
                        enable_weight_order=self.enable_weight_order,
                        max_chargers=self.max_chargers_per_route,
                    )
                    if sub is not None and sub.net_benefit > cur.net_benefit + 1e-6:
                        if best_sub is None or sub.net_benefit > best_sub.net_benefit:
                            best_sub = sub
                            dropped_o = o
                if best_sub is not None and dropped_o is not None:
                    rejected.append(dropped_o)
                    cur = best_sub
                    changed = True

            if cur.net_benefit > 0.0:
                pruned_routes.append(cur)
            else:
                rejected.extend(cur.orders)

        return pruned_routes, rejected

    def solve(self, instance: ProblemInstance, geo: GeoCache | None = None) -> SolverResult:
        t0 = time.perf_counter()
        if geo is None:
            geo = GeoCache(instance)
        use_bh = self._effective_backhaul(instance)
        seed_val = instance.seed if self.seed is None else self.seed
        rng = random.Random(seed_val)

        # Stage 1: Initial solution via Modified Clarke-Wright Savings
        cur_routes, unserved_pool = _build_cw_initial_routes(
            instance.orders,
            instance,
            geo,
            allow_chargers=self.allow_chargers,
            allow_backhaul=use_bh,
            enable_weight_order=self.enable_weight_order,
            max_chargers=self.max_chargers_per_route,
        )

        # Intra-route weight-order + 2-opt polish on initial routes
        cur_routes = [
            optimize_route_sequence(
                r.depot_id,
                r.cust_seq,
                r.orders,
                instance,
                geo,
                allow_chargers=self.allow_chargers,
                allow_backhaul=use_bh,
                enable_weight_order=self.enable_weight_order,
                max_chargers=self.max_chargers_per_route,
            )
            or r
            for r in cur_routes
        ]

        best_routes = _clone_routes(cur_routes)
        best_pool = list(unserved_pool)
        best_obj = _solution_objective(best_routes, instance, self.enable_economic_filter)
        cur_obj = best_obj

        # Stage 2: ALNS (3 Destroy + 3 Repair + Adaptive Weights + Simulated Annealing)
        if self.enable_alns and self.iterations > 0 and len(instance.orders) >= 2:
            d_weights = [1.0, 1.0, 1.0]
            r_weights = [1.0, 1.0, 1.0]
            d_scores = [0.0, 0.0, 0.0]
            r_scores = [0.0, 0.0, 0.0]
            d_uses = [0, 0, 0]
            r_uses = [0, 0, 0]

            temp = max(1500.0, abs(best_obj) * 0.08)
            cooling = 0.982

            def _pick_op(weights: list[float]) -> int:
                tot = sum(weights)
                pick = rng.uniform(0.0, tot)
                acc = 0.0
                for idx, w in enumerate(weights):
                    acc += w
                    if pick <= acc:
                        return idx
                return len(weights) - 1

            for it in range(1, self.iterations + 1):
                d_op = _pick_op(d_weights)
                r_op = _pick_op(r_weights)
                d_uses[d_op] += 1
                r_uses[r_op] += 1

                # Only re-insert destroyed orders + a small random sample of unserved pool each iteration
                rescue_sample = (
                    rng.sample(unserved_pool, min(4, len(unserved_pool)))
                    if unserved_pool
                    else []
                )
                rescue_ids = {o.order_id for o in rescue_sample}
                kept_unserved = [o for o in unserved_pool if o.order_id not in rescue_ids]

                partial_routes, destroyed = self._destroy_solution(
                    d_op, cur_routes, [], instance, geo, use_bh, rng
                )
                cand_routes, rejected_here = self._repair_solution(
                    r_op, partial_routes, destroyed + rescue_sample, instance, geo, use_bh, rng
                )
                cand_pool = kept_unserved + rejected_here

                # Local search on new best or periodic refresh
                if it % 25 == 0:
                    cand_routes = [
                        optimize_route_sequence(
                            r.depot_id,
                            r.cust_seq,
                            r.orders,
                            instance,
                            geo,
                            allow_chargers=self.allow_chargers,
                            allow_backhaul=use_bh,
                            enable_weight_order=self.enable_weight_order,
                            max_chargers=self.max_chargers_per_route,
                        )
                        or r
                        for r in cand_routes
                    ]

                cand_obj = _solution_objective(
                    cand_routes, instance, self.enable_economic_filter
                )
                delta = cand_obj - cur_obj
                accepted = False
                reward = 0.0

                if cand_obj > best_obj + 1e-6:
                    best_routes = _clone_routes(cand_routes)
                    best_pool = list(cand_pool)
                    best_obj = cand_obj
                    cur_routes = cand_routes
                    unserved_pool = cand_pool
                    cur_obj = cand_obj
                    reward = 15.0
                    accepted = True
                elif delta >= -1e-6:
                    cur_routes = cand_routes
                    unserved_pool = cand_pool
                    cur_obj = cand_obj
                    reward = 6.0 if delta > 1e-6 else 2.0
                    accepted = True
                elif temp > 1.0:
                    prob = math.exp(delta / temp)
                    if rng.random() < prob:
                        cur_routes = cand_routes
                        unserved_pool = cand_pool
                        cur_obj = cand_obj
                        reward = 2.0
                        accepted = True

                if accepted:
                    d_scores[d_op] += reward
                    r_scores[r_op] += reward

                temp *= cooling
                if it % 20 == 0:
                    rho = 0.25
                    for k in range(3):
                        if d_uses[k] > 0:
                            d_weights[k] = max(
                                0.15,
                                (1.0 - rho) * d_weights[k] + rho * (d_scores[k] / d_uses[k]),
                            )
                        if r_uses[k] > 0:
                            r_weights[k] = max(
                                0.15,
                                (1.0 - rho) * r_weights[k] + rho * (r_scores[k] / r_uses[k]),
                            )
                        d_scores[k] = 0.0
                        r_scores[k] = 0.0
                        d_uses[k] = 0
                        r_uses[k] = 0

        # Final intra-route optimization & unserved rescue pass
        polished: list[_RouteState] = []
        for r in best_routes:
            opt = optimize_route_sequence(
                r.depot_id,
                r.cust_seq,
                r.orders,
                instance,
                geo,
                allow_chargers=self.allow_chargers,
                allow_backhaul=use_bh,
                enable_weight_order=self.enable_weight_order,
                max_chargers=self.max_chargers_per_route,
            )
            polished.append(opt if opt is not None else r)

        still_unserved: list[Order] = []
        for o in best_pool:
            delta, r_idx, state = self._best_insertion_for_order(
                o, polished, instance, geo, use_bh
            )
            if state is not None and (not self.enable_economic_filter or delta > 0.0):
                if r_idx is not None:
                    polished[r_idx] = state
                else:
                    polished.append(state)
            else:
                still_unserved.append(o)

        # Inter-route consolidation pass before shift-budget & economic pruning
        polished = _merge_routes_pass(
            polished,
            instance,
            geo,
            allow_chargers=self.allow_chargers,
            use_bh=use_bh,
            enable_weight_order=self.enable_weight_order,
            max_chargers=self.max_chargers_per_route,
        )

        # Enforce fleet shift budget
        polished, shift_dropped = self._enforce_fleet_shift_budget(polished, instance)
        still_unserved.extend(shift_dropped)

        # Stage 3: Economic Pruning
        if self.enable_economic_filter:
            polished, pruned_orders = self._economic_prune(
                polished, instance, geo, use_bh
            )
            still_unserved.extend(pruned_orders)

        # Stage 4: Full RoutePlan simulation and explainable OrderDecisions
        final_routes: list[RoutePlan] = []
        order_to_route: dict[str, RoutePlan] = {}
        for idx, r in enumerate(polished, start=1):
            plan = simulate_route_energy(
                node_sequence=r.full_seq,
                orders=r.orders,
                uav=instance.fleet[r.uav_class],
                weather=instance.weather,
                instance=instance,
                route_id=f"R{idx:02d}_{r.uav_class}",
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
        metrics = build_solution_metrics(
            self.name, instance, final_routes, decisions, elapsed_ms
        )
        return SolverResult(
            metrics=metrics,
            routes=final_routes,
            decisions=decisions,
            weather=instance.weather,
        )


def _build_explainable_decisions(
    instance: ProblemInstance,
    routes: Sequence[RoutePlan],
    order_to_route: dict[str, RoutePlan],
    geo: GeoCache,
    allow_chargers: bool,
    use_bh: bool,
) -> list[OrderDecision]:
    """Generate human-readable `decision_reason` for every served and rejected order."""
    decisions: list[OrderDecision] = []

    eligible_uavs = [
        u
        for cls in ("S", "M", "L")
        if (u := instance.fleet.get(cls)) is not None
        and instance.fleet_counts.get(cls, 0) > 0
        and check_uav_eligibility(u, instance.weather, instance.era_check_required)[0]
    ]

    for o in instance.orders:
        r = order_to_route.get(o.order_id)
        if r is not None:
            o_mass = o.delivery_kg + (o.backhaul_kg if use_bh else 0.0)
            alloc_cost = r.cost_total_rub * (o_mass / max(1e-6, r.total_moved_kg))
            alloc_cpk = alloc_cost / max(1e-6, o_mass)
            alt_cpk = o.effective_value_rub(use_bh) / max(1e-6, o_mass)
            charger_stops = [
                s.node_id for s in r.stops if s.node_type == "CHARGER"
            ]
            if len(r.served_order_ids) > 1:
                ch_txt = (
                    f" via charger {', '.join(charger_stops)}"
                    if charger_stops
                    else " without recharge"
                )
                reason = (
                    f"Combined into ring {r.route_id} ({r.uav_class}, {len(r.served_order_ids)} orders){ch_txt}; "
                    f"cost {alloc_cpk:.0f} rub/kg vs alt {alt_cpk:.0f} rub/kg"
                )
            else:
                ch_txt = (
                    f" via charger {', '.join(charger_stops)}"
                    if charger_stops
                    else ""
                )
                reason = (
                    f"Direct flight {r.route_id} ({r.uav_class}){ch_txt}; "
                    f"cost {alloc_cpk:.0f} rub/kg vs alt {alt_cpk:.0f} rub/kg"
                )
            decisions.append(
                OrderDecision(
                    order_id=o.order_id,
                    node_id=o.node_id,
                    weight_kg=o.delivery_kg,
                    backhaul_kg=o.backhaul_kg if use_bh else 0.0,
                    status="SERVED",
                    route_id=r.route_id,
                    allocated_cost_rub=round(alloc_cost, 2),
                    cost_per_kg_rub=round(alloc_cpk, 2),
                    alt_value_rub=round(o.effective_value_rub(use_bh), 2),
                    decision_reason=reason,
                )
            )
            continue

        # Explain unserved order cleanly: weather/ERA block vs economic ground fallback vs range/budget deferred
        o_mass = o.delivery_kg + (o.backhaul_kg if use_bh else 0.0)
        alt_val = o.effective_value_rub(use_bh)
        alt_cpk = alt_val / max(1e-6, o_mass)
        node = instance.nodes.get(o.node_id)

        if not eligible_uavs:
            # Check specific ERA vs weather reason
            era_blocked = any(
                not u.era_lk_active or not u.drone_id_enabled
                for u in instance.fleet.values()
            )
            if instance.era_check_required and era_blocked:
                status = "DEFERRED"
                reason = (
                    "Blocked by ERA-GLONASS pre-flight gate (PP No. 83 LK inactive or Drone ID off)"
                )
            else:
                status = "DEFERRED"
                reason = (
                    f"Grounded by weather limits (T={instance.weather.temp_c:.1f}C, "
                    f"wind={instance.weather.wind_speed_ms:.1f} m/s)"
                )
        else:
            # Test standalone feasibility across depots
            best_standalone: tuple[UAVClass, list[str], EvalTuple] | None = None
            for dep in instance.depots:
                cand = select_best_uav_and_chargers(
                    dep,
                    [o.node_id],
                    [o],
                    instance,
                    geo,
                    allow_chargers=allow_chargers,
                    allow_backhaul=use_bh,
                )
                if cand is not None and (
                    best_standalone is None or _obj_key(cand[2]) > _obj_key(best_standalone[2])
                ):
                    best_standalone = cand

            if best_standalone is None:
                status = "GROUND_ONLY" if (node and node.access_type == "YEAR_ROUND") else "DEFERRED"
                reason = (
                    "Deferred: exceeds battery/payload range even with available chargers under current weather"
                )
            else:
                standalone_cost = best_standalone[2][2]
                standalone_cpk = standalone_cost / max(1e-6, o_mass)
                status = "GROUND_ONLY" if (node and node.access_type == "YEAR_ROUND") else "DEFERRED"
                access_lbl = node.access_type if node else "GROUND"
                if standalone_cpk > alt_cpk:
                    reason = (
                        f"Rejected ({status}): standalone cost {standalone_cpk:.0f} rub/kg > "
                        f"alt {alt_cpk:.0f} rub/kg ({access_lbl}); no profitable cluster within battery/compatibility limits"
                    )
                else:
                    reason = (
                        f"Deferred ({status}): fleet shift-time capacity saturated by higher-profit clusters"
                    )

        decisions.append(
            OrderDecision(
                order_id=o.order_id,
                node_id=o.node_id,
                weight_kg=o.delivery_kg,
                backhaul_kg=o.backhaul_kg if use_bh else 0.0,
                status=status,
                route_id=None,
                allocated_cost_rub=0.0,
                cost_per_kg_rub=0.0,
                alt_value_rub=round(alt_val, 2),
                decision_reason=reason,
            )
        )

    return decisions


class ExactBranchAndBoundSolver:
    """Exact Branch-and-Bound + Set-Partitioning solver for small instances (N <= 9)."""

    name = "Exact Branch-and-Bound"

    def __init__(self, allow_chargers: bool = True, max_chargers_per_route: int = 2) -> None:
        self.allow_chargers = allow_chargers
        self.max_chargers_per_route = max_chargers_per_route

    def solve(self, instance: ProblemInstance, geo: GeoCache | None = None) -> SolverResult:
        t0 = time.perf_counter()
        if geo is None:
            geo = GeoCache(instance)
        n = len(instance.orders)
        if n > 9:
            raise ValueError(
                f"ExactBranchAndBoundSolver supports N <= 9 orders (got N={n})"
            )

        orders = list(instance.orders)
        use_bh = instance.allow_backhaul

        # Check eligible UAV classes
        elig_uavs = [
            u
            for cls in ("S", "M", "L")
            if (u := instance.fleet.get(cls)) is not None
            and instance.fleet_counts.get(cls, 0) > 0
            and check_uav_eligibility(u, instance.weather, instance.era_check_required)[0]
        ]

        # Precompute optimal route for every valid subset mask in 1..(2^N - 1)
        best_for_mask: dict[int, _RouteState] = {}
        full_mask = (1 << n) - 1

        if elig_uavs and n > 0:
            max_payload = max(u.max_payload_kg for u in elig_uavs)
            max_volume = max(u.max_volume_l for u in elig_uavs)
            min_cost_per_km_lb = min(
                u.cost_per_hour_rub / (u.cruise_speed_kmh + u.max_wind_ms * 3.6)
                for u in elig_uavs
            )
            min_fixed_lb = min(
                u.fixed_ops_cost_rub + u.era_cost_per_flight_rub for u in elig_uavs
            )

            for mask in range(1, full_mask + 1):
                sub_orders = [orders[i] for i in range(n) if (mask & (1 << i))]
                if not orders_compatible(sub_orders):
                    continue
                sub_deliv = sum(o.delivery_kg for o in sub_orders)
                sub_vol = sum(o.volume_l for o in sub_orders)
                if sub_deliv > max_payload + 1e-9 or sub_vol > max_volume + 1e-9:
                    continue

                sub_elig = [
                    u
                    for u in elig_uavs
                    if sub_deliv <= u.max_payload_kg + 1e-9
                    and sub_vol <= u.max_volume_l + 1e-9
                ]
                if not sub_elig:
                    continue
                sub_cost_per_km_lb = min(
                    u.cost_per_hour_rub / (u.cruise_speed_kmh + u.max_wind_ms * 3.6)
                    for u in sub_elig
                )
                sub_fixed_lb = min(
                    u.fixed_ops_cost_rub + u.era_cost_per_flight_rub for u in sub_elig
                )

                # Group by unique node_id (if multiple orders share node, same stop)
                node_groups: dict[str, list[Order]] = {}
                for o in sub_orders:
                    node_groups.setdefault(o.node_id, []).append(o)
                unique_nodes = list(node_groups.keys())
                gross_val = sum(o.effective_value_rub(use_bh) for o in sub_orders)
                if gross_val <= sub_fixed_lb:
                    continue

                best_mask_state: _RouteState | None = None

                # Branch-and-Bound over stop permutations per depot
                for depot_id in instance.depots:
                    m = len(unique_nodes)
                    used = [False] * m
                    cur_perm: list[str] = []

                    def _bnb(last_node: str, dist_so_far: float) -> None:
                        nonlocal best_mask_state
                        if len(cur_perm) == m:
                            cand = select_best_uav_and_chargers(
                                depot_id,
                                cur_perm,
                                sub_orders,
                                instance,
                                geo,
                                allow_chargers=self.allow_chargers,
                                allow_backhaul=use_bh,
                                max_chargers=self.max_chargers_per_route,
                            )
                            if cand is not None and cand[2][1] > 0.0:
                                if (
                                    best_mask_state is None
                                    or _obj_key(cand[2]) > _obj_key(best_mask_state.eval_res)
                                ):
                                    best_mask_state = _RouteState(
                                        depot_id=depot_id,
                                        cust_seq=list(cur_perm),
                                        orders=sub_orders,
                                        uav_class=cand[0],
                                        full_seq=cand[1],
                                        eval_res=cand[2],
                                    )
                            return

                        # Lower bound on remaining distance to finish route
                        rem_nodes = [
                            unique_nodes[k] for k in range(m) if not used[k]
                        ]
                        min_rem_d = min(geo.dist[(last_node, rn)] for rn in rem_nodes) + min(
                            geo.dist[(rn, depot_id)] for rn in rem_nodes
                        )
                        lb_cost = sub_fixed_lb + (dist_so_far + min_rem_d) * sub_cost_per_km_lb
                        if gross_val - lb_cost <= 0.0:
                            return
                        if best_mask_state is not None and gross_val - lb_cost < best_mask_state.net_benefit - 1e-6:
                            return

                        # Branch closest nodes first to tighten upper bound fast
                        next_cands = sorted(
                            (k for k in range(m) if not used[k]),
                            key=lambda k: geo.dist[(last_node, unique_nodes[k])],
                        )
                        for k in next_cands:
                            nid = unique_nodes[k]
                            used[k] = True
                            cur_perm.append(nid)
                            _bnb(nid, dist_so_far + geo.dist[(last_node, nid)])
                            cur_perm.pop()
                            used[k] = False

                    _bnb(depot_id, 0.0)

                if best_mask_state is not None and best_mask_state.net_benefit > 0.0:
                    best_for_mask[mask] = best_mask_state

        # Exact Prize-Collecting Set Partitioning DP over 2^N subsets
        dp_val = [0.0] * (full_mask + 1)
        dp_choice: list[tuple[int, int] | None] = [None] * (full_mask + 1)

        for mask in range(1, full_mask + 1):
            # Option 1: drop one item (prize-collecting skip)
            best_v = 0.0
            best_c: tuple[int, int] | None = None
            for i in range(n):
                if mask & (1 << i):
                    prev = mask ^ (1 << i)
                    if dp_val[prev] > best_v:
                        best_v = dp_val[prev]
                        best_c = (prev, 0)

            # Option 2: partition mask = prev | sub where sub has a valid route
            sub = mask
            while sub > 0:
                if sub in best_for_mask:
                    prev = mask ^ sub
                    cand_v = dp_val[prev] + best_for_mask[sub].net_benefit
                    if cand_v > best_v + 1e-9:
                        best_v = cand_v
                        best_c = (prev, sub)
                sub = (sub - 1) & mask

            dp_val[mask] = best_v
            dp_choice[mask] = best_c

        # Reconstruct optimal route collection
        chosen_states: list[_RouteState] = []
        cur_m = full_mask
        while cur_m > 0 and dp_choice[cur_m] is not None:
            prev, sub = dp_choice[cur_m]  # type: ignore[misc]
            if sub != 0:
                chosen_states.append(best_for_mask[sub])
            cur_m = prev

        final_routes: list[RoutePlan] = []
        order_to_route: dict[str, RoutePlan] = {}
        for idx, r in enumerate(chosen_states, start=1):
            plan = simulate_route_energy(
                node_sequence=r.full_seq,
                orders=r.orders,
                uav=instance.fleet[r.uav_class],
                weather=instance.weather,
                instance=instance,
                route_id=f"EXACT_{idx:02d}_{r.uav_class}",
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
        metrics = build_solution_metrics(
            self.name, instance, final_routes, decisions, elapsed_ms
        )
        return SolverResult(
            metrics=metrics,
            routes=final_routes,
            decisions=decisions,
            weather=instance.weather,
        )
