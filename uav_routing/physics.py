"""Physical energy, weather degradation, wind vector, and route simulation engine."""

from __future__ import annotations

import math
from typing import Sequence

from .models import (
    LinkState,
    NodeType,
    Order,
    OrderDecision,
    ProblemInstance,
    RoutePlan,
    RouteStop,
    SolutionMetrics,
    UAVType,
    WeatherConditions,
)

EARTH_RADIUS_KM = 6371.0
CHARGE_STANDBY_RATE = 0.15


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometers between two WGS84 coordinates."""
    if lat1 == lat2 and lon1 == lon2:
        return 0.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi * 0.5) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda * 0.5) ** 2
    )
    return 2.0 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


def route_distance_km(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
    k_detour: float = 1.08,
) -> float:
    """Flight corridor distance = haversine * k_detour."""
    return haversine_km(lat1, lon1, lat2, lon2) * k_detour


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Forward azimuth in degrees [0, 360) from point 1 to point 2."""
    if lat1 == lat2 and lon1 == lon2:
        return 0.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dlambda = math.radians(lon2 - lon1)
    y = math.sin(dlambda) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlambda)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def wind_projection_kmh(bearing_deg_val: float, weather: WeatherConditions) -> float:
    """Tailwind (+) / headwind (-) projection along the flight bearing in km/h.

    Meteorological `wind_from_deg` indicates where the wind blows FROM, so the
    wind velocity vector points toward `(wind_from_deg + 180) % 360`.
    """
    wind_to_deg = (weather.wind_from_deg + 180.0) % 360.0
    wind_kmh = weather.wind_speed_ms * 3.6
    return wind_kmh * math.cos(math.radians(bearing_deg_val - wind_to_deg))


def edge_flight_stats(
    uav: UAVType,
    dist_km: float,
    bearing_deg_val: float,
    cargo_mass_kg: float,
    weather: WeatherConditions,
) -> tuple[float, float, float]:
    """Compute (energy_kwh, flight_hours, ground_speed_kmh) for one edge."""
    if dist_km <= 0.0:
        v_ground = max(15.0, uav.cruise_speed_kmh + wind_projection_kmh(bearing_deg_val, weather))
        return 0.0, 0.0, v_ground
    power_kw = uav.base_power_kw + uav.mass_power_coeff * (uav.empty_mass_kg + cargo_mass_kg)
    v_ground = max(15.0, uav.cruise_speed_kmh + wind_projection_kmh(bearing_deg_val, weather))
    flight_hours = dist_km / v_ground
    energy_kwh = power_kw * flight_hours
    return energy_kwh, flight_hours, v_ground


def energy_edge_kwh(
    uav: UAVType,
    dist_km: float,
    bearing_deg_val: float,
    cargo_mass_kg: float,
    weather: WeatherConditions,
) -> float:
    """Energy consumption in kWh for flying `dist_km` with current `cargo_mass_kg`."""
    return edge_flight_stats(uav, dist_km, bearing_deg_val, cargo_mass_kg, weather)[0]


def temp_degradation_factor(uav: UAVType, temp_c: float) -> float:
    """Linear cold-weather battery degradation factor.

    - temp_c < uav.min_temp_c -> 0.0 (UAV grounded)
    - temp_c >= 0°C -> 1.0
    - 0°C > temp_c >= -40°C -> 1.0 - 0.01 * |temp_c| (0.8 at -20°C, 0.6 at -40°C)
    """
    if temp_c < uav.min_temp_c:
        return 0.0
    if temp_c >= 0.0:
        return 1.0
    return max(0.0, 1.0 - 0.01 * abs(temp_c))


def effective_battery_kwh(uav: UAVType, temp_c: float) -> float:
    """Total usable battery energy (kWh) at temperature `temp_c` before reserve."""
    return uav.battery_kwh * temp_degradation_factor(uav, temp_c)


def available_battery_kwh(
    uav: UAVType,
    temp_c: float,
    reserve_ratio: float = 0.20,
) -> float:
    """Mission-available battery energy (kWh) after cold degradation and safety reserve."""
    return effective_battery_kwh(uav, temp_c) * max(0.0, 1.0 - reserve_ratio)


def check_uav_eligibility(
    uav: UAVType,
    weather: WeatherConditions,
    era_check_required: bool = True,
) -> tuple[bool, bool, bool, list[str], str]:
    """Check ERA-GLONASS and weather Go/No-Go eligibility for a UAV class.

    Returns (overall_ok, weather_ok, era_ok, reasons, fpl_status).
    """
    reasons: list[str] = []
    era_ok = True
    weather_ok = True
    fpl_status = "READY"

    if era_check_required:
        if not uav.era_lk_active:
            era_ok = False
            reasons.append(f"ERA-GLONASS LK inactive for class {uav.uav_class} (PP No. 83)")
            fpl_status = "BLOCKED_ERA"
        if not uav.drone_id_enabled:
            era_ok = False
            reasons.append(f"Drone ID beacon disabled for class {uav.uav_class}")
            fpl_status = "BLOCKED_ERA"

    if weather.temp_c < uav.min_temp_c:
        weather_ok = False
        reasons.append(
            f"Temperature {weather.temp_c:.1f}C below UAV {uav.uav_class} limit {uav.min_temp_c:.1f}C"
        )
        if fpl_status == "READY":
            fpl_status = "BLOCKED_WEATHER"

    if weather.wind_speed_ms > uav.max_wind_ms:
        weather_ok = False
        reasons.append(
            f"Wind {weather.wind_speed_ms:.1f} m/s exceeds UAV {uav.uav_class} limit {uav.max_wind_ms:.1f} m/s"
        )
        if fpl_status == "READY":
            fpl_status = "BLOCKED_WEATHER"

    if weather.gusts_ms > uav.max_gust_ms:
        weather_ok = False
        reasons.append(
            f"Wind gusts {weather.gusts_ms:.1f} m/s exceed UAV {uav.uav_class} limit {uav.max_gust_ms:.1f} m/s"
        )
        if fpl_status == "READY":
            fpl_status = "BLOCKED_WEATHER"

    if weather.icing_risk and not uav.icing_tolerant:
        weather_ok = False
        reasons.append(
            f"Icing risk (T={weather.temp_c:.1f}C, RH={weather.rh_pct:.0f}%, precip={weather.precip_mm:.1f}mm) without de-icing"
        )
        if fpl_status == "READY":
            fpl_status = "BLOCKED_WEATHER"

    return (era_ok and weather_ok), weather_ok, era_ok, reasons, fpl_status


def orders_compatible(orders: Sequence[Order]) -> bool:
    """Check cargo compartment compatibility (exclusive cash slots cannot mix categories)."""
    if len(orders) <= 1:
        return True
    has_exclusive = any(o.exclusive_compartment for o in orders)
    if not has_exclusive:
        return True
    categories = {o.category for o in orders}
    return len(categories) == 1


class GeoCache:
    """Precomputed pairwise distance, bearing, coordinates, and LTE flags for fast search."""

    def __init__(self, instance: ProblemInstance) -> None:
        self.instance = instance
        self.coords: dict[str, tuple[float, float]] = {}
        self.node_types: dict[str, NodeType] = {}
        self.has_lte: dict[str, bool] = {}

        for nid, node in instance.nodes.items():
            self.coords[nid] = (node.lat, node.lon)
            self.node_types[nid] = node.node_type
            self.has_lte[nid] = node.has_lte
        for did, depot in instance.depots.items():
            self.coords[did] = (depot.lat, depot.lon)
            self.node_types[did] = "DEPOT"
            self.has_lte[did] = depot.has_lte
        for cid, charger in instance.chargers.items():
            self.coords[cid] = (charger.lat, charger.lon)
            self.node_types[cid] = "CHARGER"
            self.has_lte[cid] = charger.has_lte_sync

        all_ids = list(self.coords.keys())
        self.dist: dict[tuple[str, str], float] = {}
        self.bearing: dict[tuple[str, str], float] = {}

        for u in all_ids:
            lat1, lon1 = self.coords[u]
            for v in all_ids:
                if u == v:
                    self.dist[(u, v)] = 0.0
                    self.bearing[(u, v)] = 0.0
                else:
                    lat2, lon2 = self.coords[v]
                    self.dist[(u, v)] = route_distance_km(
                        lat1, lon1, lat2, lon2, instance.k_detour
                    )
                    self.bearing[(u, v)] = bearing_deg(lat1, lon1, lat2, lon2)

        self._nearest_depot: dict[str, str] = {}
        depot_ids = list(instance.depots.keys())
        for nid in all_ids:
            if depot_ids:
                self._nearest_depot[nid] = min(
                    depot_ids, key=lambda d: self.dist[(d, nid)]
                )

        self._edge_hours_cache: dict[
            tuple[str, float, float, float], dict[tuple[str, str], float]
        ] = {}

    def nearest_depot(self, node_id: str) -> str:
        return self._nearest_depot[node_id]

    def get_edge_hours_map(
        self, uav: UAVType, weather: WeatherConditions
    ) -> dict[tuple[str, str], float]:
        """Cached map `(u, v) -> flight_hours` for a given UAV speed and wind state."""
        key = (
            uav.uav_class,
            uav.cruise_speed_kmh,
            weather.wind_speed_ms,
            weather.wind_from_deg,
        )
        cached = self._edge_hours_cache.get(key)
        if cached is not None:
            return cached
        wind_to_rad = math.radians((weather.wind_from_deg + 180.0) % 360.0)
        wind_kmh = weather.wind_speed_ms * 3.6
        wx = wind_kmh * math.cos(wind_to_rad)
        wy = wind_kmh * math.sin(wind_to_rad)
        cruise = uav.cruise_speed_kmh
        hours_map: dict[tuple[str, str], float] = {}
        for edge, d_km in self.dist.items():
            if d_km <= 0.0:
                hours_map[edge] = 0.0
            else:
                brg_rad = math.radians(self.bearing[edge])
                # cos(brg - wind_to) = cos(brg)*cos(wind_to) + sin(brg)*sin(wind_to)
                w_proj = math.cos(brg_rad) * wx + math.sin(brg_rad) * wy
                v_g = cruise + w_proj
                if v_g < 15.0:
                    v_g = 15.0
                hours_map[edge] = d_km / v_g
        self._edge_hours_cache[key] = hours_map
        return hours_map


def _build_stop_order_map(
    node_sequence: Sequence[str],
    orders: Sequence[Order],
) -> tuple[dict[int, list[Order]], list[Order]]:
    """Map orders to the first matching customer stop index along `node_sequence`."""
    orders_by_node: dict[str, list[Order]] = {}
    for o in orders:
        orders_by_node.setdefault(o.node_id, []).append(o)

    stop_orders: dict[int, list[Order]] = {}
    assigned_nodes: set[str] = set()
    for idx in range(1, len(node_sequence) - 1):
        nid = node_sequence[idx]
        if nid in orders_by_node and nid not in assigned_nodes:
            stop_orders[idx] = orders_by_node[nid]
            assigned_nodes.add(nid)

    unmatched: list[Order] = []
    for nid, olist in orders_by_node.items():
        if nid not in assigned_nodes:
            unmatched.extend(olist)

    return stop_orders, unmatched


def fast_evaluate_route(
    node_sequence: Sequence[str],
    orders: Sequence[Order],
    uav: UAVType,
    weather: WeatherConditions,
    instance: ProblemInstance,
    geo: GeoCache,
    allow_backhaul: bool | None = None,
) -> tuple[bool, float, float, float, float, int, float]:
    """Fast zero-allocation route evaluator matching `simulate_route_energy` exactly.

    Returns:
        (feasible, net_benefit_rub, cost_total_rub, min_battery_pct,
         total_energy_kwh, charges_count, total_time_min)
    """
    use_backhaul = instance.allow_backhaul if allow_backhaul is None else allow_backhaul
    if len(node_sequence) < 3 or not orders:
        return False, -1e12, 0.0, 0.0, 0.0, 0, 0.0

    if not orders_compatible(orders):
        return False, -1e12, 0.0, 0.0, 0.0, 0, 0.0

    eligible, _, _, _, _ = check_uav_eligibility(uav, weather, instance.era_check_required)
    if not eligible:
        return False, -1e12, 0.0, 0.0, 0.0, 0, 0.0

    eff_cap = effective_battery_kwh(uav, weather.temp_c)
    if eff_cap <= 0.0:
        return False, -1e12, 0.0, 0.0, 0.0, 0, 0.0

    reserve_floor = eff_cap * instance.reserve_ratio
    usable_cap = eff_cap - reserve_floor

    stop_orders, unmatched = _build_stop_order_map(node_sequence, orders)
    if unmatched:
        return False, -1e12, 0.0, 0.0, 0.0, 0, 0.0

    cargo_kg = 0.0
    volume_l = 0.0
    gross_value_rub = 0.0
    min_deadline_h = 1e9
    for o in orders:
        cargo_kg += o.delivery_kg
        volume_l += o.volume_l
        gross_value_rub += o.alt_cost_rub + o.urgency_value_rub + (
            o.backhaul_alt_value_rub if use_backhaul else 0.0
        )
        if o.deadline_hours < min_deadline_h:
            min_deadline_h = o.deadline_hours

    if cargo_kg > uav.max_payload_kg + 1e-9 or volume_l > uav.max_volume_l + 1e-9:
        return False, -1e12, 0.0, 0.0, 0.0, 0, 0.0

    n_nodes = len(node_sequence)
    leg_energies = [0.0] * (n_nodes - 1)
    leg_flight_mins = [0.0] * (n_nodes - 1)
    chargers = instance.chargers
    hours_map = geo.get_edge_hours_map(uav, weather)
    base_p = uav.base_power_kw + uav.mass_power_coeff * uav.empty_mass_kg
    alpha = uav.mass_power_coeff

    # Pre-aggregate per-stop mass/volume deltas once
    stop_deltas: dict[int, tuple[float, float, float, float]] = {}
    for s_idx, olist in stop_orders.items():
        d_k = 0.0
        d_v = 0.0
        b_k = 0.0
        b_v = 0.0
        for o in olist:
            d_k += o.delivery_kg
            d_v += o.volume_l
            if use_backhaul:
                b_k += o.backhaul_kg
                b_v += o.backhaul_volume_l
        stop_deltas[s_idx] = (d_k, d_v, b_k, b_v)

    # Forward pass 1: verify payload/volume on each stop and compute per-leg physics
    cur_cargo = cargo_kg
    cur_vol = volume_l
    max_pay = uav.max_payload_kg + 1e-9
    max_vol = uav.max_volume_l + 1e-9

    for idx in range(n_nodes - 1):
        u = node_sequence[idx]
        v = node_sequence[idx + 1]
        f_hours = hours_map[(u, v)]
        e_kwh = (base_p + alpha * cur_cargo) * f_hours
        leg_energies[idx] = e_kwh
        leg_flight_mins[idx] = f_hours * 60.0

        nxt_idx = idx + 1
        if nxt_idx < n_nodes - 1:
            delta = stop_deltas.get(nxt_idx)
            if delta is not None:
                d_k, d_v, b_k, b_v = delta
                cur_cargo = (cur_cargo - d_k if cur_cargo > d_k else 0.0) + b_k
                cur_vol = (cur_vol - d_v if cur_vol > d_v else 0.0) + b_v
                if cur_cargo > max_pay or cur_vol > max_vol:
                    return False, -1e12, 0.0, 0.0, 0.0, 0, 0.0
            else:
                ch = chargers.get(v)
                if ch is None or not ch.enabled:
                    return False, -1e12, 0.0, 0.0, 0.0, 0, 0.0

    # Pass 2: battery trace with partial recharging for fast_charge and full swap
    bat = eff_cap
    min_bat = eff_cap
    total_energy = 0.0
    total_flight_min = 0.0
    total_charge_min = 0.0
    total_charge_cost = 0.0
    charges_count = 0
    service_stops = len(stop_orders)
    energy_ok = True

    for idx in range(n_nodes - 1):
        e_kwh = leg_energies[idx]
        f_min = leg_flight_mins[idx]
        bat -= e_kwh
        total_energy += e_kwh
        total_flight_min += f_min
        if bat < min_bat:
            min_bat = bat
        if bat < reserve_floor - 1e-9:
            energy_ok = False

        nxt_idx = idx + 1
        if nxt_idx < n_nodes - 1 and nxt_idx not in stop_orders:
            v = node_sequence[nxt_idx]
            ch = chargers.get(v)
            if ch is None or not ch.enabled:
                return False, -1e12, 0.0, 0.0, 0.0, 0, 0.0

            charges_count += 1
            total_charge_cost += ch.charge_cost_rub
            if ch.mode == "swap":
                bat = eff_cap
                total_charge_min += ch.turnaround_min
            else:
                # Partial recharge: top up only what is needed to reach next enabled charger or depot + reserve
                rem_energy = 0.0
                for j in range(nxt_idx, n_nodes - 1):
                    rem_energy += leg_energies[j]
                    j_next = j + 1
                    if j_next < n_nodes - 1 and j_next not in stop_orders:
                        break
                needed = rem_energy + reserve_floor
                target = min(eff_cap, max(bat, needed))
                added = max(0.0, target - bat)
                if added > 1e-6 and usable_cap > 1e-9:
                    c_min = max(5.0, ch.turnaround_min * (added / usable_cap))
                else:
                    c_min = 0.0
                bat = target
                total_charge_min += c_min

    min_battery_pct = (min_bat / eff_cap) * 100.0 if eff_cap > 0.0 else 0.0
    service_min = service_stops * uav.service_min_per_stop
    total_time_min = total_flight_min + total_charge_min + service_min + uav.turnaround_min
    time_ok = (total_time_min / 60.0) <= min(instance.max_shift_hours, min_deadline_h)

    cost_total_rub = (
        uav.cost_per_hour_rub * (total_flight_min / 60.0)
        + uav.fixed_ops_cost_rub
        + total_charge_cost
        + CHARGE_STANDBY_RATE * uav.cost_per_hour_rub * (total_charge_min / 60.0)
        + uav.era_cost_per_flight_rub
    )
    net_benefit_rub = gross_value_rub - cost_total_rub
    feasible = energy_ok and time_ok
    return (
        feasible,
        net_benefit_rub,
        cost_total_rub,
        min_battery_pct,
        total_energy,
        charges_count,
        total_time_min,
    )


def simulate_route_energy(
    node_sequence: Sequence[str],
    orders: Sequence[Order],
    uav: UAVType,
    weather: WeatherConditions,
    instance: ProblemInstance,
    route_id: str = "R1",
    geo: GeoCache | None = None,
    allow_backhaul: bool | None = None,
) -> RoutePlan:
    """Full step-by-step physical, compliance, and economic simulation of a UAV route."""
    if geo is None:
        geo = GeoCache(instance)
    use_backhaul = instance.allow_backhaul if allow_backhaul is None else allow_backhaul

    depot_id = node_sequence[0] if node_sequence else ""
    violations: list[str] = []

    eligible, weather_ok, era_ok, elig_reasons, fpl_status = check_uav_eligibility(
        uav, weather, instance.era_check_required
    )
    violations.extend(elig_reasons)

    compat_ok = orders_compatible(orders)
    if not compat_ok:
        violations.append("Incompatible cargo compartments (exclusive slot mixed with other cargo)")

    eff_cap = effective_battery_kwh(uav, weather.temp_c)
    reserve_floor = eff_cap * instance.reserve_ratio
    usable_cap = max(0.0, eff_cap - reserve_floor)

    stop_orders, unmatched = _build_stop_order_map(node_sequence, orders)
    if unmatched:
        violations.append(
            f"Route misses customer stops for orders: {[o.order_id for o in unmatched]}"
        )

    total_delivered = sum(o.delivery_kg for o in orders)
    total_backhaul = sum(o.backhaul_kg for o in orders) if use_backhaul else 0.0
    total_moved = total_delivered + total_backhaul
    start_vol = sum(o.volume_l for o in orders)

    capacity_ok = compat_ok
    if total_delivered > uav.max_payload_kg + 1e-9:
        capacity_ok = False
        violations.append(
            f"Departure payload {total_delivered:.2f} kg > max {uav.max_payload_kg:.2f} kg"
        )
    if start_vol > uav.max_volume_l + 1e-9:
        capacity_ok = False
        violations.append(
            f"Departure volume {start_vol:.2f} L > max {uav.max_volume_l:.2f} L"
        )

    n_nodes = len(node_sequence)
    if n_nodes < 2:
        violations.append("Empty route sequence")
        return RoutePlan(
            route_id=route_id,
            depot_id=depot_id,
            uav_class=uav.uav_class,
            stops=[],
            served_order_ids=[],
            total_dist_km=0.0,
            total_flight_min=0.0,
            total_charge_min=0.0,
            total_turnaround_min=uav.turnaround_min,
            total_time_min=uav.turnaround_min,
            charges_count=0,
            total_energy_kwh=0.0,
            min_battery_pct=0.0,
            peak_cargo_kg=total_delivered,
            peak_volume_l=start_vol,
            total_delivered_kg=total_delivered,
            total_backhaul_kg=total_backhaul,
            total_moved_kg=total_moved,
            load_factor_pct=0.0,
            backhaul_ratio_pct=0.0,
            cost_total_rub=uav.fixed_ops_cost_rub,
            cost_per_kg_rub=0.0,
            gross_value_rub=0.0,
            net_benefit_rub=-uav.fixed_ops_cost_rub,
            feasible=False,
            energy_feasible=False,
            weather_feasible=weather_ok,
            era_feasible=era_ok,
            capacity_feasible=False,
            violation_reasons=violations,
            fpl_status=fpl_status if not eligible else "INVALID",
        )

    # First compute per-leg physical loads, distances, energies, and flight times
    leg_dists = [0.0] * (n_nodes - 1)
    leg_energies = [0.0] * (n_nodes - 1)
    leg_flight_mins = [0.0] * (n_nodes - 1)
    cargo_before_stop = [0.0] * n_nodes
    vol_before_stop = [0.0] * n_nodes
    cargo_after_stop = [0.0] * n_nodes
    vol_after_stop = [0.0] * n_nodes

    cur_cargo = total_delivered
    cur_vol = start_vol
    peak_cargo = cur_cargo
    peak_vol = cur_vol
    cargo_before_stop[0] = cur_cargo
    cargo_after_stop[0] = cur_cargo
    vol_before_stop[0] = cur_vol
    vol_after_stop[0] = cur_vol

    for idx in range(n_nodes - 1):
        u = node_sequence[idx]
        v = node_sequence[idx + 1]
        d_km = geo.dist[(u, v)]
        brg = geo.bearing[(u, v)]
        e_kwh, f_hours, _ = edge_flight_stats(uav, d_km, brg, cur_cargo, weather)
        leg_dists[idx] = d_km
        leg_energies[idx] = e_kwh
        leg_flight_mins[idx] = f_hours * 60.0

        nxt = idx + 1
        cargo_before_stop[nxt] = cur_cargo
        vol_before_stop[nxt] = cur_vol
        if nxt < n_nodes - 1:
            olist = stop_orders.get(nxt)
            if olist is not None:
                deliv = sum(o.delivery_kg for o in olist)
                d_vol = sum(o.volume_l for o in olist)
                bh = sum(o.backhaul_kg for o in olist) if use_backhaul else 0.0
                bh_vol = sum(o.backhaul_volume_l for o in olist) if use_backhaul else 0.0
                cur_cargo = max(0.0, cur_cargo - deliv) + bh
                cur_vol = max(0.0, cur_vol - d_vol) + bh_vol
                if cur_cargo > uav.max_payload_kg + 1e-9:
                    capacity_ok = False
                    violations.append(
                        f"Stop {v} payload {cur_cargo:.2f} kg > max {uav.max_payload_kg:.2f} kg"
                    )
                if cur_vol > uav.max_volume_l + 1e-9:
                    capacity_ok = False
                    violations.append(
                        f"Stop {v} volume {cur_vol:.2f} L > max {uav.max_volume_l:.2f} L"
                    )
                if cur_cargo > peak_cargo:
                    peak_cargo = cur_cargo
                if cur_vol > peak_vol:
                    peak_vol = cur_vol
            else:
                ch = instance.chargers.get(v)
                if ch is None or not ch.enabled:
                    capacity_ok = False
                    violations.append(f"Charger {v} is missing or disabled")
        cargo_after_stop[nxt] = cur_cargo
        vol_after_stop[nxt] = cur_vol

    # Second pass: battery trace and RouteStop construction
    stops: list[RouteStop] = []
    bat = eff_cap
    min_bat = eff_cap
    energy_ok = eff_cap > 0.0
    if not energy_ok:
        violations.append("Battery unavailable at current temperature")

    total_dist_km = 0.0
    total_flight_min = 0.0
    total_charge_min = 0.0
    total_service_min = 0.0
    total_charge_cost = 0.0
    total_energy_kwh = 0.0
    charges_count = 0

    d_lat, d_lon = geo.coords[node_sequence[0]]
    d_link: LinkState = "LTE_ONLINE" if geo.has_lte.get(node_sequence[0], True) else "BLIND_OFFLINE"
    stops.append(
        RouteStop(
            seq_idx=0,
            node_id=node_sequence[0],
            node_type="DEPOT",
            lat=d_lat,
            lon=d_lon,
            order_ids=[],
            delivered_kg=0.0,
            picked_backhaul_kg=0.0,
            cargo_onboard_kg=round(cargo_after_stop[0], 3),
            volume_onboard_l=round(vol_after_stop[0], 3),
            battery_kwh_before=round(bat, 4),
            battery_kwh_after=round(bat, 4),
            battery_pct_before=100.0 if eff_cap > 0 else 0.0,
            battery_pct_after=100.0 if eff_cap > 0 else 0.0,
            leg_dist_km=0.0,
            leg_energy_kwh=0.0,
            leg_flight_min=0.0,
            service_or_charge_min=0.0,
            link_state=d_link,
        )
    )

    for idx in range(n_nodes - 1):
        v = node_sequence[idx + 1]
        d_km = leg_dists[idx]
        e_kwh = leg_energies[idx]
        f_min = leg_flight_mins[idx]

        total_dist_km += d_km
        total_flight_min += f_min
        total_energy_kwh += e_kwh
        bat -= e_kwh
        if bat < min_bat:
            min_bat = bat
        if eff_cap > 0 and bat < reserve_floor - 1e-9:
            energy_ok = False
            pct = (bat / eff_cap) * 100.0
            violations.append(
                f"Battery at {v} ({pct:.1f}%) below 20% safety reserve"
            )

        bat_before = bat
        pct_before = (bat_before / eff_cap) * 100.0 if eff_cap > 0 else 0.0
        bat_after = bat_before
        service_or_charge = 0.0
        deliv_here = 0.0
        bh_here = 0.0
        oids_here: list[str] = []
        ntype: NodeType = "DEPOT"

        nxt = idx + 1
        if nxt < n_nodes - 1:
            olist = stop_orders.get(nxt)
            if olist is not None:
                ntype = "CUSTOMER"
                oids_here = [o.order_id for o in olist]
                deliv_here = sum(o.delivery_kg for o in olist)
                bh_here = sum(o.backhaul_kg for o in olist) if use_backhaul else 0.0
                service_or_charge = uav.service_min_per_stop
                total_service_min += service_or_charge
            else:
                ntype = "CHARGER"
                ch = instance.chargers.get(v)
                if ch is not None and ch.enabled and eff_cap > 0.0:
                    charges_count += 1
                    total_charge_cost += ch.charge_cost_rub
                    if ch.mode == "swap":
                        bat_after = eff_cap
                        service_or_charge = ch.turnaround_min
                    else:
                        rem_energy = 0.0
                        for j in range(nxt, n_nodes - 1):
                            rem_energy += leg_energies[j]
                            j_next = j + 1
                            if j_next < n_nodes - 1 and j_next not in stop_orders:
                                break
                        needed = rem_energy + reserve_floor
                        target = min(eff_cap, max(bat_before, needed))
                        added = max(0.0, target - bat_before)
                        if added > 1e-6 and usable_cap > 1e-9:
                            service_or_charge = max(
                                5.0, ch.turnaround_min * (added / usable_cap)
                            )
                        else:
                            service_or_charge = 0.0
                        bat_after = target
                    total_charge_min += service_or_charge
                    bat = bat_after

        pct_after = (bat_after / eff_cap) * 100.0 if eff_cap > 0 else 0.0
        v_lat, v_lon = geo.coords[v]
        v_link: LinkState = "LTE_ONLINE" if geo.has_lte.get(v, False) else "BLIND_OFFLINE"

        stops.append(
            RouteStop(
                seq_idx=nxt,
                node_id=v,
                node_type=ntype,
                lat=v_lat,
                lon=v_lon,
                order_ids=oids_here,
                delivered_kg=round(deliv_here, 3),
                picked_backhaul_kg=round(bh_here, 3),
                cargo_onboard_kg=round(cargo_after_stop[nxt], 3),
                volume_onboard_l=round(vol_after_stop[nxt], 3),
                battery_kwh_before=round(bat_before, 4),
                battery_kwh_after=round(bat_after, 4),
                battery_pct_before=round(pct_before, 2),
                battery_pct_after=round(pct_after, 2),
                leg_dist_km=round(d_km, 3),
                leg_energy_kwh=round(e_kwh, 4),
                leg_flight_min=round(f_min, 2),
                service_or_charge_min=round(service_or_charge, 2),
                link_state=v_link,
            )
        )

    min_battery_pct = (min_bat / eff_cap) * 100.0 if eff_cap > 0.0 else 0.0
    total_turnaround = uav.turnaround_min + total_service_min
    total_time_min = total_flight_min + total_charge_min + total_turnaround

    min_deadline_h = min((o.deadline_hours for o in orders), default=24.0)
    time_limit_h = min(instance.max_shift_hours, min_deadline_h)
    time_ok = (total_time_min / 60.0) <= time_limit_h + 1e-9
    if not time_ok:
        violations.append(
            f"Route duration {total_time_min / 60.0:.2f} h exceeds limit {time_limit_h:.2f} h"
        )

    cost_total_rub = (
        uav.cost_per_hour_rub * (total_flight_min / 60.0)
        + uav.fixed_ops_cost_rub
        + total_charge_cost
        + CHARGE_STANDBY_RATE * uav.cost_per_hour_rub * (total_charge_min / 60.0)
        + uav.era_cost_per_flight_rub
    )
    cost_per_kg_rub = cost_total_rub / total_moved if total_moved > 0.0 else 0.0
    gross_value_rub = sum(o.effective_value_rub(use_backhaul) for o in orders)
    net_benefit_rub = gross_value_rub - cost_total_rub

    load_factor_pct = (
        (peak_cargo / uav.max_payload_kg) * 100.0 if uav.max_payload_kg > 0 else 0.0
    )
    backhaul_ratio_pct = (
        (total_backhaul / total_delivered) * 100.0 if total_delivered > 0 else 0.0
    )

    feasible = (
        eligible
        and capacity_ok
        and energy_ok
        and time_ok
        and len(unmatched) == 0
    )

    return RoutePlan(
        route_id=route_id,
        depot_id=depot_id,
        uav_class=uav.uav_class,
        stops=stops,
        served_order_ids=[o.order_id for o in orders],
        total_dist_km=total_dist_km,
        total_flight_min=total_flight_min,
        total_charge_min=total_charge_min,
        total_turnaround_min=total_turnaround,
        total_time_min=total_time_min,
        charges_count=charges_count,
        total_energy_kwh=total_energy_kwh,
        min_battery_pct=min_battery_pct,
        peak_cargo_kg=peak_cargo,
        peak_volume_l=peak_vol,
        total_delivered_kg=total_delivered,
        total_backhaul_kg=total_backhaul,
        total_moved_kg=total_moved,
        load_factor_pct=load_factor_pct,
        backhaul_ratio_pct=backhaul_ratio_pct,
        cost_total_rub=cost_total_rub,
        cost_per_kg_rub=cost_per_kg_rub,
        gross_value_rub=gross_value_rub,
        net_benefit_rub=net_benefit_rub,
        feasible=feasible,
        energy_feasible=energy_ok,
        weather_feasible=weather_ok,
        era_feasible=era_ok,
        capacity_feasible=capacity_ok,
        violation_reasons=violations,
        fpl_status=fpl_status,
    )


def build_solution_metrics(
    solver_name: str,
    instance: ProblemInstance,
    routes: Sequence[RoutePlan],
    decisions: Sequence[OrderDecision],
    runtime_ms: float,
) -> SolutionMetrics:
    """Aggregate route- and order-level outcomes into standardized SolutionMetrics."""
    total_orders = len(instance.orders)
    served_orders = sum(1 for d in decisions if d.status == "SERVED")
    ground_only_orders = sum(1 for d in decisions if d.status == "GROUND_ONLY")
    deferred_orders = sum(1 for d in decisions if d.status == "DEFERRED")
    served_orders_pct = (100.0 * served_orders / total_orders) if total_orders > 0 else 0.0

    total_delivered_kg = sum(r.total_delivered_kg for r in routes)
    total_backhaul_kg = sum(r.total_backhaul_kg for r in routes)
    total_moved_kg = sum(r.total_moved_kg for r in routes)
    total_km = sum(r.total_dist_km for r in routes)
    total_flight_hours = sum(r.total_flight_min for r in routes) / 60.0
    total_charges = sum(r.charges_count for r in routes)
    total_cost_rub = sum(r.cost_total_rub for r in routes)
    cost_per_kg = (total_cost_rub / total_moved_kg) if total_moved_kg > 0.0 else 0.0

    n_routes = len(routes)
    if n_routes > 0:
        load_factor_pct = sum(r.load_factor_pct for r in routes) / n_routes
        feasible_routes = sum(1 for r in routes if r.feasible)
        energy_feasible_pct = 100.0 * sum(1 for r in routes if r.energy_feasible) / n_routes
        all_constraints_feasible_pct = 100.0 * feasible_routes / n_routes
        avg_min_battery_pct = sum(r.min_battery_pct for r in routes) / n_routes
    else:
        load_factor_pct = 0.0
        feasible_routes = 0
        energy_feasible_pct = 100.0
        all_constraints_feasible_pct = 100.0
        avg_min_battery_pct = 100.0

    backhaul_pct = (
        (100.0 * total_backhaul_kg / total_delivered_kg) if total_delivered_kg > 0.0 else 0.0
    )
    gross_value_rub = sum(r.gross_value_rub for r in routes if r.feasible)
    net_benefit_rub = sum(r.net_benefit_rub for r in routes if r.feasible)
    planned_net_benefit_rub = sum(r.net_benefit_rub for r in routes)

    return SolutionMetrics(
        solver_name=solver_name,
        seed=instance.seed,
        runtime_ms=round(runtime_ms, 2),
        served_orders=served_orders,
        total_orders=total_orders,
        served_orders_pct=round(served_orders_pct, 2),
        ground_only_orders=ground_only_orders,
        deferred_orders=deferred_orders,
        total_delivered_kg=round(total_delivered_kg, 2),
        total_backhaul_kg=round(total_backhaul_kg, 2),
        total_moved_kg=round(total_moved_kg, 2),
        total_km=round(total_km, 2),
        total_flight_hours=round(total_flight_hours, 2),
        total_charges=total_charges,
        total_cost_rub=round(total_cost_rub, 2),
        cost_per_kg=round(cost_per_kg, 2),
        load_factor_pct=round(load_factor_pct, 2),
        backhaul_pct=round(backhaul_pct, 2),
        gross_value_rub=round(gross_value_rub, 2),
        net_benefit_rub=round(net_benefit_rub, 2),
        planned_net_benefit_rub=round(planned_net_benefit_rub, 2),
        total_routes=n_routes,
        feasible_routes=feasible_routes,
        energy_feasible_pct=round(energy_feasible_pct, 2),
        all_constraints_feasible_pct=round(all_constraints_feasible_pct, 2),
        avg_min_battery_pct=round(avg_min_battery_pct, 2),
    )
