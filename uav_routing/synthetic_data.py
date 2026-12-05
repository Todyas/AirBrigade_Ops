"""Reproducible synthetic dataset generator anchored on real Yakutia coordinates."""

from __future__ import annotations

import random
from typing import Sequence

from .models import (
    AccessType,
    Charger,
    Node,
    Order,
    OrderCategory,
    PriorityLevel,
    ProblemInstance,
    UAVClass,
    UAVType,
    WeatherConditions,
)


def build_default_fleet(
    era_active_classes: Sequence[UAVClass] = ("S", "M", "L"),
) -> dict[UAVClass, UAVType]:
    """Return the heterogeneous S/M/L UAV fleet specification."""
    active = set(era_active_classes)
    return {
        "S": UAVType(
            uav_class="S",
            name="Light-10 (AirFerry-S)",
            max_payload_kg=10.0,
            max_volume_l=30.0,
            empty_mass_kg=15.0,
            cruise_speed_kmh=50.0,
            battery_kwh=1.8,
            base_power_kw=0.40,
            mass_power_coeff=0.070,
            min_temp_c=-20.0,
            max_wind_ms=10.0,
            max_gust_ms=14.0,
            icing_tolerant=False,
            cost_per_hour_rub=8000.0,
            turnaround_min=15.0,
            fixed_ops_cost_rub=1500.0,
            era_cost_per_flight_rub=250.0,
            era_lk_active=("S" in active),
            drone_id_enabled=True,
            service_min_per_stop=4.0,
        ),
        "M": UAVType(
            uav_class="M",
            name="Medium-VTOL-25 (Sakha-M)",
            max_payload_kg=25.0,
            max_volume_l=90.0,
            empty_mass_kg=45.0,
            cruise_speed_kmh=85.0,
            battery_kwh=8.0,
            base_power_kw=0.90,
            mass_power_coeff=0.048,
            min_temp_c=-35.0,
            max_wind_ms=13.0,
            max_gust_ms=16.0,
            icing_tolerant=False,
            cost_per_hour_rub=18000.0,
            turnaround_min=20.0,
            fixed_ops_cost_rub=2500.0,
            era_cost_per_flight_rub=300.0,
            era_lk_active=("M" in active),
            drone_id_enabled=True,
            service_min_per_stop=4.0,
        ),
        "L": UAVType(
            uav_class="L",
            name="Arctic-Heavy-150 (Polar-L)",
            max_payload_kg=150.0,
            max_volume_l=400.0,
            empty_mass_kg=180.0,
            cruise_speed_kmh=110.0,
            battery_kwh=40.0,
            base_power_kw=4.00,
            mass_power_coeff=0.045,
            min_temp_c=-40.0,
            max_wind_ms=15.0,
            max_gust_ms=18.0,
            icing_tolerant=True,
            cost_per_hour_rub=45000.0,
            turnaround_min=30.0,
            fixed_ops_cost_rub=5000.0,
            era_cost_per_flight_rub=400.0,
            era_lk_active=("L" in active),
            drone_id_enabled=True,
            service_min_per_stop=5.0,
        ),
    }


DEX_AERO_FLEET_COUNTS: dict[UAVClass, int] = {"S": 0, "M": 18, "L": 2}


def build_dex_aero_fleet(
    era_active_classes: Sequence[UAVClass] = ("S", "M", "L"),
) -> dict[UAVClass, UAVType]:
    """Return DEX AERO fleet profile: 18x TFM-15-8E (M) + 2x T-300-8E (L)."""
    active = set(era_active_classes)
    return {
        "M": UAVType(
            uav_class="M",
            name="TFM-15-8E (DEX AERO)",
            max_payload_kg=15.0,
            max_volume_l=60.0,
            empty_mass_kg=65.0,
            cruise_speed_kmh=140.0,
            battery_kwh=9.3,
            base_power_kw=1.20,
            mass_power_coeff=0.050,
            min_temp_c=-40.0,
            max_wind_ms=13.0,
            max_gust_ms=16.0,
            icing_tolerant=False,
            cost_per_hour_rub=18000.0,
            turnaround_min=15.0,
            fixed_ops_cost_rub=2500.0,
            era_cost_per_flight_rub=300.0,
            era_lk_active=("M" in active),
            drone_id_enabled=True,
            service_min_per_stop=4.0,
        ),
        "L": UAVType(
            uav_class="L",
            name="T-300-8E (DEX AERO)",
            max_payload_kg=100.0,
            max_volume_l=800.0,
            empty_mass_kg=300.0,
            cruise_speed_kmh=155.0,
            battery_kwh=36.3,
            base_power_kw=4.50,
            mass_power_coeff=0.045,
            min_temp_c=-40.0,
            max_wind_ms=15.0,
            max_gust_ms=18.0,
            icing_tolerant=True,
            cost_per_hour_rub=45000.0,
            turnaround_min=25.0,
            fixed_ops_cost_rub=5000.0,
            era_cost_per_flight_rub=400.0,
            era_lk_active=("L" in active),
            drone_id_enabled=True,
            service_min_per_stop=5.0,
        ),
    }


def get_season_weather(
    season_mode: str = "offseason_ice_drift",
    temp_override_c: float | None = None,
) -> WeatherConditions:
    """Return realistic Open-Meteo-calibrated weather presets for Yakutia."""
    presets = {
        "summer": WeatherConditions(
            temp_c=16.0,
            wind_speed_ms=3.5,
            wind_from_deg=210.0,
            gusts_ms=6.0,
            rh_pct=58.0,
            precip_mm=0.0,
            season_mode="summer",
        ),
        "offseason_ice_drift": WeatherConditions(
            temp_c=-10.0,
            wind_speed_ms=5.8,
            wind_from_deg=290.0,
            gusts_ms=9.0,
            rh_pct=76.0,
            precip_mm=0.0,
            season_mode="offseason_ice_drift",
        ),
        "winter_cold": WeatherConditions(
            temp_c=-25.0,
            wind_speed_ms=4.5,
            wind_from_deg=315.0,
            gusts_ms=7.5,
            rh_pct=72.0,
            precip_mm=0.0,
            season_mode="winter_cold",
        ),
    }
    if season_mode not in presets:
        raise ValueError(
            f"Unknown season_mode '{season_mode}'. Expected one of {list(presets.keys())}"
        )
    w = presets[season_mode]
    if temp_override_c is not None:
        return WeatherConditions(
            temp_c=float(temp_override_c),
            wind_speed_ms=w.wind_speed_ms,
            wind_from_deg=w.wind_from_deg,
            gusts_ms=w.gusts_ms,
            rh_pct=w.rh_pct,
            precip_mm=w.precip_mm,
            season_mode=season_mode,
        )
    return w


# Verified coordinates of Yakutia depots, chargers, and 38 settlements within ~200 km of Yakutsk
YAKUTIA_DEPOTS: list[Node] = [
    Node(
        node_id="YAKUTSK",
        name="Якутск (База)",
        node_type="DEPOT",
        lat=62.0392,
        lon=129.7358,
        population=318768,
        children=87000,
        access_type="YEAR_ROUND",
        has_lte=True,
        lte_radius_km=12.0,
        district="ГО Якутск",
    ),
    Node(
        node_id="POKROVSK",
        name="Покровск (База ЦРБ)",
        node_type="DEPOT",
        lat=61.4839,
        lon=129.1506,
        population=9320,
        children=2550,
        access_type="YEAR_ROUND",
        has_lte=True,
        lte_radius_km=8.0,
        district="Хангаласский",
    ),
]

YAKUTIA_CHARGERS: list[Charger] = [
    Charger(
        node_id="CH_NIZHNY_BESTYAKH",
        name="ЗС Нижний Бестях (Swap)",
        lat=61.9619,
        lon=129.9122,
        mode="swap",
        turnaround_min=10.0,
        charge_cost_rub=900.0,
        capacity_slots=6,
        has_lte_sync=True,
        enabled=True,
    ),
    Charger(
        node_id="CH_MAYA",
        name="ЗС Майя (Swap)",
        lat=61.7372,
        lon=130.2811,
        mode="swap",
        turnaround_min=12.0,
        charge_cost_rub=1100.0,
        capacity_slots=4,
        has_lte_sync=True,
        enabled=True,
    ),
    Charger(
        node_id="CH_OKTEMTSY",
        name="ЗС Октёмцы (Fast)",
        lat=61.6694,
        lon=129.4036,
        mode="fast_charge",
        turnaround_min=25.0,
        charge_cost_rub=950.0,
        capacity_slots=3,
        has_lte_sync=True,
        enabled=True,
    ),
    Charger(
        node_id="CH_TYUNGYULYU",
        name="ЗС Тюнгюлю (Fast)",
        lat=62.1950,
        lon=130.7130,
        mode="fast_charge",
        turnaround_min=25.0,
        charge_cost_rub=1150.0,
        capacity_slots=3,
        has_lte_sync=True,
        enabled=True,
    ),
    Charger(
        node_id="CH_BOROGONTSY",
        name="ЗС Борогонцы (Swap)",
        lat=62.6742,
        lon=131.1683,
        mode="swap",
        turnaround_min=12.0,
        charge_cost_rub=1250.0,
        capacity_slots=3,
        has_lte_sync=True,
        enabled=True,
    ),
]

# Tuple format: (node_id, name, lat, lon, population, access_type, has_lte, district)
_SETTLEMENT_SPECS: list[tuple[str, str, float, float, int, AccessType, bool, str]] = [
    # Pilot core nodes (Yakutsk/NB, Sberbank right-bank, Hangalassky CRB)
    ("NIZHNY_BESTYAKH", "Нижний Бестях", 61.9619, 129.9122, 4080, "FERRY_ICE", True, "Мегино-Кангаласский"),
    ("KERDEM", "Кердём", 61.4314, 129.1956, 974, "FERRY_ICE", True, "Хангаласский"),
    ("TIT_EBYA", "Тит-Эбя", 61.4844, 129.3183, 802, "FERRY_ICE", False, "Хангаласский"),
    ("KYSYL_YURYUYA", "Кысыл-Юрюйя", 61.3750, 129.3250, 245, "FERRY_ICE", False, "Хангаласский"),
    ("KACHIKATTSY", "Качикатцы", 61.3097, 129.2981, 950, "FERRY_ICE", True, "Хангаласский"),
    ("MAYA", "Майя", 61.7372, 130.2811, 7212, "FERRY_ICE", True, "Мегино-Кангаласский"),
    ("TYUNGYULYU", "Тюнгюлю", 62.1950, 130.7130, 2157, "FERRY_ICE", True, "Мегино-Кангаласский"),
    ("BOROGONTSY", "Борогонцы", 62.6742, 131.1683, 5029, "FERRY_ICE", True, "Усть-Алданский"),
    ("CHURAPCHA", "Чурапча", 62.0025, 132.4325, 10101, "FERRY_ICE", True, "Чурапчинский"),
    # Hangalassky surrounding villages
    ("MOKHSOGOLLOKH", "Мохсоголлох", 61.4044, 128.9433, 6268, "YEAR_ROUND", True, "Хангаласский"),
    ("BULGUNNYAKHTAKH", "Булгунняхтах", 61.3264, 128.8031, 1650, "YEAR_ROUND", True, "Хангаласский"),
    ("ULAKH_AN", "Улах-Ан", 61.5536, 129.2719, 890, "YEAR_ROUND", True, "Хангаласский"),
    ("OKTEMTSY", "Октёмцы", 61.6694, 129.4036, 2140, "YEAR_ROUND", True, "Хангаласский"),
    ("TEKHTYUR", "Техтюр", 61.7511, 129.5128, 720, "YEAR_ROUND", True, "Хангаласский"),
    ("ELANKA", "Еланка", 61.2667, 128.2333, 42, "NO_ROAD", False, "Хангаласский"),
    ("TIT_ARY", "Тит-Ары", 61.1864, 127.7983, 510, "WINTER_ROAD", False, "Хангаласский"),
    # Megino-Kangalassky right-bank settlements
    ("PAVLOVSK", "Павловск", 61.8742, 129.8556, 2320, "FERRY_ICE", True, "Мегино-Кангаласский"),
    ("KHAPTAGAI", "Хаптагай", 61.7875, 129.7847, 1120, "FERRY_ICE", True, "Мегино-Кангаласский"),
    ("RASSOLODA", "Рассолода", 61.6908, 129.6964, 490, "FERRY_ICE", False, "Мегино-Кангаласский"),
    ("TABAGA_MK", "Табага (Мег.-Канг.)", 61.7908, 130.6514, 830, "FERRY_ICE", False, "Мегино-Кангаласский"),
    ("KHOROBUT", "Хоробут", 61.5889, 130.6589, 980, "FERRY_ICE", False, "Мегино-Кангаласский"),
    ("BYUTEYDYAKH", "Бютейдях", 61.5008, 130.9222, 690, "FERRY_ICE", False, "Мегино-Кангаласский"),
    ("BALYKTAKH", "Балыктах", 62.0258, 130.8692, 910, "FERRY_ICE", False, "Мегино-Кангаласский"),
    ("TOMTOR_MK", "Томтор", 61.6531, 130.4408, 410, "FERRY_ICE", False, "Мегино-Кангаласский"),
    ("MATTA", "Матта", 62.0636, 130.4025, 455, "FERRY_ICE", False, "Мегино-Кангаласский"),
    # Ust-Aldansky right-bank settlements
    ("SOTTINTSY", "Соттинцы", 62.5503, 130.3694, 1520, "FERRY_ICE", True, "Усть-Алданский"),
    ("OGORODTAKH", "Огородтах", 62.5364, 130.5872, 940, "FERRY_ICE", False, "Усть-Алданский"),
    ("MAYAGAS", "Маягас", 62.6606, 131.0156, 560, "FERRY_ICE", False, "Усть-Алданский"),
    ("TANDA", "Танда", 63.2683, 131.5944, 520, "WINTER_ROAD", False, "Усть-Алданский"),
    # Churapchinsky and Amginsky settlements
    ("OZHULUN", "Ожулун", 61.9708, 132.1642, 1180, "FERRY_ICE", True, "Чурапчинский"),
    ("DIRING", "Диринг", 61.8153, 132.0289, 1290, "FERRY_ICE", True, "Чурапчинский"),
    ("AMGA", "Амга", 60.8964, 131.9647, 6530, "FERRY_ICE", True, "Амгинский"),
    ("ABAGA", "Абага", 61.0128, 132.3333, 1170, "FERRY_ICE", False, "Амгинский"),
    # Left-bank settlements (year-round road to Yakutsk)
    ("NAMTSY", "Намцы", 62.7164, 129.6656, 10200, "YEAR_ROUND", True, "Намский"),
    ("APPANY", "Аппаны", 62.6522, 129.6400, 1890, "YEAR_ROUND", True, "Намский"),
    ("KHATYRYK", "Хатырык", 62.9278, 129.4619, 1260, "YEAR_ROUND", True, "Намский"),
    ("BERDIGESTYAKH", "Бердигестях", 62.0942, 126.7039, 6700, "YEAR_ROUND", True, "Горный"),
    ("MAGARAS", "Магарас", 62.1264, 127.7917, 940, "YEAR_ROUND", True, "Горный"),
    ("KYUERELYAKH", "Кюерелях", 62.4567, 125.9158, 490, "WINTER_ROAD", False, "Горный"),
]

_SBER_CASH_NODES = {"NIZHNY_BESTYAKH", "MAYA", "TYUNGYULYU", "BOROGONTSY", "CHURAPCHA"}
_CRB_MED_NODES = {"KERDEM", "TIT_EBYA", "KYSYL_YURYUYA", "KACHIKATTSY"}


def _build_nodes_and_chargers(
    num_chargers: int,
) -> tuple[dict[str, Node], dict[str, Node], dict[str, Charger]]:
    depots = {d.node_id: d for d in YAKUTIA_DEPOTS}
    nodes: dict[str, Node] = {d.node_id: d for d in YAKUTIA_DEPOTS}
    for nid, name, lat, lon, pop, acc, lte, dist in _SETTLEMENT_SPECS:
        children = int(round(pop * 0.273))
        nodes[nid] = Node(
            node_id=nid,
            name=name,
            node_type="CUSTOMER",
            lat=lat,
            lon=lon,
            population=pop,
            children=children,
            access_type=acc,
            has_lte=lte,
            lte_radius_km=5.0 if lte else 0.0,
            district=dist,
        )

    chargers: dict[str, Charger] = {}
    for idx, ch in enumerate(YAKUTIA_CHARGERS):
        chargers[ch.node_id] = Charger(
            node_id=ch.node_id,
            name=ch.name,
            lat=ch.lat,
            lon=ch.lon,
            mode=ch.mode,
            turnaround_min=ch.turnaround_min,
            charge_cost_rub=ch.charge_cost_rub,
            capacity_slots=ch.capacity_slots,
            has_lte_sync=ch.has_lte_sync,
            enabled=(idx < num_chargers),
        )
    return nodes, depots, chargers


def _make_order_for_node(
    order_idx: int,
    node: Node,
    rng: random.Random,
    season_mode: str,
) -> Order:
    """Calibrate weekly consolidated demand and seasonal alternative cost for a node."""
    # Med demand baseline calibrated to ~0.08 kg/person/month (weekly batch ~0.02 kg/person + commercial)
    med_weekly = max(1.2, 0.022 * node.population * 0.25 + 0.03 * node.children * 0.1)
    ecom_weekly = max(2.0, 0.010 * node.population)

    if node.node_id in _CRB_MED_NODES:
        category: OrderCategory = "med"
        delivery_kg = round(min(9.5, max(2.8, med_weekly * 0.9 + rng.uniform(1.2, 2.8))), 2)
        backhaul_kg = round(delivery_kg * rng.uniform(0.35, 0.50), 2)
        priority: PriorityLevel = "urgent"
        exclusive = False
    elif node.node_id in _SBER_CASH_NODES and rng.random() < 0.72:
        category = "bank_cash"
        delivery_kg = round(rng.uniform(4.5, 9.5), 2)
        backhaul_kg = round(delivery_kg * rng.uniform(0.30, 0.45), 2)
        priority = "urgent"
        exclusive = node.node_id in {"MAYA", "TYUNGYULYU", "CHURAPCHA"}
    elif node.population < 150:
        category = "med"
        delivery_kg = round(rng.uniform(0.6, 1.3), 2)
        backhaul_kg = round(delivery_kg * 0.25, 2)
        priority = "standard"
        exclusive = False
    else:
        category = rng.choice(["ecom", "spare_parts", "med"])
        raw_w = 0.0022 * node.population + rng.uniform(2.0, 4.5)
        if node.access_type == "YEAR_ROUND":
            raw_w = min(raw_w, rng.uniform(2.0, 5.5))
        delivery_kg = round(min(18.0, max(1.8, raw_w)), 2)
        backhaul_kg = round(delivery_kg * rng.uniform(0.22, 0.44), 2)
        priority = "urgent" if (category == "med" and rng.random() < 0.45) else "standard"
        exclusive = False

    volume_l = round(delivery_kg * rng.uniform(2.1, 2.8), 2)
    backhaul_vol = round(backhaul_kg * rng.uniform(2.0, 2.6), 2)

    # Alternative ground/hovercraft/ice-road cost depends strongly on river barrier & season
    if node.access_type == "YEAR_ROUND":
        # Paved/all-season road exists -> low ground delivery cost (often cheaper than drone!)
        per_kg_alt = rng.uniform(350.0, 620.0)
        if season_mode == "offseason_ice_drift":
            per_kg_alt *= 1.05
        urgency_val = 900.0 if priority == "urgent" else 0.0
    elif node.access_type == "FERRY_ICE":
        if season_mode == "offseason_ice_drift":
            # Hovercraft / helicopter / frozen-river crossing disruption (2000-4500+ rub/kg equivalent)
            per_kg_alt = rng.uniform(2350.0, 3450.0)
        elif season_mode == "winter_cold":
            # Ice crossing open, but extreme cold & slow schedule
            per_kg_alt = rng.uniform(1650.0, 2450.0)
        else:
            # Summer ferry queues & long haul
            per_kg_alt = rng.uniform(1450.0, 2200.0)
        urgency_val = rng.uniform(2200.0, 4200.0) if priority == "urgent" else rng.uniform(300.0, 900.0)
    elif node.access_type == "WINTER_ROAD":
        if season_mode == "winter_cold":
            per_kg_alt = rng.uniform(1550.0, 2250.0)
        elif season_mode == "offseason_ice_drift":
            per_kg_alt = rng.uniform(2400.0, 3200.0)
        else:
            per_kg_alt = rng.uniform(1900.0, 2600.0)
        urgency_val = rng.uniform(1500.0, 2600.0) if priority == "urgent" else 200.0
    else:  # NO_ROAD
        per_kg_alt = rng.uniform(2100.0, 2900.0)
        urgency_val = 400.0

    if category == "bank_cash":
        per_kg_alt *= 1.25
        urgency_val += 3500.0
    elif category == "med":
        urgency_val += 2200.0

    alt_cost_rub = round(delivery_kg * per_kg_alt, 2)
    backhaul_alt_value_rub = round(backhaul_kg * (per_kg_alt * 0.72), 2)
    deadline_hours = 10.0 if priority == "urgent" else 24.0

    return Order(
        order_id=f"ORD_{order_idx:03d}",
        node_id=node.node_id,
        delivery_kg=delivery_kg,
        backhaul_kg=backhaul_kg,
        volume_l=volume_l,
        backhaul_volume_l=backhaul_vol,
        category=category,
        priority=priority,
        deadline_hours=deadline_hours,
        exclusive_compartment=exclusive,
        alt_cost_rub=alt_cost_rub,
        backhaul_alt_value_rub=backhaul_alt_value_rub,
        urgency_value_rub=round(urgency_val, 2),
    )


def generate_yakutia_instance(
    seed: int = 42,
    season_mode: str = "offseason_ice_drift",
    num_chargers: int = 3,
    temp_override_c: float | None = None,
    fleet_counts: dict[UAVClass, int] | None = None,
    era_check_required: bool = True,
    era_active_classes: Sequence[UAVClass] = ("S", "M", "L"),
    fleet_profile: str = "default",
) -> ProblemInstance:
    """Build the reproducible 38-settlement Yakutia pilot instance."""
    rng = random.Random(seed)
    nodes, depots, chargers = _build_nodes_and_chargers(num_chargers)
    if fleet_profile == "dex_aero":
        fleet = build_dex_aero_fleet(era_active_classes=era_active_classes)
        if fleet_counts is None:
            fleet_counts = dict(DEX_AERO_FLEET_COUNTS)
    else:
        fleet = build_default_fleet(era_active_classes=era_active_classes)
        if fleet_counts is None:
            fleet_counts = {"S": 6, "M": 6, "L": 3}
    weather = get_season_weather(season_mode=season_mode, temp_override_c=temp_override_c)

    customers = [n for n in nodes.values() if n.node_type == "CUSTOMER"]
    orders: list[Order] = []
    for idx, cust in enumerate(customers, start=1):
        orders.append(_make_order_for_node(idx, cust, rng, season_mode))

    return ProblemInstance(
        nodes=nodes,
        depots=depots,
        chargers=chargers,
        fleet=fleet,
        fleet_counts=dict(fleet_counts),
        orders=orders,
        weather=weather,
        season_mode=season_mode,
        k_detour=1.08,
        reserve_ratio=0.20,
        max_shift_hours=10.0,
        era_check_required=era_check_required,
        allow_backhaul=True,
        seed=seed,
        region_name="Yakutia",
    )


def generate_hangalassky_cluster(
    seed: int = 42,
    season_mode: str = "offseason_ice_drift",
    num_customers: int = 8,
    temp_override_c: float | None = None,
) -> ProblemInstance:
    """Build an 8-customer Hangalassky CRB + Megino edge cluster for Exact vs ALNS benchmarking."""
    if not (1 <= num_customers <= 9):
        raise ValueError("Exact benchmark cluster expects 1 <= num_customers <= 9")

    rng = random.Random(seed)
    all_nodes, all_depots, all_chargers = _build_nodes_and_chargers(num_chargers=3)
    cluster_ids = [
        "KERDEM",
        "TIT_EBYA",
        "KYSYL_YURYUYA",
        "KACHIKATTSY",
        "ULAKH_AN",
        "OKTEMTSY",
        "RASSOLODA",
        "BULGUNNYAKHTAKH",
        "PAVLOVSK",
    ][:num_customers]

    depots = {"POKROVSK": all_depots["POKROVSK"]}
    nodes: dict[str, Node] = {"POKROVSK": all_depots["POKROVSK"]}
    for nid in cluster_ids:
        nodes[nid] = all_nodes[nid]

    chargers = {
        cid: all_chargers[cid]
        for cid in ("CH_OKTEMTSY", "CH_NIZHNY_BESTYAKH")
        if cid in all_chargers
    }
    for ch in chargers.values():
        ch.enabled = True

    fleet = build_default_fleet()
    weather = get_season_weather(season_mode=season_mode, temp_override_c=temp_override_c)

    orders: list[Order] = []
    for idx, nid in enumerate(cluster_ids, start=1):
        node = nodes[nid]
        deliv = round(rng.uniform(2.5, 5.8), 2)
        bh = round(deliv * rng.uniform(0.30, 0.48), 2)
        vol = round(deliv * 2.4, 2)
        bh_vol = round(bh * 2.2, 2)
        per_kg = 2700.0 if node.access_type == "FERRY_ICE" else 900.0
        orders.append(
            Order(
                order_id=f"CRB_{idx:02d}",
                node_id=nid,
                delivery_kg=deliv,
                backhaul_kg=bh,
                volume_l=vol,
                backhaul_volume_l=bh_vol,
                category="med",
                priority="urgent" if node.access_type == "FERRY_ICE" else "standard",
                deadline_hours=12.0,
                exclusive_compartment=False,
                alt_cost_rub=round(deliv * per_kg, 2),
                backhaul_alt_value_rub=round(bh * per_kg * 0.75, 2),
                urgency_value_rub=2600.0 if node.access_type == "FERRY_ICE" else 500.0,
            )
        )

    return ProblemInstance(
        nodes=nodes,
        depots=depots,
        chargers=chargers,
        fleet=fleet,
        fleet_counts={"S": 4, "M": 4, "L": 2},
        orders=orders,
        weather=weather,
        season_mode=season_mode,
        k_detour=1.08,
        reserve_ratio=0.20,
        max_shift_hours=10.0,
        era_check_required=True,
        allow_backhaul=True,
        seed=seed,
        region_name="Hangalassky-Cluster",
    )
