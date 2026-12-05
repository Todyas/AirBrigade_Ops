"""Adapter for loading the team's weekly kg CSV demand datasets and exporting service outputs."""

from __future__ import annotations

import io
import json
import math
import re
from pathlib import Path
from typing import Any, Literal, Sequence

import pandas as pd

from .charger_placement import _make_swap_charger
from .models import (
    AccessType,
    Charger,
    Node,
    Order,
    OrderCategory,
    PriorityLevel,
    ProblemInstance,
    SolverResult,
    UAVClass,
)
from .physics import haversine_km
from .solver_alns import ALNSSolver
from .synthetic_data import (
    _SETTLEMENT_SPECS,
    DEX_AERO_FLEET_COUNTS,
    YAKUTIA_CHARGERS,
    YAKUTIA_DEPOTS,
    build_default_fleet,
    build_dex_aero_fleet,
    get_season_weather,
)

DepotsMode = Literal["pilot_2_depots", "yakutsk_only"]

_CYR_TO_LAT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}

_CATEGORY_SPECS: tuple[tuple[str, str, OrderCategory, PriorityLevel, bool, float], ...] = (
    ("delivery_parcels", "return_parcels", "ecom", "standard", False, 2.5),
    ("delivery_medical", "return_medical", "med", "urgent", False, 2.2),
    ("delivery_valuables", "return_valuables", "bank_cash", "urgent", True, 1.8),
)


def _norm_name(name: str) -> str:
    return re.sub(r"[^a-zа-яё0-9]+", "", str(name).strip().lower().replace("ё", "е"))


def _slugify_node_id(name: str, used_ids: set[str]) -> str:
    trans = "".join(_CYR_TO_LAT.get(ch, ch) for ch in str(name).strip().lower())
    base = re.sub(r"[^a-z0-9]+", "_", trans).strip("_").upper() or "SETTLEMENT"
    candidate = base
    idx = 2
    while candidate in used_ids:
        candidate = f"{base}_{idx}"
        idx += 1
    return candidate


def infer_season_from_date(week_start: Any) -> str:
    """Infer Sakha seasonal regime from a `week_start` date string or datetime."""
    if week_start is None or (isinstance(week_start, float) and math.isnan(week_start)):
        return "offseason_ice_drift"
    ts = pd.to_datetime(week_start, errors="coerce")
    if pd.isna(ts):
        return "offseason_ice_drift"
    month = int(ts.month)
    if month in (4, 5, 10, 11):
        return "offseason_ice_drift"
    if month in (12, 1, 2, 3):
        return "winter_cold"
    return "summer"


def _parse_bool_flag(val: Any) -> bool | None:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in {"1", "true", "yes", "y", "да", "есть"}:
        return True
    if s in {"0", "false", "no", "n", "нет", "none"}:
        return False
    return None


def _parse_access_type(val: Any) -> AccessType | None:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    s = str(val).strip().upper()
    valid: dict[str, AccessType] = {
        "YEAR_ROUND": "YEAR_ROUND",
        "FERRY_ICE": "FERRY_ICE",
        "WINTER_ROAD": "WINTER_ROAD",
        "NO_ROAD": "NO_ROAD",
    }
    return valid.get(s)


def _match_known_settlement(
    name: str, lat: float, lon: float
) -> tuple[str, str, float, float, int, AccessType, bool, str] | None:
    norm = _norm_name(name)
    for spec in _SETTLEMENT_SPECS:
        if _norm_name(spec[1]) == norm or _norm_name(spec[0]) == norm:
            return spec
    best_spec = None
    best_dist = 8.0
    for spec in _SETTLEMENT_SPECS:
        d = haversine_km(lat, lon, spec[2], spec[3])
        if d <= best_dist:
            best_dist = d
            best_spec = spec
    return best_spec


def _enrich_settlement(
    row: dict[str, Any],
    used_ids: set[str],
    yakutsk_coords: tuple[float, float],
) -> Node:
    name = str(row.get("settlement") or row.get("name") or "").strip()
    lat = float(row.get("latitude") if "latitude" in row else row["lat"])
    lon = float(row.get("longitude") if "longitude" in row else row["lon"])

    spec = _match_known_settlement(name, lat, lon)
    if spec is not None and spec[0] not in used_ids:
        node_id = spec[0]
    else:
        node_id = _slugify_node_id(name, used_ids)
    used_ids.add(node_id)

    pop_raw = row.get("population")
    pop = int(pop_raw) if pop_raw is not None and pd.notna(pop_raw) else (spec[4] if spec else 800)

    children_raw = row.get("children")
    children = (
        int(children_raw)
        if children_raw is not None and pd.notna(children_raw)
        else int(round(pop * 0.273))
    )

    acc = _parse_access_type(row.get("access_type"))
    if acc is None:
        if spec is not None:
            acc = spec[5]
        else:
            dist_yk = haversine_km(lat, lon, yakutsk_coords[0], yakutsk_coords[1])
            if dist_yk > 250.0:
                acc = "WINTER_ROAD"
            elif lon > 129.85:
                acc = "FERRY_ICE"
            else:
                acc = "YEAR_ROUND"

    lte = _parse_bool_flag(row.get("has_lte"))
    if lte is None:
        lte = spec[6] if spec is not None else (pop >= 900)

    dist_name = row.get("district")
    district = (
        str(dist_name).strip()
        if dist_name is not None and pd.notna(dist_name) and str(dist_name).strip()
        else (spec[7] if spec is not None else "Yakutia")
    )

    return Node(
        node_id=node_id,
        name=name or (spec[1] if spec else node_id),
        node_type="CUSTOMER",
        lat=lat,
        lon=lon,
        population=pop,
        children=children,
        access_type=acc,
        has_lte=lte,
        lte_radius_km=5.0 if lte else 0.0,
        district=district,
    )


def compute_order_economics(
    delivery_kg: float,
    backhaul_kg: float,
    category: OrderCategory,
    access_type: AccessType,
    season_mode: str,
    priority: PriorityLevel,
) -> tuple[float, float, float]:
    """Deterministically compute (alt_cost_rub, backhaul_alt_value_rub, urgency_value_rub)."""
    if access_type == "YEAR_ROUND":
        per_kg_alt = 485.0 * (1.05 if season_mode == "offseason_ice_drift" else 1.0)
        urgency_val = 900.0 if priority == "urgent" else 0.0
    elif access_type == "FERRY_ICE":
        if season_mode == "offseason_ice_drift":
            per_kg_alt = 2900.0
        elif season_mode == "winter_cold":
            per_kg_alt = 2050.0
        else:
            per_kg_alt = 1825.0
        urgency_val = 3000.0 if priority == "urgent" else 600.0
    elif access_type == "WINTER_ROAD":
        if season_mode == "winter_cold":
            per_kg_alt = 1900.0
        elif season_mode == "offseason_ice_drift":
            per_kg_alt = 2800.0
        else:
            per_kg_alt = 2250.0
        urgency_val = 2050.0 if priority == "urgent" else 200.0
    else:  # NO_ROAD
        per_kg_alt = 2500.0
        urgency_val = 400.0

    if category == "bank_cash":
        per_kg_alt *= 1.25
        urgency_val += 3500.0
    elif category == "med":
        urgency_val += 2200.0

    return (
        round(delivery_kg * per_kg_alt, 2),
        round(backhaul_kg * (per_kg_alt * 0.72), 2),
        round(urgency_val, 2),
    )


def _configure_chargers(
    nodes: dict[str, Node],
    num_chargers: int,
    use_elrp_stations: bool,
    elrp_json_path: Path,
) -> dict[str, Charger]:
    if num_chargers <= 0:
        return {
            ch.node_id: Charger(
                node_id=ch.node_id,
                name=ch.name,
                lat=ch.lat,
                lon=ch.lon,
                mode=ch.mode,
                turnaround_min=ch.turnaround_min,
                charge_cost_rub=ch.charge_cost_rub,
                capacity_slots=ch.capacity_slots,
                has_lte_sync=ch.has_lte_sync,
                enabled=False,
            )
            for ch in YAKUTIA_CHARGERS
        }

    if use_elrp_stations and num_chargers == 3 and elrp_json_path.exists():
        elrp_data = json.loads(elrp_json_path.read_text(encoding="utf-8"))
        rec = elrp_data.get("recommended_stations", [])
        if rec:
            chargers: dict[str, Charger] = {}
            for s in rec:
                nid = s["node_id"]
                if nid in nodes:
                    cid = f"CH_{nid}"
                    chargers[cid] = _make_swap_charger(
                        ProblemInstance(
                            nodes=nodes,
                            depots={},
                            chargers={},
                            fleet={},
                            fleet_counts={},
                            orders=[],
                            weather=get_season_weather("offseason_ice_drift"),
                        ),
                        nid,
                    )
            if chargers:
                return chargers

    return {
        ch.node_id: Charger(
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
        for idx, ch in enumerate(YAKUTIA_CHARGERS)
    }


def _read_csv_auto(source: Path | str | io.StringIO) -> pd.DataFrame:
    return pd.read_csv(source, sep=None, engine="python")


def load_weekly_df(
    df: pd.DataFrame,
    week: int | str | None = None,
    season_mode: str | None = None,
    temp_override_c: float | None = None,
    num_chargers: int = 3,
    use_elrp_stations: bool = True,
    elrp_json_path: Path = Path("reports/charger_placement_results.json"),
    fleet_counts: dict[UAVClass, int] | None = None,
    depots_mode: DepotsMode = "pilot_2_depots",
    max_chunk_kg: float = 20.0,
    max_radius_km: float = 220.0,
    max_settlements: int = 60,
    era_check_required: bool = True,
    era_active_classes: Sequence[UAVClass] = ("S", "M", "L"),
    seed: int = 42,
    fleet_profile: str = "default",
) -> tuple[ProblemInstance, dict[str, Any]]:
    """Build a region-agnostic ProblemInstance from a team weekly CSV DataFrame."""
    work = df.copy()
    work.columns = [str(c).strip() for c in work.columns]

    rename_map: dict[str, str] = {}
    if "settlement" not in work.columns and "name" in work.columns:
        rename_map["name"] = "settlement"
    if "latitude" not in work.columns and "lat" in work.columns:
        rename_map["lat"] = "latitude"
    if "longitude" not in work.columns and "lon" in work.columns:
        rename_map["lon"] = "longitude"
    for base_col in (
        "delivery_parcels",
        "delivery_medical",
        "delivery_valuables",
        "return_parcels",
        "return_medical",
        "return_valuables",
    ):
        if base_col not in work.columns and f"{base_col}_kg" in work.columns:
            rename_map[f"{base_col}_kg"] = base_col
    if rename_map:
        work = work.rename(columns=rename_map)

    required = {
        "settlement", "latitude", "longitude",
        "delivery_parcels", "delivery_medical", "delivery_valuables",
        "return_parcels", "return_medical", "return_valuables",
    }
    missing = sorted(required - set(work.columns))
    if missing:
        raise ValueError(f"Missing required CSV columns: {missing}")

    available_weeks: list[Any] = []
    selected_week = week
    if "week" in work.columns and not work["week"].dropna().empty:
        available_weeks = list(dict.fromkeys(work["week"].dropna().tolist()))
        if selected_week is None:
            selected_week = available_weeks[0]
        else:
            matched = [w for w in available_weeks if str(w) == str(selected_week)]
            if not matched:
                raise ValueError(f"Week {selected_week!r} not found in CSV (available: {available_weeks})")
            selected_week = matched[0]
        work = work[work["week"].astype(str) == str(selected_week)].copy()

    inferred_season = season_mode
    week_start_val = None
    week_end_val = None
    if "week_start" in work.columns and not work["week_start"].dropna().empty:
        week_start_val = str(work["week_start"].dropna().iloc[0])
    if "week_end" in work.columns and not work["week_end"].dropna().empty:
        week_end_val = str(work["week_end"].dropna().iloc[0])
    if inferred_season is None:
        inferred_season = infer_season_from_date(week_start_val)

    selected_depots = (
        [YAKUTIA_DEPOTS[0]] if depots_mode == "yakutsk_only" else list(YAKUTIA_DEPOTS)
    )
    depots = {d.node_id: d for d in selected_depots}
    yk = (YAKUTIA_DEPOTS[0].lat, YAKUTIA_DEPOTS[0].lon)

    for col in (
        "delivery_parcels", "delivery_medical", "delivery_valuables",
        "return_parcels", "return_medical", "return_valuables",
    ):
        work[col] = pd.to_numeric(work[col], errors="coerce").fillna(0.0).clip(lower=0.0)

    work["_total_kg"] = (
        work["delivery_parcels"]
        + work["delivery_medical"]
        + work["delivery_valuables"]
        + work["return_parcels"]
        + work["return_medical"]
        + work["return_valuables"]
    )
    work["_dist_yk_km"] = work.apply(
        lambda r: haversine_km(float(r["latitude"]), float(r["longitude"]), yk[0], yk[1]),
        axis=1,
    )
    in_zone = work[work["_dist_yk_km"] <= max_radius_km]
    if not in_zone.empty:
        work = in_zone
    filtered_out_rows = 0
    if len(work) > max_settlements:
        filtered_out_rows = len(work) - max_settlements
        work = work.sort_values("_total_kg", ascending=False).head(max_settlements)

    nodes: dict[str, Node] = {d.node_id: d for d in selected_depots}
    used_ids: set[str] = set(nodes.keys())
    orders: list[Order] = []
    order_seq = 1
    split_events = 0

    for row_dict in work.to_dict(orient="records"):
        # Skip rows whose settlement duplicates an existing depot name/coords
        cname = _norm_name(row_dict["settlement"])
        if any(_norm_name(d.name.split(" (")[0]) == cname for d in selected_depots):
            continue

        node = _enrich_settlement(row_dict, used_ids, yk)
        nodes[node.node_id] = node

        for del_col, ret_col, cat, prio, excl, vol_factor in _CATEGORY_SPECS:
            d_kg = float(row_dict[del_col])
            r_kg = float(row_dict[ret_col])
            if d_kg <= 1e-6 and r_kg <= 1e-6:
                continue

            alt_tot, bh_tot, urg_tot = compute_order_economics(
                delivery_kg=d_kg,
                backhaul_kg=r_kg,
                category=cat,
                access_type=node.access_type,
                season_mode=inferred_season,
                priority=prio,
            )
            n_chunks = max(1, int(math.ceil(max(d_kg, r_kg) / max_chunk_kg)))
            if n_chunks > 1:
                split_events += 1

            for chunk_idx in range(n_chunks):
                cd = round(d_kg / n_chunks, 2)
                cr = round(r_kg / n_chunks, 2)
                orders.append(
                    Order(
                        order_id=f"ORD_{order_seq:03d}" if n_chunks == 1 else f"ORD_{order_seq:03d}_P{chunk_idx + 1}",
                        node_id=node.node_id,
                        delivery_kg=cd,
                        backhaul_kg=cr,
                        volume_l=round(cd * vol_factor, 2),
                        backhaul_volume_l=round(cr * (vol_factor * 0.9), 2),
                        category=cat,
                        priority=prio,
                        deadline_hours=10.0 if prio == "urgent" else 24.0,
                        exclusive_compartment=excl,
                        alt_cost_rub=round(alt_tot / n_chunks, 2),
                        backhaul_alt_value_rub=round(bh_tot / n_chunks, 2),
                        urgency_value_rub=round(urg_tot / n_chunks, 2),
                    )
                )
                order_seq += 1

    chargers = _configure_chargers(nodes, num_chargers, use_elrp_stations, elrp_json_path)
    if fleet_profile == "dex_aero":
        fleet = build_dex_aero_fleet(era_active_classes=era_active_classes)
        default_counts = dict(DEX_AERO_FLEET_COUNTS)
    else:
        fleet = build_default_fleet(era_active_classes=era_active_classes)
        default_counts = {"S": 6, "M": 6, "L": 0}
    weather = get_season_weather(season_mode=inferred_season, temp_override_c=temp_override_c)
    f_counts = dict(fleet_counts) if fleet_counts is not None else default_counts

    instance = ProblemInstance(
        nodes=nodes,
        depots=depots,
        chargers=chargers,
        fleet=fleet,
        fleet_counts=f_counts,
        orders=orders,
        weather=weather,
        season_mode=inferred_season,
        k_detour=1.08,
        reserve_ratio=0.20,
        max_shift_hours=10.0,
        era_check_required=era_check_required,
        allow_backhaul=True,
        seed=seed,
        region_name="Yakutia",
    )
    meta = {
        "available_weeks": available_weeks,
        "selected_week": selected_week,
        "week_start": week_start_val,
        "week_end": week_end_val,
        "inferred_season": inferred_season,
        "settlements_loaded": len([n for n in nodes.values() if n.node_type == "CUSTOMER"]),
        "orders_generated": len(orders),
        "split_heavy_categories": split_events,
        "filtered_out_settlements": filtered_out_rows,
    }
    return instance, meta


def load_weekly_csv(csv_path: Path | str, **kwargs: Any) -> tuple[ProblemInstance, dict[str, Any]]:
    """Load the team's weekly kg CSV file into a ProblemInstance."""
    df = _read_csv_auto(Path(csv_path))
    return load_weekly_df(df, **kwargs)


def load_weekly_csv_text(csv_text: str, **kwargs: Any) -> tuple[ProblemInstance, dict[str, Any]]:
    """Load raw CSV text (e.g. from browser upload) into a ProblemInstance."""
    df = _read_csv_auto(io.StringIO(csv_text))
    return load_weekly_df(df, **kwargs)


def build_service_dataframes(result: SolverResult) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convert SolverResult into (routes_executed_df, order_decisions_df)."""
    route_rows = [
        {
            "route_id": r.route_id,
            "depot_id": r.depot_id,
            "uav_class": r.uav_class,
            "fpl_status": r.fpl_status,
            "stops_sequence": " -> ".join(s.node_id for s in r.stops),
            "served_orders": len(r.served_order_ids),
            "total_dist_km": round(r.total_dist_km, 2),
            "total_time_min": round(r.total_time_min, 2),
            "charges_count": r.charges_count,
            "min_battery_pct": round(r.min_battery_pct, 2),
            "total_delivered_kg": round(r.total_delivered_kg, 2),
            "total_backhaul_kg": round(r.total_backhaul_kg, 2),
            "load_factor_pct": round(r.load_factor_pct, 2),
            "cost_total_rub": round(r.cost_total_rub, 2),
            "cost_per_kg_rub": round(r.cost_per_kg_rub, 2),
            "net_benefit_rub": round(r.net_benefit_rub, 2),
            "feasible": r.feasible,
        }
        for r in result.routes
    ]
    decision_rows = [d.to_dict() for d in result.decisions]
    return pd.DataFrame(route_rows), pd.DataFrame(decision_rows)


def export_service_datasets(
    result: SolverResult,
    out_dir: Path | str = Path("reports/service_output"),
    prefix: str = "",
) -> dict[str, Path]:
    """Write `routes_executed.csv` and `order_decisions.csv` to disk."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    routes_df, decisions_df = build_service_dataframes(result)
    routes_path = target / f"{prefix}routes_executed.csv"
    decisions_path = target / f"{prefix}order_decisions.csv"
    routes_df.to_csv(routes_path, index=False, encoding="utf-8")
    decisions_df.to_csv(decisions_path, index=False, encoding="utf-8")
    return {"routes_executed_csv": routes_path, "order_decisions_csv": decisions_path}


def export_sample_team_csv(
    out_path: Path | str = Path("data/sample_team_weekly_orders.csv"),
    seed: int = 42,
) -> Path:
    """Generate a 3-week sample dataset matching the team's weekly kg CSV schema."""
    import random

    rng = random.Random(seed)
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    weeks = [
        (16, "2027-04-19", "2027-04-25", 1.15),
        (28, "2027-07-12", "2027-07-18", 0.90),
        (45, "2027-11-08", "2027-11-14", 1.25),
    ]
    rows: list[dict[str, Any]] = []
    for week_num, w_start, w_end, scale in weeks:
        for nid, name, lat, lon, pop, acc, lte, dist in _SETTLEMENT_SPECS:
            base_parcel = round(max(2.0, min(68.0, (0.0045 * pop + rng.uniform(1.0, 4.0)) * scale)), 2)
            base_med = round(max(1.0, min(14.0, (0.0012 * pop + rng.uniform(0.8, 2.5)) * scale)), 2)
            has_bank = nid in {"NIZHNY_BESTYAKH", "MAYA", "TYUNGYULYU", "BOROGONTSY", "CHURAPCHA"}
            del_val = round(rng.uniform(4.0, 9.5) * scale, 2) if has_bank else 0.0
            rows.append(
                {
                    "settlement": name,
                    "latitude": lat,
                    "longitude": lon,
                    "week": week_num,
                    "week_start": w_start,
                    "week_end": w_end,
                    "delivery_parcels": base_parcel,
                    "delivery_medical": base_med,
                    "delivery_valuables": del_val,
                    "return_parcels": round(base_parcel * rng.uniform(0.20, 0.35), 2),
                    "return_medical": round(base_med * rng.uniform(0.30, 0.45), 2),
                    "return_valuables": round(del_val * rng.uniform(0.30, 0.45), 2) if del_val > 0 else 0.0,
                    "access_type": acc,
                    "has_lte": lte,
                    "district": dist,
                    "population": pop,
                }
            )
    pd.DataFrame(rows).to_csv(target, index=False, encoding="utf-8")
    return target


def main() -> None:
    sample_csv = export_sample_team_csv()
    inst, meta = load_weekly_csv(sample_csv, week=16, fleet_counts={"S": 6, "M": 6, "L": 0})
    res = ALNSSolver(seed=42, iterations=100, allow_chargers=True).solve(inst)
    out = export_service_datasets(res)
    print(f"Sample CSV: {sample_csv} | meta={meta}")
    print(
        f"ALNS result: cost={res.metrics.cost_per_kg:.2f} RUB/kg, "
        f"net={res.metrics.net_benefit_rub:,.2f} RUB, "
        f"served={res.metrics.served_orders_pct:.1f}%, routes={res.metrics.total_routes}"
    )
    for k, p in out.items():
        print(f"  {k}: {p}")


if __name__ == "__main__":
    main()
