"""Unit tests for automatic ELRP swap-charger placement."""

from __future__ import annotations

from pathlib import Path

from uav_routing.charger_placement import optimize_charger_placement, score_candidate_sites
from uav_routing.data_loader import export_sample_team_csv, load_weekly_csv_text
from uav_routing.synthetic_data import generate_yakutia_instance


def test_candidate_scoring_filters_depots_and_no_lte() -> None:
    """Only non-depot settlements with LTE/power should be considered as charger candidates."""
    inst = generate_yakutia_instance(seed=42, num_chargers=0)
    scored = score_candidate_sites(inst)

    assert len(scored) >= 10
    for c in scored:
        node = inst.nodes[c["node_id"]]
        assert node.node_type == "CUSTOMER"
        assert node.has_lte is True
        assert c["isolated_demand_kg_90km"] >= 0.0


def test_elrp_forward_selection_improves_over_zero() -> None:
    """ELRP forward selection finds valid stations and improves over 0-charger baseline."""
    res = optimize_charger_placement(
        seed=42,
        max_stations=2,
        top_m=5,
        search_iterations=25,
        verify_iterations=40,
    )
    hist = res["selection_history"]
    assert len(hist) == 3  # k=0, 1, 2
    assert hist[0]["k"] == 0
    assert res["recommended_k"] >= 1
    assert isinstance(res["invest_now_k"], int)
    assert res["invest_now_k"] >= 0
    assert len(res["recommended_stations"]) == res["recommended_k"]
    for row in hist:
        assert "cum_incremental_weekly_gain_rub" in row
        assert "incremental_opex_covered" in row
        assert "opex_breakeven_scale_x" in row
        assert "payback_24m_scale_x" in row
    best_net = max(h["weighted_net_benefit_rub"] for h in hist[1:])
    assert best_net >= hist[0]["weighted_net_benefit_rub"] - 1e-6


def test_score_candidate_sites_aggregates_multiple_orders_per_node() -> None:
    """Candidate scoring sums all order categories/chunks at a node instead of overwriting."""
    csv_text = "\n".join(
        [
            "settlement,latitude,longitude,week,week_start,week_end,delivery_parcels,delivery_medical,delivery_valuables,return_parcels,return_medical,return_valuables",
            "Майя,61.7372,130.2811,16,2027-04-19,2027-04-25,65.0,6.0,8.0,15.0,2.0,3.0",
        ]
    )
    inst, _ = load_weekly_csv_text(csv_text, max_chunk_kg=20.0)
    scored = score_candidate_sites(inst)
    maya_rows = [r for r in scored if r["node_id"] == "MAYA"]
    assert len(maya_rows) == 1
    expected_total = 65.0 + 6.0 + 8.0 + 15.0 + 2.0 + 3.0
    assert abs(maya_rows[0]["isolated_demand_kg_90km"] - expected_total) < 0.2


def test_elrp_from_team_csv(tmp_path: Path) -> None:
    """ELRP optimizer runs end-to-end directly from the team's weekly kg CSV schema."""
    sample_path = export_sample_team_csv(tmp_path / "team_weekly.csv", seed=42)
    inst_check, _ = load_weekly_csv_text(sample_path.read_text(encoding="utf-8"), week=16)

    res = optimize_charger_placement(
        seed=42,
        csv_path=sample_path,
        max_stations=2,
        top_m=4,
        search_iterations=15,
        verify_iterations=25,
    )
    assert res["data_source"]["type"] == "team_csv"
    assert len(res["selection_history"]) == 3
    assert res["recommended_k"] >= 1
    assert len(res["recommended_stations"]) == res["recommended_k"]
    for st in res["recommended_stations"]:
        assert st["node_id"] in inst_check.nodes
