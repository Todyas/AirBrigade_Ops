"""Unit tests for automatic ELRP swap-charger placement."""

from __future__ import annotations

from uav_routing.charger_placement import optimize_charger_placement, score_candidate_sites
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
    assert len(res["recommended_stations"]) == res["recommended_k"]
    best_net = max(h["weighted_net_benefit_rub"] for h in hist[1:])
    assert best_net >= hist[0]["weighted_net_benefit_rub"] - 1e-6
