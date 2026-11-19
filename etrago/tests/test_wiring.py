"""Tasks 12c and 12d: guard rails of the wiring in electrical.py and
market_optimization.py."""

import pandas as pd
import pytest


def test_island_rule_off_gives_none():
    from etrago.cluster.electrical import _island_rule_share

    assert _island_rule_share({"island_rule_in_focus": False}, True) is None
    assert _island_rule_share({}, False) is None


def test_island_rule_needs_exact_focus():
    from etrago.cluster.electrical import _island_rule_share

    with pytest.raises(ValueError, match="exact focus clustering"):
        _island_rule_share({"island_rule_in_focus": True}, False)


def test_island_rule_share_from_settings():
    from etrago.cluster.electrical import _island_rule_share

    assert _island_rule_share({"island_rule_in_focus": True}, True) == 0.5
    settings = {"island_rule_in_focus": True, "island_min_share": 0.2}
    assert _island_rule_share(settings, True) == 0.2


def test_fallback_reason_without_cluster_zones():
    from etrago.execute.market_optimization import (
        _missing_cluster_zones_reason,
    )

    reason = _missing_cluster_zones_reason(None, "DE5")
    assert "no cluster zones" in reason


def test_fallback_reason_names_available_configs():
    from etrago.execute.market_optimization import (
        _missing_cluster_zones_reason,
    )

    reason = _missing_cluster_zones_reason(
        pd.DataFrame(columns=["DE2", "DE3"]), "DE5"
    )
    assert "DE2" in reason and "DE5" in reason
    assert "csv" not in reason
