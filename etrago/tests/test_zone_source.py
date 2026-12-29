# -*- coding: utf-8 -*-
# Copyright 2026 Europa-Universität Flensburg
#
# This program is free software; you can redistribute it and/or
# modify it under the terms of the GNU Affero General Public License as
# published by the Free Software Foundation; either version 3 of the
# License, or (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public
# License along with this program.  If not, see
# <http://www.gnu.org/licenses/>.

# File description
"""
Tests for the zone source (market_zone_shapes) in zone-aware
clustering and the market stage.
"""

from types import SimpleNamespace

import pandas as pd

__copyright__ = "Europa-Universität Flensburg"
__license__ = "GNU Affero General Public License Version 3 (AGPL-3.0)"
__url__ = "https://github.com/openego/eTraGo/blob/main/LICENSE"
__author__ = "TomNoldin"


def _recording_loader(zones, calls):
    def loader(config, source="Reconstructed"):
        calls.append((config, source))
        return zones

    return loader


def test_source_default_is_basic():
    from etrago.tools.market_zones import market_zone_source

    args = {"method": {"market_optimization": {"market_zones": "DE5"}}}
    assert market_zone_source(args) == "Basic"


def test_source_from_args():
    from etrago.tools.market_zones import market_zone_source

    args = {
        "method": {
            "market_optimization": {"market_zone_shapes": "Reconstructed"}
        }
    }
    assert market_zone_source(args) == "Reconstructed"


def test_partitions_pass_source_to_loader(buses, zones, monkeypatch):
    import etrago.tools.market_zones as market_zones

    calls = []
    monkeypatch.setattr(
        market_zones,
        "load_market_zones_from_zenodo",
        _recording_loader(zones, calls),
    )
    market_zones.assign_zone_partitions(buses, ["DE2"], source="Basic")
    assert calls == [("DE2", "Basic")]


def test_market_busmap_passes_source_to_loader(zones, monkeypatch):
    import etrago.tools.market_zones as market_zones

    nodes = pd.DataFrame(
        {
            "x": [9.2, 10.4, 12.0],
            "y": [54.1, 54.1, 55.5],
            "country": ["DE", "DE", "DK"],
            "carrier": "AC",
        },
        index=pd.Index(["10", "11", "DK0"], name="bus_id"),
    )
    cluster_zones = pd.DataFrame({"TEST": [1, 2]}, index=["10", "11"])
    calls = []
    monkeypatch.setattr(
        market_zones,
        "load_market_zones_from_zenodo",
        _recording_loader(zones, calls),
    )
    market_zones.create_market_zone_busmap_from_clusters(
        SimpleNamespace(buses=nodes.copy()),
        cluster_zones,
        "TEST",
        source="Basic",
    )
    assert calls == [("TEST", "Basic")]


def test_log_difference_passes_source(zones, monkeypatch):
    from etrago.execute.market_optimization import (
        _log_zone_assignment_difference,
    )
    import etrago.tools.market_zones as market_zones

    nodes = pd.DataFrame(
        {
            "x": [9.2, 10.4],
            "y": [54.1, 54.1],
            "country": ["DE", "DE"],
            "carrier": "AC",
        },
        index=pd.Index(["10", "11"], name="bus_id"),
    )
    cluster_zones = pd.DataFrame({"TEST": [1, 2]}, index=["10", "11"])
    calls = []
    monkeypatch.setattr(
        market_zones,
        "load_market_zones_from_zenodo",
        _recording_loader(zones, calls),
    )
    _log_zone_assignment_difference(
        SimpleNamespace(buses=nodes), cluster_zones, "TEST", source="Basic"
    )
    assert calls == [("TEST", "Basic")]


def test_island_min_share_default():
    from etrago.cluster.electrical import (
        ISLAND_MIN_SHARE,
        _island_rule_share,
    )

    assert ISLAND_MIN_SHARE == 0.25
    assert _island_rule_share({"island_rule_in_focus": True}, True) == 0.25
