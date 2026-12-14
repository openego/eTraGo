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
Tests for the input and result checks of zone-aware clustering and
for the zone log of the market stage.
"""

from types import SimpleNamespace
import inspect
import logging

from shapely.geometry import box
import geopandas as gpd
import pandas as pd
import pytest

__copyright__ = "Europa-Universität Flensburg"
__license__ = "GNU Affero General Public License Version 3 (AGPL-3.0)"
__url__ = "https://github.com/openego/eTraGo/blob/main/LICENSE"
__author__ = "TomNoldin"


@pytest.fixture
def overlapping_zone():
    """One zone made of two overlapping polygon parts."""
    return gpd.GeoDataFrame(
        {"id": [1, 1]},
        geometry=[box(9.0, 54.0, 10.0, 55.0), box(9.5, 54.0, 10.5, 55.0)],
        crs="EPSG:4326",
    )


@pytest.fixture
def node_in_overlap():
    return SimpleNamespace(
        buses=pd.DataFrame(
            {"x": [9.7], "y": [54.5], "country": ["DE"], "carrier": "AC"},
            index=pd.Index(["10"], name="bus_id"),
        )
    )


def test_log_difference_handles_overlapping_parts(
    overlapping_zone, node_in_overlap, caplog
):
    from etrago.execute.market_optimization import (
        _log_zone_assignment_difference,
    )

    cluster_zones = pd.DataFrame({"TEST": [1]}, index=["10"])
    with caplog.at_level(logging.INFO):
        _log_zone_assignment_difference(
            node_in_overlap, cluster_zones, "TEST", zones=overlapping_zone
        )
    assert "0 of 1 German nodes" in caplog.text


def test_log_difference_uses_given_zones(
    overlapping_zone, node_in_overlap, monkeypatch
):
    from etrago.execute.market_optimization import (
        _log_zone_assignment_difference,
    )
    import etrago.tools.market_zones as market_zones

    def no_loading(config, source="Reconstructed"):
        raise AssertionError("zones were loaded again")

    monkeypatch.setattr(
        market_zones, "load_market_zones_from_zenodo", no_loading
    )
    cluster_zones = pd.DataFrame({"TEST": [1]}, index=["10"])
    _log_zone_assignment_difference(
        node_in_overlap, cluster_zones, "TEST", zones=overlapping_zone
    )


def test_island_rule_leaving_too_few_buses_fails_clearly():
    from etrago.cluster.spatial import _cluster_partition_kmedoids

    buses = pd.DataFrame(
        {"x": [9.0, 9.1, 10.0], "y": [54.0, 54.0, 55.0]},
        index=pd.Index(["a", "b", "c"]),
    )
    connections = pd.DataFrame({"bus0": ["a"], "bus1": ["b"]})
    weight = pd.Series({"a": 100, "b": 100, "c": 1})
    with pytest.raises(ValueError, match="after the island rule"):
        _cluster_partition_kmedoids(
            None,
            buses,
            connections,
            weight,
            3,
            0,
            "TEST",
            island_min_share=0.25,
        )


def test_zone_without_cluster_fails():
    from etrago.cluster.spatial import check_zones_have_clusters

    zone_table = pd.DataFrame(
        {"DE2": [1, 1, 2], "DE3": [1, 2, 3]}, index=["a", "b", "c"]
    )
    cluster_zones = pd.DataFrame({"DE2": [1, 2], "DE3": [1, 2]})
    with pytest.raises(ValueError, match=r"\[3\] of DE3"):
        check_zones_have_clusters(cluster_zones, zone_table)


def test_every_zone_with_cluster_passes():
    from etrago.cluster.spatial import check_zones_have_clusters

    zone_table = pd.DataFrame({"DE2": [1, 1, 2]}, index=["a", "b", "c"])
    cluster_zones = pd.DataFrame({"DE2": [1, 2, 2]})
    assert check_zones_have_clusters(cluster_zones, zone_table) is None


@pytest.mark.parametrize("value", [None, -0.1, "0.25", True])
def test_invalid_island_min_share_is_rejected(value):
    from etrago.cluster.electrical import _island_min_share

    with pytest.raises(ValueError, match="island_min_share"):
        _island_min_share({"island_min_share": value})


def test_island_min_share_from_settings():
    from etrago.cluster.electrical import ISLAND_MIN_SHARE, _island_min_share

    assert _island_min_share({}) == ISLAND_MIN_SHARE
    assert _island_min_share({"island_min_share": 0}) == 0


def test_one_default_for_island_min_share():
    from etrago.cluster.electrical import ISLAND_MIN_SHARE
    from etrago.cluster.spatial import (
        ISLAND_MIN_SHARE as SPATIAL_DEFAULT,
        zone_aware_kmedoids_clustering,
    )

    default = (
        inspect.signature(zone_aware_kmedoids_clustering)
        .parameters["island_min_share"]
        .default
    )
    assert ISLAND_MIN_SHARE == SPATIAL_DEFAULT == default == 0.25
