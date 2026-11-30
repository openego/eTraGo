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
Characterisation tests: pin the behaviour of the existing team code
at 47e04aac before anything is changed. They must pass unchanged
after every task of the zone-aware clustering plan.
"""

import pandas as pd
import pytest

from etrago.cluster.spatial import (
    _allocate_component_clusters,
    _cluster_partition_kmedoids,
    exact_focus_kmedoids_clustering,
)
from etrago.tools.market_zones import assign_market_zones_to_bus_dataframe

from .synthetic_grid import ZONE_OF

__copyright__ = "Europa-Universität Flensburg"
__license__ = "GNU Affero General Public License Version 3 (AGPL-3.0)"
__url__ = "https://github.com/openego/eTraGo/blob/main/LICENSE"
__author__ = "TomNoldin"


def zone_buses(buses, zone):
    return buses[[ZONE_OF[b] == zone for b in buses.index]]


def test_allocation_matches_budget_and_gives_each_component_one(weight):
    components = [pd.Index(["a0", "a1", "a2", "a3"]), pd.Index(["i0"])]
    allocation = _allocate_component_clusters(components, weight, 3)
    assert allocation == [2, 1]


def test_allocation_fails_when_budget_below_component_count(weight):
    components = [pd.Index(["a0"]), pd.Index(["i0"]), pd.Index(["iso"])]
    with pytest.raises(ValueError, match="disconnected components"):
        _allocate_component_clusters(components, weight, 2)


def test_island_consumes_a_cluster_today(fake_etrago, buses, lines, weight):
    """Nebenbefund of the plan: every component gets at least one
    cluster, so the island {i0, i1} takes one of two zone-1 clusters."""
    busmap, _ = _cluster_partition_kmedoids(
        fake_etrago,
        zone_buses(buses, 1),
        lines,
        weight,
        n_clusters=2,
        label_offset=100,
        partition_name="zone 1",
    )
    assert busmap.nunique() == 2
    assert busmap["i0"] == busmap["i1"]
    assert set(busmap[busmap == busmap["i0"]].index) == {"i0", "i1"}


def test_partition_labels_start_at_offset(fake_etrago, buses, lines, weight):
    busmap, medoids = _cluster_partition_kmedoids(
        fake_etrago,
        zone_buses(buses, 2),
        lines,
        weight,
        n_clusters=3,
        label_offset=100,
        partition_name="zone 2",
    )
    assert sorted(busmap.unique(), key=int) == ["100", "101", "102"]
    assert sorted(medoids.index) == [100, 101, 102]


def test_partition_clustering_is_reproducible(
    fake_etrago, buses, lines, weight
):
    runs = [
        _cluster_partition_kmedoids(
            fake_etrago,
            zone_buses(buses, 2),
            lines,
            weight,
            n_clusters=3,
            label_offset=0,
            partition_name="zone 2",
        )[0]
        for _ in range(2)
    ]
    pd.testing.assert_series_equal(runs[0], runs[1])


def test_exact_focus_clustering_with_zone_1_as_focus(
    fake_etrago, network, weight, monkeypatch
):
    """The focus lookup needs the database; replace it with zone 1."""
    import etrago.cluster.spatial as spatial

    monkeypatch.setattr(
        spatial,
        "buses_inside_focus_region",
        lambda etrago, net, region: net.buses.index[
            [ZONE_OF[b] == 1 for b in net.buses.index]
        ],
    )
    monkeypatch.setattr(
        spatial, "_first_free_numeric_cluster_label", lambda etrago: 0
    )
    busmap, _ = exact_focus_kmedoids_clustering(
        fake_etrago,
        network,
        weight,
        n_clusters=5,
        focus_region="unused",
        n_clusters_focus=2,
    )
    assert busmap.nunique() == 5
    assert set(busmap.index) == set(network.buses.index)


def test_point_in_polygon_assignment(buses, zones):
    geo = assign_market_zones_to_bus_dataframe(buses, zones)
    assert geo["id"].astype(int).to_dict() == ZONE_OF
    assert set(geo["marketzone"]) == {"Zone_1", "Zone_2"}
    assert (geo["cluster"] == geo["id"].astype(int) - 1).all()
