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
Tasks 7 to 9: zone-aware clustering end to end on the synthetic grid,
zone per cluster, market busmap from cluster zones.
"""

from types import SimpleNamespace

import networkx as nx
import pandas as pd
import pytest

from .synthetic_grid import ZONE_OF

__copyright__ = "Europa-Universität Flensburg"
__license__ = "GNU Affero General Public License Version 3 (AGPL-3.0)"
__url__ = "https://github.com/openego/eTraGo/blob/main/LICENSE"
__author__ = "TomNoldin"


@pytest.fixture
def clustered(fake_etrago, network, weight, zone_table):
    from etrago.cluster.spatial import zone_aware_kmedoids_clustering

    return zone_aware_kmedoids_clustering(
        fake_etrago,
        network,
        weight,
        n_clusters=4,
        zone_table=zone_table,
        island_min_share=0.5,
        label_offset=0,
    )


def test_budget_and_coverage(clustered, network):
    busmap, medoids, info = clustered
    assert busmap.nunique() == 4
    assert set(busmap.index) == set(network.buses.index)
    assert len(medoids) == 4


def test_each_zone_gets_its_share(clustered):
    busmap, _, info = clustered
    main = info[~info["island"]]
    per_zone = busmap[main.index].groupby(main["TEST"]).nunique().to_dict()
    assert per_zone == {1: 2, 2: 2}


def test_clusters_are_zone_pure_apart_from_islands(clustered):
    busmap, _, info = clustered
    main = info[~info["island"]]
    zones_per_cluster = main.groupby(busmap[main.index])["TEST"].nunique()
    assert (zones_per_cluster == 1).all()


def test_islands_follow_their_lines(clustered):
    busmap, _, info = clustered
    assert set(info.index[info["island"]]) == {"i0", "i1", "iso"}
    assert (
        ZONE_OF[busmap[busmap == busmap["i1"]].index.drop(["i0", "i1"])[0]]
        == 2
    )


def test_no_false_meshing(clustered, network):
    """Esterl et al. (2024): every cluster must be connected through
    its own lines; isolated buses are the only exception."""
    busmap, _, _ = clustered
    lines = network.lines
    for label, members in busmap.groupby(busmap):
        members = set(members.index) - {"iso"}
        graph = nx.Graph()
        graph.add_nodes_from(members)
        graph.add_edges_from(
            lines.loc[
                lines.bus0.isin(members) & lines.bus1.isin(members),
                ["bus0", "bus1"],
            ].itertuples(index=False, name=None)
        )
        assert nx.is_connected(graph), f"cluster {label} is not connected"


def test_reproducible(fake_etrago, network, weight, zone_table):
    from etrago.cluster.spatial import zone_aware_kmedoids_clustering

    runs = [
        zone_aware_kmedoids_clustering(
            fake_etrago,
            network,
            weight,
            n_clusters=4,
            zone_table=zone_table,
            island_min_share=0.5,
            label_offset=0,
        )[0]
        for _ in range(2)
    ]
    pd.testing.assert_series_equal(runs[0], runs[1])


def test_focus_budget(fake_etrago, network, weight, zone_table):
    from etrago.cluster.spatial import zone_aware_kmedoids_clustering

    focus = pd.Index(["a0", "a1", "a3", "a4"])
    busmap, _, info = zone_aware_kmedoids_clustering(
        fake_etrago,
        network,
        weight,
        n_clusters=5,
        zone_table=zone_table,
        focus_ids=focus,
        n_clusters_focus=1,
        island_min_share=0.5,
        label_offset=0,
    )
    assert busmap[focus].nunique() == 1
    assert busmap.nunique() == 5


def test_small_partition_splits_into_components(
    fake_etrago, buses, lines, weight, zone_table
):
    """A partition below the threshold becomes one island per connected
    component, so that its parts can follow different lines. p0 and p1
    form zone 3 (weight 2) without a line between them; attached as a
    whole they would end up in one disconnected cluster."""
    from etrago.cluster.spatial import zone_aware_kmedoids_clustering

    extra_buses = pd.DataFrame(
        {
            "x": [8.8, 10.8],
            "y": [54.0, 54.3],
            "country": ["DE", "DE"],
            "carrier": ["AC", "AC"],
        },
        index=pd.Index(["p0", "p1"], name="bus_id"),
    )
    extra_lines = pd.DataFrame(
        {
            "bus0": ["p0", "p1"],
            "bus1": ["a0", "b5"],
            "s_nom": [300, 300],
            "length": [0.2, 0.2],
        },
        index=["lp0", "lp1"],
    )
    network = SimpleNamespace(
        buses=pd.concat([buses, extra_buses]),
        lines=pd.concat([lines, extra_lines]),
    )
    zones = pd.concat(
        [zone_table, pd.DataFrame({"TEST": [3, 3]}, index=["p0", "p1"])]
    )
    busmap, _, info = zone_aware_kmedoids_clustering(
        fake_etrago,
        network,
        pd.concat([weight, pd.Series({"p0": 1, "p1": 1})]),
        n_clusters=4,
        zone_table=zones,
        island_min_share=0.5,
        label_offset=0,
    )
    assert busmap.nunique() == 4
    assert info.loc[["p0", "p1"], "island"].all()
    assert busmap["p0"] == busmap["a0"]
    assert busmap["p1"] == busmap["b5"]
    assert busmap["p0"] != busmap["p1"]


def test_zone_per_cluster(clustered, zone_table, weight):
    from etrago.cluster.spatial import cluster_zones_from_members

    busmap, _, _ = clustered
    cluster_zones = cluster_zones_from_members(busmap, zone_table, weight)
    assert list(cluster_zones.columns) == ["TEST"]
    assert set(cluster_zones.index) == set(busmap.unique())
    # The cluster that took the island is dominated by zone-2 weight.
    assert cluster_zones.loc[busmap["i1"], "TEST"] == 2


def test_zone_per_cluster_tie_goes_to_smaller_zone():
    """Equal summed weight in zones 2 and 1: the smaller zone id wins,
    whatever the order of the members."""
    from etrago.cluster.spatial import cluster_zones_from_members

    busmap = pd.Series({"x": "0", "y": "0", "z": "1"})
    zone_table = pd.DataFrame({"TEST": {"x": 2, "y": 1, "z": 3}})
    weight = pd.Series({"x": 5, "y": 5, "z": 1})
    cluster_zones = cluster_zones_from_members(busmap, zone_table, weight)
    assert cluster_zones["TEST"].to_dict() == {"0": 1, "1": 3}


def test_market_busmap_matches_point_in_polygon(zones):
    """If every cluster lies inside its zone, the new path must give the
    same labels as create_market_zone_busmap()."""
    from etrago.tools.market_zones import (
        assign_market_zones_to_bus_dataframe,
        create_market_zone_busmap_from_clusters,
    )

    nodes = pd.DataFrame(
        {
            "x": [9.2, 9.3, 10.4, 10.5, 12.0],
            "y": [54.1, 54.2, 54.1, 54.2, 55.5],
            "country": ["DE", "DE", "DE", "DE", "DK"],
            "carrier": "AC",
        },
        index=pd.Index(["10", "11", "12", "13", "DK0"], name="bus_id"),
    )
    cluster_zones = pd.DataFrame(
        {"TEST": [1, 1, 2, 2]}, index=["10", "11", "12", "13"]
    )
    expected = assign_market_zones_to_bus_dataframe(nodes, zones)["cluster"]

    net = SimpleNamespace(buses=nodes.copy())
    busmap, medoids = create_market_zone_busmap_from_clusters(
        net, cluster_zones, "TEST", zones=zones
    )
    assert busmap.to_dict() == expected.astype(str).to_dict()
    assert medoids.empty


def test_market_busmap_rejects_german_bus_without_zone():
    """A German node missing from cluster_zones must not silently become
    a market zone "DE"."""
    from etrago.tools.market_zones import (
        create_market_zone_busmap_from_clusters,
    )

    nodes = pd.DataFrame(
        {
            "x": [9.2, 10.4, 12.0],
            "y": [54.1, 54.1, 55.5],
            "country": ["DE", "DE", "DK"],
            "carrier": "AC",
        },
        index=pd.Index(["10", "11", "DK0"], name="bus_id"),
    )
    cluster_zones = pd.DataFrame({"TEST": [1]}, index=["10"])
    net = SimpleNamespace(buses=nodes.copy())
    with pytest.raises(ValueError, match="1 German buses have no zone"):
        create_market_zone_busmap_from_clusters(net, cluster_zones, "TEST")


def test_foreign_node_inside_zone_polygon_keeps_polygon_zone(zones):
    """As in create_market_zone_busmap(), a foreign node inside a zone
    polygon (like Luxembourg in J2) joins that zone."""
    from etrago.tools.market_zones import (
        assign_market_zones_to_bus_dataframe,
        create_market_zone_busmap_from_clusters,
    )

    nodes = pd.DataFrame(
        {
            "x": [9.2, 10.4, 9.5, 12.0],
            "y": [54.1, 54.1, 54.5, 55.5],
            "country": ["DE", "DE", "LU", "DK"],
            "carrier": "AC",
        },
        index=pd.Index(["10", "11", "LU0", "DK0"], name="bus_id"),
    )
    cluster_zones = pd.DataFrame({"TEST": [1, 2]}, index=["10", "11"])
    expected = assign_market_zones_to_bus_dataframe(nodes, zones)["cluster"]

    net = SimpleNamespace(buses=nodes.copy())
    busmap, _ = create_market_zone_busmap_from_clusters(
        net, cluster_zones, "TEST", zones=zones
    )
    assert busmap["LU0"] == busmap["10"]
    assert busmap.to_dict() == expected.astype(str).to_dict()
