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
Island threshold, partition clustering with islands, attaching
islands to the cluster they are wired to.
"""

import pandas as pd
import pytest

from .synthetic_grid import ZONE_OF

__copyright__ = "Europa-Universität Flensburg"
__license__ = "GNU Affero General Public License Version 3 (AGPL-3.0)"
__url__ = "https://github.com/openego/eTraGo/blob/main/LICENSE"
__author__ = "TomNoldin"


def zone_buses(buses, zone):
    return buses[[ZONE_OF[b] == zone for b in buses.index]]


MAIN_1 = pd.Index(["a0", "a1", "a2", "a3", "a4", "a5"])
ISLAND = pd.Index(["i0", "i1"])


def test_small_component_becomes_island(weight):
    from etrago.cluster.spatial import _split_islands

    # Zone 1 weighs 62, two clusters: mean 31, threshold
    # 0.5 * 31 = 15.5.
    kept, islands = _split_islands([MAIN_1, ISLAND], weight, 2, 0.5)
    assert [list(c) for c in kept] == [list(MAIN_1)]
    assert [list(c) for c in islands] == [list(ISLAND)]


def test_zero_share_keeps_every_component(weight):
    from etrago.cluster.spatial import _split_islands

    kept, islands = _split_islands([MAIN_1, ISLAND], weight, 2, 0.0)
    assert len(kept) == 2
    assert islands == []


def test_heaviest_component_is_always_kept(weight):
    from etrago.cluster.spatial import _split_islands

    kept, islands = _split_islands([MAIN_1, ISLAND], weight, 2, 100.0)
    assert [list(c) for c in kept] == [list(MAIN_1)]
    assert [list(c) for c in islands] == [list(ISLAND)]


def test_partition_with_island_rule_frees_the_cluster(
    fake_etrago, buses, lines, weight
):
    from etrago.cluster.spatial import _cluster_partition_kmedoids

    busmap, medoids, islands = _cluster_partition_kmedoids(
        fake_etrago,
        zone_buses(buses, 1),
        lines,
        weight,
        n_clusters=2,
        label_offset=0,
        partition_name="zone 1",
        island_min_share=0.5,
    )
    assert set(busmap.index) == set(MAIN_1)
    assert busmap.nunique() == 2
    assert [list(c) for c in islands] == [list(ISLAND)]


@pytest.fixture
def assigned():
    """Hand-made busmap: zone 1 in cluster 0, zone 2 split so that b3
    (wired to i1 with 500 MVA) and b4 (wired to i0 with 200 MVA) sit in
    different clusters."""
    busmap = pd.Series(
        {
            "a0": "0",
            "a1": "0",
            "a2": "0",
            "a3": "0",
            "a4": "0",
            "a5": "0",
            "b0": "1",
            "b1": "1",
            "b3": "1",
            "b2": "2",
            "b4": "2",
            "b5": "2",
        },
        name="cluster",
    )
    medoids = pd.Series({0: "a1", 1: "b0", 2: "b5"})
    return busmap, medoids


def partition_of():
    return pd.Series({bus: (zone,) for bus, zone in ZONE_OF.items()})


def test_island_goes_to_cluster_with_most_capacity(assigned, buses, lines):
    from etrago.cluster.spatial import _attach_islands

    busmap, medoids = assigned
    result = _attach_islands(
        busmap, [ISLAND], lines, buses, medoids, partition_of()
    )
    assert result["i0"] == result["i1"] == "1"


def test_capacity_tie_goes_to_smaller_label(assigned, buses, lines):
    from etrago.cluster.spatial import _attach_islands

    busmap, medoids = assigned
    tied = lines.copy()
    tied.loc[(tied.bus0 == "i0") & (tied.bus1 == "b4"), "s_nom"] = 500
    result = _attach_islands(
        busmap, [ISLAND], tied, buses, medoids, partition_of()
    )
    assert result["i0"] == "1"


def test_island_behind_island_is_attached_in_second_round(
    assigned, buses, lines
):
    from etrago.cluster.spatial import _attach_islands

    busmap, medoids = assigned
    extra_bus = pd.DataFrame(
        {"x": [9.9], "y": [54.5], "country": ["DE"], "carrier": ["AC"]},
        index=pd.Index(["j0"], name="bus_id"),
    )
    extra_line = pd.DataFrame(
        {"bus0": ["j0"], "bus1": ["i1"], "s_nom": [100], "length": [0.1]},
        index=["lj"],
    )
    keys = partition_of()
    keys["j0"] = (1,)
    result = _attach_islands(
        busmap,
        [pd.Index(["j0"]), ISLAND],
        pd.concat([lines, extra_line]),
        pd.concat([buses, extra_bus]),
        medoids,
        keys,
    )
    assert result["j0"] == result["i1"] == "1"


def test_isolated_bus_goes_to_nearest_medoid_of_own_partition(
    assigned, buses, lines
):
    from etrago.cluster.spatial import _attach_islands

    busmap, medoids = assigned
    # iso (10.5, 54.45) is closest to b5 (10.6, 54.3) -> cluster 2.
    result = _attach_islands(
        busmap, [pd.Index(["iso"])], lines, buses, medoids, partition_of()
    )
    assert result["iso"] == "2"


def test_attach_keeps_existing_assignment(assigned, buses, lines):
    from etrago.cluster.spatial import _attach_islands

    busmap, medoids = assigned
    result = _attach_islands(
        busmap,
        [ISLAND, pd.Index(["iso"])],
        lines,
        buses,
        medoids,
        partition_of(),
    )
    pd.testing.assert_series_equal(
        result.loc[busmap.index], busmap, check_names=False
    )
    assert set(result.index) == set(buses.index)


def test_islands_wired_only_among_themselves(assigned, buses, lines):
    """No round attaches k0 or k1 by line: k0 (first in the list) goes
    to the nearest medoid of zone 2, b5 -> cluster 2. k1 then follows
    its line to k0 in the next round, although its own nearest medoid
    is b0 (cluster 1)."""
    from etrago.cluster.spatial import _attach_islands

    busmap, medoids = assigned
    extra_buses = pd.DataFrame(
        {
            "x": [10.55, 10.25],
            "y": [54.5, 54.1],
            "country": ["DE", "DE"],
            "carrier": ["AC", "AC"],
        },
        index=pd.Index(["k0", "k1"], name="bus_id"),
    )
    extra_line = pd.DataFrame(
        {"bus0": ["k0"], "bus1": ["k1"], "s_nom": [100], "length": [0.5]},
        index=["lk"],
    )
    keys = partition_of()
    keys["k0"] = (2,)
    keys["k1"] = (2,)
    result = _attach_islands(
        busmap,
        [pd.Index(["k0"]), pd.Index(["k1"])],
        pd.concat([lines, extra_line]),
        pd.concat([buses, extra_buses]),
        medoids,
        keys,
    )
    assert result["k0"] == result["k1"] == "2"


def test_dc_capacity_is_taken_from_links():
    from etrago.cluster.spatial import _with_dc_capacity

    nan = float("nan")
    connections = pd.DataFrame(
        {
            "bus0": ["a0", "i0", "i1"],
            "bus1": ["a1", "b4", "b3"],
            "s_nom": [1000.0, nan, nan],
        },
        index=["l0", "DC_7", "DC_9"],
    )
    links = pd.DataFrame({"p_nom": [800.0, 50.0]}, index=["7", "8"])
    result = _with_dc_capacity(connections, links)
    assert result.loc["l0", "s_nom"] == 1000
    assert result.loc["DC_7", "s_nom"] == 800
    assert pd.isna(result.loc["DC_9", "s_nom"])
    assert pd.isna(connections.loc["DC_7", "s_nom"])


def test_island_follows_dc_capacity(assigned, buses, lines):
    """i1-b3 carries 500 MVA to cluster 1, i0-b4 200 MVA to cluster 2.
    A 1000 MW DC link i0-b5 tips the island to cluster 2; without its
    capacity the island would go to cluster 1."""
    from etrago.cluster.spatial import _attach_islands, _with_dc_capacity

    busmap, medoids = assigned
    dc_row = pd.DataFrame(
        {"bus0": ["i0"], "bus1": ["b5"], "s_nom": [float("nan")]},
        index=["DC_5"],
    )
    links = pd.DataFrame({"p_nom": [1000.0]}, index=["5"])
    connections = _with_dc_capacity(pd.concat([lines, dc_row]), links)
    result = _attach_islands(
        busmap, [ISLAND], connections, buses, medoids, partition_of()
    )
    assert result["i0"] == result["i1"] == "2"


def test_kept_components_fit_the_budget():
    """The threshold 0.5 * 99 / 2 = 24.75 keeps all three components,
    but only two fit a budget of 2: the lightest becomes an island."""
    from etrago.cluster.spatial import _split_islands

    components = [pd.Index(["x"]), pd.Index(["y"]), pd.Index(["z"])]
    weight = pd.Series({"x": 34, "y": 33, "z": 32})
    kept, islands = _split_islands(components, weight, 2, 0.5)
    assert [list(c) for c in kept] == [["x"], ["y"]]
    assert [list(c) for c in islands] == [["z"]]


def test_island_prefers_cluster_of_own_region(assigned, buses, lines):
    """Island rule in focus clustering: the island sits in the focus
    region together with cluster 2 (b2, b4, b5). Its 200 MVA to b4 win
    over 500 MVA to b3 in the outside cluster 1 when the own region is
    preferred."""
    from etrago.cluster.spatial import _attach_islands

    busmap, medoids = assigned
    focus = ["i0", "i1", "b2", "b4", "b5"]
    region_of = pd.Series(
        ["focus" if bus in focus else "outside" for bus in buses.index],
        index=buses.index,
    )
    preferred = _attach_islands(
        busmap,
        [ISLAND],
        lines,
        buses,
        medoids,
        region_of,
        prefer_own_partition=True,
    )
    assert preferred["i0"] == preferred["i1"] == "2"
    default = _attach_islands(
        busmap, [ISLAND], lines, buses, medoids, region_of
    )
    assert default["i0"] == "1"
