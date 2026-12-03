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
Zone per original bus and partition keys.
"""

import pandas as pd

from .synthetic_grid import ZONE_OF

__copyright__ = "Europa-Universität Flensburg"
__license__ = "GNU Affero General Public License Version 3 (AGPL-3.0)"
__url__ = "https://github.com/openego/eTraGo/blob/main/LICENSE"
__author__ = "TomNoldin"


def test_zone_per_german_bus(buses, zones):
    from etrago.tools.market_zones import assign_zone_partitions

    foreign = pd.DataFrame(
        {"x": [12.0], "y": [55.5], "country": ["DK"], "carrier": ["AC"]},
        index=pd.Index(["dk0"], name="bus_id"),
    )
    table = assign_zone_partitions(
        pd.concat([buses, foreign]), ["TEST"], zones_by_config={"TEST": zones}
    )
    assert list(table.columns) == ["TEST"]
    assert "dk0" not in table.index
    assert table["TEST"].to_dict() == ZONE_OF


def test_zones_are_loaded_through_the_module(buses, zones, monkeypatch):
    """A caller may redirect
    market_zones.load_market_zones_from_zenodo, e.g. to reconstructed
    shapefiles; assign_zone_partitions() must use the redirect."""
    import etrago.tools.market_zones as market_zones

    calls = []

    def fake_loader(config, source="Reconstructed"):
        calls.append(config)
        return zones

    monkeypatch.setattr(
        market_zones, "load_market_zones_from_zenodo", fake_loader
    )
    table = market_zones.assign_zone_partitions(buses, ["DE2", "DE5"])
    assert calls == ["DE2", "DE5"]
    assert list(table.columns) == ["DE2", "DE5"]


def test_partition_key_without_focus(zone_table):
    from etrago.cluster.spatial import partition_keys

    keys = partition_keys(zone_table)
    assert keys["a0"] == (1,)
    assert keys["b0"] == (2,)


def test_partition_key_with_focus(zone_table):
    from etrago.cluster.spatial import partition_keys

    keys = partition_keys(zone_table, focus_ids=pd.Index(["a0", "a1"]))
    assert keys["a0"] == (1, True)
    assert keys["a2"] == (1, False)
    assert keys["b0"] == (2, False)
    assert keys.nunique() == 3


def test_overlapping_parts_of_one_zone_are_merged(buses):
    from shapely.geometry import box
    import geopandas as gpd

    from etrago.tools.market_zones import assign_zone_partitions

    zones = gpd.GeoDataFrame(
        {"id": [1, 1, 2]},
        geometry=[
            box(8.5, 53.5, 9.95, 55.0),
            box(9.3, 53.5, 9.95, 55.0),
            box(9.95, 53.5, 11.5, 55.0),
        ],
        crs="EPSG:4326",
    )
    table = assign_zone_partitions(buses, ["TEST"], {"TEST": zones})
    assert table["TEST"].to_dict() == ZONE_OF


def test_bus_in_two_zones_is_rejected(buses):
    from shapely.geometry import box
    import geopandas as gpd
    import pytest

    from etrago.tools.market_zones import assign_zone_partitions

    # b0 (10.2, 54.0) lies inside both polygons.
    zones = gpd.GeoDataFrame(
        {"id": [1, 2]},
        geometry=[box(8.5, 53.5, 10.3, 55.0), box(9.95, 53.5, 11.5, 55.0)],
        crs="EPSG:4326",
    )
    with pytest.raises(ValueError, match="more than one market zone"):
        assign_zone_partitions(buses, ["TEST"], {"TEST": zones})
