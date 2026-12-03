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
