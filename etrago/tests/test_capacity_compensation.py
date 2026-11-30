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
Tasks 13 to 16: interzonal capacity compensation (real border capacity
per zone pair in the market model).
"""

from types import SimpleNamespace
import logging

import numpy as np
import pandas as pd
import pytest

__copyright__ = "Europa-Universität Flensburg"
__license__ = "GNU Affero General Public License Version 3 (AGPL-3.0)"
__url__ = "https://github.com/openego/eTraGo/blob/main/LICENSE"
__author__ = "TomNoldin"


# Original-grid buses a-e are German, x is foreign (not in the zone
# table).
ZONE_TABLE = pd.DataFrame(
    {"DE4": [1, 1, 2, 3, 2], "DE2": [1, 1, 1, 2, 2]},
    index=["a", "b", "c", "d", "e"],
)
ORIG_LINES = pd.DataFrame(
    {
        "bus0": ["a", "b", "d", "c", "a", "b", "e"],
        "bus1": ["b", "c", "c", "e", "x", "d", "a"],
        "s_nom": [100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 50.0],
        "carrier": ["AC", "AC", "AC", "AC", "AC", "DC", "AC"],
    },
    index=["L1", "L2", "L3", "L4", "L5", "L6", "L7"],
)


def _as_dict(real):
    return {
        (row.config, row.zone0, row.zone1): row.s_nom
        for row in real.itertuples()
    }


# Task 13: real_border_capacity()


def test_real_border_capacity_per_config():
    from etrago.tools.market_zones import real_border_capacity

    real = real_border_capacity(ORIG_LINES, ZONE_TABLE)

    assert list(real.columns) == ["config", "zone0", "zone1", "s_nom"]
    assert _as_dict(real) == {
        ("DE4", 1, 2): 250.0,  # L2 + L7
        ("DE4", 2, 3): 300.0,  # L3, stored as zone0 < zone1
        ("DE2", 1, 2): 750.0,  # L3 + L4 + L7
    }


def test_real_border_capacity_ignores_foreign_and_dc():
    from etrago.tools.market_zones import real_border_capacity

    real = real_border_capacity(ORIG_LINES, ZONE_TABLE)

    # L5 ends abroad, L6 is DC: neither counts, whatever the zones.
    assert real.s_nom.sum() == 250.0 + 300.0 + 750.0


# Task 14: _market_bus_zones()


def test_market_bus_zones():
    from etrago.execute.market_optimization import _market_bus_zones

    busmap = pd.Series({"a": "0", "b": "0", "c": "1", "f": "9"})
    cluster_zones = pd.DataFrame({"DE4": [1, 1, 2]}, index=["a", "b", "c"])

    zones = _market_bus_zones(busmap, cluster_zones, "DE4")

    assert zones.to_dict() == {"0": 1, "1": 2}


def test_market_bus_zones_rejects_mixed_market_bus():
    from etrago.execute.market_optimization import _market_bus_zones

    busmap = pd.Series({"a": "0", "b": "0"})
    cluster_zones = pd.DataFrame({"DE4": [1, 2]}, index=["a", "b"])

    with pytest.raises(ValueError, match="more than one zone"):
        _market_bus_zones(busmap, cluster_zones, "DE4")


# Task 15: compensate_interzonal_capacity()


def _links():
    return pd.DataFrame(
        {
            "bus0": ["0", "2", "1", "0", "1"],
            "bus1": ["1", "1", "F", "2", "0"],
            "p_nom": [100.0, 50.0, 300.0, 10.0, 25.0],
            "p_nom_min": [100.0, 0.0, 300.0, 10.0, 25.0],
            "p_nom_max": [np.inf, 80.0, np.inf, np.inf, np.inf],
        },
        index=["t_1", "t_2", "t_3", "t_4", "t_5"],
    )


ZONE_OF_BUS = pd.Series({"0": 1, "1": 2, "2": 3})


def test_compensation_scales_links_to_real_capacity():
    from etrago.execute.market_optimization import (
        compensate_interzonal_capacity,
    )

    net = SimpleNamespace(links=_links())
    real = pd.Series({(1, 2): 250.0, (2, 3): 25.0})
    names = pd.Index(["t_1", "t_2", "t_3", "t_5"])  # t_4 is no transshipment

    table = compensate_interzonal_capacity(net, names, ZONE_OF_BUS, real)

    links = net.links
    # Pair (1, 2): t_1 + t_5 = 125 in the model, 250 real -> factor 2.
    assert links.loc["t_1", ["p_nom", "p_nom_min"]].tolist() == [200.0, 200.0]
    assert links.loc["t_5", "p_nom"] == 50.0
    assert np.isinf(links.loc["t_1", "p_nom_max"])
    # Pair (2, 3): 50 in the model, 25 real -> factor 0.5.
    assert links.loc["t_2", ["p_nom", "p_nom_min", "p_nom_max"]].tolist() == [
        25.0,
        0.0,
        40.0,
    ]
    # Foreign link and link outside the names stay as they were.
    assert links.loc["t_3", "p_nom"] == 300.0
    assert links.loc["t_4", "p_nom"] == 10.0
    assert table.loc[(1, 2)].tolist() == [125.0, 250.0, 2.0]
    assert table.loc[(2, 3)].tolist() == [50.0, 25.0, 0.5]
    assert list(table.columns) == ["model", "real", "factor"]


def test_compensation_warns_about_pair_without_link(caplog):
    from etrago.execute.market_optimization import (
        compensate_interzonal_capacity,
    )

    net = SimpleNamespace(links=_links())
    real = pd.Series({(1, 2): 250.0, (2, 3): 25.0, (1, 3): 40.0})
    names = pd.Index(["t_1", "t_2", "t_5"])

    with caplog.at_level(logging.WARNING):
        compensate_interzonal_capacity(net, names, ZONE_OF_BUS, real)

    assert "(1, 3)" in caplog.text and "40" in caplog.text
    assert net.links.loc["t_4", "p_nom"] == 10.0


def test_compensation_keeps_link_without_real_capacity(caplog):
    from etrago.execute.market_optimization import (
        compensate_interzonal_capacity,
    )

    net = SimpleNamespace(links=_links())
    real = pd.Series({(1, 2): 250.0})
    names = pd.Index(["t_1", "t_4", "t_5"])  # t_4 joins zones 1 and 3

    with caplog.at_level(logging.WARNING):
        table = compensate_interzonal_capacity(net, names, ZONE_OF_BUS, real)

    assert net.links.loc["t_4", "p_nom"] == 10.0
    assert "(1, 3)" in caplog.text
    assert (1, 3) not in table.index


# Task 16: _apply_capacity_compensation() (wiring in build_market_model)


def _fake_self(settings, real=None):
    fake = SimpleNamespace(
        args={"method": {"market_optimization": settings}},
        cluster_market_zones=pd.DataFrame(
            {"DE4": [1, 2, 3]}, index=["n0", "n1", "n2"]
        ),
    )
    if real is not None:
        fake.real_border_capacity = real
    return fake


BUSMAP = pd.Series({"n0": "0", "n1": "1", "n2": "2"})
REAL = pd.DataFrame(
    {
        "config": ["DE4", "DE4", "DE2"],
        "zone0": [1, 2, 1],
        "zone1": [2, 3, 2],
        "s_nom": [250.0, 25.0, 999.0],
    }
)


def test_wiring_off_by_default():
    from etrago.execute.market_optimization import (
        _apply_capacity_compensation,
    )

    fake = _fake_self({"market_zones": "DE4"}, REAL)
    net = SimpleNamespace(links=_links())

    result = _apply_capacity_compensation(
        fake, net, BUSMAP, pd.Index(["t_1", "t_5"]), True
    )

    assert result is None
    assert net.links.equals(_links())


def test_wiring_needs_cluster_zones():
    from etrago.execute.market_optimization import (
        _apply_capacity_compensation,
    )

    settings = {"market_zones": "DE4", "interzonal_capacity_compensation": 1}
    fake = _fake_self(settings, REAL)
    net = SimpleNamespace(links=_links())

    with pytest.raises(ValueError, match="interzonal_capacity_compensation"):
        _apply_capacity_compensation(
            fake, net, BUSMAP, pd.Index(["t_1"]), False
        )


def test_wiring_needs_real_border_capacity():
    from etrago.execute.market_optimization import (
        _apply_capacity_compensation,
    )

    settings = {"market_zones": "DE4", "interzonal_capacity_compensation": 1}
    fake = _fake_self(settings)  # no real_border_capacity
    net = SimpleNamespace(links=_links())

    with pytest.raises(ValueError, match="real_border_capacity"):
        _apply_capacity_compensation(
            fake, net, BUSMAP, pd.Index(["t_1"]), True
        )


def test_wiring_uses_config_of_market_zones():
    from etrago.execute.market_optimization import (
        _apply_capacity_compensation,
    )

    settings = {
        "market_zones": "DE4",
        "interzonal_capacity_compensation": True,
    }
    fake = _fake_self(settings, REAL)
    net = SimpleNamespace(links=_links())

    table = _apply_capacity_compensation(
        fake, net, BUSMAP, pd.Index(["t_1", "t_2", "t_5"]), True
    )

    # DE4 rows only: (1, 2) -> 250 and (2, 3) -> 25, the DE2 row is
    # ignored.
    assert net.links.loc["t_1", "p_nom"] == 200.0
    assert net.links.loc["t_2", "p_nom"] == 25.0
    assert table["real"].sum() == 275.0


def test_wiring_skips_status_quo(caplog):
    from etrago.execute.market_optimization import (
        _apply_capacity_compensation,
    )

    settings = {
        "market_zones": "status_quo",
        "interzonal_capacity_compensation": True,
    }
    fake = _fake_self(settings, REAL)
    net = SimpleNamespace(links=_links())

    with caplog.at_level(
        logging.INFO, logger="etrago.execute.market_optimization"
    ):
        result = _apply_capacity_compensation(
            fake, net, BUSMAP, pd.Index(["t_1"]), False
        )

    assert result is None
    assert net.links.equals(_links())
    assert "status_quo" in caplog.text
