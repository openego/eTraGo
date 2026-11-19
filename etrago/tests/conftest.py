"""Shared fixtures for the zone-aware clustering tests.

The grid itself is described in synthetic_grid.py.
"""

from types import SimpleNamespace

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

from .synthetic_grid import BUSES, LINES, ZONE_OF


@pytest.fixture
def fake_etrago():
    """Minimal stand-in for Etrago: only the args the clustering reads."""
    return SimpleNamespace(
        args={
            "network_clustering": {
                "method": {
                    "cpu_cores": 1,
                    "remove_stubs": False,
                    "n_init": 10,
                    "max_iter": 100,
                    "tol": 1e-6,
                    "random_state": 42,
                }
            },
            "export_results_path": None,
        }
    )


@pytest.fixture
def buses():
    df = pd.DataFrame.from_dict(
        BUSES, orient="index", columns=["x", "y", "weight"]
    )
    df.index.name = "bus_id"
    df["country"] = "DE"
    df["carrier"] = "AC"
    return df.drop(columns="weight")


@pytest.fixture
def weight():
    return pd.Series({bus: w for bus, (_, _, w) in BUSES.items()})


@pytest.fixture
def lines(buses):
    df = pd.DataFrame(LINES, columns=["bus0", "bus1", "s_nom"])
    df.index = [f"l{i}" for i in range(len(df))]
    # Euclidean length in degrees is enough for the Dijkstra assignment.
    df["length"] = (
        (
            buses.loc[df.bus0, ["x", "y"]].values
            - buses.loc[df.bus1, ["x", "y"]].values
        )
        ** 2
    ).sum(axis=1) ** 0.5
    return df


@pytest.fixture
def network(buses, lines):
    """Duck-typed network: exact_focus_kmedoids_clustering reads only
    .buses and the connection component."""
    return SimpleNamespace(buses=buses, lines=lines)


@pytest.fixture
def zones():
    """Two zone polygons in EPSG:4326, same columns as the shapefiles."""
    return gpd.GeoDataFrame(
        {"id": [1, 2]},
        geometry=[box(8.5, 53.5, 9.95, 55.0), box(9.95, 53.5, 11.5, 55.0)],
        crs="EPSG:4326",
    )


@pytest.fixture
def zone_table(buses):
    """Zone per bus for one configuration, as assign_zone_partitions()
    is planned to return it."""
    return pd.DataFrame({"TEST": pd.Series(ZONE_OF)}).loc[buses.index]
