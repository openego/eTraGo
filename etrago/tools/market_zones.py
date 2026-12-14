#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun 10 11:11:44 2026

@author: Mohsen Mansouri
"""

# -*- coding: utf-8 -*-

from pathlib import Path
from urllib.request import urlretrieve
import hashlib
import logging

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

logger = logging.getLogger(__name__)

ZENODO_MARKET_ZONE_RECORD = "https://zenodo.org/records/14833526/files"

MARKET_ZONE_SHAPEFILES = {
    "DE2": {
        "base": "BZR_config_2_DE2",
        "md5": {
            ".dbf": "078993bc32af1695da0b221b337b15f6",
            ".prj": "c742bee3d4edfc2948a2ad08de1790a5",
            ".shp": "95283edee5b17e9b1a4c4d5ef54f1043",
            ".shx": "b5f52663ac6c905e8ff529f09d8c74db",
        },
    },
    "DE3": {
        "base": "BZR_config_12_DE3",
        "md5": {
            ".dbf": "2d16f00cdf277d4bfb616fa8544dedeb",
            ".prj": "c742bee3d4edfc2948a2ad08de1790a5",
            ".shp": "61a74508d5912859db2251de7fc94070",
            ".shx": "45609c8e76b0313884fe19d03f3c14a9",
        },
    },
    "DE4": {
        "base": "BZR_config_13_DE4",
        "md5": {
            ".dbf": "0e10162d94e445b1a66df2bfff937e75",
            ".prj": "c742bee3d4edfc2948a2ad08de1790a5",
            ".shp": "69020b6ecfa73ca27d2340909a27358d",
            ".shx": "b09d076bd243943076cbcfe80e5b5885",
        },
    },
    "DE5": {
        "base": "BZR_config_14_DE5",
        "md5": {
            ".dbf": "e8dbcb76ff1c774c96d24e5cd9bb45b2",
            ".prj": "c742bee3d4edfc2948a2ad08de1790a5",
            ".shp": "8608842d2f785ccac70215c4338e6d5b",
            ".shx": "005524edb5e03d339b5b992c75e2a960",
        },
    },
}


def _market_zone_cache_dir():
    """
    Package-relative cache directory:
    etrago/data/shapes_biddingzones
    """
    return Path(__file__).resolve().parents[1] / "data" / "shapes_biddingzones"


def _md5sum(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def download_market_zone_shapefile(market_zones):
    """
    Download the required shapefile components from Zenodo and return the .shp path.
    """
    if market_zones not in MARKET_ZONE_SHAPEFILES:
        raise ValueError(
            "Invalid market_zones setting. "
            "Allowed values are: 'DE2', 'DE3', 'DE4', 'DE5'."
        )

    cache_dir = _market_zone_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)

    info = MARKET_ZONE_SHAPEFILES[market_zones]
    base = info["base"]

    for ext, expected_md5 in info["md5"].items():
        filename = f"{base}{ext}"
        target = cache_dir / filename
        url = f"{ZENODO_MARKET_ZONE_RECORD}/{filename}?download=1"

        needs_download = True

        if target.exists():
            if _md5sum(target) == expected_md5:
                needs_download = False
            else:
                logger.warning(
                    "MD5 mismatch for %s. Re-downloading from Zenodo.",
                    target,
                )

        if needs_download:
            logger.info("Downloading %s from Zenodo.", filename)
            urlretrieve(url, target)

            actual_md5 = _md5sum(target)
            if actual_md5 != expected_md5:
                raise RuntimeError(
                    f"MD5 check failed for {filename}. "
                    f"Expected {expected_md5}, got {actual_md5}."
                )

    return cache_dir / f"{base}.shp"


# Reconstructed zone files (T. Noldin, 11.11.2026): whole ding0 MV grid
# districts following their eGon2035 110 kV bus, zones numbered as in ACER
# Decision 11/2022 (J1 = 1, ..., J5 = 5). One GeoPackage per configuration.
RECONSTRUCTED_MARKET_ZONE_URL = (
    "https://cloud.fossilexit.net/s/CgggMcBSM4GsaxK/download"
    "?path=/20261112_BZR_configs_reconstructed&files={filename}"
)

RECONSTRUCTED_MARKET_ZONE_FILES = {
    "DE2": {
        "file": "BZR_config_2_DE2_rekonstruiert_20261111.gpkg",
        "md5": "9ea2a670903166c55dbb821adf28a3d0",
    },
    "DE3": {
        "file": "BZR_config_12_DE3_rekonstruiert_20261111.gpkg",
        "md5": "54a01a946d71908ba1857a4f5f70cd3d",
    },
    "DE4": {
        "file": "BZR_config_13_DE4_rekonstruiert_20261111.gpkg",
        "md5": "49ca5e3c4d8da020faa91ba7ef74d955",
    },
    "DE5": {
        "file": "BZR_config_14_DE5_rekonstruiert_20261111.gpkg",
        "md5": "67806fec745fbeafec6871efc627b59c",
    },
}

MARKET_ZONE_SOURCES = ("Basic", "Reconstructed")


def download_reconstructed_market_zone_file(market_zones):
    """
    Download the reconstructed GeoPackage of one configuration (MD5-checked)
    into etrago/data/shapes_biddingzones and return its path.
    """
    if market_zones not in RECONSTRUCTED_MARKET_ZONE_FILES:
        raise ValueError(
            "Invalid market_zones setting. "
            "Allowed values are: 'DE2', 'DE3', 'DE4', 'DE5'."
        )

    cache_dir = _market_zone_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)

    info = RECONSTRUCTED_MARKET_ZONE_FILES[market_zones]
    target = cache_dir / info["file"]

    if target.exists() and _md5sum(target) == info["md5"]:
        return target

    if target.exists():
        logger.warning("MD5 mismatch for %s. Downloading it again.", target)
    logger.info("Downloading %s.", info["file"])
    urlretrieve(
        RECONSTRUCTED_MARKET_ZONE_URL.format(filename=info["file"]), target
    )

    actual_md5 = _md5sum(target)
    if actual_md5 != info["md5"]:
        raise RuntimeError(
            f"MD5 check failed for {info['file']}. "
            f"Expected {info['md5']}, got {actual_md5}."
        )

    return target


def load_market_zones_from_zenodo(market_zones, source="Reconstructed"):
    """
    Load market-zone geometries for DE2, DE3, DE4 or DE5.

    source (case-insensitive): "Reconstructed" (default; GeoPackages of the
    reconstructed ACER zones, zones numbered J1 = 1, ...) or "Basic"
    (shapefiles of Zenodo record 14833526, used up to the 16.11.2026 round).
    """
    source = {s.lower(): s for s in MARKET_ZONE_SOURCES}.get(
        str(source).lower(), source
    )
    if source not in MARKET_ZONE_SOURCES:
        raise ValueError(
            "market_zone_shapes must be 'Basic' or 'Reconstructed', "
            f"found {source!r}"
        )

    if source == "Reconstructed":
        path = download_reconstructed_market_zone_file(market_zones)
    else:
        path = download_market_zone_shapefile(market_zones)

    logger.info(
        "Market zones %s from %s (source %s, md5 %s)",
        market_zones,
        path.name,
        source,
        _md5sum(path),
    )

    zones = gpd.read_file(path).to_crs(epsg=4326)
    zones["id"] = zones["id"].astype(int)
    zones = zones.explode(index_parts=False).reset_index(drop=True)

    return zones


def assign_market_zones_to_bus_dataframe(buses, zones):
    """
    Assign market-zone IDs to a bus DataFrame.

    Returns a GeoDataFrame with:
    - id
    - marketzone
    - cluster
    """
    geometry = [Point(xy) for xy in zip(buses["x"].values, buses["y"].values)]

    geo_buses = gpd.GeoDataFrame(
        buses.copy(),
        geometry=geometry,
        crs="EPSG:4326",
    )

    geo_buses = gpd.sjoin(
        geo_buses,
        zones[["geometry", "id"]],
        how="left",
        predicate="within",
    )

    # Assign nearest zone to German buses that are not inside a zone polygon.
    buses_no_zone = geo_buses[
        (geo_buses["country"] == "DE") & (geo_buses["id"].isna())
    ]

    if not buses_no_zone.empty:
        zones_projected = zones.to_crs(epsg=3035)
        buses_projected = geo_buses.to_crs(epsg=3035)

        for idx in buses_no_zone.index:
            distances = zones_projected.geometry.distance(
                buses_projected.loc[idx].geometry
            )
            nearest_zone_idx = distances.idxmin()
            geo_buses.at[idx, "id"] = zones.loc[nearest_zone_idx, "id"]

    def assign_zone(row):
        if pd.notnull(row["id"]):
            return f"Zone_{int(row['id'])}"
        return row["country"]

    geo_buses["marketzone"] = geo_buses.apply(assign_zone, axis=1)
    geo_buses["cluster"] = geo_buses.groupby("marketzone").ngroup()

    return geo_buses


def create_market_zone_busmap(net, market_zones, source="Reconstructed"):
    """
    Use inside build_market_model().

    Adds cluster column to net.buses and returns:
    - busmap
    - medoid_idx
    """
    zones = load_market_zones_from_zenodo(market_zones, source=source)
    geo_buses = assign_market_zones_to_bus_dataframe(net.buses, zones)

    net.buses["cluster"] = geo_buses["cluster"].reindex(net.buses.index)

    busmap = pd.Series(
        net.buses.cluster.astype(int).astype(str),
        net.buses.index,
    )

    medoid_idx = pd.Series(dtype=str)

    return busmap, medoid_idx


def market_zone_source(args):
    """Return the configured source of the market-zone files.

    Same lookup and default as in build_market_model(), so that
    zone-aware clustering and the market stage use the same zones.

    Parameters
    ----------
    args : dict
        eTraGo settings.

    Returns
    -------
    str
        market_zone_shapes, "Basic" if not set.
    """
    return args["method"]["market_optimization"].get(
        "market_zone_shapes", "Basic"
    )


def create_market_zone_busmap_from_clusters(
    net, cluster_zones, config, zones=None, source="Reconstructed"
):
    """Create the market-zone busmap from the zones of the clusters.

    Like create_market_zone_busmap(), but German buses take their zone
    from cluster_zones[config] instead of a point-in-polygon test.
    Foreign buses keep the point-in-polygon zone of the old path (a
    foreign bus inside a zone polygon joins that zone, otherwise its
    country). Labels follow the same rule: "Zone_<id>" or country, then
    groupby("marketzone").ngroup().

    Parameters
    ----------
    net : pypsa.Network
        Network to be clustered to market zones.
    cluster_zones : pandas.DataFrame
        Zone id per cluster bus and configuration.
    config : str
        Zone configuration, e.g. "DE5".
    zones : geopandas.GeoDataFrame, optional
        Zone polygons; by default loaded via
        load_market_zones_from_zenodo(config, source=source).
    source : str, optional
        Source of the zone files, see load_market_zones_from_zenodo().

    Returns
    -------
    busmap : pandas.Series
        Market bus per bus.
    medoid_idx : pandas.Series
        Empty series, as in create_market_zone_busmap().
    """
    german = net.buses["country"] == "DE"
    zone_id = cluster_zones[config].reindex(net.buses.index).astype(float)
    zone_id = zone_id.where(german)

    missing = net.buses.index[german & zone_id.isna()]
    if not missing.empty:
        raise ValueError(
            f"{len(missing)} German buses have no zone for {config} in "
            f"cluster_zones, e.g. {list(missing[:5])}."
        )

    foreign = net.buses[~german]
    if not foreign.empty:
        if zones is None:
            zones = load_market_zones_from_zenodo(config, source=source)
        geo_foreign = assign_market_zones_to_bus_dataframe(foreign, zones)
        foreign_ids = geo_foreign["id"]
        foreign_ids = foreign_ids[~foreign_ids.index.duplicated()]
        zone_id[foreign.index] = foreign_ids.reindex(foreign.index)

    marketzone = pd.Series(
        [
            f"Zone_{int(zone)}" if pd.notnull(zone) else country
            for zone, country in zip(zone_id, net.buses["country"])
        ],
        index=net.buses.index,
    )
    net.buses["cluster"] = marketzone.groupby(marketzone).ngroup()

    busmap = pd.Series(
        net.buses.cluster.astype(int).astype(str),
        net.buses.index,
    )

    medoid_idx = pd.Series(dtype=str)

    return busmap, medoid_idx


def assign_zone_partitions(
    buses, configs, zones_by_config=None, source="Reconstructed"
):
    """Return the market-zone id of every German bus per configuration.

    A bus inside overlapping parts of one zone keeps that zone; a bus
    inside two different zones raises a ValueError.

    Parameters
    ----------
    buses : pandas.DataFrame
        Buses with country, x and y.
    configs : list of str
        Zone configurations, e.g. ["DE2", "DE5"].
    zones_by_config : dict, optional
        Zone polygons per configuration. By default they are loaded
        via load_market_zones_from_zenodo(config, source=source),
        looked up at call time so that a redirect of that function
        applies.
    source : str, optional
        Source of the zone files, see load_market_zones_from_zenodo().

    Returns
    -------
    pandas.DataFrame
        Indexed by bus id (country == "DE" only) with one integer column
        per configuration.
    """
    german = buses[buses["country"] == "DE"]
    table = pd.DataFrame(index=german.index)

    for config in configs:
        if zones_by_config is not None:
            zones = zones_by_config[config]
        else:
            zones = load_market_zones_from_zenodo(config, source=source)

        geo_buses = assign_market_zones_to_bus_dataframe(german, zones)
        zone_ids = geo_buses["id"].astype(int)

        # Overlapping polygons give a bus one row per polygon.
        n_zones = zone_ids.groupby(level=0).nunique()
        if (n_zones > 1).any():
            ambiguous = n_zones.index[n_zones > 1]
            raise ValueError(
                f"{len(ambiguous)} buses lie in more than one market zone of "
                f"{config}, e.g. {list(ambiguous[:5])}."
            )
        table[config] = zone_ids[~zone_ids.index.duplicated()]

    return table


def real_border_capacity(lines, zone_table):
    """Return the AC line capacity between German zones.

    Summed s_nom per configuration and zone pair. Lines with a bus
    outside zone_table (abroad) and lines with another carrier than "AC"
    are ignored.

    Parameters
    ----------
    lines : pandas.DataFrame
        Lines of the original grid with bus0, bus1, carrier and s_nom.
    zone_table : pandas.DataFrame
        Zone id per German bus and configuration.

    Returns
    -------
    pandas.DataFrame
        Columns config, zone0, zone1 (zone0 < zone1) and s_nom.
    """
    ac = lines[
        (lines["carrier"] == "AC")
        & lines["bus0"].isin(zone_table.index)
        & lines["bus1"].isin(zone_table.index)
    ]
    frames = []
    for config in zone_table.columns:
        zone0 = ac["bus0"].map(zone_table[config]).astype(int)
        zone1 = ac["bus1"].map(zone_table[config]).astype(int)
        border = zone0 != zone1
        frames.append(
            pd.DataFrame(
                {
                    "config": config,
                    "zone0": zone0.where(zone0 < zone1, zone1),
                    "zone1": zone1.where(zone0 < zone1, zone0),
                    "s_nom": ac["s_nom"],
                }
            )[border]
        )
    columns = ["config", "zone0", "zone1", "s_nom"]
    if not frames:
        return pd.DataFrame(columns=columns)
    return (
        pd.concat(frames)
        .groupby(["config", "zone0", "zone1"], sort=False)["s_nom"]
        .sum()
        .reset_index()[columns]
    )


def assign_market_zone_column_to_network(
    network, market_zones, source="Reconstructed"
):
    """
    Use inside standalone assign_market_zones_to_buses().

    Adds:
    - network.buses["zone"]
    - network.buses["marketzone"]
    """
    if market_zones == "none":
        print("market_zones='none': no market-zone shapefile assigned.")
        return network

    zones = load_market_zones_from_zenodo(market_zones, source=source)
    geo_buses = assign_market_zones_to_bus_dataframe(network.buses, zones)

    network.buses["zone"] = geo_buses["id"].reindex(network.buses.index)
    network.buses["marketzone"] = geo_buses["marketzone"].reindex(
        network.buses.index
    )

    missing = network.buses["zone"].isna().sum()
    print(f"{missing} Bussen konnte keine Zone zugewiesen werden.")

    return network
