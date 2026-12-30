"""Static configuration: scenario discovery, carrier groups and palettes."""

from dataclasses import dataclass
from pathlib import Path
import re

PACKAGE_DIR = Path(__file__).resolve().parent
ETRAGO_DIR = PACKAGE_DIR.parent
DEFAULT_RESULTS_DIR = ETRAGO_DIR / "results_071026"
DEFAULT_DATA_DIR = ETRAGO_DIR / "data"

STAGES = (
    "pre_market_optimization",
    "market_optimization",
    "grid_optimization",
)

# Fixed display order. Colour follows the configuration, never its rank.
SCENARIO_ORDER = ["status_quo", "DE2", "DE3", "DE4", "DE5"]
SCENARIO_LABELS = {
    "status_quo": "Status quo (DE/LU)",
    "DE2": "DE2 - two zones",
    "DE3": "DE3 - three zones",
    "DE4": "DE4 - four zones",
    "DE5": "DE5 - five zones",
}

# Shapefiles that were used by etrago.tools.market_zones (same MD5 set).
ZONE_SHAPEFILES = {
    "DE2": "shapes_biddingzones/BZR_config_2_DE2.shp",
    "DE3": "shapes_biddingzones/BZR_config_12_DE3.shp",
    "DE4": "shapes_biddingzones/BZR_config_13_DE4.shp",
    "DE5": "shapes_biddingzones/BZR_config_14_DE5.shp",
}
# Reconstructed ACER zones (market_zone_shapes = "Reconstructed" in args.json),
# downloaded by etrago.tools.market_zones into the same folder.
RECONSTRUCTED_ZONE_FILES = {
    "DE2": "shapes_biddingzones/BZR_config_2_DE2_rekonstruiert_20261111.gpkg",
    "DE3": "shapes_biddingzones/BZR_config_12_DE3_rekonstruiert_20261111.gpkg",
    "DE4": "shapes_biddingzones/BZR_config_13_DE4_rekonstruiert_20261111.gpkg",
    "DE5": "shapes_biddingzones/BZR_config_14_DE5_rekonstruiert_20261111.gpkg",
}
FOCUS_SHAPE = "shapes_focus_region/vg250_focus_region.geojson"
COUNTRY_SHAPE = "shapes_europe/ne_110m_admin_0_countries.shp"

# Countries in the eGon2035 electrical model.
MODEL_COUNTRIES = [
    "DE", "AT", "BE", "CH", "CZ", "DK", "FR", "GB", "LU", "NL", "NO", "PL",
    "SE",
]

# --------------------------------------------------------------------------
# Carrier groups (max. eight per chart - see dataviz rules)
# --------------------------------------------------------------------------
GEN_GROUPS = {
    "wind_onshore": "Wind onshore",
    "wind_offshore": "Wind offshore",
    "solar": "Solar",
    "solar_rooftop": "Solar",
    "run_of_river": "Hydro",
    "reservoir": "Hydro",
    "pumped_hydro": "Hydro",
    "biomass": "Biomass",
    "central_biomass_CHP": "Biomass",
    "industrial_biomass_CHP": "Biomass",
    "OCGT": "Gas & H2",
    "CCGT": "Gas & H2",
    "central_gas_CHP": "Gas & H2",
    "industrial_gas_CHP": "Gas & H2",
    "nuclear": "Nuclear",
    "coal": "Coal, oil & other",
    "lignite": "Coal, oil & other",
    "oil": "Coal, oil & other",
    "others": "Coal, oil & other",
    "other_non_renewable": "Coal, oil & other",
    "H2_to_power": "Gas & H2",
}
GEN_GROUP_ORDER = [
    "Wind onshore", "Wind offshore", "Solar", "Hydro", "Biomass", "Gas & H2",
    "Nuclear", "Coal, oil & other",
]
VRES_CARRIERS = ["wind_onshore", "wind_offshore", "solar", "solar_rooftop"]
CURTAIL_GROUPS = {
    "wind_onshore": "Wind onshore",
    "wind_offshore": "Wind offshore",
    "solar": "Solar",
    "solar_rooftop": "Solar",
}
CURTAIL_GROUP_ORDER = ["Wind onshore", "Wind offshore", "Solar"]

# Electrical generator links feeding an AC bus (electric output = -p1).
POWER_LINKS = [
    "OCGT", "CCGT", "central_gas_CHP", "industrial_gas_CHP", "H2_to_power",
]

# Flexibility options: (label, component, carriers, measure)
#   measure "consumption"  -> sum of p0 > 0 (electricity drawn)
#   measure "discharge"    -> storage-unit dispatch
#   measure "shift"        -> |p0| / 2 (energy moved in time)
FLEX_OPTIONS = [
    ("Batteries", "storage_units", ["battery"], "discharge"),
    ("Pumped hydro", "storage_units", ["pumped_hydro"], "discharge"),
    ("Electrolysis", "links", ["power_to_H2"], "consumption"),
    ("Heat pumps & e-boilers", "links",
     ["central_heat_pump", "rural_heat_pump", "central_resistive_heater"],
     "consumption"),
    ("E-mobility charging", "links", ["BEV_charger"], "consumption"),
    ("Demand-side management", "links", ["dsm"], "shift"),
    ("H2-to-power", "links", ["H2_to_power"], "output"),
]
FLEX_ORDER = [f[0] for f in FLEX_OPTIONS]

# --------------------------------------------------------------------------
# Palette roles. Hex values are resolved in the browser so that light and
# dark mode each use their own validated steps (dataviz reference palette).
# --------------------------------------------------------------------------
SCENARIO_COLOR = {
    "status_quo": "@s1", "DE2": "@s2", "DE3": "@s3", "DE4": "@s4",
    "DE5": "@s5",
}
GEN_GROUP_COLOR = dict(zip(GEN_GROUP_ORDER, [f"@s{i}" for i in range(1, 9)]))
CURTAIL_COLOR = {
    "Wind onshore": "@s1", "Wind offshore": "@s2", "Solar": "@s4",
}
FLEX_COLOR = dict(zip(FLEX_ORDER, [f"@s{i}" for i in range(1, 9)]))

# Thresholds
CONGESTION_SHARE = 0.98  # |flow| >= 98 % of the limit counts as congested
HIGH_LOADING = 0.70
# German zones count as "apart" in an hour when their prices differ by more
# than this (€/MWh). Below it the zones share one price.
GAP_THRESHOLD = 0.1
# A unit is a price-setter candidate when its bid lies within
# PRICE_MATCH_ABS + PRICE_MATCH_REL * |price| of the zone price
# (method after Geis et al. 2026, Energy Economics 157, 109213).
PRICE_MATCH_ABS = 0.02
PRICE_MATCH_REL = 0.002

# Price-setting technology (max. eight coloured groups + "not identified").
# Solar, hydro and "others" all bid about 0 €/MWh in eGon2035 and cannot be
# told apart by price.
ZERO_COST = "Solar, hydro & others (≈0 €/MWh)"
PRICE_SETTER_NONE = "Not identified"
PRICE_SETTER_GROUPS = {
    # supply
    "solar": ZERO_COST, "solar_rooftop": ZERO_COST, "run_of_river": ZERO_COST,
    "reservoir": ZERO_COST, "others": ZERO_COST, "geo_thermal": ZERO_COST,
    "wind_onshore": "Wind", "wind_offshore": "Wind",
    "nuclear": "Nuclear",
    "lignite": "Coal, lignite & biomass", "coal": "Coal, lignite & biomass",
    "biomass": "Coal, lignite & biomass",
    "central_biomass_CHP": "Coal, lignite & biomass",
    "industrial_biomass_CHP": "Coal, lignite & biomass",
    "OCGT": "Gas, H2 & oil", "CCGT": "Gas, H2 & oil",
    "central_gas_CHP": "Gas, H2 & oil", "industrial_gas_CHP": "Gas, H2 & oil",
    "H2_to_power": "Gas, H2 & oil", "oil": "Gas, H2 & oil",
    "other_non_renewable": "Gas, H2 & oil",
    "load shedding": PRICE_SETTER_NONE,
    # storage units (dispatch and charging)
    "battery": "Storage (battery, pumped hydro)",
    "pumped_hydro": "Storage (battery, pumped hydro)",
    # flexible demand
    "power_to_H2": "Electrolysis",
    "central_heat_pump": "Heat pumps, e-cars & DSM",
    "rural_heat_pump": "Heat pumps, e-cars & DSM",
    "central_resistive_heater": "Heat pumps, e-cars & DSM",
    "BEV_charger": "Heat pumps, e-cars & DSM",
    "dsm": "Heat pumps, e-cars & DSM",
}
PRICE_SETTER_ORDER = [
    ZERO_COST, "Wind", "Nuclear", "Coal, lignite & biomass", "Gas, H2 & oil",
    "Storage (battery, pumped hydro)", "Electrolysis", "Heat pumps, e-cars & DSM",
    PRICE_SETTER_NONE,
]
PRICE_SETTER_COLOR = dict(zip(PRICE_SETTER_ORDER[:-1], [f"@s{i}" for i in range(1, 9)]))
PRICE_SETTER_COLOR[PRICE_SETTER_NONE] = "@muted"
# Tie-break when several candidates match (Geis et al.: supply before demand,
# then the least flexible technology). Lower rank wins.
# Deviation from Geis et al.: a plant with a constant cost at 0 MW or full
# output whose cost equals the price is also a candidate (rank 2). In the LP
# it is marginal, and it anchors the price: units with a flexible bid
# (storage, e-cars, heat pumps) running at part load always match the price
# by construction and would otherwise take these hours.
PRICE_SETTER_RANK = {
    "generator": 0,         # constant marginal cost, part load
    "fuel_link": 1,         # gas / H2 / CHP plants: fuel price / efficiency
    "at_bound": 2,          # generator or fuel link at 0 MW / full output
    "storage_dispatch": 3,  # marginal storage value / efficiency
    "heat": 4, "electrolysis": 5, "flex_demand": 6,
    "storage_charge": 7,
}


@dataclass
class Scenario:
    key: str           # status_quo | DE2 | ...
    path: Path
    run_name: str

    @property
    def label(self):
        return SCENARIO_LABELS.get(self.key, self.key)

    @property
    def is_split(self):
        return self.key in ZONE_SHAPEFILES

    def stage(self, name):
        return self.path / name


def discover_scenarios(results_dir):
    """Find one result directory per market-zone configuration."""
    results_dir = Path(results_dir)
    found = {}
    for child in sorted(results_dir.iterdir()):
        if not child.is_dir() or not (child / "grid_optimization").exists():
            continue
        match = re.match(r"results_(status_quo|DE\d)_", child.name)
        if not match:
            continue
        key = match.group(1)
        if key in found:
            # Keep the most recent run of a configuration.
            if child.name < found[key].path.name:
                continue
        found[key] = Scenario(key, child, child.name.replace("results_", ""))
    ordered = [found[k] for k in SCENARIO_ORDER if k in found]
    ordered += [s for k, s in found.items() if k not in SCENARIO_ORDER]
    return ordered
