"""Optional model changes from the SPREAD.SH improvement plan (Dec. 2026).

Every option is off unless switched on in ``args``. The keys:

``args["hydro_calibration"]``
    {"active": bool, "ror_full_load_hours": {country: float},
     "reservoir_full_load_hours": {country: float}}
    Gives run-of-river and reservoir generators a monthly p_max_pu profile
    scaled to the full-load hours of the TYNDP 2020 market run per country,
    instead of the flat 0.65 of ``manual_fixes_datamodel`` (about 5,700 h
    everywhere).

``args["hvdc_corridors"]``
    {"active": bool, "corridors": list of dicts (optional)}
    Adds the German HVDC corridors of the 2035 grid as controllable DC links
    (eGon2035 has none inside Germany).

``args["nuclear_seasonal"]``
    {"active": bool, "min_share": float (default 0.5),
     "availability": {country: 12 monthly values} (optional overrides)}
    Nuclear outside Germany gets a monthly availability (p_max_pu, all
    stages) and, in the (pre-)market, a minimum output of
    min_share x availability without unit commitment.

``args["method"]["market_optimization"]["redispatch_settings"]``
    {"countries": list or None, "management_cost": float,
     "res_premium": {carrier: float}, "fix_flexibility": bool,
     "flex_link_carriers": list}
    * countries: only ramp-up/-down in these countries (None = everywhere);
    * management_cost: cost per MWh for every redispatch action;
    * res_premium: market premium per MWh a curtailed plant is paid on top of
      its lost market revenue (only on ramp-down);
    * fix_flexibility: storage units and flexible links (heat pumps,
      e-car charging, DSM, electrolysers) keep their market dispatch in the
      grid stage; any change goes through priced ramp components.
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# 1. Hydro
# --------------------------------------------------------------------------

# Monthly shape (Jan..Dec, mean 1) of run-of-river generation: snowmelt peak
# in May-July, low in winter. Estimate (rounded from typical ENTSO-E
# statistics); the TYNDP file has annual values only.
ROR_MONTHLY = np.array(
    [0.65, 0.62, 0.75, 0.98, 1.30, 1.42, 1.38, 1.18, 0.98, 0.85, 0.72, 0.68]
)
# Reservoirs store the summer inflow and produce more in winter (estimate).
RESERVOIR_MONTHLY = np.array(
    [1.30, 1.25, 1.15, 0.95, 0.80, 0.75, 0.80, 0.85, 0.90, 1.00, 1.10, 1.25]
)
# Annual full-load hours = generation / capacity in the TYNDP 2020 market run
# (sheet "MarketRun" / "Capacity"), scenario Distributed Energy, climate year
# 1984, mean of 2030 and 2040 (as eGon-data). Reservoir includes "PS Open".
# File: Spread_SH/resources/TYNDP-2020-Scenario-Datafile.xlsx
ROR_FULL_LOAD_HOURS = {
    "AT": 4760.0, "BE": 2830.0, "CH": 3990.0, "CZ": 1800.0, "DE": 3330.0,
    "FR": 3190.0, "GB": 2020.0, "LU": 3140.0, "NL": 2530.0, "PL": 1800.0,
    "default": 3510.0,  # capacity-weighted mean of the countries above
}
RESERVOIR_FULL_LOAD_HOURS = {
    "AT": 1970.0, "CH": 2230.0, "CZ": 1120.0, "DE": 1650.0, "FR": 2240.0,
    "NO": 3920.0, "PL": 1260.0, "SE": 4410.0,
    "default": 3330.0,  # capacity-weighted mean of the countries above
}


def _monthly_profile(snapshots, shape, full_load_hours):
    shape = shape / shape.mean()
    cf = full_load_hours / 8760.0
    month = pd.DatetimeIndex(snapshots).month.values - 1
    return np.clip(shape[month] * cf, 0.0, 1.0)


def calibrate_hydro(self):
    cfg = self.args.get("hydro_calibration") or {}
    if not cfg.get("active", False):
        return

    n = self.network
    flh_table = {
        "run_of_river": dict(ROR_FULL_LOAD_HOURS),
        "reservoir": dict(RESERVOIR_FULL_LOAD_HOURS),
    }
    flh_table["run_of_river"].update(cfg.get("ror_full_load_hours", {}))
    flh_table["reservoir"].update(cfg.get("reservoir_full_load_hours", {}))

    gens = n.generators
    country = gens.bus.map(n.buses.country)
    cols = {}
    for carrier, shape in (
        ("run_of_river", ROR_MONTHLY),
        ("reservoir", RESERVOIR_MONTHLY),
    ):
        for gid in gens.index[gens.carrier == carrier]:
            table = flh_table[carrier]
            flh = table.get(country[gid], table["default"])
            cols[gid] = _monthly_profile(n.snapshots, shape, flh)

    if not cols:
        return
    prof = pd.DataFrame(cols, index=n.snapshots)
    prof.columns.name = n.generators_t.p_max_pu.columns.name
    n.generators_t.p_max_pu = pd.concat(
        [n.generators_t.p_max_pu.drop(columns=prof.columns, errors="ignore"),
         prof],
        axis=1,
    )
    p_nom = gens.loc[prof.columns, "p_nom"]
    logger.info(
        "hydro_calibration: %s generators get a monthly profile, "
        "%.1f GW, mean capacity factor %.3f (was 0.65)",
        len(prof.columns),
        p_nom.sum() / 1e3,
        (prof.mean() * p_nom).sum() / p_nom.sum(),
    )


# --------------------------------------------------------------------------
# 2. HVDC corridors
# --------------------------------------------------------------------------

# Converter sites (lon, lat), NEP 2037/2045 (2023), first stage.
HVDC_CORRIDORS = [
    {"name": "SuedLink_DC3", "from": (9.14, 53.90), "to": (9.15, 49.15),
     "p_nom": 2000.0, "length": 700.0},   # Brunsbüttel - Großgartach
    {"name": "SuedLink_DC4", "from": (9.37, 53.92), "to": (10.18, 50.00),
     "p_nom": 2000.0, "length": 550.0},   # Wilster - Bergrheinfeld
    {"name": "SuedOstLink_DC5", "from": (11.63, 52.25), "to": (12.23, 48.56),
     "p_nom": 2000.0, "length": 540.0},   # Wolmirstedt - Isar
    {"name": "A-Nord_DC1", "from": (7.25, 53.37), "to": (6.62, 51.27),
     "p_nom": 2000.0, "length": 300.0},   # Emden-Ost - Osterath
    {"name": "Ultranet_DC2", "from": (6.62, 51.27), "to": (8.44, 49.23),
     "p_nom": 2000.0, "length": 340.0},   # Osterath - Philippsburg
]


def _nearest_bus(buses, lon, lat):
    d = (buses.x - lon) ** 2 + ((buses.y - lat) * 1.6) ** 2
    return d.idxmin()


def add_hvdc_corridors(self):
    cfg = self.args.get("hvdc_corridors") or {}
    if not cfg.get("active", False):
        return

    n = self.network
    cand = n.buses[
        (n.buses.country == "DE")
        & (n.buses.carrier == "AC")
        & (n.buses.v_nom >= 380)
    ]
    rows = {}
    for c in cfg.get("corridors", HVDC_CORRIDORS):
        b0 = _nearest_bus(cand, *c["from"])
        b1 = _nearest_bus(cand, *c["to"])
        rows["hvdc_" + c["name"]] = {
            "bus0": b0,
            "bus1": b1,
            "carrier": "DC",
            "p_nom": c["p_nom"],
            "p_nom_min": c["p_nom"],
            "p_nom_max": c["p_nom"],
            "p_nom_extendable": False,
            "p_min_pu": -1.0,
            "p_max_pu": 1.0,
            "efficiency": 1.0,
            "length": c["length"],
            "capital_cost": 0.0,
            "marginal_cost": 0.0,
        }
    df = pd.DataFrame.from_dict(rows, orient="index")
    if "scn_name" in n.links.columns:
        df["scn_name"] = self.args["scn_name"]
    n.import_components_from_dataframe(df, "Link")
    for name, r in df.iterrows():
        logger.info(
            "hvdc_corridors: %s %s -> %s, %.0f MW",
            name, r.bus0, r.bus1, r.p_nom,
        )


# --------------------------------------------------------------------------
# 3. Nuclear abroad: seasonal availability and must-run
# --------------------------------------------------------------------------

# Monthly availability (Jan..Dec) of the nuclear fleet, share of installed
# capacity. Estimates: refuelling and maintenance outages are planned in
# spring/summer (ENTSO-E BZR 2025 Annex A: FR planned outage rate 26.2 %;
# monthly shape from typical ENTSO-E transparency data). To be checked.
NUCLEAR_AVAILABILITY = {
    "FR": [.86, .84, .78, .70, .66, .65, .67, .68, .70, .74, .82, .86],
    "SE": [.90, .90, .88, .80, .72, .72, .76, .82, .86, .90, .91, .91],
    "CZ": [.91, .91, .88, .80, .77, .78, .82, .85, .88, .90, .91, .91],
    "GB": [.83, .83, .81, .78, .75, .74, .75, .77, .79, .81, .83, .83],
    "CH": [.92, .92, .88, .78, .72, .70, .73, .80, .86, .90, .92, .92],
    "NL": [.94, .94, .94, .80, .75, .75, .80, .90, .94, .94, .94, .94],
}
# Countries not listed get the capacity-weighted mean shape (FR dominates).
NUCLEAR_AVAILABILITY["default"] = NUCLEAR_AVAILABILITY["FR"]


def _nuclear_cfg(self):
    cfg = self.args.get("nuclear_seasonal") or {}
    table = dict(NUCLEAR_AVAILABILITY)
    table.update(cfg.get("availability", {}))
    return cfg, table


def nuclear_availability(self):
    """Monthly p_max_pu for nuclear outside Germany (all stages).

    Called in adjust_network, before clustering, so the pre-market, market
    and grid networks all see the same availability.
    """
    cfg, table = _nuclear_cfg(self)
    if not cfg.get("active", False):
        return
    n = self.network
    gens = n.generators
    country = gens.bus.map(n.buses.country)
    sel = gens.index[(gens.carrier == "nuclear") & (country != "DE")]
    if sel.empty:
        logger.warning("nuclear_seasonal: no nuclear generator abroad")
        return
    month = pd.DatetimeIndex(n.snapshots).month.values - 1
    prof = pd.DataFrame(
        {
            g: np.asarray(table.get(country[g], table["default"]))[month]
            for g in sel
        },
        index=n.snapshots,
    )
    prof.columns.name = n.generators_t.p_max_pu.columns.name
    n.generators_t.p_max_pu = pd.concat(
        [n.generators_t.p_max_pu.drop(columns=sel, errors="ignore"), prof],
        axis=1,
    )
    p_nom = gens.loc[sel, "p_nom"]
    logger.info(
        "nuclear_seasonal: %s generators, %.1f GW, mean availability %.3f",
        len(sel),
        p_nom.sum() / 1e3,
        (prof.mean() * p_nom).sum() / p_nom.sum(),
    )


def nuclear_must_run(self, network):
    """Nuclear abroad without unit commitment, with a minimum output of
    min_share x availability, in the (pre-)market networks.

    Called at the end of set_unit_commitment. Replaces the linear unit
    commitment, which lets a fleet of one generator per country run at any
    level between 0 and 100 %.
    """
    cfg, _ = _nuclear_cfg(self)
    if not cfg.get("active", False):
        return
    share = float(cfg.get("min_share", 0.5))
    gens = network.generators
    country = gens.bus.map(network.buses.country)
    sel = gens.index[(gens.carrier == "nuclear") & (country != "DE")]
    if sel.empty:
        return
    network.generators.loc[sel, "committable"] = False
    network.generators.loc[sel, "p_min_pu"] = 0.0
    p_max = network.get_switchable_as_dense("Generator", "p_max_pu")[sel]
    p_min = p_max * share
    p_min.columns.name = network.generators_t.p_min_pu.columns.name
    network.generators_t.p_min_pu = pd.concat(
        [
            network.generators_t.p_min_pu.drop(columns=sel, errors="ignore"),
            p_min,
        ],
        axis=1,
    )
    logger.info(
        "nuclear_seasonal: %s generators must run at %.2f x availability, "
        "unit commitment off",
        len(sel),
        share,
    )


# --------------------------------------------------------------------------
# 4. Redispatch settings (grid stage)
# --------------------------------------------------------------------------


def redispatch_settings(self):
    return self.args["method"]["market_optimization"].get(
        "redispatch_settings"
    ) or {}


FLEX_LINK_CARRIERS = [
    "BEV_charger",
    "dsm",
    "central_heat_pump",
    "rural_heat_pump",
    "central_resistive_heater",
    "power_to_H2",
]


def fix_flexibility_in_grid(self):
    """Fix storage units and flexible links to the market dispatch.

    Links: p_min_pu = p_max_pu = market p0 / p_nom; a "<name> ramp_up" link
    (more of the same flow) and a "<name> ramp_down" link (reverse flow,
    i.e. less of it) carry the change at the original marginal cost plus the
    management cost.

    Storage units: the market dispatch (disaggregated pro rata to p_nom within
    market zone and carrier) becomes a fixed generator "<name> market_fix";
    the storage unit itself only models the change against the market, with
    the management cost on its dispatch and its own state of charge, so
    changes are energy-neutral over the period. The bounds of the change keep
    the total within +-p_nom; the state of charge of the change is an
    approximation (it is not added to the market state of charge).
    """
    cfg = redispatch_settings(self)
    if not cfg.get("fix_flexibility", False):
        return

    n = self.network
    m = self.market_model
    cost = float(cfg.get("management_cost", 0.0))
    countries = cfg.get("countries")
    sns = n.snapshots

    # ---- links ----------------------------------------------------------
    carriers = cfg.get("flex_link_carriers", FLEX_LINK_CARRIERS)
    links = n.links[
        n.links.carrier.isin(carriers)
        & ~n.links.index.str.contains("ramp")
        & n.links.index.isin(m.links.index)
        & ~n.links.p_nom_extendable
        & (n.links.p_nom > 0)
    ]
    skipped = n.links[
        n.links.carrier.isin(carriers)
        & ~n.links.index.str.contains("ramp")
        & ~n.links.index.isin(links.index)
    ]
    if len(skipped):
        logger.info(
            "fix_flexibility: %s flexible links not fixed (extendable in the "
            "grid stage or not in the market model): %s",
            len(skipped),
            skipped.carrier.value_counts().to_dict(),
        )

    if len(links):
        names = links.index
        p_nom = links.p_nom
        p0 = m.links_t.p0.reindex(index=sns, columns=names).fillna(0.0)
        pmax = n.get_switchable_as_dense("Link", "p_max_pu")[names]
        pmin = n.get_switchable_as_dense("Link", "p_min_pu")[names]
        fixed = p0.div(p_nom).clip(lower=pmin, upper=pmax)

        up = (pmax - fixed).clip(lower=0.0)
        down = (pmin - fixed).clip(upper=0.0)
        if countries is not None:
            c0 = links.bus0.map(n.buses.country)
            c1 = links.bus1.map(n.buses.country)
            outside = names[~(c0.isin(countries) | c1.isin(countries))]
            up[outside] = 0.0
            down[outside] = 0.0

        for attr, df in (("p_max_pu", fixed), ("p_min_pu", fixed)):
            cur = n.links_t[attr].drop(columns=names, errors="ignore")
            n.links_t[attr] = pd.concat([cur, df], axis=1)

        eff_t = n.links_t.efficiency
        for suffix, sign, pmx, pmn in (
            (" ramp_up", 1.0, up, up * 0.0),
            (" ramp_down", -1.0, down * 0.0, down),
        ):
            new = names + suffix
            n.madd(
                "Link",
                new,
                bus0=links.bus0.values,
                bus1=links.bus1.values,
                carrier=links.carrier.values,
                p_nom=p_nom.values,
                efficiency=links.efficiency.values,
                marginal_cost=(links.marginal_cost + sign * cost).values,
            )
            for attr, df in (("p_max_pu", pmx), ("p_min_pu", pmn)):
                d = df.copy()
                d.columns = new
                n.links_t[attr] = pd.concat([n.links_t[attr], d], axis=1)
            has = names[names.isin(eff_t.columns)]
            if len(has):
                d = eff_t[has].copy()
                d.columns = has + suffix
                n.links_t.efficiency = pd.concat([n.links_t.efficiency, d],
                                                 axis=1)

        logger.info(
            "fix_flexibility: %s links fixed to the market dispatch (%s)",
            len(names),
            links.carrier.value_counts().to_dict(),
        )

    # ---- storage units --------------------------------------------------
    su = n.storage_units[
        ~n.storage_units.p_nom_extendable & (n.storage_units.p_nom > 0)
    ]
    if su.empty or m.storage_units.empty:
        return
    if not hasattr(self, "market_busmap"):
        logger.warning("fix_flexibility: no market busmap, storage not fixed")
        return

    zone = su.bus.astype(str).map(self.market_busmap)
    m_su = m.storage_units
    m_p = m.storage_units_t.p.reindex(index=sns).fillna(0.0)
    p_market = pd.DataFrame(0.0, index=sns, columns=su.index)
    missing = []
    for (z, carrier), grp in su.groupby([zone, su.carrier]):
        msel = m_su.index[
            (m_su.bus.astype(str) == str(z)) & (m_su.carrier == carrier)
        ]
        if msel.empty:
            missing += list(grp.index)
            continue
        total = m_p[msel].sum(axis=1)
        share = grp.p_nom / grp.p_nom.sum()
        for name in grp.index:
            p_market[name] = total * share[name]
    if missing:
        logger.warning(
            "fix_flexibility: %s storage units without market dispatch "
            "(left free)", len(missing)
        )
    done = su.index.difference(pd.Index(missing))
    p_nom = su.p_nom[done]
    p_market = p_market[done].clip(lower=-p_nom, upper=p_nom, axis=1)

    up = (1.0 - p_market.div(p_nom))          # more discharge
    down = -(1.0 + p_market.div(p_nom))       # more charging (<= 0)
    if countries is not None:
        outside = done[~su.bus[done].map(n.buses.country).isin(countries)]
        up[outside] = 0.0
        down[outside] = 0.0

    for attr, df in (("p_max_pu", up), ("p_min_pu", down)):
        cur = n.storage_units_t[attr].drop(columns=done, errors="ignore")
        n.storage_units_t[attr] = pd.concat([cur, df], axis=1)
    n.storage_units.loc[done, "marginal_cost"] = (
        n.storage_units.loc[done, "marginal_cost"] + cost
    )
    n.storage_units.loc[done, "cyclic_state_of_charge"] = True

    fix = done + " market_fix"
    n.madd(
        "Generator",
        fix,
        bus=su.bus[done].values,
        carrier=su.carrier[done].values,
        p_nom=p_nom.values,
        marginal_cost=0.0,
    )
    rel = p_market.div(p_nom)
    rel.columns = fix
    for attr in ("p_max_pu", "p_min_pu"):
        n.generators_t[attr] = pd.concat([n.generators_t[attr], rel], axis=1)

    logger.info(
        "fix_flexibility: %s storage units fixed to the market dispatch "
        "(%.1f GW); market dispatch as '<name> market_fix' generators",
        len(done),
        p_nom.sum() / 1e3,
    )


def limit_redispatch_countries(self):
    """Remove ramp components outside ``redispatch_settings["countries"]``."""
    countries = redispatch_settings(self).get("countries")
    if countries is None:
        return
    n = self.network
    g = n.generators[n.generators.index.str.contains(" ramp_")]
    g_out = g.index[~g.bus.map(n.buses.country).isin(countries)]
    li = n.links[n.links.index.str.contains(" ramp_")]
    c0 = li.bus0.map(n.buses.country)
    c1 = li.bus1.map(n.buses.country)
    l_out = li.index[~(c0.isin(countries) | c1.isin(countries))]
    n.mremove("Generator", g_out)
    n.mremove("Link", l_out)
    logger.info(
        "redispatch countries %s: removed %s ramp generators and %s ramp "
        "links outside", countries, len(g_out), len(l_out)
    )
