"""Split the foreign "others" generators of eGon2035 into a renewable and a
non-renewable part.

Background
----------
eGon-data maps the TYNDP 2020 categories "Other RES" and "Other non-RES" to
one carrier ``others`` (electrical_neighbours.map_carriers_tyndp). The
scenario parameters only define a marginal cost for ``other_non_renewable``,
so fill_etrago_gen.add_marginal_costs sets ``others`` to 0 €/MWh, and the
generators have no time series (p_max_pu = 1). About 36 GW abroad then run
8,760 h at zero cost (312 TWh in the 18.12. market vs. about 107 TWh in the
TYNDP market run).

This module splits every foreign ``others`` generator by the TYNDP capacity
shares of its country:

* the non-renewable part becomes carrier ``other_non_renewable`` with the
  marginal cost of the eGon parameters (about 110 €/MWh: gas + CO2 at OCGT
  efficiency), so it only runs when prices are high;
* the renewable part keeps carrier ``others`` and gets a constant p_max_pu
  equal to its TYNDP full-load hours / 8760.

Switch it on with ``args["foreign_others_split"] = {"active": True}``;
optional keys ``non_res_marginal_cost`` (€/MWh), ``res_full_load_hours``.
"""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Share of "Other non-RES" in "Other non-RES" + "Other RES" capacity per
# country. TYNDP 2020 Scenario Datafile, sheet "Capacity", scenario
# "Distributed Energy", climate year 1984, mean of 2030 and 2040 (the same
# 2035 interpolation eGon-data uses). Node "UK" = GB. File:
# Spread_SH/resources/TYNDP-2020-Scenario-Datafile.xlsx
NON_RES_SHARE = {
    "AT": 0.614, "BE": 0.865, "CH": 0.426, "CZ": 0.535, "DK": 0.272,
    "FR": 0.423, "GB": 0.002, "LU": 0.390, "NL": 0.875, "NO": 0.776,
    "PL": 0.796, "SE": 0.000,
}
# eGon2035 scenario parameter for other_non_renewable:
# (gas 25.6 €/MWh_th + 76.5 €/t * 0.268 t/MWh_th) / 0.42 (OCGT) ≈ 110 €/MWh
NON_RES_MARGINAL_COST = 110.0
# TYNDP 2020 market run: "Other RES" about 85 TWh on 18.0 GW ≈ 4,700 h
RES_FULL_LOAD_HOURS = 4700.0

NON_RES_CARRIER = "other_non_renewable"


def split_foreign_others(self):
    """Split foreign ``others`` generators (see module docstring)."""
    cfg = self.args.get("foreign_others_split") or {}
    if not cfg.get("active", False):
        return

    n = self.network
    cost = float(cfg.get("non_res_marginal_cost", NON_RES_MARGINAL_COST))
    flh = float(cfg.get("res_full_load_hours", RES_FULL_LOAD_HOURS))
    cf = min(1.0, flh / 8760.0)

    gens = n.generators
    country = gens.bus.map(n.buses.country)
    sel = gens[(gens.carrier == "others") & country.notna() & (country != "DE")]
    if sel.empty:
        logger.info("foreign_others_split: no foreign 'others' generators")
        return

    new_rows = []
    skipped = []
    for gid, row in sel.iterrows():
        share = NON_RES_SHARE.get(country[gid])
        if share is None:
            skipped.append(country[gid])
            continue
        p_nom = row.p_nom
        # renewable part: stays "others", limited availability
        n.generators.at[gid, "p_nom"] = p_nom * (1 - share)
        if "p_nom_min" in gens:
            n.generators.at[gid, "p_nom_min"] = min(row.get("p_nom_min", 0.0), p_nom * (1 - share))
        n.generators.at[gid, "p_max_pu"] = cf
        if gid in n.generators_t.p_max_pu.columns:
            n.generators_t.p_max_pu[gid] = np.minimum(n.generators_t.p_max_pu[gid], cf)
        # non-renewable part: new generator with a fuel + CO2 cost
        if share > 0:
            new = row.copy()
            new["carrier"] = NON_RES_CARRIER
            new["p_nom"] = p_nom * share
            if "p_nom_min" in new:
                new["p_nom_min"] = 0.0
            new["p_max_pu"] = 1.0
            new["marginal_cost"] = cost
            new.name = f"{gid}_{NON_RES_CARRIER}"
            new_rows.append(new)

    if new_rows:
        add = pd.DataFrame(new_rows)
        add.index.name = n.generators.index.name
        n.import_components_from_dataframe(add, "Generator")
    if NON_RES_CARRIER not in n.carriers.index:
        n.add("Carrier", NON_RES_CARRIER)

    moved = sum(r["p_nom"] for r in new_rows)
    logger.info(
        "foreign_others_split: %d foreign 'others' generators split, %.1f GW "
        "moved to %s at %.1f €/MWh, renewable part limited to %.0f h "
        "(p_max_pu %.3f)%s",
        len(sel) - len(skipped), moved / 1e3, NON_RES_CARRIER, cost, flh, cf,
        f"; no share for {sorted(set(skipped))}" if skipped else "",
    )
