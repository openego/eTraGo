# -*- coding: utf-8 -*-
# Copyright 2016-2023  Flensburg University of Applied Sciences,
# Europa-Universität Flensburg,
# Centre for Sustainable Energy Systems,
# DLR-Institute for Networked Energy Systems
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
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# File description
"""
Defines the market optimization within eTraGo
"""

import os

if "READTHEDOCS" not in os.environ:
    import logging

    import numpy as np
    import pandas as pd

    logger = logging.getLogger(__name__)

__copyright__ = (
    "Flensburg University of Applied Sciences, "
    "Europa-Universität Flensburg, "
    "Centre for Sustainable Energy Systems, "
    "DLR-Institute for Networked Energy Systems"
)
__license__ = "GNU Affero General Public License Version 3 (AGPL-3.0)"
__author__ = "ulfmueller, ClaraBuettner, CarlosEpia"


def grid_optimization(
    self,
    factor_redispatch_cost=1,
    management_cost=0,
    time_depended_cost=True,
    fre_mangement_fee=0,
):
    logger.info("Start building grid optimization model")

    # Drop existing ramping generators
    self.network.mremove(
        "Generator",
        self.network.generators[
            self.network.generators.index.str.contains("ramp")
        ].index,
    )
    self.network.mremove(
        "Link",
        self.network.links[
            self.network.links.index.str.contains("ramp")
        ].index,
    )

    fix_electrolyzer_investments = (
        self.args["method"]["market_optimization"].get(
            "fix_electrolyzer_investments_in_grid",
            False,
        )
    )

    if fix_electrolyzer_investments:
        fix_market_electrolyzer_investments(self)

    if self.args["method"]["market_optimization"].get(
        "fix_storage_investments_in_grid", False
    ):
        fix_market_storage_investments(self)

    if self.args["method"]["market_optimization"].get(
        "fix_h2_conversion_investments_in_grid", False
    ):
        fix_market_conversion_investments(self)

    if self.args["method"]["market_optimization"].get(
        "fix_interzonal_capacity_in_grid", False
    ):
        fix_market_interzonal_capacity(self)

    fix_chp_generation(self)

    add_redispatch_generators(
        self,
        factor_redispatch_cost,
        management_cost,
        time_depended_cost,
        fre_mangement_fee,
    )

    if not self.args["method"]["market_optimization"]["redispatch"]:
        self.network.mremove(
            "Generator",
            self.network.generators[
                self.network.generators.index.str.contains("ramp")
            ].index,
        )
        self.network.mremove(
            "Link",
            self.network.links[
                self.network.links.index.str.contains("ramp")
            ].index,
        )
    logger.info("Start solving grid optimization model")

    # Replace NaN values in quadratic costs to keep problem linear
    self.network.generators.marginal_cost_quadratic.fillna(0.0, inplace=True)
    self.network.links.marginal_cost_quadratic.fillna(0.0, inplace=True)

    # Replacevery small values with zero to avoid numerical problems
    self.network.generators_t.p_max_pu.where(
        self.network.generators_t.p_max_pu.abs() > 1e-5,
        other=0.0,
        inplace=True,
    )
    self.network.generators_t.p_min_pu.where(
        self.network.generators_t.p_min_pu.abs() > 1e-5,
        other=0.0,
        inplace=True,
    )
    self.network.links_t.p_max_pu.where(
        self.network.links_t.p_max_pu.abs() > 1e-5, other=0.0, inplace=True
    )

    self.network.links_t.p_min_pu.where(
        self.network.links_t.p_min_pu.abs() > 1e-5, other=0.0, inplace=True
    )

    self.network.links.loc[
        (
            self.network.links.bus0.isin(
                self.network.buses[self.network.buses.country == "GB"].index
            )
        )
        & (
            self.network.links.bus1.isin(
                self.network.buses[self.network.buses.country == "GB"].index
            )
        )
        & (self.network.links.carrier == "DC"),
        "p_nom_max",
    ] = np.inf

    self.network.storage_units.loc[
        (
            self.network.storage_units.bus.isin(
                self.network.buses[self.network.buses.country != "DE"].index
            )
        )
        & (self.network.storage_units.carrier == "battery"),
        "p_nom_max",
    ] = np.inf

    if self.args["method"]["type"] == "lopf":
        self.lopf()
    else:
        self.sclopf(
            post_lopf=False,
            n_process=4,
            delta=0.01,
            n_overload=0,
            div_ext_lines=False,
        )


def fix_chp_generation(self):
    # Select generator and link components that are fixed after
    # the market optimization.
    gens_fixed = self.network.generators[
        self.network.generators.carrier.str.endswith("_CHP")
    ].index

    links_fixed = self.network.links[
        self.network.links.carrier.str.endswith("_CHP")
    ].index

    # Fix generator dispatch from market simulation:
    # Set p_max_pu of generators using results from (disaggregated) market
    # model
    self.network.generators_t.p_max_pu.loc[:, gens_fixed] = (
        self.market_model.generators_t.p[gens_fixed].mul(
            1.01 / self.market_model.generators.p_nom[gens_fixed]
        )
    )

    # Set p_min_pu of generators using results from (disaggregated) market
    # model
    self.network.generators_t.p_min_pu.loc[:, gens_fixed] = (
        self.market_model.generators_t.p[gens_fixed].mul(
            0.99 / self.market_model.generators.p_nom[gens_fixed]
        )
    )

    # Fix link dispatch (gas turbines) from market simulation
    # Set p_max_pu of links using results from (disaggregated) market model
    self.network.links_t.p_max_pu.loc[:, links_fixed] = (
        self.market_model.links_t.p0[links_fixed].mul(
            1.01 / self.market_model.links.p_nom[links_fixed]
        )
    )

    # Set p_min_pu of links using results from (disaggregated) market model
    self.network.links_t.p_min_pu.loc[:, links_fixed] = (
        self.market_model.links_t.p0[links_fixed].mul(
            0.99 / self.market_model.links.p_nom[links_fixed]
        )
    )


def fix_market_electrolyzer_investments(self):
    """
    Carry the electrolyzer investment decision from the market model
    into the grid model.

    Capacity/location are fixed.
    Dispatch remains flexible in the grid optimization.
    """

    carrier = "power_to_H2"

    market_links = self.market_model.links
    grid_links = self.network.links

    market_idx = market_links.index[
        market_links.carrier == carrier
    ]

    grid_idx = grid_links.index[
        grid_links.carrier == carrier
    ]

    # The same physical electrolyzers should exist in both models.
    missing_in_grid = market_idx.difference(grid_idx)
    missing_in_market = grid_idx.difference(market_idx)

    if len(missing_in_grid) or len(missing_in_market):
        raise RuntimeError(
            "Electrolyzer mapping between market and grid model is inconsistent.\n"
            f"Missing in grid: {missing_in_grid.tolist()}\n"
            f"Missing in market: {missing_in_market.tolist()}"
        )

    # market_model.p_nom already contains the capacity resulting from
    # the pre-market investment optimization.
    market_capacity = (
        market_links.loc[market_idx, "p_nom"]
        .astype(float)
        .clip(lower=0.0)
    )

    old_grid_capacity = grid_links.loc[market_idx, "p_nom"].copy()

    if self.args["method"]["market_optimization"].get(
        "optimize_electrolyzer_location_in_grid", False
    ):
        # In the market model all electrolysers of one zone bus and one H2
        # bus are equivalent, so their split between nodes is arbitrary.
        # Keep only the total of each group (market zone, or market zone and
        # H2 bus) and let the grid optimisation choose the nodes
        # (constraint in tools/constraints.py).
        market_args = self.args["method"]["market_optimization"]
        group = market_links.loc[market_idx, "bus0"].astype(str)
        if market_args.get("electrolyzer_location_group", "zone") == "zone_h2":
            group = (
                group
                + "|"
                + market_links.loc[market_idx, "bus1"]
                .astype(str)
                .str.replace(r"_zone.*$", "", regex=True)
            )
        groups = {
            key: (list(idx), float(market_capacity[idx].sum()))
            for key, idx in group.groupby(group).groups.items()
        }
        self.network.location_groups = {
            ("Link", key): value for key, value in groups.items()
        }
        grid_links.loc[market_idx, "p_nom_extendable"] = True

        # A linear model puts the whole group on the cheapest node, so the
        # capacity per node is limited to a share of the group total (at
        # least an even split, so small groups stay feasible).
        max_share = market_args.get("electrolyzer_location_max_share", 1.0)
        if max_share < 1.0:
            for links, target in groups.values():
                grid_links.loc[links, "p_nom_max"] = _cap_per_node(
                    target,
                    grid_links.loc[links, "p_nom_min"],
                    grid_links.loc[links, "p_nom_max"],
                    max_share,
                )

        logger.info(
            "Electrolyzer locations are optimised in the grid model: "
            "%s links in %s groups keep the market total of %.3f MW "
            "(max. %.0f %% of a group per node).",
            len(market_idx),
            len(groups),
            market_capacity.sum(),
            100 * max_share,
        )
        return

    # Transfer the market investment decision.
    grid_links.loc[market_idx, "p_nom"] = market_capacity

    # Do NOT allow the grid optimization to relocate/re-size electrolyzers.
    grid_links.loc[market_idx, "p_nom_extendable"] = False

    logger.info(
        "Fixed %s electrolyzer investments from market model. "
        "Market capacity: %.3f MW; "
        "grid capacity before fixing: %.3f MW; "
        "grid capacity after fixing: %.3f MW.",
        len(market_idx),
        market_capacity.sum(),
        old_grid_capacity.sum(),
        grid_links.loc[market_idx, "p_nom"].sum(),
    )

    logger.info(
        "Extendable power_to_H2 links after fixing: %s",
        grid_links.loc[market_idx, "p_nom_extendable"].sum(),
    )


# Market investments in these components are handed to the grid model.
STORAGE_UNIT_CARRIERS = ["battery"]
STORE_CARRIERS = [
    "central_heat_store",
    "rural_heat_store",
    "H2_overground",
    "H2_underground",
]
STORE_LINK_CARRIERS = [
    "central_heat_store_charger",
    "central_heat_store_discharger",
    "rural_heat_store_charger",
    "rural_heat_store_discharger",
]
CONVERSION_LINK_CARRIERS = [
    "H2_to_power",
    "H2_to_CH4",
    "CH4_to_H2",
]


# With optimize_electrolyzer_location_in_grid these move with the
# electrolysers: only their market total per group is kept.
H2_LOOP_CARRIERS = ("H2_to_power", "H2_overground", "H2_underground")


def _optimize_h2_location(self):
    return self.args["method"]["market_optimization"].get(
        "optimize_electrolyzer_location_in_grid", False
    )


def _market_bus(self, buses):
    """Map grid buses to market buses (shared H2 nodes may have been split
    into '<node>_zone<z>' copies in the market model; those are merged)."""
    return pd.Series(buses, index=buses.index).astype(str).map(
        self.market_busmap
    )


def _distribute(target, cap_min, cap_max):
    """eTraGo's disaggregation rule: every unit keeps its minimum and the
    additional capacity is shared in proportion to the maximum."""
    cap_min = cap_min.fillna(0.0).clip(lower=0.0)
    weight = cap_max.replace(np.inf, 1e7).fillna(1e7).clip(lower=0.0)
    extra = max(float(target) - cap_min.sum(), 0.0)
    if weight.sum() <= 0:
        weight = pd.Series(1.0, index=cap_min.index)
    return cap_min + extra * weight / weight.sum()


def _cap_per_node(target, cap_min, cap_max, max_share):
    """Upper limit per node for a group whose total is kept at ``target``:
    ``max_share`` of the total, raised to the lowest common level that still
    lets the nodes (with their own maxima) reach the total."""
    cap_min = cap_min.fillna(0.0)
    cap_max = cap_max.fillna(np.inf)
    level = max_share * target
    for _ in range(len(cap_max)):
        # nodes limited by their own maximum are full, the others share
        # the rest equally
        full = cap_max <= level
        if full.all():
            break
        new = (target - cap_max[full].sum()) / (~full).sum()
        if new <= level:
            break
        level = new
    return np.minimum(cap_max, np.maximum(level, cap_min))


def _fix_component(self, grid_df, market_df, carriers, cap, keys,
                   component=None, free_carriers=()):
    """Fix extendable grid components to the market capacity of their group.

    A group is (market bus of each key column, carrier). Returns the number
    of fixed components, the fixed market capacity and the number of grid
    groups without a market counterpart (these stay extendable).

    Groups of ``free_carriers`` are not fixed: they stay extendable and only
    their total is kept at the market result (``location_groups``, constraint
    in tools/constraints.py), so the grid model chooses the nodes. Used to
    move the H2 loop (H2-to-power, H2 stores) together with the
    electrolysers when ``optimize_electrolyzer_location_in_grid`` is set.
    """
    max_share = self.args["method"]["market_optimization"].get(
        "electrolyzer_location_max_share", 1.0
    )
    ext = grid_df[
        grid_df.carrier.isin(carriers)
        & grid_df[f"{cap}_extendable"].fillna(False).astype(bool)
    ]
    if ext.empty:
        return 0, 0.0, 0
    grid_key = pd.Series(
        list(zip(*[_market_bus(self, ext[k]) for k in keys], ext.carrier)),
        index=ext.index,
    )

    mkt = market_df[market_df.carrier.isin(carriers)]
    mkt_key = pd.Series(
        list(
            zip(
                *[
                    mkt[k].astype(str).str.replace(r"_zone.*$", "", regex=True)
                    for k in keys
                ],
                mkt.carrier,
            )
        ),
        index=mkt.index,
    )
    mkt_cap = mkt[cap].groupby(mkt_key).sum()

    fixed, total, unmatched = 0, 0.0, 0
    for key, idx in grid_key.groupby(grid_key).groups.items():
        if key not in mkt_cap.index:
            unmatched += 1
            continue
        if key[-1] in free_carriers:
            cap_min = grid_df.loc[idx, f"{cap}_min"].fillna(0.0)
            target = max(float(mkt_cap[key]), cap_min.sum())
            if max_share < 1.0:
                grid_df.loc[idx, f"{cap}_max"] = _cap_per_node(
                    target, cap_min, grid_df.loc[idx, f"{cap}_max"], max_share
                )
            if not hasattr(self.network, "location_groups"):
                self.network.location_groups = {}
            self.network.location_groups[(component, key)] = (
                list(idx),
                target,
            )
            fixed += len(idx)
            total += mkt_cap[key]
            continue
        new = _distribute(
            mkt_cap[key],
            grid_df.loc[idx, f"{cap}_min"],
            grid_df.loc[idx, f"{cap}_max"],
        )
        grid_df.loc[idx, cap] = new
        grid_df.loc[idx, f"{cap}_min"] = new
        grid_df.loc[idx, f"{cap}_extendable"] = False
        fixed += len(idx)
        total += mkt_cap[key]
    return fixed, total, unmatched


def fix_market_storage_investments(self):
    """Carry battery and store investments of the market model into the grid
    model, as is done for electrolysers.

    The market model holds zonal capacities; they are distributed to the
    grid nodes of the same zone and carrier with eTraGo's disaggregation rule
    (p_nom_min + additional capacity in proportion to p_nom_max) and then
    fixed, so the grid optimisation can no longer relocate or resize them.
    Dispatch stays free.
    """
    if not hasattr(self, "market_busmap"):
        logger.warning(
            "No market busmap available, storage investments are not fixed."
        )
        return

    free = H2_LOOP_CARRIERS if _optimize_h2_location(self) else ()
    jobs = [
        ("battery", "StorageUnit", self.network.storage_units,
         self.market_model.storage_units, STORAGE_UNIT_CARRIERS, "p_nom",
         ["bus"]),
        ("stores", "Store", self.network.stores, self.market_model.stores,
         STORE_CARRIERS, "e_nom", ["bus"]),
        ("store links", "Link", self.network.links, self.market_model.links,
         STORE_LINK_CARRIERS, "p_nom", ["bus0", "bus1"]),
    ]
    for name, component, grid_df, market_df, carriers, cap, keys in jobs:
        n, total, unmatched = _fix_component(
            self, grid_df, market_df, carriers, cap, keys, component, free
        )
        logger.info(
            "Fixed %s %s to the market investment (%.1f %s in total); "
            "%s groups without market counterpart stay extendable.",
            n,
            name,
            total / 1e3,
            "GWh" if cap == "e_nom" else "GW",
            unmatched,
        )


def fix_market_conversion_investments(self):
    """Carry the market investment in gas/H2 conversion links (H2_to_power,
    H2_to_CH4, CH4_to_H2) into the grid model.

    Without this, the grid optimisation decides these investments again
    from zero, while the market model dispatched the pre-market capacity.
    Capacities are distributed and fixed like the store links; dispatch
    stays free.
    """
    if not hasattr(self, "market_busmap"):
        logger.warning(
            "No market busmap available, conversion links are not fixed."
        )
        return

    n, total, unmatched = _fix_component(
        self,
        self.network.links,
        self.market_model.links,
        CONVERSION_LINK_CARRIERS,
        "p_nom",
        ["bus0", "bus1"],
        "Link",
        H2_LOOP_CARRIERS if _optimize_h2_location(self) else (),
    )
    logger.info(
        "Fixed %s gas/H2 conversion links to the market investment "
        "(%.2f GW in total); %s groups without market counterpart stay "
        "extendable.",
        n,
        total / 1e3,
        unmatched,
    )


def fix_market_interzonal_capacity(self):
    """Keep the German borders at their existing capacity in the grid model.

    Applies to AC lines and DC links between a German and a foreign market
    zone. The market model uses the existing capacity there
    (``fix_interzonal_capacity_in_market``), the grid model could expand it.
    Not affected: lines inside Germany (also between German zones), inside
    one market zone (e.g. DE-LU) and between two foreign zones.

    Minimum and maximum are set to the existing capacity and the components
    stay extendable. The total per zone pair and type must be the market
    capacity, otherwise a ``RuntimeError`` is raised.
    """
    # imported here to avoid a circular import
    from etrago.execute.market_optimization import _german_zones

    if not hasattr(self, "market_busmap"):
        raise RuntimeError(
            "fix_interzonal_capacity_in_grid needs the market busmap."
        )
    german = _german_zones(self, self.market_busmap)

    # Market links between AC zones: AC lines became "transshipment_" links,
    # both types have the carrier "DC". bus0/bus1 may be swapped.
    market = self.market_model.links
    market = market[market.carrier == "DC"]
    market_key = pd.Series(
        [
            (
                tuple(sorted((str(b0), str(b1)))),
                "AC" if str(name).startswith("transshipment_") else "DC",
            )
            for name, b0, b1 in zip(market.index, market.bus0, market.bus1)
        ],
        index=market.index,
        dtype=object,
    )
    market_cap = {
        key: float(market.loc[idx, "p_nom"].sum())
        for key, idx in market_key.groupby(market_key).groups.items()
    }

    count = {"AC": 0, "DC": 0}
    total = {"AC": 0.0, "DC": 0.0}
    for kind, df, carrier, nom in (
        ("AC", self.network.lines, "AC", "s_nom"),
        ("DC", self.network.links, "DC", "p_nom"),
    ):
        sel = df[df.carrier == carrier]
        zones = pd.DataFrame(
            {
                "z0": _market_bus(self, sel.bus0),
                "z1": _market_bus(self, sel.bus1),
            }
        )
        if zones.isna().any().any():
            raise RuntimeError(
                f"{kind} components without market zone: "
                f"{zones.index[zones.isna().any(axis=1)].tolist()}"
            )
        border = zones[zones.z0.isin(german) != zones.z1.isin(german)]
        pairs = pd.Series(
            [tuple(sorted(z)) for z in zip(border.z0, border.z1)],
            index=border.index,
            dtype=object,
        )
        for pair, idx in pairs.groupby(pairs).groups.items():
            existing = df.loc[idx, nom].astype(float)
            if (pair, kind) not in market_cap:
                raise RuntimeError(
                    f"No {kind} market link for the German border {pair} "
                    f"(grid components {list(idx)})."
                )
            target = market_cap[(pair, kind)]
            if abs(target - existing.sum()) > max(1.0, 1e-3 * existing.sum()):
                raise RuntimeError(
                    f"German border {pair} ({kind}): the market capacity "
                    f"({target:.1f} MW) is not the existing capacity "
                    f"({existing.sum():.1f} MW). Set "
                    "fix_interzonal_capacity_in_market to 'german' or 'all'."
                )
            df.loc[idx, f"{nom}_min"] = existing
            df.loc[idx, f"{nom}_max"] = existing
            count[kind] += len(idx)
            total[kind] += existing.sum()

    logger.info(
        "German borders fixed to the market capacity in the grid model: "
        "%s AC lines (%.2f GW), %s DC links (%.2f GW).",
        count["AC"],
        total["AC"] / 1e3,
        count["DC"],
        total["DC"] / 1e3,
    )


def add_redispatch_generators(
    self,
    factor_redispatch_cost,
    management_cost,
    time_depended_cost,
    fre_mangement_fee,
):
    """Add components and parameters to model redispatch with costs

    This function currently assumes that the market_model includes all
    generators and links for the spatial resolution of the grid optimization

    Returns
    -------
    None.

    """

    # Select generator and link components that are considered in redispatch
    # all others can be redispatched without any extra costs
    gens_redispatch = self.network.generators[
        (
            self.network.generators.carrier.isin(
                [
                    "coal",
                    "lignite",
                    "nuclear",
                    "oil",
                    "others",
                    "reservoir",
                    "run_of_river",
                    "solar",
                    "wind_offshore",
                    "wind_onshore",
                    "solar_rooftop",
                    "biomass",
                    "OCGT",
                ]
            )
            & (~self.network.generators.index.str.contains("ramp"))
        )
    ].index

    # this function is called here before p_max_pu is modified to set the
    # dispatch values from the market optimization.
    p_max_pu_all = self.network.get_switchable_as_dense(
        "Generator", "p_max_pu"
    ).copy()

    links_redispatch = self.network.links[
        (
            self.network.links.carrier.isin(["OCGT", "CCGT"])
            & (~self.network.links.index.str.contains("ramp"))
        )
    ].index

    management_cost_carrier = pd.Series(
        index=self.network.generators.loc[gens_redispatch].carrier.unique(),
        data=management_cost,
    )
    management_cost_carrier["OCGT"] = management_cost
    management_cost_carrier["CCGT"] = management_cost
    if fre_mangement_fee:
        management_cost_carrier[
            ["wind_onshore", "wind_offshore", "solar", "solar_rooftop"]
        ] = fre_mangement_fee

    management_cost_per_generator = management_cost_carrier.loc[
        self.network.generators.loc[gens_redispatch, "carrier"].values
    ]
    management_cost_per_generator.index = gens_redispatch

    management_cost_per_link = management_cost_carrier.loc[
        self.network.links.loc[links_redispatch, "carrier"].values
    ]
    management_cost_per_link.index = links_redispatch

    if time_depended_cost:
        management_cost_per_generator = pd.DataFrame(
            index=self.network.snapshots,
            columns=management_cost_per_generator.index,
        )
        management_cost_per_link = pd.DataFrame(
            index=self.network.snapshots,
            columns=management_cost_per_link.index,
        )
        for i in self.network.snapshots:
            management_cost_per_generator.loc[i, :] = (
                management_cost_carrier.loc[
                    self.network.generators.loc[
                        gens_redispatch, "carrier"
                    ].values
                ].values
            )

            management_cost_per_link.loc[i, :] = management_cost_carrier.loc[
                self.network.links.loc[links_redispatch, "carrier"].values
            ].values

    # Fix generator dispatch from market simulation:
    # Set p_max_pu of generators using results from (disaggregated) market
    # model
    self.network.generators_t.p_max_pu.loc[:, gens_redispatch] = (
        self.market_model.generators_t.p[gens_redispatch].mul(
            1 / self.market_model.generators.p_nom[gens_redispatch]
        )
    )

    # Set p_min_pu of generators using results from (disaggregated) market
    # model
    self.network.generators_t.p_min_pu.loc[:, gens_redispatch] = (
        self.market_model.generators_t.p[gens_redispatch].mul(
            1 / self.market_model.generators.p_nom[gens_redispatch]
        )
    )

    # Fix link dispatch (gas turbines) from market simulation
    # Set p_max_pu of links using results from (disaggregated) market model
    self.network.links_t.p_max_pu.loc[:, links_redispatch] = (
        self.market_model.links_t.p0[links_redispatch]
        .clip(lower=0.0)
        .mul(1 / self.market_model.links.p_nom[links_redispatch])
    )

    # Set p_min_pu of links using results from (disaggregated) market model
    self.network.links_t.p_min_pu.loc[:, links_redispatch] = (
        self.market_model.links_t.p0[links_redispatch]
        .clip(lower=0.0)
        .mul(1 / self.market_model.links.p_nom[links_redispatch])
    )

    # Calculate costs for redispatch
    # Extract prices per market zone from market model results
    market_price_per_bus = self.market_model.buses_t.marginal_price.copy()

    # Set market price for each disaggregated generator according to the bus
    # can be reduced liner by setting a factor_redispatch_cost
    market_price_per_generator = (
        market_price_per_bus.loc[
            :, self.market_model.generators.loc[gens_redispatch, "bus"]
        ]
        * factor_redispatch_cost
    )

    market_price_per_link = (
        market_price_per_bus.loc[
            :, self.market_model.links.loc[links_redispatch, "bus1"]
        ]
        * factor_redispatch_cost
    )

    if not time_depended_cost:
        market_price_per_generator = market_price_per_generator.median()
        market_price_per_generator.index = gens_redispatch
        market_price_per_link = market_price_per_link.median()
        market_price_per_link.index = links_redispatch
    else:
        market_price_per_generator.columns = gens_redispatch
        market_price_per_link.columns = links_redispatch
        market_price_per_generator = market_price_per_generator.loc[
            self.network.snapshots
        ]

    # Costs for ramp_up generators are first set the marginal_cost for each
    # generator
    if time_depended_cost:
        ramp_up_costs = pd.DataFrame(
            index=self.network.snapshots,
            columns=gens_redispatch,
        )
        for i in ramp_up_costs.index:
            ramp_up_costs.loc[i, gens_redispatch] = (
                self.network.generators.loc[
                    gens_redispatch, "marginal_cost"
                ].values
            )

    else:
        ramp_up_costs = self.network.generators.loc[
            gens_redispatch, "marginal_cost"
        ]

    # In case the market price is higher than the marginal_cost (e.g. for
    # renewables) ramp up costs are set to the market price. This way,
    # every generator gets at least the costs at the market.
    # In case the marginal cost are higher, e.g. because of fuel costs,
    # the real marginal price is payed for redispatch

    if time_depended_cost:
        ramp_up_costs[market_price_per_generator > ramp_up_costs] = (
            market_price_per_generator
        )

    else:
        ramp_up_costs[
            market_price_per_generator
            > self.network.generators.loc[gens_redispatch, "marginal_cost"]
        ] = market_price_per_generator

    ramp_up_costs = ramp_up_costs + management_cost_per_generator.values

    # Costs for ramp down generators consist of the market price
    # which is still payed for the generation. Fuel costs can be saved,
    # therefore the ramp down costs are reduced by the marginal costs
    if time_depended_cost:
        ramp_down_costs = (
            market_price_per_generator
            - self.network.generators.loc[
                gens_redispatch, "marginal_cost"
            ].values
        )
        ramp_down_costs.columns = gens_redispatch + " ramp_down"
    else:
        ramp_down_costs = (
            market_price_per_generator
            - self.network.generators.loc[
                gens_redispatch, "marginal_cost"
            ].values
        )
    ramp_down_costs = ramp_down_costs + management_cost_per_generator.values
    # Add ramp up generators to the network for the grid optimization
    # Marginal cost are incread by a management fee of 4 EUR/MWh
    self.network.madd(
        "Generator",
        gens_redispatch + " ramp_up",
        bus=self.network.generators.loc[gens_redispatch, "bus"].values,
        p_nom=self.network.generators.loc[gens_redispatch, "p_nom"].values,
        carrier=self.network.generators.loc[gens_redispatch, "carrier"].values,
    )

    if time_depended_cost:
        ramp_up_costs.columns += " ramp_up"
        self.network.generators_t.marginal_cost = pd.concat(
            [self.network.generators_t.marginal_cost, ramp_up_costs], axis=1
        )
    else:
        self.network.generators.loc[
            gens_redispatch + " ramp_up", "marginal_cost"
        ] = ramp_up_costs

    # Set maximum feed-in limit for ramp up generators based on feed-in of
    # (disaggregated) generators from the market optimization and potential
    # feedin time series

    self.network.generators_t.p_max_pu.loc[:, gens_redispatch + " ramp_up"] = (
        (
            p_max_pu_all.loc[:, gens_redispatch].mul(
                self.network.generators.loc[gens_redispatch, "p_nom"]
            )
            - (
                self.market_model.generators_t.p.loc[
                    self.network.snapshots, gens_redispatch
                ]
            )
        )
        .clip(lower=0.0)
        .mul(1 / self.network.generators.loc[gens_redispatch, "p_nom"])
        .values
    )

    # Add ramp up links to the network for the grid optimization
    # Marginal cost are incread by a management fee of 4 EUR/MWh
    if time_depended_cost:
        ramp_up_costs_links = pd.DataFrame(
            index=self.network.snapshots,
            columns=links_redispatch,
        )
        for i in ramp_up_costs.index:
            ramp_up_costs_links.loc[i, links_redispatch] = (
                self.network.links.loc[
                    links_redispatch, "marginal_cost"
                ].values
            )

        ramp_up_costs_links[
            market_price_per_link.loc[self.network.snapshots]
            > ramp_up_costs_links
        ] = market_price_per_link

    else:
        ramp_up_costs_links = self.network.links.loc[
            links_redispatch + " ramp_up", "marginal_cost"
        ]

        ramp_up_costs_links[
            market_price_per_link
            > self.network.links.loc[links_redispatch, "marginal_cost"]
        ] = market_price_per_link

    ramp_up_costs_links = ramp_up_costs_links + management_cost_per_link.values

    self.network.madd(
        "Link",
        links_redispatch + " ramp_up",
        bus0=self.network.links.loc[links_redispatch, "bus0"].values,
        bus1=self.network.links.loc[links_redispatch, "bus1"].values,
        p_nom=self.network.links.loc[links_redispatch, "p_nom"].values,
        carrier=self.network.links.loc[links_redispatch, "carrier"].values,
        efficiency=self.network.links.loc[
            links_redispatch, "efficiency"
        ].values,
    )

    if time_depended_cost:
        ramp_up_costs_links.columns += " ramp_up"
        self.network.links_t.marginal_cost = pd.concat(
            [self.network.links_t.marginal_cost, ramp_up_costs_links], axis=1
        )
    else:
        self.network.links.loc[
            links_redispatch + " ramp_up", "marginal_cost"
        ] = ramp_up_costs_links

    # Set maximum feed-in limit for ramp up links based on feed-in of
    # (disaggregated) links from the market optimization
    self.network.links_t.p_max_pu.loc[:, links_redispatch + " ramp_up"] = (
        (
            self.network.links.loc[links_redispatch, "p_nom"]
            - (
                self.market_model.links_t.p0.loc[
                    self.network.snapshots, links_redispatch
                ]
            )
        )
        .clip(lower=0.0)
        .mul(1 / self.network.links.loc[links_redispatch, "p_nom"])
        .values
    )

    # Add ramp down generators to the network for the grid optimization
    # Marginal cost are incread by a management fee of 4 EUR/MWh, since the
    # feedin is negative, the costs are multiplyed by (-1)
    self.network.madd(
        "Generator",
        gens_redispatch + " ramp_down",
        bus=self.network.generators.loc[gens_redispatch, "bus"].values,
        p_nom=self.network.generators.loc[gens_redispatch, "p_nom"].values,
        carrier=self.network.generators.loc[gens_redispatch, "carrier"].values,
    )

    if time_depended_cost:
        self.network.generators_t.marginal_cost = pd.concat(
            [self.network.generators_t.marginal_cost, -ramp_down_costs], axis=1
        )
    else:
        self.network.generators.loc[
            gens_redispatch + " ramp_down", "marginal_cost"
        ] = -(ramp_down_costs.values)

    # Ramp down generators can not feed-in addtional energy
    self.network.generators_t.p_max_pu.loc[
        :, gens_redispatch + " ramp_down"
    ] = 0.0
    # Ramp down can be at maximum as high as the feed-in of the
    # (disaggregated) generators in the market model
    self.network.generators_t.p_min_pu.loc[
        :, gens_redispatch + " ramp_down"
    ] = (
        -(
            self.market_model.generators_t.p.loc[
                self.network.snapshots, gens_redispatch
            ]
            .clip(lower=0.0)
            .mul(1 / self.network.generators.loc[gens_redispatch, "p_nom"])
        )
    ).values

    # Add ramp down links to the network for the grid optimization
    # Marginal cost are currently only the management fee of 4 EUR/MWh,
    # other costs are somehow complicated due to the gas node and fuel costs
    # this is still an open ToDO.
    self.network.madd(
        "Link",
        links_redispatch + " ramp_down",
        bus0=self.network.links.loc[links_redispatch, "bus0"].values,
        bus1=self.network.links.loc[links_redispatch, "bus1"].values,
        p_nom=self.network.links.loc[links_redispatch, "p_nom"].values,
        marginal_cost=-(management_cost),
        carrier=self.network.links.loc[links_redispatch, "carrier"].values,
        efficiency=self.network.links.loc[
            links_redispatch, "efficiency"
        ].values,
    )

    # Ramp down links can not feed-in addtional energy
    self.network.links_t.p_max_pu.loc[:, links_redispatch + " ramp_down"] = 0.0

    # Ramp down can be at maximum as high as the feed-in of the
    # (disaggregated) links in the market model
    self.network.links_t.p_min_pu.loc[:, links_redispatch + " ramp_down"] = (
        -(
            self.market_model.links_t.p0.loc[
                self.network.snapshots, links_redispatch
            ]
            .clip(lower=0.0)
            .mul(1 / self.network.links.loc[links_redispatch, "p_nom"])
        )
    ).values

    # Check if the network contains any problems
    self.network.consistency_check()

    # just for the current status2019 scenario a quick fix for buses which
    # do not have a connection
    # self.network.buses.drop(
    #     self.network.buses[
    #         self.network.buses.index.isin(['47085', '47086', '37865', '37870'
    #                                        ])].index, inplace=True)


def extra_functionality():
    return None
