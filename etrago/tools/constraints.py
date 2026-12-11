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
Constraints.py includes additional constraints for eTraGo-optimizations
"""

import logging
import time
import os

from pyomo.environ import Constraint, ConstraintList
from pypsa.descriptors import (
    expand_series,
    get_switchable_as_dense as get_as_dense,
)
from pypsa.optimization.compat import get_var, define_constraints, linexpr
import numpy as np
import pandas as pd
import pyomo.environ as po
import saio
import sqlalchemy
from sqlalchemy.orm import sessionmaker

if "READTHEDOCS" not in os.environ:
    from etrago.tools import db

logger = logging.getLogger(__name__)

__copyright__ = (
    "Flensburg University of Applied Sciences, "
    "Europa-Universität Flensburg, "
    "Centre for Sustainable Energy Systems, "
    "DLR-Institute for Networked Energy Systems"
)
__license__ = "GNU Affero General Public License Version 3 (AGPL-3.0)"
__author__ = """ulfmueller, s3pp, wolfbunke, mariusves, lukasol, AmeliaNadal,
CarlosEpia, ClaraBuettner, KathiEsterl"""


def _get_crossborder_components(network, cntr="all"):
    """
    Identifies foreign buses and crossborder ac- and dc-lines for all foreign
    countries or only one specific.

    Parameters
    ----------
    network : :class:`pypsa.Network
        Overall container of PyPSA
    cntr : str, optional
        Country code of the returned buses and lines. The default is 'all'.

    Returns
    -------
    buses_de : pandas.base.Index
        Index of buses located in Germany
    buses_for : pandas.base.Index
        Index of buses located in selected country
    cb0 : pandas.base.Index
        Index of ac-lines from foreign country to Germany
    cb1 : pandas.base.Index
        Index of ac-lines from Germany to foreign country
    cb0_link : pandas.base.Index
        Index of dc-lines from foreign country to Germany
    cb1_link : pandas.base.Index
        Index of dc-lines from Germany to foreign country

    """
    buses_de = network.buses.index[network.buses.country == "DE"]

    if cntr == "all":
        buses_for = network.buses.index[network.buses.country != "DE"]
    else:
        buses_for = network.buses.index[network.buses.country == cntr]

    cb0 = network.lines.index[
        (network.lines.bus0.isin(buses_for))
        & (network.lines.bus1.isin(buses_de))
    ]

    cb1 = network.lines.index[
        (network.lines.bus1.isin(buses_for))
        & (network.lines.bus0.isin(buses_de))
    ]

    cb0_link = network.links.index[
        (network.links.bus0.isin(buses_for))
        & (network.links.bus1.isin(buses_de))
        & (network.links.carrier == "DC")
    ]

    cb1_link = network.links.index[
        (network.links.bus0.isin(buses_de))
        & (network.links.bus1.isin(buses_for))
        & (network.links.carrier == "DC")
    ]

    return buses_de, buses_for, cb0, cb1, cb0_link, cb1_link


def _max_line_ext(self, network, snapshots):
    """
    Extra-functionality that limits overall line expansion to a multiple
    of existing capacity.

    Parameters
    ----------
    network : :class:`pypsa.Network
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps considered in the optimization

    Returns
    -------
    None

    """

    lines_snom = network.lines.s_nom_min.sum()

    links_elec = network.links[network.links.carrier == "DC"]
    links_index = links_elec.index
    links_pnom = links_elec.p_nom_min.sum()

    def _rule(m):
        lines_opt = sum(
            m.passive_branch_s_nom[index]
            for index in m.passive_branch_s_nom_index
        )

        links_opt = sum(m.link_p_nom[index] for index in links_index)

        return (lines_opt + links_opt) <= (
            lines_snom + links_pnom
        ) * self.args["extra_functionality"]["max_line_ext"]

    network.model.max_line_ext = Constraint(rule=_rule)


def _max_line_ext_nmp(self, network, snapshots):
    """
    Extra-functionality that limits overall line expansion to a multiple
    of existing capacity without pyomo.

    Parameters
    ----------
    network : :class:`pypsa.Network
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps considered in the optimization

    Returns
    -------
    None.

    """

    lines_snom = network.lines.s_nom.sum()

    links_elec = network.links[network.links.carrier == "DC"]
    links_index = links_elec.index
    links_pnom = links_elec.p_nom_min.sum()

    get_var(network, "Line", "s_nom")

    def _rule(m):
        lines_opt = sum(
            m.passive_branch_s_nom[index]
            for index in m.passive_branch_s_nom_index
        )

        links_opt = sum(m.link_p_nom[index] for index in links_index)

        return (lines_opt + links_opt) <= (
            lines_snom + links_pnom
        ) * self.args["extra_functionality"]["max_line_ext"]

    network.model.max_line_ext = Constraint(rule=_rule)


def _max_battery_expansion_germany(self, network, snapshots):
    """
    Set maximum expanded capacity of batteries in Germany.

    Parameters
    ----------
    network : :class:`pypsa.Network
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps considered in the optimization

    Returns
    -------
    None.

    """
    home_battery_capacity = network.storage_units[
        network.storage_units.carrier == "battery"
    ].p_nom_min.sum()

    batteries = network.storage_units[
        (network.storage_units.carrier == "battery")
        & (
            network.storage_units.bus.isin(
                network.buses[network.buses.country == "DE"].index
            )
        )
    ]

    def _rule_max(m):
        batteries_opt = sum(
            m.storage_p_nom[index] for index in batteries.index
        )
        return batteries_opt <= (1) * (
            self.args["extra_functionality"]["max_battery_expansion_germany"]
            + home_battery_capacity
        )

    network.model.max_battery_ext = Constraint(rule=_rule_max)


def _fixed_battery_expansion_germany(self, network, snapshots):
    """
    Define the overall expanded capacity of batteries in Germany.
    To avoid nummerical problems, a difference of 0.1% is allowed.

    Parameters
    ----------
    network : :class:`pypsa.Network
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps considered in the optimization

    Returns
    -------
    None.

    """
    home_battery_capacity = network.storage_units[
        network.storage_units.carrier == "battery"
    ].p_nom_min.sum()

    batteries = network.storage_units[
        (network.storage_units.carrier == "battery")
        & (
            network.storage_units.bus.isin(
                network.buses[network.buses.country == "DE"].index
            )
        )
    ]

    def _rule_min(m):
        batteries_opt = sum(
            m.storage_p_nom[index] for index in batteries.index
        )
        return (batteries_opt) >= (0.999) * (
            self.args["extra_functionality"]["fixed_battery_expansion_germany"]
            + home_battery_capacity
        )

    def _rule_max(m):
        batteries_opt = sum(
            m.storage_p_nom[index] for index in batteries.index
        )
        return batteries_opt <= (1.001) * (
            self.args["extra_functionality"]["fixed_battery_expansion_germany"]
            + home_battery_capacity
        )

    network.model.min_battery_ext = Constraint(rule=_rule_min)
    network.model.max_battery_ext = Constraint(rule=_rule_max)


def _min_ely_capacity_germany(self, network, snapshots):
    """
    Define the overall expanded capacity of batteries in Germany.
    To avoid nummerical problems, a difference of 0.1% is allowed.

    Parameters
    ----------
    network : :class:`pypsa.Network
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps considered in the optimization

    Returns
    -------
    None.

    """
    ely_de = network.links[
        (network.links.carrier == "power_to_H2")
        & (
            network.links.bus0.isin(
                network.buses[network.buses.country == "DE"].index
            )
        )
    ]

    def _rule_min(m):
        ely_opt = sum(m.link_p_nom[index] for index in ely_de.index)
        return (ely_opt) >= (
            self.args["extra_functionality"]["min_ely_capacity_germany"]
        )

    network.model.min_ely_ext_germany = Constraint(rule=_rule_min)


def _min_ely_capacity_germany_linopy(self, network, snapshots):
    """
    Define the overall expanded capacity of batteries in Germany.
    To avoid nummerical problems, a difference of 0.1% is allowed.

    Parameters
    ----------
    network : :class:`pypsa.Network
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps considered in the optimization

    Returns
    -------
    None.

    """
    ely_de = list(
        network.links[
            (network.links.carrier == "power_to_H2")
            & (
                network.links.bus0.isin(
                    network.buses[network.buses.country == "DE"].index
                )
            )
        ].index
    )

    if len(ely_de) > 0:
        define_constraints(
            network,
            get_var(network, "Link", "p_nom").loc[:, ely_de].sum(),
            ">=",
            (self.args["extra_functionality"]["min_ely_capacity_germany"]),
            "Global",
            "min_electrolysis_germany",
        )


def _min_renewable_share_nmp(self, network, snapshots):
    """
    Extra-functionality that limits the minimum share of renewable generation.
    Add key 'min_renewable_share' and minimal share in p.u. as float
    to args.extra_functionality.

    Parameters
    ----------
    network : :class:`pypsa.Network
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps considered in the optimization

    Returns
    -------
    None.

    """

    renewables = [
        "biomass",
        "central_biomass_CHP",
        "industrial_biomass_CHP",
        "solar",
        "solar_rooftop",
        "wind_offshore",
        "wind_onshore",
        "run_of_river",
        "other_renewable",
        "central_biomass_CHP_heat",
        "solar_thermal_collector",
        "geo_thermal",
    ]

    res = network.generators.index[network.generators.carrier.isin(renewables)]

    renew = (
        get_var(network, "Generator", "p")
        .loc[network.snapshots, res]
        .mul(network.snapshot_weightings.generators, axis=0)
    )
    total = get_var(network, "Generator", "p").mul(
        network.snapshot_weightings.generators, axis=0
    )

    renew_production = linexpr((1, renew)).sum().sum()
    total_production = (
        linexpr(
            (-self.args["extra_functionality"]["min_renewable_share"], total)
        )
        .sum()
        .sum()
    )

    expr = renew_production + total_production

    define_constraints(network, expr, ">=", 0, "Generator", "min_renew_share")


def _min_renewable_share(self, network, snapshots):
    """
    Extra-functionality that limits the minimum share of renewable generation.
    Add key 'min_renewable_share' and minimal share in p.u. as float
    to args.extra_functionality.

    Parameters
    ----------
    network : :class:`pypsa.Network
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps considered in the optimization

    Returns
    -------
    None.

    """

    renewables = [
        "biomass",
        "central_biomass_CHP",
        "industrial_biomass_CHP",
        "solar",
        "solar_rooftop",
        "wind_offshore",
        "wind_onshore",
        "run_of_river",
        "other_renewable",
        "CH4_biogas",
        "central_biomass_CHP_heat",
        "solar_thermal_collector",
        "geo_thermal",
    ]

    res = list(
        network.generators.index[network.generators.carrier.isin(renewables)]
    )

    total = list(network.generators.index)

    def _rule(m):
        renewable_production = sum(
            m.generator_p[gen, sn] * network.snapshot_weightings.generators[sn]
            for gen in res
            for sn in snapshots
        )
        total_production = sum(
            m.generator_p[gen, sn] * network.snapshot_weightings.generators[sn]
            for gen in total
            for sn in snapshots
        )

        return (
            renewable_production
            >= total_production
            * self.args["extra_functionality"]["min_renewable_share"]
        )

    network.model.min_renewable_share = Constraint(rule=_rule)


def _max_redispatch(self, network, snapshots):
    """
    Extra-functionality that limits the maximum usage of redispatch.
    Add key 'max_redispatch' and maximual amount of redispatch in MWh
    to args.extra_functionality.

    Parameters
    ----------
    network : :class:`pypsa.Network
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps considered in the optimization

    Returns
    -------
    None.

    """

    ramp_up = list(
        network.generators.index[
            network.generators.index.str.contains("ramp_up")
        ]
    )
    ramp_up_links = list(
        network.links.index[network.links.index.str.contains("ramp_up")]
    )

    def _rule(m):
        redispatch_gens = sum(
            m.generator_p[gen, sn] * network.snapshot_weightings.generators[sn]
            for gen in ramp_up
            for sn in snapshots
        )
        redispatch_links = sum(
            m.link_p[gen, sn]
            * network.links.loc[gen, "efficiency"]
            * network.snapshot_weightings.generators[sn]
            for gen in ramp_up_links
            for sn in snapshots
        )
        return (redispatch_gens + redispatch_links) <= self.args[
            "extra_functionality"
        ]["max_redispatch"]

    if len(ramp_up) > 0 or len(ramp_up_links) > 0:
        network.model.max_redispatch = Constraint(rule=_rule)
    else:
        print("""Constraint max_redispatch was not added,
              there are no redispatch generators or links.""")


def _max_redispatch_ramp_down(self, network, snapshots):
    """
    Extra-functionality that limits the maximum usage of redispatch.
    Add key 'max_redispatch' and maximual amount of redispatch in MWh
    to args.extra_functionality.

    Parameters
    ----------
    network : :class:`pypsa.Network
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps considered in the optimization

    Returns
    -------
    None.

    """

    ramp_up = list(
        network.generators.index[
            network.generators.index.str.contains("ramp_down")
        ]
    )
    ramp_up_links = list(
        network.links.index[network.links.index.str.contains("ramp_down")]
    )

    def _rule(m):
        redispatch_gens = sum(
            m.generator_p[gen, sn] * network.snapshot_weightings.generators[sn]
            for gen in ramp_up
            for sn in snapshots
        )
        redispatch_links = sum(
            m.link_p[gen, sn]
            * network.links.loc[gen, "efficiency"]
            * network.snapshot_weightings.generators[sn]
            for gen in ramp_up_links
            for sn in snapshots
        )
        return (redispatch_gens + redispatch_links) >= self.args[
            "extra_functionality"
        ]["max_redispatch_ramp_down"]

    if len(ramp_up) > 0 or len(ramp_up_links) > 0:
        network.model.max_redispatch_ramp_down = Constraint(rule=_rule)
    else:
        print("""Constraint max_redispatch was not added,
              there are no redispatch generators or links.""")


def _max_redispatch_linopy(self, network, snapshots):
    """
    Extra-functionality that limits the maximum usage of redispatch.
    Add key 'max_redispatch' and maximual amount of redispatch in MWh
    to args.extra_functionality.

    Parameters
    ----------
    network : :class:`pypsa.Network
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps considered in the optimization

    Returns
    -------
    None.

    """

    ramp_up = list(
        network.generators.index[
            (network.generators.index.str.contains("ramp_up"))
        ]
    )
    ramp_up_links = list(
        network.links.index[(network.links.index.str.contains("ramp_up"))]
    )

    if len(ramp_up) > 0 or len(ramp_up_links) > 0:
        define_constraints(
            network,
            get_var(network, "Generator", "p").loc[:, ramp_up].sum()
            + get_var(network, "Link", "p").loc[:, ramp_up_links].sum(),
            "<=",
            (self.args["extra_functionality"]["max_redispatch"]),
            "Global",
            "max_redispatch",
        )
    else:
        print("""Constraint max_redispatch_germany was not added,
              there are no redispatch generators or links.""")


def _max_redispatch_germany(self, network, snapshots):
    """
    Extra-functionality that limits the maximum usage of redispatch in Germany.
    Add key 'max_redispatch_germany' and maximual amount of redispatch in MWh
    in Germany to args.extra_functionality. The redispatch in other countries
    is not limited in this constraint.

    Parameters
    ----------
    network : :class:`pypsa.Network
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps considered in the optimization

    Returns
    -------
    None.

    """

    ramp_up = list(
        network.generators.index[
            (network.generators.index.str.contains("ramp_up"))
            & (
                network.generators.bus.isin(
                    network.buses.index[network.buses.country == "DE"]
                )
            )
        ]
    )
    ramp_up_links = list(
        network.links.index[
            (network.links.index.str.contains("ramp_up"))
            & (
                network.links.bus0.isin(
                    network.buses.index[network.buses.country == "DE"]
                )
            )
        ]
    )

    def _rule(m):
        redispatch_gens = sum(
            m.generator_p[gen, sn] * network.snapshot_weightings.generators[sn]
            for gen in ramp_up
            for sn in snapshots
        )
        redispatch_links = sum(
            m.link_p[gen, sn]
            * network.links.loc[gen, "efficiency"]
            * network.snapshot_weightings.generators[sn]
            for gen in ramp_up_links
            for sn in snapshots
        )
        return (redispatch_gens + redispatch_links) <= self.args[
            "extra_functionality"
        ]["max_redispatch_germany"]

    if len(ramp_up) > 0 or len(ramp_up_links) > 0:
        network.model.max_redispatch = Constraint(rule=_rule)
    else:
        print("""Constraint max_redispatch_germany was not added,
              there are no redispatch generators or links.""")


def _max_redispatch_germany_linopy(self, network, snapshots):
    """
    Extra-functionality that limits the maximum usage of redispatch in Germany.
    Add key 'max_redispatch_germany' and maximual amount of redispatch in MWh
    in Germany to args.extra_functionality. The redispatch in other countries
    is not limited in this constraint.

    Parameters
    ----------
    network : :class:`pypsa.Network
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps considered in the optimization

    Returns
    -------
    None.

    """

    ramp_up = list(
        network.generators.index[
            (network.generators.index.str.contains("ramp_up"))
            & (
                network.generators.bus.isin(
                    network.buses.index[network.buses.country == "DE"]
                )
            )
        ]
    )
    ramp_up_links = list(
        network.links.index[
            (network.links.index.str.contains("ramp_up"))
            & (
                network.links.bus0.isin(
                    network.buses.index[network.buses.country == "DE"]
                )
            )
        ]
    )

    if len(ramp_up) > 0 or len(ramp_up_links) > 0:
        define_constraints(
            network,
            get_var(network, "Generator", "p").loc[:, ramp_up].sum()
            + get_var(network, "Link", "p").loc[:, ramp_up_links].sum(),
            "<=",
            (self.args["extra_functionality"]["max_redispatch_germany"]),
            "Global",
            "max_redispatch_germany",
        )
    else:
        print("""Constraint max_redispatch_germany was not added,
              there are no redispatch generators or links.""")


def _cross_border_flow(self, network, snapshots):
    """
    Extra_functionality that limits overall AC crossborder flows from/to
    Germany. Add key 'cross_border_flow' and array with minimal and maximal
    import/export
    Example: {'cross_border_flow': [-x, y]} (with x Import, y Export)

    Parameters
    ----------
    network : :class:`pypsa.Network
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps considered in the optimization

    Returns
    -------
    None.

    """

    (
        buses_de,
        buses_for,
        cb0,
        cb1,
        cb0_link,
        cb1_link,
    ) = _get_crossborder_components(network)

    export = pd.Series(
        data=self.args["extra_functionality"]["cross_border_flow"]
    )

    def _rule_min(m):
        cb_flow = (
            -sum(
                m.passive_branch_p["Line", line, sn]
                * network.snapshot_weightings.objective[sn]
                for line in cb0
                for sn in snapshots
            )
            + sum(
                m.passive_branch_p["Line", line, sn]
                * network.snapshot_weightings.objective[sn]
                for line in cb1
                for sn in snapshots
            )
            - sum(
                m.link_p[link, sn] * network.snapshot_weightings.objective[sn]
                for link in cb0_link
                for sn in snapshots
            )
            + sum(
                m.link_p[link, sn] * network.snapshot_weightings.objective[sn]
                for link in cb1_link
                for sn in snapshots
            )
        )
        return cb_flow >= export[0]

    def _rule_max(m):
        cb_flow = (
            -sum(
                m.passive_branch_p["Line", line, sn]
                * network.snapshot_weightings.objective[sn]
                for line in cb0
                for sn in snapshots
            )
            + sum(
                m.passive_branch_p["Line", line, sn]
                * network.snapshot_weightings.objective[sn]
                for line in cb1
                for sn in snapshots
            )
            - sum(
                m.link_p[link, sn] * network.snapshot_weightings.objective[sn]
                for link in cb0_link
                for sn in snapshots
            )
            + sum(
                m.link_p[link, sn] * network.snapshot_weightings.objective[sn]
                for link in cb1_link
                for sn in snapshots
            )
        )
        return cb_flow <= export[1]

    network.model.cross_border_flows_min = Constraint(rule=_rule_min)
    network.model.cross_border_flows_max = Constraint(rule=_rule_max)


def _cross_border_flow_nmp(self, network, snapshots):
    """
    Extra_functionality that limits overall crossborder flows from/to Germany.
    Add key 'cross_border_flow' and array with minimal and maximal
    import/export
    Example: {'cross_border_flow': [-x, y]} (with x Import, y Export)

    Parameters
    ----------
    network : :class:`pypsa.Network
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps considered in the optimization

    Returns
    -------
    None.

    """

    (
        buses_de,
        buses_for,
        cb0,
        cb1,
        cb0_link,
        cb1_link,
    ) = _get_crossborder_components(network)

    export = pd.Series(
        data=self.args["extra_functionality"]["cross_border_flow"]
    )

    cb0_flow = (
        get_var(network, "Line", "s")
        .loc[snapshots, cb0]
        .mul(network.snapshot_weightings.objective, axis=0)
    )

    cb1_flow = (
        get_var(network, "Line", "s")
        .loc[snapshots, cb1]
        .mul(network.snapshot_weightings.objective, axis=0)
    )

    cb0_link_flow = (
        get_var(network, "Link", "p")
        .loc[snapshots, cb0_link]
        .mul(network.snapshot_weightings.objective, axis=0)
    )

    cb1_link_flow = (
        get_var(network, "Link", "p")
        .loc[snapshots, cb1_link]
        .mul(network.snapshot_weightings.objective, axis=0)
    )

    expr = (
        linexpr((-1, cb0_flow)).sum().sum()
        + linexpr((1, cb1_flow)).sum().sum()
        + linexpr((-1, cb0_link_flow)).sum().sum()
        + linexpr((1, cb1_link_flow)).sum().sum()
    )

    define_constraints(network, expr, ">=", export[0], "Line", "min_cb_flow")
    define_constraints(network, expr, "<=", export[1], "Line", "max_cb_flow")


def _cross_border_flow_linopy(self, network, snapshots):
    """
    Extra_functionality that limits overall crossborder flows from/to Germany.
    Add key 'cross_border_flow' and array with minimal and maximal
    import/export
    Example: {'cross_border_flow': [-x, y]} (with x Import, y Export)

    Parameters
    ----------
    network : :class:`pypsa.Network
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps considered in the optimization

    Returns
    -------
    None.

    """
    (
        buses_de,
        buses_for,
        cb0,
        cb1,
        cb0_link,
        cb1_link,
    ) = _get_crossborder_components(network)

    export = pd.Series(
        data=self.args["extra_functionality"]["cross_border_flow"]
    )

    if not network.lines.empty:
        define_constraints(
            network,
            get_var(network, "Line", "s").loc[:, cb1].sum()
            - get_var(network, "Line", "s").loc[:, cb0].sum()
            + get_var(network, "Link", "p").loc[:, cb1_link].sum()
            - get_var(network, "Link", "p").loc[:, cb0_link].sum(),
            ">=",
            (export[0]),
            "Global",
            "min_cross_border",
        )

        define_constraints(
            network,
            get_var(network, "Line", "s").loc[:, cb1].sum()
            - get_var(network, "Line", "s").loc[:, cb0].sum()
            + get_var(network, "Link", "p").loc[:, cb1_link].sum()
            - get_var(network, "Link", "p").loc[:, cb0_link].sum(),
            "<=",
            (export[1]),
            "Global",
            "max_cross_border",
        )
    else:
        define_constraints(
            network,
            get_var(network, "Link", "p").loc[:, cb1_link].sum()
            - get_var(network, "Link", "p").loc[:, cb0_link].sum(),
            ">=",
            (export[0]),
            "Global",
            "min_cross_border",
        )

        define_constraints(
            network,
            get_var(network, "Link", "p").loc[:, cb1_link].sum()
            - get_var(network, "Link", "p").loc[:, cb0_link].sum(),
            "<=",
            (export[1]),
            "Global",
            "max_cross_border",
        )


def _cross_border_flow_per_country_nmp(self, network, snapshots):
    """
    Extra_functionality that limits AC crossborder flows for each given
    foreign country from/to Germany.
    Add key 'cross_border_flow_per_country' to args.extra_functionality and
    define dictionary of country keys and desired limitations of im/exports
    in MWh
    Example: {'cross_border_flow_per_country': {'DK':[-X, Y], 'FR':[0,0]}}

    Parameters
    ----------
    network : :class:`pypsa.Network
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps considered in the optimization

    Returns
    -------
    None.

    """

    buses_de = network.buses.index[network.buses.country == "DE"]

    countries = network.buses.country.unique()

    export_per_country = pd.DataFrame(
        data=self.args["extra_functionality"]["cross_border_flow_per_country"]
    ).transpose()

    for cntr in export_per_country.index:
        if cntr in countries:
            (
                buses_de,
                buses_for,
                cb0,
                cb1,
                cb0_link,
                cb1_link,
            ) = _get_crossborder_components(network, cntr)

            cb0_flow = (
                get_var(network, "Line", "s")
                .loc[snapshots, cb0]
                .mul(network.snapshot_weightings.objective, axis=0)
            )

            cb1_flow = (
                get_var(network, "Line", "s")
                .loc[snapshots, cb1]
                .mul(network.snapshot_weightings.objective, axis=0)
            )

            cb0_link_flow = (
                get_var(network, "Link", "p")
                .loc[snapshots, cb0_link]
                .mul(network.snapshot_weightings.objective, axis=0)
            )

            cb1_link_flow = (
                get_var(network, "Link", "p")
                .loc[snapshots, cb1_link]
                .mul(network.snapshot_weightings.objective, axis=0)
            )

            expr = (
                linexpr((-1, cb0_flow)).sum().sum()
                + linexpr((1, cb1_flow)).sum().sum()
                + linexpr((-1, cb0_link_flow)).sum().sum()
                + linexpr((1, cb1_link_flow)).sum().sum()
            )

            define_constraints(
                network,
                expr,
                ">=",
                export_per_country[cntr][0],
                "Line",
                "min_cb_flow_" + cntr,
            )
            define_constraints(
                network,
                expr,
                "<=",
                export_per_country[cntr][1],
                "Line",
                "max_cb_flow_" + cntr,
            )


def _cross_border_flow_per_country(self, network, snapshots):
    """
    Extra_functionality that limits AC crossborder flows for each given
    foreign country from/to Germany.
    Add key 'cross_border_flow_per_country' to args.extra_functionality and
    define dictionary of country keys and desired limitations of im/exports
    in MWh
    Example: {'cross_border_flow_per_country': {'DK':[-X, Y], 'FR':[0,0]}}

    Parameters
    ----------
    network : :class:`pypsa.Network
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps considered in the optimization

    Returns
    -------
    None.

    """

    buses_de = network.buses.index[network.buses.country == "DE"]

    countries = network.buses.country.unique()

    export_per_country = pd.DataFrame(
        data=self.args["extra_functionality"]["cross_border_flow_per_country"]
    ).transpose()

    for cntr in export_per_country.index:
        if cntr in countries:
            (
                buses_de,
                buses_for,
                cb0,
                cb1,
                cb0_link,
                cb1_link,
            ) = _get_crossborder_components(network, cntr)

            def _rule_min(m):
                cb_flow = (
                    -sum(
                        m.passive_branch_p["Line", line, sn]
                        * network.snapshot_weightings.objective[sn]
                        for line in cb0
                        for sn in snapshots
                    )
                    + sum(
                        m.passive_branch_p["Line", line, sn]
                        * network.snapshot_weightings.objective[sn]
                        for line in cb1
                        for sn in snapshots
                    )
                    - sum(
                        m.link_p[link, sn]
                        * network.snapshot_weightings.objective[sn]
                        for link in cb0_link
                        for sn in snapshots
                    )
                    + sum(
                        m.link_p[link, sn]
                        * network.snapshot_weightings.objective[sn]
                        for link in cb1_link
                        for sn in snapshots
                    )
                )
                return cb_flow >= export_per_country[0][cntr]

            setattr(
                network.model,
                "min_cross_border-" + cntr,
                Constraint(rule=_rule_min),
            )

            def _rule_max(m):
                cb_flow = (
                    -sum(
                        m.passive_branch_p["Line", line, sn]
                        * network.snapshot_weightings.objective[sn]
                        for line in cb0
                        for sn in snapshots
                    )
                    + sum(
                        m.passive_branch_p["Line", line, sn]
                        * network.snapshot_weightings.objective[sn]
                        for line in cb1
                        for sn in snapshots
                    )
                    - sum(
                        m.link_p[link, sn]
                        * network.snapshot_weightings.objective[sn]
                        for link in cb0_link
                        for sn in snapshots
                    )
                    + sum(
                        m.link_p[link, sn]
                        * network.snapshot_weightings.objective[sn]
                        for link in cb1_link
                        for sn in snapshots
                    )
                )
                return cb_flow <= export_per_country[1][cntr]

            setattr(
                network.model,
                "max_cross_border-" + cntr,
                Constraint(rule=_rule_max),
            )


def _cross_border_flow_per_country_linopy(self, network, snapshots):
    """
    Extra_functionality that limits AC crossborder flows for each given
    foreign country from/to Germany.
    Add key 'cross_border_flow_per_country' to args.extra_functionality and
    define dictionary of country keys and desired limitations of im/exports
    in MWh
    Example: {'cross_border_flow_per_country': {'DK':[-X, Y], 'FR':[0,0]}}

    Parameters
    ----------
    network : :class:`pypsa.Network
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps considered in the optimization

    Returns
    -------
    None.

    """

    buses_de = network.buses.index[network.buses.country == "DE"]

    countries = network.buses.country.unique()

    export_per_country = pd.DataFrame(
        data=self.args["extra_functionality"]["cross_border_flow_per_country"]
    ).transpose()

    for cntr in export_per_country.index:
        if cntr in countries:
            (
                buses_de,
                buses_for,
                cb0,
                cb1,
                cb0_link,
                cb1_link,
            ) = _get_crossborder_components(network, cntr)

            if not network.lines.empty:
                define_constraints(
                    network,
                    get_var(network, "Line", "s").loc[:, cb1].sum()
                    - get_var(network, "Line", "s").loc[:, cb0].sum()
                    + get_var(network, "Link", "p").loc[:, cb1_link].sum()
                    - get_var(network, "Link", "p").loc[:, cb0_link].sum(),
                    ">=",
                    (export_per_country[0][cntr]),
                    "Global",
                    "min_cross_border-" + cntr,
                )

                define_constraints(
                    network,
                    get_var(network, "Line", "s").loc[:, cb1].sum()
                    - get_var(network, "Line", "s").loc[:, cb0].sum()
                    + get_var(network, "Link", "p").loc[:, cb1_link].sum()
                    - get_var(network, "Link", "p").loc[:, cb0_link].sum(),
                    "<=",
                    (export_per_country[1][cntr]),
                    "Global",
                    "max_cross_border-" + cntr,
                )
            else:
                define_constraints(
                    network,
                    get_var(network, "Link", "p").loc[:, cb1_link].sum()
                    - get_var(network, "Link", "p").loc[:, cb0_link].sum(),
                    ">=",
                    (export_per_country[0][cntr]),
                    "Global",
                    "min_cross_border-" + cntr,
                )

                define_constraints(
                    network,
                    get_var(network, "Link", "p").loc[:, cb1_link].sum()
                    - get_var(network, "Link", "p").loc[:, cb0_link].sum(),
                    "<=",
                    (export_per_country[1][cntr]),
                    "Global",
                    "max_cross_border-" + cntr,
                )


def _generation_potential(network, carrier, cntr="all"):
    """
    Function that calculates the generation potential for chosen carriers and
    countries.

    Parameters
    ----------
    network : :class:`pypsa.Network
        Overall container of PyPSA
    carrier : str
        Energy carrier of generator
    cntr : str, optional
        Country code or 'all'. The default is 'all'.

    Returns
    -------
    gens : pandas.base.Index
        Index of generators with given carrier in chosen country
    potential : float
        Gerneration potential in MW

    """

    if cntr == "all":
        gens = network.generators.index[network.generators.carrier == carrier]
    else:
        gens = network.generators.index[
            (network.generators.carrier == carrier)
            & (
                network.generators.bus.astype(str).isin(
                    network.buses.index[network.buses.country == cntr]
                )
            )
        ]
    if carrier in ["wind_onshore", "wind_offshore", "solar"]:
        potential = (
            (
                network.generators.p_nom[gens]
                * network.generators_t.p_max_pu[gens].mul(
                    network.snapshot_weightings.generators, axis=0
                )
            )
            .sum()
            .sum()
        )
    else:
        potential = (
            network.snapshot_weightings.generators.sum()
            * network.generators.p_nom[gens].sum()
        )
    return gens, potential


def _capacity_factor(self, network, snapshots):
    """
    Extra-functionality that limits overall dispatch of generators with chosen
    energy carrier.
    Add key 'capacity_factor' to args.extra_functionality and set limits in
    a dictonary as a fraction of generation potential.
    Example: 'capacity_factor': {'run_of_river': [0, 0.5], 'solar': [0.1, 1]}

    Parameters
    ----------
    network : :class:`pypsa.Network
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps considered in the optimization

    Returns
    -------
    None.

    """
    arg = self.args["extra_functionality"]["capacity_factor"]
    carrier = arg.keys()

    for c in carrier:
        factor = arg[c]
        gens, potential = _generation_potential(network, c, cntr="all")

        def _rule_max(m):
            dispatch = sum(
                m.generator_p[gen, sn]
                * network.snapshot_weightings.generators[sn]
                for gen in gens
                for sn in snapshots
            )

            return dispatch <= factor[1] * potential

        setattr(network.model, "max_flh_" + c, Constraint(rule=_rule_max))

        def _rule_min(m):
            dispatch = sum(
                m.generator_p[gen, sn]
                * network.snapshot_weightings.generators[sn]
                for gen in gens
                for sn in snapshots
            )

            return dispatch >= factor[0] * potential

        setattr(network.model, "min_flh_" + c, Constraint(rule=_rule_min))


def _capacity_factor_nmp(self, network, snapshots):
    """
    Extra-functionality that limits overall dispatch of generators with chosen
    energy carrier.
    Add key 'capacity_factor' to args.extra_functionality and set limits in
    a dictonary as a fraction of generation potential.
    Example: 'capacity_factor': {'run_of_river': [0, 0.5], 'solar': [0.1, 1]}

    Parameters
    ----------
    network : :class:`pypsa.Network
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps considered in the optimization

    Returns
    -------
    None.

    """
    arg = self.args["extra_functionality"]["capacity_factor"]
    carrier = arg.keys()

    for c in carrier:
        gens, potential = _generation_potential(network, c, cntr="all")

        generation = (
            get_var(network, "Generator", "p")
            .loc[snapshots, gens]
            .mul(network.snapshot_weightings.generators, axis=0)
        )

        define_constraints(
            network,
            linexpr((1, generation)).sum().sum(),
            ">=",
            arg[c][0] * potential,
            "Generator",
            "min_flh_" + c,
        )
        define_constraints(
            network,
            linexpr((1, generation)).sum().sum(),
            "<=",
            arg[c][1] * potential,
            "Generator",
            "max_flh_" + c,
        )


def _capacity_factor_per_cntr(self, network, snapshots):
    """
    Extra-functionality that limits dispatch of generators with chosen
    energy carrier located in the chosen country.
    Add key 'capacity_factor_per_cntr' to args.extra_functionality and set
    limits per carrier in a dictonary with country codes as keys.

    Example:
    'capacity_factor_per_cntr': {'DE':{'run_of_river': [0, 0.5],
                                       'wind_onshore': [0.1, 1]},
                                 'DK':{'wind_onshore':[0, 0.7]}}

    Parameters
    ----------
    network : :class:`pypsa.Network
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps considered in the optimization

    Returns
    -------
    None.
    """
    arg = self.args["extra_functionality"]["capacity_factor_per_cntr"]
    for cntr in arg.keys():
        carrier = arg[cntr].keys()
        for c in carrier:
            factor = arg[cntr][c]
            gens, potential = _generation_potential(network, c, cntr)

            if len(gens) > 0:

                def _rule_max(m):
                    dispatch = sum(
                        m.generator_p[gen, sn]
                        * network.snapshot_weightings.generators[sn]
                        for gen in gens
                        for sn in snapshots
                    )

                    return dispatch <= factor[1] * potential

                setattr(
                    network.model,
                    "max_flh_" + cntr + "_" + c,
                    Constraint(rule=_rule_max),
                )

                def _rule_min(m):
                    dispatch = sum(
                        m.generator_p[gen, sn]
                        * network.snapshot_weightings.generators[sn]
                        for gen in gens
                        for sn in snapshots
                    )

                    return dispatch >= factor[0] * potential

                setattr(
                    network.model,
                    "min_flh_" + cntr + "_" + c,
                    Constraint(rule=_rule_min),
                )

            else:
                print(
                    "Carrier "
                    + c
                    + " is not available in "
                    + cntr
                    + ". Skipping this constraint."
                )


def _capacity_factor_per_cntr_nmp(self, network, snapshots):
    """
    Extra-functionality that limits dispatch of generators with chosen
    energy carrier located in the chosen country.
    Add key 'capacity_factor_per_cntr' to args.extra_functionality and set
    limits per carrier in a dictonary with country codes as keys.

    Example:
    'capacity_factor_per_cntr': {'DE':{'run_of_river': [0, 0.5],
                                       'wind_onshore': [0.1, 1]},
                                 'DK':{'wind_onshore':[0, 0.7]}}

    Parameters
    ----------
    network : :class:`pypsa.Network
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps considered in the optimization

    Returns
    -------
    None.
    """
    arg = self.args["extra_functionality"]["capacity_factor_per_cntr"]
    for cntr in arg.keys():
        carrier = arg[cntr].keys()
        for c in carrier:
            gens, potential = _generation_potential(network, c, cntr)

            if len(gens) > 0:
                generation = (
                    get_var(network, "Generator", "p")
                    .loc[snapshots, gens]
                    .mul(network.snapshot_weightings.generators, axis=0)
                )

                define_constraints(
                    network,
                    linexpr((1, generation)).sum().sum(),
                    ">=",
                    arg[cntr][c][0] * potential,
                    "Generator",
                    "min_flh_" + c + "_" + cntr,
                )
                define_constraints(
                    network,
                    linexpr((1, generation)).sum().sum(),
                    "<=",
                    arg[cntr][c][1] * potential,
                    "Generator",
                    "max_flh_" + c + "_" + cntr,
                )

            else:
                print(
                    "Carrier "
                    + c
                    + " is not available in "
                    + cntr
                    + ". Skipping this constraint."
                )


def _capacity_factor_per_gen(self, network, snapshots):
    """
    Extra-functionality that limits dispatch for each generator with chosen
    energy carrier.
    Add key 'capacity_factor_per_gen' to args.extra_functionality and set
    limits in a dictonary as a fraction of generation potential.
    Example:
    'capacity_factor_per_gen': {'run_of_river': [0, 0.5], 'solar': [0.1, 1]}

    Parameters
    ----------
    network : :class:`pypsa.Network
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps considered in the optimization

    Returns
    -------
    None.

    """
    arg = self.args["extra_functionality"]["capacity_factor_per_gen"]
    carrier = arg.keys()
    snapshots = network.snapshots
    for c in carrier:
        factor = arg[c]
        gens = network.generators.index[network.generators.carrier == c]
        for g in gens:
            if c in ["wind_onshore", "wind_offshore", "solar"]:
                potential = (
                    (
                        network.generators.p_nom[g]
                        * network.generators_t.p_max_pu[g].mul(
                            network.snapshot_weightings.generators, axis=0
                        )
                    )
                    .sum()
                    .sum()
                )
            else:
                potential = (
                    network.snapshot_weightings.generators.sum()
                    * network.generators.p_nom[g].sum()
                )

            def _rule_max(m):
                dispatch = sum(
                    m.generator_p[g, sn]
                    * network.snapshot_weightings.generators[sn]
                    for sn in snapshots
                )

                return dispatch <= factor[1] * potential

            setattr(network.model, "max_flh_" + g, Constraint(rule=_rule_max))

            def _rule_min(m):
                dispatch = sum(
                    m.generator_p[g, sn]
                    * network.snapshot_weightings.generators[sn]
                    for sn in snapshots
                )

                return dispatch >= factor[0] * potential

            setattr(network.model, "min_flh_" + g, Constraint(rule=_rule_min))


def _capacity_factor_per_gen_nmp(self, network, snapshots):
    """
    Extra-functionality that limits dispatch for each generator with chosen
    energy carrier.
    Add key 'capacity_factor_per_gen' to args.extra_functionality and set
    limits in a dictonary as a fraction of generation potential.
    Example:
    'capacity_factor_per_gen': {'run_of_river': [0, 0.5], 'solar': [0.1, 1]}

    Parameters
    ----------
    network : :class:`pypsa.Network
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps considered in the optimization

    Returns
    -------
    None.

    """
    arg = self.args["extra_functionality"]["capacity_factor_per_gen"]
    carrier = arg.keys()
    snapshots = network.snapshots
    for c in carrier:
        gens = network.generators.index[network.generators.carrier == c]
        for g in gens:
            if c in ["wind_onshore", "wind_offshore", "solar"]:
                potential = (
                    (
                        network.generators.p_nom[g]
                        * network.generators_t.p_max_pu[g].mul(
                            network.snapshot_weightings.generators, axis=0
                        )
                    )
                    .sum()
                    .sum()
                )
            else:
                potential = (
                    network.snapshot_weightings.generators.sum()
                    * network.generators.p_nom[g].sum()
                )

            generation = (
                get_var(network, "Generator", "p")
                .loc[snapshots, g]
                .mul(network.snapshot_weightings.generators, axis=0)
            )

            define_constraints(
                network,
                linexpr((1, generation)).sum(),
                ">=",
                arg[c][0] * potential,
                "Generator",
                "min_flh_" + g,
            )
            define_constraints(
                network,
                linexpr((1, generation)).sum(),
                "<=",
                arg[c][1] * potential,
                "Generator",
                "max_flh_" + g,
            )


def _capacity_factor_per_gen_cntr(self, network, snapshots):
    """
    Extra-functionality that limits dispatch of each generator with chosen
    energy carrier located in the chosen country.
    Add key 'capacity_factor_per_gen_cntr' to args.extra_functionality and set
    limits per carrier in a dictonary with country codes as keys.

    Example:
    'capacity_factor_per_gen_cntr': {'DE':{'run_of_river': [0, 0.5],
                                       'wind_onshore': [0.1, 1]},
                                 'DK':{'wind_onshore':[0, 0.7]}}

    Parameters
    ----------
    network : :class:`pypsa.Network
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps considered in the optimization

    Returns
    -------
    None.
    """
    arg = self.args["extra_functionality"]["capacity_factor_per_gen_cntr"]
    for cntr in arg.keys():
        carrier = arg[cntr].keys()
        snapshots = network.snapshots
        for c in carrier:
            factor = arg[cntr][c]
            gens = network.generators.index[
                (network.generators.carrier == c)
                & (
                    network.generators.bus.astype(str).isin(
                        network.buses.index[network.buses.country == cntr]
                    )
                )
            ]

            if len(gens) > 0:
                for g in gens:
                    if c in ["wind_onshore", "wind_offshore", "solar"]:
                        potential = (
                            (
                                network.generators.p_nom[g]
                                * network.generators_t.p_max_pu[g].mul(
                                    network.snapshot_weightings.generators,
                                    axis=0,
                                )
                            )
                            .sum()
                            .sum()
                        )
                    else:
                        potential = (
                            network.snapshot_weightings.generators.sum()
                            * network.generators.p_nom[g].sum()
                        )

                    def _rule_max(m):
                        dispatch = sum(
                            m.generator_p[g, sn]
                            * network.snapshot_weightings.generators[sn]
                            for sn in snapshots
                        )
                        return dispatch <= factor[1] * potential

                    setattr(
                        network.model,
                        "max_flh_" + cntr + "_" + g,
                        Constraint(rule=_rule_max),
                    )

                    def _rule_min(m):
                        dispatch = sum(
                            m.generator_p[g, sn]
                            * network.snapshot_weightings.generators[sn]
                            for sn in snapshots
                        )
                        return dispatch >= factor[0] * potential

                    setattr(
                        network.model,
                        "min_flh_" + cntr + "_" + g,
                        Constraint(rule=_rule_min),
                    )

            else:
                print(
                    "Carrier "
                    + c
                    + " is not available in "
                    + cntr
                    + ". Skipping this constraint."
                )


def _capacity_factor_per_gen_cntr_nmp(self, network, snapshots):
    """
    Extra-functionality that limits dispatch of each generator with chosen
    energy carrier located in the chosen country.
    Add key 'capacity_factor_per_gen_cntr' to args.extra_functionality and set
    limits per carrier in a dictonary with country codes as keys.

    Example:
    'capacity_factor_per_gen_cntr': {'DE':{'run_of_river': [0, 0.5],
                                       'wind_onshore': [0.1, 1]},
                                 'DK':{'wind_onshore':[0, 0.7]}}

    Parameters
    ----------
    network : :class:`pypsa.Network
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps considered in the optimization

    Returns
    -------
    None.
    """
    arg = self.args["extra_functionality"]["capacity_factor_per_gen_cntr"]
    for cntr in arg.keys():
        carrier = arg[cntr].keys()

        for c in carrier:
            gens = network.generators.index[
                (network.generators.carrier == c)
                & (
                    network.generators.bus.astype(str).isin(
                        network.buses.index[network.buses.country == cntr]
                    )
                )
            ]

            if len(gens) > 0:
                for g in gens:
                    if c in ["wind_onshore", "wind_offshore", "solar"]:
                        potential = (
                            (
                                network.generators.p_nom[g]
                                * network.generators_t.p_max_pu[g].mul(
                                    network.snapshot_weightings.generators,
                                    axis=0,
                                )
                            )
                            .sum()
                            .sum()
                        )
                    else:
                        potential = (
                            network.snapshot_weightings.generators.sum()
                            * network.generators.p_nom[g].sum()
                        )

                    generation = (
                        get_var(network, "Generator", "p")
                        .loc[snapshots, g]
                        .mul(network.snapshot_weightings.generators, axis=0)
                    )

                    define_constraints(
                        network,
                        linexpr((1, generation)).sum(),
                        ">=",
                        arg[cntr][c][0] * potential,
                        "Generator",
                        "min_flh_" + g,
                    )
                    define_constraints(
                        network,
                        linexpr((1, generation)).sum(),
                        "<=",
                        arg[cntr][c][1] * potential,
                        "Generator",
                        "max_flh_" + g,
                    )

            else:
                print(
                    "Carrier "
                    + c
                    + " is not available in "
                    + cntr
                    + ". Skipping this constraint."
                )


# The value is static scenario data, so it is read once per process and reused
# by every later optimisation (pre-market model and each grid iteration).
_MAX_GAS_GENERATION_CACHE = {}


def read_max_gas_generation(self, retries=3, retry_wait_s=60):
    """Return values limiting annual gas production in Germany."""

    scn_name = self.args["scn_name"]
    cache_key = (str(self.args["db"]), scn_name)
    if cache_key in _MAX_GAS_GENERATION_CACHE:
        return _MAX_GAS_GENERATION_CACHE[cache_key]

    arg_def = {
        "eGon2035": {
            "CH4": 36_000_000,
            "biogas": 10_000_000,
        },
        "eGon2035_lowflex": {
            "CH4": 36_000_000,
            "biogas": 10_000_000,
        },
        "eGon100RE": {
            "biogas": 133_465_842,
        },
        "powerd2025": {
            "biogas": 58_288_115,
            "CH4": 842_433_316,
        },
        "powerd2030": {
            "biogas": 58_288_271,
            "CH4": 213_616_374,
        },
        "powerd2035": {
            "biogas": 191_753_884,
            "CH4": 35,
        },
    }

    for attempt in range(1, retries + 1):
        try:
            arg = _query_max_gas_generation(self, scn_name)
            break
        except (sqlalchemy.exc.NoSuchTableError, LookupError) as error:
            logging.warning(
                "The database query for 'scenario.egon_scenario_parameters' "
                f"failed. Fallback values are used. Error: {error}"
            )
            arg = arg_def[scn_name]
            break
        except Exception as error:  # e.g. HTTP 429 from the OEP API
            if attempt < retries:
                logging.warning(
                    f"Reading max. gas generation failed (attempt {attempt}/"
                    f"{retries}): {error}. Retrying in {retry_wait_s} s."
                )
                time.sleep(retry_wait_s)
            else:
                logging.warning(
                    "Reading max. gas generation from the database failed "
                    f"after {retries} attempts ({error}). Using the default "
                    f"values for {scn_name}: {arg_def[scn_name]}."
                )
                arg = arg_def[scn_name]

    _MAX_GAS_GENERATION_CACHE[cache_key] = arg
    return arg


def _query_max_gas_generation(self, scn_name):
    """Query the gas-generation limits from the scenario parameters table."""
    engine = db.connection(section=self.args["db"])
    session = None

    try:
        if "oep.iks.cs.ovgu.de" in str(engine.url):
            saio.register_schema("tables", engine)
            from saio.tables import (
                edut_00_137 as egon_scenario_parameters,
            )
        else:
            saio.register_schema("grid", engine)
            from saio.grid import egon_scenario_parameters

        session = sessionmaker(bind=engine)()

        df = saio.as_pandas(
            session.query(egon_scenario_parameters).filter(
                egon_scenario_parameters.name
                == scn_name.split("_")[0]
            )
        )

        if df.empty:
            raise LookupError(
                f"No gas parameters found for scenario {scn_name!r}."
            )

        return df["gas_parameters"].iloc[0][
            "max_gas_generation_overtheyear"
        ]

    finally:
        if session is not None:
            session.close()
        engine.dispose()


def add_ch4_constraints_linopy(self, network, snapshots):
    """
    Add CH4 constraints for optimization with linopy

    Functionality that limits the dispatch of CH4 generators. In
    Germany, there is one limitation specific for biogas and one
    limitation specific for natural gas (natural gas only in eGon2035).
    Abroad, each generator has its own limitation contains in the
    column e_nom_max.

    Parameters
    ----------
    network : :class:`pypsa.Network`
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps considered in the optimization

    Returns
    -------
    None.
    """
    scn_name = self.args["scn_name"]
    n_snapshots = self.args["end_snapshot"] - self.args["start_snapshot"] + 1

    # Add constraint for Germany
    arg = read_max_gas_generation(self)
    gas_carrier = arg.keys()

    carrier_names = {
        "eGon2035": {"CH4": "CH4_NG", "biogas": "CH4_biogas"},
        "eGon2035_lowflex": {"CH4": "CH4_NG", "biogas": "CH4_biogas"},
        "eGon100RE": {"biogas": "CH4"},
        "powerd2025": {"biogas": "biogas", "CH4": "CH4"},
        "powerd2030": {"biogas": "biogas", "CH4": "CH4"},
        "powerd2035": {"biogas": "biogas", "CH4": "CH4"},
    }
    for c in gas_carrier:
        gens = network.generators.index[
            (network.generators.carrier == carrier_names[scn_name][c])
            & (
                network.generators.bus.astype(str).isin(
                    network.buses.index[network.buses.country == "DE"]
                )
            )
        ]
        if not gens.empty:
            factor = arg[c]
            generation = (
                get_var(network, "Generator", "p").loc[snapshots, gens]
                * network.snapshot_weightings.generators
            )
            define_constraints(
                network,
                generation,
                "<=",
                factor * (n_snapshots / 8760),
                "Genertor",
                "max_flh_DE_" + c,
            )

    # Add contraints for neigbouring countries
    gen_abroad = network.generators[
        (network.generators.carrier == "CH4")
        & (
            network.generators.bus.astype(str).isin(
                network.buses.index[network.buses.country != "DE"]
            )
        )
        & (network.generators.e_nom_max != np.inf)
    ]
    for g in gen_abroad.index:
        factor = network.generators.e_nom_max[g]

        generation = (
            get_var(network, "Generator", "p").loc[snapshots, g]
            * network.snapshot_weightings.generators
        )
        define_constraints(
            network,
            generation,
            "<=",
            factor * (n_snapshots / 8760),
            "Genertor",
            "max_flh_abroad_" + str(g).replace(" ", "_"),
        )


def add_ch4_constraints(self, network, snapshots):
    """
    Add CH4 constraints for optimization with pyomo

    Functionality that limits the dispatch of CH4 generators. In
    Germany, there is one limitation specific for biogas and one
    limitation specific for natural gas (natural gas only in eGon2035).
    Abroad, each generator has its own limitation contains in the
    column e_nom_max.

    Parameters
    ----------
    network : :class:`pypsa.Network`
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps considered in the optimization

    Returns
    -------
    None.
    """
    scn_name = self.args["scn_name"]
    n_snapshots = self.args["end_snapshot"] - self.args["start_snapshot"] + 1

    # Add constraint for Germany
    arg = read_max_gas_generation(self)
    gas_carrier = arg.keys()

    carrier_names = {
        "eGon2035": {"CH4": "CH4_NG", "biogas": "CH4_biogas"},
        "eGon2035_lowflex": {"CH4": "CH4_NG", "biogas": "CH4_biogas"},
        "eGon100RE": {"biogas": "CH4"},
        "powerd2025": {"biogas": "biogas", "CH4": "CH4"},
        "powerd2030": {"biogas": "biogas", "CH4": "CH4"},
        "powerd2035": {"biogas": "biogas", "CH4": "CH4"},
    }

    for c in gas_carrier:
        gens = network.generators.index[
            (network.generators.carrier == carrier_names[scn_name][c])
            & (
                network.generators.bus.astype(str).isin(
                    network.buses.index[network.buses.country == "DE"]
                )
            )
        ]
        if not gens.empty:
            factor = arg[c]

            def _rule_max(m):
                dispatch = sum(
                    m.generator_p[gen, sn]
                    * network.snapshot_weightings.generators[sn]
                    for gen in gens
                    for sn in snapshots
                )

                return dispatch <= factor * (n_snapshots / 8760)

            setattr(
                network.model, "max_flh_DE_" + c, Constraint(rule=_rule_max)
            )

    # Add contraints for neigbouring countries
    gen_abroad = network.generators[
        (network.generators.carrier == "CH4")
        & (
            network.generators.bus.astype(str).isin(
                network.buses.index[network.buses.country != "DE"]
            )
        )
        & (network.generators.e_nom_max != np.inf)
    ]
    for g in gen_abroad.index:
        factor = network.generators.e_nom_max[g]

        def _rule_max(m):
            dispatch = sum(
                m.generator_p[g, sn]
                * network.snapshot_weightings.generators[sn]
                for sn in snapshots
            )

            return dispatch <= factor * (n_snapshots / 8760)

        setattr(
            network.model,
            "max_flh_abroad_" + str(g).replace(" ", "_"),
            Constraint(rule=_rule_max),
        )


def add_ch4_constraints_nmp(self, network, snapshots):
    """
    Add CH4 constraints for optimization without pyomo

    Functionality that limits the dispatch of CH4 generators. In
    Germany, there is one limitation specific for biogas and one
    limitation specific for natural gas (natural gas only in eGon2035).
    Abroad, each generator has its own limitation contains in the
    column e_nom_max.

    Parameters
    ----------
    network : :class:`pypsa.Network`
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps considered in the optimization

    Returns
    -------
    None.
    """

    scn_name = self.args["scn_name"]
    n_snapshots = self.args["end_snapshot"] - self.args["start_snapshot"] + 1

    # Add constraint for Germany
    arg = read_max_gas_generation(self)
    gas_carrier = arg.keys()

    carrier_names = {
        "eGon2035": {"CH4": "CH4_NG", "biogas": "CH4_biogas"},
        "eGon100RE": {"biogas": "CH4"},
    }

    for c in gas_carrier:
        gens = network.generators.index[
            (network.generators.carrier == carrier_names[scn_name][c])
            & (
                network.generators.bus.astype(str).isin(
                    network.buses.index[network.buses.country == "DE"]
                )
            )
        ]
        if not gens.empty:
            factor = arg[c]

            generation = (
                get_var(network, "Generator", "p")
                .loc[snapshots, gens]
                .mul(network.snapshot_weightings.generators, axis=0)
            )

            define_constraints(
                network,
                linexpr((1, generation)).sum().sum(),
                "<=",
                factor * (n_snapshots / 8760),
                "Generator",
                "max_flh_DE_" + c,
            )

    # Add contraints for neigbouring countries
    gen_abroad = network.generators[
        (network.generators.carrier == "CH4")
        & (
            network.generators.bus.astype(str).isin(
                network.buses.index[network.buses.country != "DE"]
            )
        )
        & (network.generators.e_nom_max != np.inf)
    ]
    for g in gen_abroad.index:
        factor = network.generators.e_nom_max[g]

        generation = (
            get_var(network, "Generator", "p")
            .loc[snapshots, g]
            .mul(network.snapshot_weightings.generators, axis=0)
        )

        define_constraints(
            network,
            linexpr((1, generation)).sum(),
            "<=",
            factor * (n_snapshots / 8760),
            "Generator",
            "max_flh_DE_" + str(g).replace(" ", "_"),
        )


def add_biomass_constraint(self, network, snapshots):

    # Add limits (in MWh) from pypsa-eur run
    limits_per_scenario = {
        "powerd2025": 170006952,
        "powerd2030": 561448487,
        "powerd2035": 656706909,
    }
    if network.buses.scn_name.iloc[0] in limits_per_scenario.keys():
        effifiency_rural_biomass_boiler = 0.85
        efficiency_central_biomass_chp_elec = 0.269

        to_limit_rural = network.generators[
            (network.generators.carrier.isin(["rural_biomass_boiler"]))
            & (
                network.generators.bus.isin(
                    network.buses[network.buses.country == "DE"].index
                )
            )
        ].index

        to_limit_chp = network.generators[
            (network.generators.carrier.isin(["urban_central_biomass_CHP"]))
            & (
                network.generators.bus.isin(
                    network.buses[network.buses.country == "DE"].index
                )
            )
        ].index

        def _rule_max(m):
            dispatch_rural_boiler = sum(
                m.generator_p[g, sn]
                * network.snapshot_weightings.generators[sn]
                for g in to_limit_rural
                for sn in snapshots
            )
            dispatch_central_chp = sum(
                m.generator_p[g, sn]
                * network.snapshot_weightings.generators[sn]
                for g in to_limit_chp
                for sn in snapshots
            )
            return (
                dispatch_rural_boiler * effifiency_rural_biomass_boiler
                + dispatch_central_chp * efficiency_central_biomass_chp_elec
            ) <= limits_per_scenario[self.args["scn_name"]]

        setattr(
            network.model,
            "max_biomass_germany",
            Constraint(rule=_rule_max),
        )


def add_biomass_constraint_linopy(self, network, snapshots):

    # Add limits (in MWh) from pypsa-eur run
    limits_per_scenario = {
        "powerd2025": 170006952,
        "powerd2030": 561448487,
        "powerd2035": 656706909,
    }

    if network.buses.scn_name.iloc[0] in limits_per_scenario.keys():
        factor = limits_per_scenario[network.buses.scn_name.iloc[0]]
        effifiency_rural_biomass_boiler = 0.85
        efficiency_central_biomass_chp_elec = 0.269

        to_limit_rural = network.generators[
            (network.generators.carrier.isin(["rural_biomass_boiler"]))
            & (
                network.generators.bus.isin(
                    network.buses[network.buses.country == "DE"].index
                )
            )
        ].index

        to_limit_chp = network.generators[
            (network.generators.carrier.isin(["central_biomass_CHP"]))
            & (
                network.generators.bus.isin(
                    network.buses[network.buses.country == "DE"].index
                )
            )
        ].index
        generation_boiler = get_var(network, "Generator", "p").loc[
            snapshots, to_limit_rural
        ]
        generation_chp = get_var(network, "Generator", "p").loc[
            snapshots, to_limit_chp
        ]

        define_constraints(
            network,
            linexpr(
                (
                    effifiency_rural_biomass_boiler
                    * network.snapshot_weightings.generators,
                    generation_boiler,
                ),
                (
                    efficiency_central_biomass_chp_elec
                    * network.snapshot_weightings.generators,
                    generation_chp,
                ),
            ).sum(),
            "<=",
            factor,
            "Generator",
            "max_biomass_dispatch_de",
        )


def snapshot_clustering_daily_bounds(self, network, snapshots):
    """
    Bound the storage level to 0.5 max_level every 24th hour.

    Parameters
    ----------
    network : :class:`pypsa.Network`
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps that will be constrained

    Returns
    -------
    None

    """
    sus = network.storage_units
    # take every first hour of the clustered days
    network.model.period_starts = network.snapshot_weightings.index[0::24]

    network.model.storages = sus.index

    print("Setting daily_bounds constraint")

    def day_rule(m, s, p):
        """
        Sets the soc of the every first hour to the
        soc of the last hour of the day (i.e. + 23 hours)
        """
        return (
            m.state_of_charge[s, p]
            == m.state_of_charge[s, p + pd.Timedelta(hours=23)]
        )

    network.model.period_bound = Constraint(
        network.model.storages, network.model.period_starts, rule=day_rule
    )


def snapshot_clustering_daily_bounds_nmp(self, network, snapshots):
    """
    Bound the storage level to 0.5 max_level every 24th hour.

    Parameters
    ----------
    network : :class:`pypsa.Network`
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps that will be constrained

    Returns
    -------
    None

    """

    c = "StorageUnit"

    period_starts = snapshots[0::24]
    period_ends = period_starts + pd.Timedelta(hours=23)

    eh = expand_series(
        network.snapshot_weightings.objective[period_ends],
        network.storage_units.index,
    )  # elapsed hours

    eff_stand = expand_series(1 - network.df(c).standing_loss, period_ends).T
    eff_dispatch = expand_series(
        network.df(c).efficiency_dispatch, period_ends
    ).T
    eff_store = expand_series(network.df(c).efficiency_store, period_ends).T

    soc = get_var(network, c, "state_of_charge").loc[period_ends, :]

    soc_peroid_start = get_var(network, c, "state_of_charge").loc[
        period_starts
    ]

    coeff_var = [
        (-1, soc),
        (
            -1 / eff_dispatch * eh,
            get_var(network, c, "p_dispatch").loc[period_ends, :],
        ),
        (eff_store * eh, get_var(network, c, "p_store").loc[period_ends, :]),
    ]

    lhs, *axes = linexpr(*coeff_var, return_axes=True)

    def masked_term(coeff, var, cols):
        return (
            linexpr((coeff[cols], var[cols]))
            .reindex(index=axes[0], columns=axes[1], fill_value="")
            .values
        )

    lhs += masked_term(
        eff_stand, soc_peroid_start, network.storage_units.index
    )

    rhs = -get_as_dense(network, c, "inflow", period_ends).mul(eh)

    define_constraints(network, lhs, "==", rhs, "daily_bounds")


def snapshot_clustering_seasonal_storage(
    self, network, snapshots, simplified=False
):
    """
    Depicts intertemporal dependencies of storage units and stores when using
    snapshot clustering to typical periods for temporal complexity reduction.

    According to:
        L. Kotzur et al: 'Time series aggregation for energy
        system design:
        Modeling seasonal storage', 2018

    Parameters
    ----------
    network : :class:`pypsa.Network`
        Overall container of PyPSA
    snapshots : list
        A list of datetime objects representing the timestamps of the snapshots
        to be clustered.
    simplified : bool, optional
        A flag indicating whether to use a simplified version of the model that
        does not include intra-temporal constraints and variables.

    Returns
    -------
    None
    """

    sus = network.storage_units
    sto = network.stores

    if self.args["snapshot_clustering"]["how"] == "weekly":
        network.model.period_starts = network.snapshot_weightings.index[0::168]
    elif self.args["snapshot_clustering"]["how"] == "monthly":
        network.model.period_starts = network.snapshot_weightings.index[0::720]
    else:
        network.model.period_starts = network.snapshot_weightings.index[0::24]

    network.model.storages = sus.index
    network.model.stores = sto.index

    candidates = self.cluster_temporal.index.get_level_values(0).unique()

    # create set for inter-temp constraints and variables
    network.model.candidates = po.Set(initialize=candidates, ordered=True)

    if not simplified:
        # create intra soc variable for each storage/store and each hour
        network.model.state_of_charge_intra = po.Var(
            sus.index, network.snapshots
        )
        network.model.state_of_charge_intra_store = po.Var(
            sto.index, network.snapshots
        )

    else:
        network.model.state_of_charge_intra_max = po.Var(
            sus.index, network.model.candidates
        )
        network.model.state_of_charge_intra_min = po.Var(
            sus.index, network.model.candidates
        )
        network.model.state_of_charge_intra_store_max = po.Var(
            sto.index, network.model.candidates
        )
        network.model.state_of_charge_intra_store_min = po.Var(
            sto.index, network.model.candidates
        )

        # create intra soc variable for each storage and each hour
        network.model.state_of_charge_intra = po.Var(
            sus.index, network.snapshots
        )
        network.model.state_of_charge_intra_store = po.Var(
            sto.index, network.snapshots
        )

        def intra_max(model, st, h):
            cand = self.cluster_ts["Candidate_day"][h]
            return (
                model.state_of_charge_intra_max[st, cand]
                >= model.state_of_charge_intra[st, h]
            )

        network.model.soc_intra_max = Constraint(
            network.model.storages, network.snapshots, rule=intra_max
        )

        def intra_min(model, st, h):
            cand = self.cluster_ts["Candidate_day"][h]
            return (
                model.state_of_charge_intra_min[st, cand]
                <= model.state_of_charge_intra[st, h]
            )

        network.model.soc_intra_min = Constraint(
            network.model.storages, network.snapshots, rule=intra_min
        )

        def intra_max_store(model, st, h):
            cand = self.cluster_ts["Candidate_day"][h]
            return (
                model.state_of_charge_intra_store_max[st, cand]
                >= model.state_of_charge_intra_store[st, h]
            )

        network.model.soc_intra_store_max = Constraint(
            network.model.stores, network.snapshots, rule=intra_max_store
        )

        def intra_min_store(model, st, h):
            cand = self.cluster_ts["Candidate_day"][h]
            return (
                model.state_of_charge_intra_store_min[st, cand]
                <= model.state_of_charge_intra_store[st, h]
            )

        network.model.soc_intra_store_min = Constraint(
            network.model.stores, network.snapshots, rule=intra_min_store
        )

    def intra_soc_rule(m, s, h):
        """
        Sets soc_inter of first hour of every day to 0. Other hours
        are set by technical coherences of storage units

        According to:
        L. Kotzur et al: 'Time series aggregation for energy
        system design:
        Modeling seasonal storage', 2018, equation no. 18
        """

        if (
            self.args["snapshot_clustering"]["how"] == "weekly"
            and h in network.snapshot_weightings[0::168].index
        ):
            expr = m.state_of_charge_intra[s, h] == 0
        elif (
            self.args["snapshot_clustering"]["how"] == "monthly"
            and h in network.snapshot_weightings[0::720].index
        ):
            expr = m.state_of_charge_intra[s, h] == 0
        elif (
            self.args["snapshot_clustering"]["how"] == "daily" and h.hour == 0
        ):
            expr = m.state_of_charge_intra[s, h] == 0
        else:
            expr = m.state_of_charge_intra[s, h] == m.state_of_charge_intra[
                s, h - pd.DateOffset(hours=1)
            ] * (1 - network.storage_units.at[s, "standing_loss"]) - (
                m.storage_p_dispatch[s, h - pd.DateOffset(hours=1)]
                / network.storage_units.at[s, "efficiency_dispatch"]
                - network.storage_units.at[s, "efficiency_store"]
                * m.storage_p_store[s, h - pd.DateOffset(hours=1)]
            )
        return expr

    def intra_soc_rule_store(m, s, h):
        if (
            self.args["snapshot_clustering"]["how"] == "weekly"
            and h in network.snapshot_weightings[0::168].index
        ):
            expr = m.state_of_charge_intra_store[s, h] == 0
        elif (
            self.args["snapshot_clustering"]["how"] == "monthly"
            and h in network.snapshot_weightings[0::720].index
        ):
            expr = m.state_of_charge_intra_store[s, h] == 0
        elif (
            self.args["snapshot_clustering"]["how"] == "daily" and h.hour == 0
        ):
            expr = m.state_of_charge_intra_store[s, h] == 0
        else:
            expr = (
                m.state_of_charge_intra_store[s, h]
                == m.state_of_charge_intra_store[s, h - pd.DateOffset(hours=1)]
                * (1 - network.stores.at[s, "standing_loss"])
                + m.store_p[s, h - pd.DateOffset(hours=1)]
            )
        return expr

    network.model.soc_intra = po.Constraint(
        network.model.storages, network.snapshots, rule=intra_soc_rule
    )
    network.model.soc_intra_store = po.Constraint(
        network.model.stores, network.snapshots, rule=intra_soc_rule_store
    )

    # create inter soc variable for each storage/store and each candidate
    network.model.state_of_charge_inter = po.Var(
        sus.index, network.model.candidates, within=po.NonNegativeReals
    )
    network.model.state_of_charge_inter_store = po.Var(
        sto.index, network.model.candidates, within=po.NonNegativeReals
    )

    def inter_storage_soc_rule(m, s, i):
        """
        Define the state_of_charge_inter as the state_of_charge_inter of
        the day before minus the storage losses plus the state_of_charge_intra
        of one hour after the last hour of the representative day.
        For the last reperesentive day, the soc_inter is the same as
        the first day due to cyclic soc condition

        According to:
        L. Kotzur et al: 'Time series aggregation for energy system design:
        Modeling seasonal storage', 2018, equation no. 19
        """
        if i == network.model.candidates.at(-1):
            last_hour = self.cluster_temporal["last_hour_RepresentativeDay"][i]
            expr = po.Constraint.Skip
        else:
            last_hour = self.cluster_temporal["last_hour_RepresentativeDay"][i]
            if self.args["snapshot_clustering"]["how"] == "weekly":
                hrs = 168
            elif self.args["snapshot_clustering"]["how"] == "monthly":
                hrs = 720
            else:
                hrs = 24
            expr = m.state_of_charge_inter[
                s, i + 1
            ] == m.state_of_charge_inter[s, i] * (
                1 - network.storage_units.at[s, "standing_loss"]
            ) ** hrs + m.state_of_charge_intra[
                s, last_hour
            ] * (
                1 - network.storage_units.at[s, "standing_loss"]
            ) - (
                m.storage_p_dispatch[s, last_hour]
                / network.storage_units.at[s, "efficiency_dispatch"]
                - network.storage_units.at[s, "efficiency_store"]
                * m.storage_p_store[s, last_hour]
            )
        return expr

    def inter_store_soc_rule(m, s, i):
        if i == network.model.candidates.at(-1):
            last_hour = self.cluster_temporal["last_hour_RepresentativeDay"][i]
            expr = po.Constraint.Skip
        else:
            last_hour = self.cluster_temporal["last_hour_RepresentativeDay"][i]
            if self.args["snapshot_clustering"]["how"] == "weekly":
                hrs = 168
            elif self.args["snapshot_clustering"]["how"] == "monthly":
                hrs = 720
            else:
                hrs = 24
            expr = (
                m.state_of_charge_inter_store[s, i + 1]
                == m.state_of_charge_inter_store[s, i]
                * (1 - network.stores.at[s, "standing_loss"]) ** hrs
                + m.state_of_charge_intra_store[s, last_hour]
                * (1 - network.stores.at[s, "standing_loss"])
                + m.store_p[s, last_hour]
            )
        return expr

    network.model.inter_storage_soc_constraint = po.Constraint(
        sus.index, network.model.candidates, rule=inter_storage_soc_rule
    )
    network.model.inter_store_soc_constraint = po.Constraint(
        sto.index, network.model.candidates, rule=inter_store_soc_rule
    )

    # new definition of the state_of_charge used in pypsa

    network.model.del_component("state_of_charge_constraint")
    network.model.del_component("state_of_charge_constraint_index")
    network.model.del_component("state_of_charge_constraint_index_0")
    network.model.del_component("state_of_charge_constraint_index_1")

    network.model.del_component("store_constraint")
    network.model.del_component("store_constraint_index")
    network.model.del_component("store_constraint_index_0")
    network.model.del_component("store_constraint_index_1")

    def total_state_of_charge(m, s, h):
        """
        Define the state_of_charge as the sum of state_of_charge_inter
        and state_of_charge_intra

        According to:
        L. Kotzur et al: 'Time series aggregation for energy system design:
        Modeling seasonal storage', 2018
        """

        return (
            m.state_of_charge[s, h]
            == m.state_of_charge_intra[s, h]
            + m.state_of_charge_inter[s, self.cluster_ts["Candidate_day"][h]]
        )

    def total_state_of_charge_store(m, s, h):
        return (
            m.store_e[s, h]
            == m.state_of_charge_intra_store[s, h]
            + m.state_of_charge_inter_store[
                s, self.cluster_ts["Candidate_day"][h]
            ]
        )

    network.model.total_storage_constraint = po.Constraint(
        sus.index, network.snapshots, rule=total_state_of_charge
    )
    network.model.total_store_constraint = po.Constraint(
        sto.index, network.snapshots, rule=total_state_of_charge_store
    )

    network.model.del_component("state_of_charge_lower")
    network.model.del_component("state_of_charge_lower_index")
    network.model.del_component("state_of_charge_lower_index_0")
    network.model.del_component("state_of_charge_lower_index_1")

    network.model.del_component("store_e_lower")
    network.model.del_component("store_e_lower_index")
    network.model.del_component("store_e_lower_index_0")
    network.model.del_component("store_e_lower_index_1")

    def state_of_charge_lower(m, s, h):
        """
        Define the state_of_charge as the sum of state_of_charge_inter
        and state_of_charge_intra

        According to:
        L. Kotzur et al: 'Time series aggregation for energy system design:
        Modeling seasonal storage', 2018
        """

        # Choose datetime of representive day
        if self.args["snapshot_clustering"]["how"] == "weekly":
            hrs = 168
            candidate = self.cluster_ts["Candidate_day"][h]
            last_hour = self.cluster_temporal.loc[candidate][
                "last_hour_RepresentativeDay"
            ]
            first_hour = last_hour - pd.DateOffset(hours=167)
            period_start = self.cluster_ts.index[0::168][candidate - 1]
            delta_t = h - period_start
            intra_hour = first_hour + delta_t
        elif self.args["snapshot_clustering"]["how"] == "monthly":
            hrs = 720
            candidate = self.cluster_ts["Candidate_day"][h]
            last_hour = self.cluster_temporal.loc[candidate][
                "last_hour_RepresentativeDay"
            ]
            first_hour = last_hour - pd.DateOffset(hours=719)
            period_start = self.cluster_ts.index[0::720][candidate - 1]
            delta_t = h - period_start
            intra_hour = first_hour + delta_t
        else:
            hrs = 24
            date = str(
                network.snapshots[
                    network.snapshots.dayofyear - 1
                    == self.cluster_temporal["RepresentativeDay"][h.dayofyear]
                ][0]
            ).split(" ")[0]
            hour = str(h).split(" ")[1]
            intra_hour = pd.to_datetime(date + " " + hour)

        return (
            m.state_of_charge_intra[s, intra_hour]
            + m.state_of_charge_inter[s, self.cluster_ts["Candidate_day"][h]]
            * (1 - network.storage_units.at[s, "standing_loss"]) ** hrs
            >= 0
        )

    def state_of_charge_lower_store(m, s, h):
        # Choose datetime of representive day
        if self.args["snapshot_clustering"]["how"] == "weekly":
            hrs = 168
            candidate = self.cluster_ts["Candidate_day"][h]
            last_hour = self.cluster_temporal.loc[candidate][
                "last_hour_RepresentativeDay"
            ]
            first_hour = last_hour - pd.DateOffset(hours=167)
            period_start = self.cluster_ts.index[0::168][candidate - 1]
            delta_t = h - period_start
            intra_hour = first_hour + delta_t
        elif self.args["snapshot_clustering"]["how"] == "monthly":
            hrs = 720
            candidate = self.cluster_ts["Candidate_day"][h]
            last_hour = self.cluster_temporal.loc[candidate][
                "last_hour_RepresentativeDay"
            ]
            first_hour = last_hour - pd.DateOffset(hours=719)
            period_start = self.cluster_ts.index[0::720][candidate - 1]
            delta_t = h - period_start
            intra_hour = first_hour + delta_t
        else:
            hrs = 24
            date = str(
                network.snapshots[
                    network.snapshots.dayofyear - 1
                    == self.cluster_temporal["RepresentativeDay"][h.dayofyear]
                ][0]
            ).split(" ")[0]
            hour = str(h).split(" ")[1]
            intra_hour = pd.to_datetime(date + " " + hour)

        if "DSM" in s:
            low = (
                network.stores.e_nom[s]
                * network.stores_t.e_min_pu.at[intra_hour, s]
            )
        else:
            low = 0

        return (
            m.state_of_charge_intra_store[s, intra_hour]
            + m.state_of_charge_inter_store[
                s, self.cluster_ts["Candidate_day"][h]
            ]
            * (1 - network.stores.at[s, "standing_loss"]) ** hrs
            >= low
        )

    def state_of_charge_lower_simplified(m, s, h):
        """
        Define the state_of_charge as the sum of state_of_charge_inter
        and state_of_charge_intra

        According to:
        L. Kotzur et al: 'Time series aggregation for energy system design:
        Modeling seasonal storage', 2018
        """
        if self.args["snapshot_clustering"]["how"] == "weekly":
            hrs = 168
        elif self.args["snapshot_clustering"]["how"] == "monthly":
            hrs = 720
        else:
            hrs = 24

        return (
            m.state_of_charge_intra_min[s, self.cluster_ts["Candidate_day"][h]]
            + m.state_of_charge_inter[s, self.cluster_ts["Candidate_day"][h]]
            * (1 - network.storage_units.at[s, "standing_loss"]) ** hrs
            >= 0
        )

    def state_of_charge_lower_store_simplified(m, s, h):
        if self.args["snapshot_clustering"]["how"] == "weekly":
            hrs = 168
        elif self.args["snapshot_clustering"]["how"] == "monthly":
            hrs = 720
        else:
            hrs = 24

        if "DSM" in s:
            if self.args["snapshot_clustering"]["how"] == "weekly":
                candidate = self.cluster_ts["Candidate_day"][h]
                last_hour = self.cluster_temporal.loc[candidate][
                    "last_hour_RepresentativeDay"
                ]
                first_hour = last_hour - pd.DateOffset(hours=167)
                period_start = self.cluster_ts.index[0::168][candidate - 1]
                delta_t = h - period_start
                intra_hour = first_hour + delta_t
            elif self.args["snapshot_clustering"]["how"] == "monthly":
                candidate = self.cluster_ts["Candidate_day"][h]
                last_hour = self.cluster_temporal.loc[candidate][
                    "last_hour_RepresentativeDay"
                ]
                first_hour = last_hour - pd.DateOffset(hours=719)
                period_start = self.cluster_ts.index[0::720][candidate - 1]
                delta_t = h - period_start
                intra_hour = first_hour + delta_t
            else:
                date = str(
                    network.snapshots[
                        network.snapshots.dayofyear - 1
                        == self.cluster_temporal["RepresentativeDay"][
                            h.dayofyear
                        ]
                    ][0]
                ).split(" ")[0]
                hour = str(h).split(" ")[1]
                intra_hour = pd.to_datetime(date + " " + hour)
            low = (
                network.stores.e_nom[s]
                * network.stores_t.e_min_pu.at[intra_hour, s]
            )
        else:
            low = 0

        return (
            m.state_of_charge_intra_store_min[
                s, self.cluster_ts["Candidate_day"][h]
            ]
            + m.state_of_charge_inter_store[
                s, self.cluster_ts["Candidate_day"][h]
            ]
            * (1 - network.stores.at[s, "standing_loss"]) ** hrs
            >= low
        )

    if simplified:
        network.model.state_of_charge_lower = po.Constraint(
            sus.index,
            self.cluster_ts.index,
            rule=state_of_charge_lower_simplified,
        )
        network.model.state_of_charge_lower_store = po.Constraint(
            sto.index,
            self.cluster_ts.index,
            rule=state_of_charge_lower_store_simplified,
        )

    else:
        network.model.state_of_charge_lower = po.Constraint(
            sus.index, self.cluster_ts.index, rule=state_of_charge_lower
        )
        network.model.state_of_charge_lower_store = po.Constraint(
            sto.index,
            self.cluster_ts.index,
            rule=state_of_charge_lower_store,
        )

    network.model.del_component("state_of_charge_upper")
    network.model.del_component("state_of_charge_upper_index")
    network.model.del_component("state_of_charge_upper_index_0")
    network.model.del_component("state_of_charge_upper_index_1")

    network.model.del_component("store_e_upper")
    network.model.del_component("store_e_upper_index")
    network.model.del_component("store_e_upper_index_0")
    network.model.del_component("store_e_upper_index_1")

    def state_of_charge_upper(m, s, h):
        # Choose datetime of representive day
        if self.args["snapshot_clustering"]["how"] == "weekly":
            hrs = 168
            candidate = self.cluster_ts["Candidate_day"][h]
            last_hour = self.cluster_temporal.loc[candidate][
                "last_hour_RepresentativeDay"
            ]
            first_hour = last_hour - pd.DateOffset(hours=167)
            period_start = self.cluster_ts.index[0::168][candidate - 1]
            delta_t = h - period_start
            intra_hour = first_hour + delta_t
        elif self.args["snapshot_clustering"]["how"] == "monthly":
            hrs = 720
            candidate = self.cluster_ts["Candidate_day"][h]
            last_hour = self.cluster_temporal.loc[candidate][
                "last_hour_RepresentativeDay"
            ]
            first_hour = last_hour - pd.DateOffset(hours=719)
            period_start = self.cluster_ts.index[0::720][candidate - 1]
            delta_t = h - period_start
            intra_hour = first_hour + delta_t
        else:
            hrs = 24  # 0
            date = str(
                network.snapshots[
                    network.snapshots.dayofyear - 1
                    == self.cluster_temporal["RepresentativeDay"][h.dayofyear]
                ][0]
            ).split(" ")[0]
            hour = str(h).split(" ")[1]
            intra_hour = pd.to_datetime(date + " " + hour)

        if network.storage_units.p_nom_extendable[s]:
            p_nom = m.storage_p_nom[s]
        else:
            p_nom = network.storage_units.p_nom[s]

        return (
            m.state_of_charge_intra[s, intra_hour]
            + m.state_of_charge_inter[s, self.cluster_ts["Candidate_day"][h]]
            * (1 - network.storage_units.at[s, "standing_loss"]) ** hrs
            <= p_nom * network.storage_units.at[s, "max_hours"]
        )

    def state_of_charge_upper_store(m, s, h):
        # Choose datetime of representive day
        if self.args["snapshot_clustering"]["how"] == "weekly":
            hrs = 168
            candidate = self.cluster_ts["Candidate_day"][h]
            last_hour = self.cluster_temporal.loc[candidate][
                "last_hour_RepresentativeDay"
            ]
            first_hour = last_hour - pd.DateOffset(hours=167)
            period_start = self.cluster_ts.index[0::168][candidate - 1]
            delta_t = h - period_start
            intra_hour = first_hour + delta_t
        elif self.args["snapshot_clustering"]["how"] == "monthly":
            hrs = 720
            candidate = self.cluster_ts["Candidate_day"][h]
            last_hour = self.cluster_temporal.loc[candidate][
                "last_hour_RepresentativeDay"
            ]
            first_hour = last_hour - pd.DateOffset(hours=719)
            period_start = self.cluster_ts.index[0::720][candidate - 1]
            delta_t = h - period_start
            intra_hour = first_hour + delta_t
        else:
            hrs = 24  # 0
            date = str(
                network.snapshots[
                    network.snapshots.dayofyear - 1
                    == self.cluster_temporal["RepresentativeDay"][h.dayofyear]
                ][0]
            ).split(" ")[0]
            hour = str(h).split(" ")[1]
            intra_hour = pd.to_datetime(date + " " + hour)

        if network.stores.e_nom_extendable[s]:
            e_nom = m.store_e_nom[s]
        else:
            if "DSM" in s:
                e_nom = (
                    network.stores.e_nom[s]
                    * network.stores_t.e_max_pu.at[intra_hour, s]
                )
            else:
                e_nom = network.stores.e_nom[s]

        return (
            m.state_of_charge_intra_store[s, intra_hour]
            + m.state_of_charge_inter_store[
                s, self.cluster_ts["Candidate_day"][h]
            ]
            * (1 - network.stores.at[s, "standing_loss"]) ** hrs
            <= e_nom
        )

    def state_of_charge_upper_simplified(m, s, h):
        if self.args["snapshot_clustering"]["how"] == "weekly":
            hrs = 168
        elif self.args["snapshot_clustering"]["how"] == "monthly":
            hrs = 720
        else:
            hrs = 24  # 0

        if network.storage_units.p_nom_extendable[s]:
            p_nom = m.storage_p_nom[s]
        else:
            p_nom = network.storage_units.p_nom[s]

        return (
            m.state_of_charge_intra_max[s, self.cluster_ts["Candidate_day"][h]]
            + m.state_of_charge_inter[s, self.cluster_ts["Candidate_day"][h]]
            * (1 - network.storage_units.at[s, "standing_loss"]) ** hrs
            <= p_nom * network.storage_units.at[s, "max_hours"]
        )

    def state_of_charge_upper_store_simplified(m, s, h):
        if self.args["snapshot_clustering"]["how"] == "weekly":
            hrs = 168
        elif self.args["snapshot_clustering"]["how"] == "monthly":
            hrs = 720
        else:
            hrs = 24  # 0

        if network.stores.e_nom_extendable[s]:
            e_nom = m.store_e_nom[s]
        else:
            if "DSM" in s:
                if self.args["snapshot_clustering"]["how"] == "weekly":
                    candidate = self.cluster_ts["Candidate_day"][h]
                    last_hour = self.cluster_temporal.loc[candidate][
                        "last_hour_RepresentativeDay"
                    ]
                    first_hour = last_hour - pd.DateOffset(hours=167)
                    period_start = self.cluster_ts.index[0::168][candidate - 1]
                    delta_t = h - period_start
                    intra_hour = first_hour + delta_t

                elif self.args["snapshot_clustering"]["how"] == "monthly":
                    candidate = self.cluster_ts["Candidate_day"][h]
                    last_hour = self.cluster_temporal.loc[candidate][
                        "last_hour_RepresentativeDay"
                    ]
                    first_hour = last_hour - pd.DateOffset(hours=719)
                    period_start = self.cluster_ts.index[0::720][candidate - 1]
                    delta_t = h - period_start
                    intra_hour = first_hour + delta_t

                else:
                    date = str(
                        network.snapshots[
                            network.snapshots.dayofyear - 1
                            == self.cluster_temporal["RepresentativeDay"][
                                h.dayofyear
                            ]
                        ][0]
                    ).split(" ")[0]
                    hour = str(h).split(" ")[1]
                    intra_hour = pd.to_datetime(date + " " + hour)
                e_nom = (
                    network.stores.e_nom[s]
                    * network.stores_t.e_max_pu.at[intra_hour, s]
                )

            else:
                e_nom = network.stores.e_nom[s]

        return (
            m.state_of_charge_intra_store_max[
                s, self.cluster_ts["Candidate_day"][h]
            ]
            + m.state_of_charge_inter_store[
                s, self.cluster_ts["Candidate_day"][h]
            ]
            * (1 - network.stores.at[s, "standing_loss"]) ** hrs
            <= e_nom
        )

    if simplified:
        network.model.state_of_charge_upper = po.Constraint(
            sus.index,
            self.cluster_ts.index,
            rule=state_of_charge_upper_simplified,
        )
        network.model.state_of_charge_upper_store = po.Constraint(
            sto.index,
            self.cluster_ts.index,
            rule=state_of_charge_upper_store_simplified,
        )

    else:
        network.model.state_of_charge_upper = po.Constraint(
            sus.index, self.cluster_ts.index, rule=state_of_charge_upper
        )
        network.model.state_of_charge_upper_store = po.Constraint(
            sto.index,
            self.cluster_ts.index,
            rule=state_of_charge_upper_store,
        )

    def cyclic_state_of_charge(m, s):
        """
        Defines cyclic condition like pypsas 'state_of_charge_contraint'.
        There are small differences to original results.
        """
        last_day = self.cluster_temporal.index[-1]
        last_calc_hour = self.cluster_temporal["last_hour_RepresentativeDay"][
            last_day
        ]
        last_inter = m.state_of_charge_inter[s, last_day]
        last_intra = m.state_of_charge_intra[s, last_calc_hour]
        first_day = self.cluster_temporal.index[0]

        if self.args["snapshot_clustering"]["how"] == "weekly":
            hrs = 167
        elif self.args["snapshot_clustering"]["how"] == "monthly":
            hrs = 719
        else:
            hrs = 23

        first_calc_hour = self.cluster_temporal["last_hour_RepresentativeDay"][
            first_day
        ] - pd.DateOffset(hours=hrs)
        first_inter = m.state_of_charge_inter[s, first_day]
        first_intra = m.state_of_charge_intra[s, first_calc_hour]

        return first_intra + first_inter == (
            (last_intra + last_inter)
            * (1 - network.storage_units.at[s, "standing_loss"])
            - (
                m.storage_p_dispatch[s, last_calc_hour]
                / network.storage_units.at[s, "efficiency_dispatch"]
                - m.storage_p_store[s, last_calc_hour]
                * network.storage_units.at[s, "efficiency_store"]
            )
        )

    def cyclic_state_of_charge_store(m, s):
        last_day = self.cluster_temporal.index[-1]
        last_calc_hour = self.cluster_temporal["last_hour_RepresentativeDay"][
            last_day
        ]
        last_inter = m.state_of_charge_inter_store[s, last_day]
        last_intra = m.state_of_charge_intra_store[s, last_calc_hour]
        first_day = self.cluster_temporal.index[0]

        if self.args["snapshot_clustering"]["how"] == "weekly":
            hrs = 167
        elif self.args["snapshot_clustering"]["how"] == "monthly":
            hrs = 719
        else:
            hrs = 23

        first_calc_hour = self.cluster_temporal["last_hour_RepresentativeDay"][
            first_day
        ] - pd.DateOffset(hours=hrs)
        first_inter = m.state_of_charge_inter_store[s, first_day]
        first_intra = m.state_of_charge_intra_store[s, first_calc_hour]

        expr = first_intra + first_inter == (
            (last_intra + last_inter)
            * (1 - network.stores.at[s, "standing_loss"])
            + m.store_p[s, last_calc_hour]
        )

        return expr

    network.model.cyclic_storage_constraint = po.Constraint(
        sus.index, rule=cyclic_state_of_charge
    )
    network.model.cyclic_store_constraint = po.Constraint(
        sto.index, rule=cyclic_state_of_charge_store
    )


def snapshot_clustering_seasonal_storage_hourly(self, network, snapshots):
    """
    Depicts intertemporal dependencies of storage units and stores when using
    snapshot clustering to typical periods for temporal complexity reduction.

    According to:
        L. Kotzur et al: 'Time series aggregation for energy
        system design:
        Modeling seasonal storage', 2018

    Parameters
    ----------
    network : :class:`pypsa.Network`
        Overall container of PyPSA
    snapshots : list
        A list of datetime objects representing the timestamps of the snapshots
        to be clustered.

    Returns
    -------
    None
    """

    # TODO: updaten mit stores (Sektorkopplung)

    network.model.del_component("state_of_charge_all")
    network.model.del_component("state_of_charge_all_index")
    network.model.del_component("state_of_charge_all_index_0")
    network.model.del_component("state_of_charge_all_index_1")
    network.model.del_component("state_of_charge_constraint")
    network.model.del_component("state_of_charge_constraint_index")
    network.model.del_component("state_of_charge_constraint_index_0")
    network.model.del_component("state_of_charge_constraint_index_1")

    candidates = self.cluster_temporal.index.get_level_values(0).unique()
    network.model.state_of_charge_all = po.Var(
        network.storage_units.index,
        candidates - 1 + self.args["start_snapshot"],
        within=po.NonNegativeReals,
    )
    network.model.storages = network.storage_units.index

    def set_soc_all(m, s, h):
        if h == self.args["start_snapshot"]:
            prev = (
                self.cluster_temporal.index.get_level_values(0)[-1]
                - 1
                + self.args["start_snapshot"]
            )

        else:
            prev = h - 1

        cluster_hour = self.cluster_temporal["Hour"][
            h + 1 - self.args["start_snapshot"]
        ]

        expr = m.state_of_charge_all[s, h] == m.state_of_charge_all[
            s, prev
        ] * (1 - network.storage_units.at[s, "standing_loss"]) - (
            m.storage_p_dispatch[s, cluster_hour]
            / network.storage_units.at[s, "efficiency_dispatch"]
            - network.storage_units.at[s, "efficiency_store"]
            * m.storage_p_store[s, cluster_hour]
        )
        return expr

    network.model.soc_all = po.Constraint(
        network.model.storages,
        candidates - 1 + self.args["start_snapshot"],
        rule=set_soc_all,
    )

    def soc_equals_soc_all(m, s, h):
        hour = (h.dayofyear - 1) * 24 + h.hour

        return m.state_of_charge_all[s, hour] == m.state_of_charge[s, h]

    network.model.soc_equals_soc_all = po.Constraint(
        network.model.storages, network.snapshots, rule=soc_equals_soc_all
    )

    network.model.del_component("state_of_charge_upper")
    network.model.del_component("state_of_charge_upper_index")
    network.model.del_component("state_of_charge_upper_index_0")
    network.model.del_component("state_of_charge_upper_index_1")

    def state_of_charge_upper(m, s, h):
        if network.storage_units.p_nom_extendable[s]:
            p_nom = m.storage_p_nom[s]
        else:
            p_nom = network.storage_units.p_nom[s]

        return (
            m.state_of_charge_all[s, h]
            <= p_nom * network.storage_units.at[s, "max_hours"]
        )

    network.model.state_of_charge_upper = po.Constraint(
        network.storage_units.index,
        candidates - 1 + self.args["start_snapshot"],
        rule=state_of_charge_upper,
    )


def snapshot_clustering_seasonal_storage_nmp(self, n, sns, simplified=False):
    """
    Depicts intertemporal dependencies of storage units and stores when using
    snapshot clustering to typical periods for temporal complexity reduction.

    According to:
        L. Kotzur et al: 'Time series aggregation for energy
        system design:
        Modeling seasonal storage', 2018

    Parameters
    ----------
    n : :class:`pypsa.Network`
        Overall container of PyPSA
    sns : list
        A list of datetime objects representing the timestamps of the snapshots
        to be clustered.
    simplified : bool, optional
        A flag indicating whether to use a simplified version of the model that
        does not include intra-temporal constraints and variables.

    Returns
    -------
    None
    """

    # TODO: so noch nicht korrekt...
    # TODO: updaten mit stores (Sektorkopplung)
    # TODO: simplified ergänzen

    sus = n.storage_units

    c = "StorageUnit"

    period_starts = sns[0::24]

    candidates = n.cluster.index.get_level_values(0).unique()

    soc_total = get_var(n, c, "state_of_charge")

    # inter_soc
    # Set lower and upper bound for soc_inter
    lb = pd.DataFrame(index=candidates, columns=sus.index, data=0)
    ub = pd.DataFrame(index=candidates, columns=sus.index, data=np.inf)

    # Create soc_inter variable for each storage and each day
    define_variables(n, lb, ub, "StorageUnit", "soc_inter")

    # Define soc_intra
    # Set lower and upper bound for soc_intra
    lb = pd.DataFrame(index=sns, columns=sus.index, data=-np.inf)
    ub = pd.DataFrame(index=sns, columns=sus.index, data=np.inf)

    # Set soc_intra to 0 at first hour of every day
    lb.loc[period_starts, :] = 0
    ub.loc[period_starts, :] = 0

    # Create intra soc variable for each storage and each hour
    define_variables(n, lb, ub, "StorageUnit", "soc_intra")
    soc_intra = get_var(n, c, "soc_intra")

    last_hour = n.cluster["last_hour_RepresentativeDay"].values

    soc_inter = get_var(n, c, "soc_inter")
    next_soc_inter = soc_inter.shift(-1).fillna(soc_inter.loc[candidates[0]])

    last_soc_intra = soc_intra.loc[last_hour].set_index(candidates)

    eff_stand = expand_series(1 - n.df(c).standing_loss, candidates).T
    eff_dispatch = expand_series(n.df(c).efficiency_dispatch, candidates).T
    eff_store = expand_series(n.df(c).efficiency_store, candidates).T

    dispatch = get_var(n, c, "p_dispatch").loc[last_hour].set_index(candidates)
    store = get_var(n, c, "p_store").loc[last_hour].set_index(candidates)

    coeff_var = [
        (-1, next_soc_inter),
        (eff_stand.pow(24), soc_inter),
        (eff_stand, last_soc_intra),
        (-1 / eff_dispatch, dispatch),
        (eff_store, store),
    ]

    lhs, *axes = linexpr(*coeff_var, return_axes=True)

    define_constraints(n, lhs, "==", 0, c, "soc_inter_constraints")

    coeff_var = [
        (-1, soc_total),
        (1, soc_intra),
        (
            1,
            soc_inter.loc[n.cluster_ts.loc[sns, "Candidate_day"]].set_index(
                sns
            ),
        ),
    ]
    lhs, *axes = linexpr(*coeff_var, return_axes=True)

    define_constraints(n, lhs, "==", 0, c, "soc_intra_constraints")


def snapshot_clustering_seasonal_storage_hourly_nmp(self, n, sns):
    """
    Depicts intertemporal dependencies of storage units and stores when using
    snapshot clustering to typical periods for temporal complexity reduction.

    According to:
        L. Kotzur et al: 'Time series aggregation for energy
        system design:
        Modeling seasonal storage', 2018

    Parameters
    ----------
    n : :class:`pypsa.Network`
        Overall container of PyPSA
    sns : list
        A list of datetime objects representing the timestamps of the snapshots
        to be clustered.

    Returns
    -------
    None
    """

    print("TODO")

    # TODO: implementieren


def split_dispatch_disaggregation_constraints(self, n, sns):
    """
    Add constraints for state of charge of storage units and stores
    when separating the optimization into smaller subproblems
    while conducting thedispatch_disaggregation in temporally fully resolved
    network

    The state of charge at the end of each slice is set to the value
    calculated in the optimization with the temporally reduced network
    to account to ensure compatibility and to reproduce saisonality

    Parameters
    ----------
    network : :class:`pypsa.Network`
        Overall container of PyPSA
    snapshots : pandas.DatetimeIndex
        List of timesteps considered in the optimization

    Returns
    -------
    None.
    """
    tsa_hour = sns[sns.isin(self.conduct_dispatch_disaggregation.index)]
    if len(tsa_hour) > 1:
        tsa_hour = tsa_hour[-1]
    else:
        tsa_hour = tsa_hour[0]
    n.model.soc_values = self.conduct_dispatch_disaggregation.loc[tsa_hour]

    sus = n.storage_units.index
    # for stores, exclude emob and dsm because of their special constraints
    sto = n.stores[
        ~n.stores.carrier.isin(["battery storage", "battery_storage", "dsm"])
    ].index

    def disaggregation_sus_soc(m, s, h):
        """
        Sets soc at the end of the time slice in disptach_disaggregation
        to value calculated in temporally reduced lopf without slices.
        """
        return m.state_of_charge[s, h] == m.soc_values[s]

    n.model.split_dispatch_sus_soc = po.Constraint(
        sus, sns[-1:], rule=disaggregation_sus_soc
    )

    def disaggregation_sto_soc(m, s, h):
        """
        Sets soc at the end of the time slice in disptach_disaggregation
        to value calculated in temporally reduced lopf without slices.
        """
        return m.store_e[s, h] == m.soc_values[s]

    n.model.split_dispatch_sto_soc = po.Constraint(
        sto, sns[-1:], rule=disaggregation_sto_soc
    )


def split_dispatch_disaggregation_constraints_nmp(self, n, sns):
    print("TODO")

    # TODO: implementieren


def fixed_storage_unit_soc_at_the_end(n, sns):
    """
    Defines energy balance constraints for storage units. In principal the
    constraints states:

    previous_soc + p_store - p_dispatch + inflow - spill == soc
    """
    from xarray import DataArray

    sns = n.snapshots[-1]
    m = n.model
    c = "StorageUnit"
    assets = n.df(c)
    if assets.empty:
        return

    # elapsed hours
    eh = n.snapshot_weightings.stores[sns]
    # efficiencies
    eff_stand = (1 - n.storage_units.standing_loss).pow(eh)
    eff_dispatch = n.storage_units.efficiency_dispatch
    eff_store = n.storage_units.efficiency_store

    # SOC first hour of the year
    post_soc = n.storage_units_t.state_of_charge.loc[n.snapshots[0]]

    # SOC last hour of the year
    soc = m[f"{c}-state_of_charge"].loc[sns]

    lhs = [
        (1, soc),
        (-1 / eff_dispatch * eh, m[f"{c}-p_dispatch"].loc[sns]),
        (eff_store * eh, m[f"{c}-p_store"].loc[sns]),
    ]

    if f"{c}-spill" in m.variables:
        lhs += [(-eh, m[f"{c}-spill"])]

    # We add inflow and initial soc for noncyclic assets to rhs
    rhs = DataArray((-n.storage_units.inflow).mul(eh) + (eff_stand * post_soc))

    m.add_constraints(lhs, "=", rhs, name=f"{c}-energy_balance_end")


def fixed_storage_unit_soc_at_horizon_end(self, n, sns):
    """
    Sets soc of seasonal storage units (reservoir) at the end of each horizon
    to the one from the pre market model allowing a small flexibility

    1.01 * soc_pre_market >= soc_market >= 0.99 * soc_pre_market
    """
    from xarray import DataArray

    sns = sns[-1]
    m = n.model
    c = "StorageUnit"
    assets = n.df(c)
    assets = assets[assets.carrier == "reservoir"]

    if assets.empty:
        return

    # SOC last hour of the horizon
    soc_market = m[f"{c}-state_of_charge"].loc[sns].loc[assets.index]

    # SOC last hour of the year
    soc_pre_market = self.args["pre_market_seasonal_soc"]

    # Allowed relative deviation from the pre-market SOC. A retry of a
    # failed rolling-horizon window can widen it or drop it (None).
    band = self.args.get("pre_market_seasonal_soc_band", 0.05)
    if band is None:
        return

    lhs = [
        (1, soc_market),
    ]

    rhs_upper = DataArray((1 + band) * soc_pre_market)
    rhs_lower = DataArray((1 - band) * soc_pre_market)

    m.add_constraints(lhs, "<", rhs_upper, name=f"{c}-soc_horizon_end_upper")
    m.add_constraints(lhs, ">", rhs_lower, name=f"{c}-soc_horizon_end_lower")


class Constraints:
    def __init__(
        self,
        args,
        conduct_dispatch_disaggregation,
        apply_on="grid_model",
        cluster_temporal=None,
        cluster_ts=None,
    ):
        self.args = args
        self.conduct_dispatch_disaggregation = conduct_dispatch_disaggregation
        self.apply_on = apply_on
        self.cluster_temporal = cluster_temporal
        self.cluster_ts = cluster_ts

    def functionality(self, network, snapshots):
        """Add constraints to pypsa-model using extra-functionality.
        Serveral constraints can be choosen at once. Possible constraints are
        set and described in the above functions.

        Parameters
        ----------
        network : :class:`pypsa.Network`
            Overall container of PyPSA
        snapshots : pandas.DatetimeIndex
            List of timesteps considered in the optimization

        """

        if (self.args["method"]["distribution_grids"] != False) & (
            self.apply_on == "grid_model"
        ):
            couple_distribution_links(self, network, snapshots)

        if "CH4" in network.buses.carrier.values:
            if self.args["method"]["formulation"] == "pyomo":

                if self.args["scn_name"] in [
                    "eGon100RE",
                    "powerd2025",
                    "powerd2030",
                    "powerd2035",
                ]:
                    add_electrolysis_coupling_constraints(network, snapshots)
                    add_chp_constraints_simplyfied(network, snapshots)
                else:
                    add_chp_constraints(network, snapshots)

                if (
                    self.args["scn_name"] not in ["status2019", "status2023"]
                ) & (len(snapshots) > 1500):
                    add_ch4_constraints(self, network, snapshots)
                    add_biomass_constraint(self, network, snapshots)

            elif self.args["method"]["formulation"] == "linopy":
                if (
                    self.args["scn_name"] not in ["status2019", "status2023"]
                ) & (len(snapshots) > 1500):
                    add_ch4_constraints_linopy(self, network, snapshots)
                    add_biomass_constraint_linopy(self, network, snapshots)

                if self.apply_on == "last_market_model":
                    fixed_storage_unit_soc_at_the_end(network, snapshots)
                elif self.apply_on == "market_model":
                    fixed_storage_unit_soc_at_horizon_end(
                        self, network, snapshots
                    )
                add_chp_constraints_linopy(network, snapshots)
            else:
                add_chp_constraints_nmp(network)
                if self.args["scn_name"] not in ["status2019", "status2023"]:
                    add_ch4_constraints_nmp(self, network, snapshots)

        for constraint in self.args["extra_functionality"].keys():
            if self.args["method"]["formulation"] == "pyomo":
                try:
                    eval("_" + constraint + "(self, network, snapshots)")
                    logger.info(
                        "Added extra_functionality {}".format(constraint)
                    )
                except Exception:
                    if str(
                            constraint
                    ).startswith(
                        "biogas_sh_"
                    ):
                        raise

                    logger.warning(
                        "Constraint {} not defined".format(
                            constraint
                        )
                    )
            elif self.args["method"]["formulation"] == "linopy":
                try:
                    eval(
                        "_" + constraint + "_linopy(self, network, snapshots)"
                    )

                    logger.info(
                        "Added extra_functionality {}".format(
                            constraint
                        )
                    )

                except Exception:

                    # Biogas.SH constraints are essential.
                    # Never silently continue if one of them fails.
                    if str(constraint).startswith(
                            "biogas_sh_"
                    ):
                        raise

                    logger.warning(
                        "Constraint {} not defined for linopy formulation".format(
                            constraint
                        )
                        + ". New constraints can be defined in "
                        + "etrago/tools/constraint.py."
                    )
            else:
                try:
                    eval("_" + constraint + "_nmp(self, network, snapshots)")
                    logger.info(
                        "Added extra_functionality {} without pyomo".format(
                            constraint
                        )
                    )
                except:
                    logger.warning(
                        "Constraint {} not defined".format(constraint)
                    )

        if (
            self.args["snapshot_clustering"]["active"]
            and self.args["snapshot_clustering"]["method"] == "typical_periods"
            and self.apply_on == "grid_model"
        ):
            if (
                self.args["snapshot_clustering"]["storage_constraints"]
                == "daily_bounds"
            ):
                if self.args["method"]["formulation"] == "pyomo":
                    snapshot_clustering_daily_bounds(self, network, snapshots)
                else:
                    snapshot_clustering_daily_bounds_nmp(
                        self, network, snapshots
                    )

            elif (
                self.args["snapshot_clustering"]["storage_constraints"]
                == "soc_constraints"
            ):
                if self.args["snapshot_clustering"]["how"] == "hourly":
                    if self.args["method"]["formulation"] == "pyomo":
                        snapshot_clustering_seasonal_storage_hourly(
                            self, network, snapshots
                        )
                    else:
                        snapshot_clustering_seasonal_storage_hourly_nmp(
                            self, network, snapshots
                        )
                else:
                    if self.args["method"]["formulation"] == "pyomo":
                        snapshot_clustering_seasonal_storage(
                            self, network, snapshots
                        )
                    else:
                        snapshot_clustering_seasonal_storage_nmp(
                            self, network, snapshots
                        )

            elif (
                self.args["snapshot_clustering"]["storage_constraints"]
                == "soc_constraints_simplified"
            ):
                if self.args["snapshot_clustering"]["how"] == "hourly":
                    logger.info(
                        """soc_constraints_simplified not possible while hourly
                        clustering -> changed to soc_constraints"""
                    )

                    if self.args["method"]["formulation"] == "pyomo":
                        snapshot_clustering_seasonal_storage_hourly(
                            self, network, snapshots
                        )
                    else:
                        snapshot_clustering_seasonal_storage_hourly_nmp(
                            self, network, snapshots
                        )

                if self.args["method"]["formulation"] == "pyomo":
                    snapshot_clustering_seasonal_storage(
                        self, network, snapshots, simplified=True
                    )
                else:
                    snapshot_clustering_seasonal_storage_nmp(
                        self, network, snapshots, simplified=True
                    )

            else:
                logger.error(
                    """If you want to use constraints considering the storage
                    behaviour, snapshot clustering constraints must be in
                    [daily_bounds, soc_constraints,
                     soc_constraints_simplified]"""
                )

        if self.conduct_dispatch_disaggregation is not False:
            if self.args["method"]["formulation"] == "pyomo":
                split_dispatch_disaggregation_constraints(
                    self, network, snapshots
                )
            else:
                split_dispatch_disaggregation_constraints_nmp(
                    self, network, snapshots
                )


def add_chp_constraints_nmp(n):
    """
    Limits the dispatch of combined heat and power links based on
    T.Brown et. al : Synergies of sector coupling and transmission
    reinforcement in a cost-optimised, highly renewable European energy system,
    2018

    Parameters
    ----------
    n : pypsa.Network
        Network container

    Returns
    -------
    None.

    """
    # backpressure limit
    c_m = 0.75

    # marginal loss for each additional generation of heat
    c_v = 0.15
    electric_bool = n.links.carrier == "central_gas_CHP"
    heat_bool = n.links.carrier == "central_gas_CHP_heat"

    electric = n.links.index[electric_bool]
    heat = n.links.index[heat_bool]

    n.links.loc[heat, "efficiency"] = (
        n.links.loc[electric, "efficiency"] / c_v
    ).values.mean()

    ch4_nodes_with_chp = n.buses.loc[
        n.links.loc[electric, "bus0"].values
    ].index.unique()

    for i in ch4_nodes_with_chp:
        elec_chp = n.links[
            (n.links.carrier == "central_gas_CHP") & (n.links.bus0 == i)
        ].index

        heat_chp = n.links[
            (n.links.carrier == "central_gas_CHP_heat") & (n.links.bus0 == i)
        ].index

        link_p = get_var(n, "Link", "p")
        # backpressure

        lhs_1 = sum(
            c_m * n.links.at[h_chp, "efficiency"] * link_p[h_chp]
            for h_chp in heat_chp
        )

        lhs_2 = sum(
            n.links.at[e_chp, "efficiency"] * link_p[e_chp]
            for e_chp in elec_chp
        )

        lhs = linexpr((1, lhs_1), (-1, lhs_2))

        define_constraints(
            n, lhs, "<=", 0, "chplink_" + str(i), "backpressure"
        )

        # top_iso_fuel_line
        lhs, *ax = linexpr(
            (1, sum(link_p[h_chp] for h_chp in heat_chp)),
            (1, sum(link_p[h_e] for h_e in elec_chp)),
            return_axes=True,
        )

        define_constraints(
            n,
            lhs,
            "<=",
            n.links.loc[elec_chp].p_nom.sum(),
            "chplink_" + str(i),
            "top_iso_fuel_line_fix",
            axes=ax,
        )


def add_electrolysis_coupling_constraints(network, snapshots):
    efficiency_waste_heat = 0.2
    efficiency_o2 = 0.015

    ely = network.links[
        (network.links.carrier == "power_to_H2")
        & (
            network.links.bus0.isin(
                network.buses[network.buses.country == "DE"].index
            )
        )
    ]

    for e in ely.index:
        if e + "_waste_heat" in network.generators.index:

            def ely_waste_heat(model, snapshot):
                lhs = sum(
                    model.generator_p[ely_heat, snapshot]
                    for ely_heat in [e + "_waste_heat"]
                )

                rhs = sum(
                    efficiency_waste_heat * model.link_p[ely, snapshot]
                    for ely in [e]
                )

                return lhs == rhs

            setattr(
                network.model,
                "ely_waste_heat_" + str(e),
                Constraint(list(snapshots), rule=ely_waste_heat),
            )

        if e + "_O2" in network.generators.index:

            def ely_oxygen(model, snapshot):
                lhs = sum(
                    model.generator_p[ely_o2, snapshot]
                    for ely_o2 in [e + "_O2"]
                )

                rhs = sum(
                    efficiency_o2 * model.link_p[ely, snapshot] for ely in [e]
                )

                return lhs == rhs

            setattr(
                network.model,
                "ely_oxygen_" + str(e),
                Constraint(list(snapshots), rule=ely_oxygen),
            )


def add_chp_constraints_simplyfied(network, snapshots):
    efficiency_heat = 0.42500
    electric_bool = network.links.carrier == "central_gas_CHP"

    electric = network.links.index[electric_bool]

    ch4_nodes_with_chp = network.buses.loc[
        network.links.loc[electric, "bus0"].values
    ].index.unique()

    for i in ch4_nodes_with_chp:
        elec_chp = network.links[
            (network.links.carrier == "central_gas_CHP")
            & (network.links.bus0 == i)
        ].index

        heat_chp = elec_chp + "_heat"

        def fixed_chp(model, snapshot):
            lhs = sum(model.generator_p[h_chp, snapshot] for h_chp in heat_chp)

            rhs = sum(
                efficiency_heat * model.link_p[e_chp, snapshot]
                for e_chp in elec_chp
            )

            return lhs == rhs

        setattr(
            network.model,
            "chp_constraint_" + str(i),
            Constraint(list(snapshots), rule=fixed_chp),
        )
    # Constraints for biomass CHP
    efficiency_central_biomass_chp_elec = 0.269
    efficiency_central_biomass_chp_heat = 0.825
    biomass_chp_elec = network.generators[
        network.generators.carrier == "central_biomass_CHP"
    ]
    biomass_chp_heat = network.generators[
        network.generators.carrier == "central_biomass_CHP_heat"
    ]
    for cntr in network.buses[
        network.buses.index.isin(biomass_chp_elec.bus.values)
    ].country.unique():
        biomass_chp_elec_c = biomass_chp_elec[
            biomass_chp_elec.bus.isin(
                network.buses[network.buses.country == cntr].index
            )
        ].index
        biomass_chp_heat_c = biomass_chp_heat[
            biomass_chp_heat.bus.isin(
                network.buses[network.buses.country == cntr].index
            )
        ].index

        def fixed_chp_biomass(model, snapshot):
            lhs = sum(
                model.generator_p[h_chp, snapshot]
                for h_chp in biomass_chp_heat_c
            )

            rhs = sum(
                (
                    efficiency_central_biomass_chp_heat
                    / efficiency_central_biomass_chp_elec
                )
                * model.generator_p[e_chp, snapshot]
                for e_chp in biomass_chp_elec_c
            )

            return lhs == rhs

        setattr(
            network.model,
            "biomass_chp_constraint_" + cntr,
            Constraint(list(snapshots), rule=fixed_chp_biomass),
        )


def add_chp_constraints(network, snapshots):
    """
    Limits the dispatch of combined heat and power links based on
    T.Brown et. al : Synergies of sector coupling and transmission
    reinforcement in a cost-optimised, highly renewable European energy system,
    2018

    Parameters
    ----------
    network : pypsa.Network
        Network container
    snapshots : pandas.DataFrame
        Timesteps to optimize

    Returns
    -------
    None.

    """

    # backpressure limit
    c_m = 0.75

    # marginal loss for each additional generation of heat
    c_v = 0.15
    electric_bool = network.links.carrier == "central_gas_CHP"
    heat_bool = network.links.carrier == "central_gas_CHP_heat"

    electric = network.links.index[electric_bool]
    heat = network.links.index[heat_bool]

    network.links.loc[heat, "efficiency"] = (
        network.links.loc[electric, "efficiency"] / c_v
    ).values.mean()

    ch4_nodes_with_chp = network.buses.loc[
        network.links.loc[electric, "bus0"].values
    ].index.unique()

    for i in ch4_nodes_with_chp:
        elec_chp = network.links[
            (network.links.carrier == "central_gas_CHP")
            & (network.links.bus0 == i)
        ].index

        heat_chp = network.links[
            (network.links.carrier == "central_gas_CHP_heat")
            & (network.links.bus0 == i)
        ].index

        # Guarantees c_m p_b1  \leq p_g1
        def backpressure(model, snapshot):
            lhs = sum(
                c_m
                * network.links.at[h_chp, "efficiency"]
                * model.link_p[h_chp, snapshot]
                for h_chp in heat_chp
            )

            rhs = sum(
                network.links.at[e_chp, "efficiency"]
                * model.link_p[e_chp, snapshot]
                for e_chp in elec_chp
            )

            return lhs <= rhs

        setattr(
            network.model,
            "backpressure_" + str(i),
            Constraint(list(snapshots), rule=backpressure),
        )

        # Guarantees p_g1 +c_v p_b1 \leq p_g1_nom
        def top_iso_fuel_line(model, snapshot):
            lhs = sum(
                model.link_p[h_chp, snapshot] for h_chp in heat_chp
            ) + sum(model.link_p[e_chp, snapshot] for e_chp in elec_chp)

            rhs = network.links[
                (network.links.carrier == "central_gas_CHP")
                & (network.links.bus0 == i)
            ].p_nom.sum()

            return lhs <= rhs

        setattr(
            network.model,
            "top_iso_fuel_line_" + str(i),
            Constraint(list(snapshots), rule=top_iso_fuel_line),
        )


def add_chp_constraints_linopy(network, snapshots):
    """
    Limits the dispatch of combined heat and power links based on
    T.Brown et. al : Synergies of sector coupling and transmission
    reinforcement in a cost-optimised, highly renewable European energy system,
    2018

    Parameters
    ----------
    network : pypsa.Network
        Network container
    snapshots : pandas.DataFrame
        Timesteps to optimize

    Returns
    -------
    None.

    """

    # backpressure limit
    c_m = 0.75

    # marginal loss for each additional generation of heat
    c_v = 0.15
    electric_bool = network.links.carrier == "central_gas_CHP"
    heat_bool = network.links.carrier == "central_gas_CHP_heat"

    if (network.links.carrier == "central_gas_CHP_heat").any():
        electric = network.links.index[electric_bool]
        heat = network.links.index[heat_bool]

        network.links.loc[heat, "efficiency"] = (
            network.links.loc[electric, "efficiency"] / c_v
        ).values.mean()

        ch4_nodes_with_chp = network.buses.loc[
            network.links.loc[electric, "bus0"].values
        ].index.unique()

        for i in ch4_nodes_with_chp:
            elec_chp = network.links[
                (network.links.carrier == "central_gas_CHP")
                & (network.links.bus0 == i)
            ].index

            heat_chp = network.links[
                (network.links.carrier == "central_gas_CHP_heat")
                & (network.links.bus0 == i)
            ].index

            for snapshot in snapshots:
                dispatch_heat = (
                    c_m
                    * get_var(network, "Link", "p").loc[snapshot, heat_chp]
                    * network.links.loc[heat_chp, "efficiency"]
                ).sum()
                dispatch_elec = (
                    get_var(network, "Link", "p").loc[snapshot, elec_chp]
                    * network.links.loc[elec_chp, "efficiency"]
                ).sum()

                define_constraints(
                    network,
                    (dispatch_heat - dispatch_elec),
                    "<=",
                    0,
                    "Link",
                    "backpressure_" + i + "_" + str(snapshot),
                )

                define_constraints(
                    network,
                    get_var(network, "Link", "p").loc[snapshot, heat_chp].sum()
                    + get_var(network, "Link", "p")
                    .loc[snapshot, elec_chp]
                    .sum(),
                    "<=",
                    network.links[
                        (network.links.carrier == "central_gas_CHP")
                        & (network.links.bus0 == i)
                    ].p_nom.sum(),
                    "Link",
                    "top_iso_fuel_line_" + i + "_" + str(snapshot),
                )


def _biogas_sh_resource_hourly(self, network, snapshots):
    """Only the linopy formulation is implemented for the hourly limit."""
    raise NotImplementedError(
        "The hourly raw-biogas limit (technical.biogas_sh."
        "resource_hourly_limit) is only implemented for linopy."
    )


def _biogas_sh_resource_hourly_linopy(self, network, snapshots):
    """
    Hourly limit on the raw-biogas use of all Biogas.SH routes.

    Complements the annual constraint _biogas_sh_resource_linopy: in every
    snapshot the total raw-biogas use must not exceed

        max_fraction_of_mean_supply x annual raw energy / 8760

    where raw use = onsite electricity / eta_el + onsite heat / eta_heat
    + biomethane / eta_upgrade + direct raw biogas to SWFL / eta_raw_swfl.
    It uses the same efficiencies, CSV and generator groups as the annual
    constraint and needs it to be registered. Aggregate over all plants.
    """

    import pandas as pd

    extra = self.args["extra_functionality"]
    fraction = float(
        extra["biogas_sh_resource_hourly"]["max_fraction_of_mean_supply"]
    )
    resource = extra.get("biogas_sh_resource")

    if not resource:
        raise ValueError(
            "biogas_sh_resource_hourly needs the shared raw-biogas "
            "resource constraint (biogas_sh_resource) to be active."
        )

    frame = pd.read_csv(resource["csv_path"])
    annual_mwh = float(
        pd.to_numeric(frame["raw_biogas_mwh_hs_a"], errors="coerce")
        .fillna(0.0)
        .clip(lower=0.0)
        .sum()
    )
    limit_mw = fraction * annual_mwh / 8760.0

    eta_el = float(resource.get("eta_el", 0.38))
    eta_heat = float(resource.get("eta_heat", 0.45))
    eta_upgrade = float(resource.get("eta_upgrade", 0.96))
    eta_raw = float(resource.get("eta_raw_swfl", 1.0))

    (
        electricity,
        heat,
        ch4,
        raw_swfl,
    ) = _get_clustered_biogas_sh_generators(
        network=network,
        raw_swfl_carrier=str(
            resource.get(
                "raw_swfl_generator_carrier",
                "biogas_sh_raw_biogas_swfl",
            )
        ).strip(),
    )

    if not (electricity or heat or ch4 or raw_swfl):
        raise ValueError(
            "biogas_sh_resource_hourly: no Biogas.SH generators found."
        )

    gen_p = get_var(network, "Generator", "p")

    for snapshot in snapshots:

        use = 0

        if electricity:
            use = use + gen_p.loc[snapshot, electricity].sum() / eta_el

        if heat:
            use = use + gen_p.loc[snapshot, heat].sum() / eta_heat

        if ch4:
            use = use + gen_p.loc[snapshot, ch4].sum() / eta_upgrade

        if raw_swfl:
            use = use + gen_p.loc[snapshot, raw_swfl].sum() / eta_raw

        define_constraints(
            network,
            use,
            "<=",
            limit_mw,
            "Generator",
            "biogas_sh_resource_hourly_" + str(snapshot),
        )

    logger.info(
        f"Added the hourly raw-biogas limit of {limit_mw:.2f} MW_Hs."
    )


def _biogas_sh_upgrading_min_load(self, network, snapshots):
    """Only the linopy formulation is implemented for the min-load floor."""
    raise NotImplementedError(
        "The upgrading minimum load (technical.biogas_sh.upgrading_min_load) "
        "is only implemented for the linopy formulation."
    )


def _biogas_sh_upgrading_min_load_linopy(self, network, snapshots):
    """
    Must-run floor for the central upgrading plant (PSA).

    The summed dispatch of all Biogas.SH biomethane generators (carrier
    CH4_biogas, names starting with biogas_sh_) must be at least
    min_power_mw_hs in every snapshot. It is applied to the aggregate, not
    to single plants. Registered through
    args["extra_functionality"]["biogas_sh_upgrading_min_load"].
    """

    min_power = float(
        self.args["extra_functionality"][
            "biogas_sh_upgrading_min_load"
        ]["min_power_mw_hs"]
    )

    generators = network.generators
    selected = generators.index[
        (generators.carrier == "CH4_biogas")
        & generators.index.str.startswith("biogas_sh_")
    ]

    if len(selected) == 0:
        raise ValueError(
            "biogas_sh_upgrading_min_load: no Biogas.SH biomethane "
            "generators found."
        )

    capacity = float(generators.loc[selected, "p_nom"].sum())

    if capacity < min_power:
        raise ValueError(
            "biogas_sh_upgrading_min_load: the biomethane capacity "
            f"({capacity:.2f} MW) is below the required minimum "
            f"({min_power:.2f} MW)."
        )

    gen_p = get_var(network, "Generator", "p")

    for snapshot in snapshots:
        define_constraints(
            network,
            gen_p.loc[snapshot, selected].sum(),
            ">=",
            min_power,
            "Generator",
            "biogas_sh_upgrading_min_load_" + str(snapshot),
        )

    logger.info(
        f"Added the upgrading minimum load of {min_power:.2f} MW_Hs."
    )


def _biogas_sh_swfl_co2_cap(self, network, snapshots):
    """Only the linopy formulation is implemented for the CO2 cap."""
    raise NotImplementedError(
        "The SWFL fossil CO2 cap (technical.swfl.operating_framework."
        "fossil_co2_cap) is only implemented for linopy."
    )


def _biogas_sh_swfl_co2_cap_linopy(self, network, snapshots):
    """
    Cap on the direct fossil CO2 of SWFL.

    Fossil gas is all fuel drawn from the SWFL natural-gas bus by Links
    (gas boilers, gas-to-power, reserve boiler). Biomethane and raw biogas
    sit on their own buses and count as zero. The cap in tCO2/a is scaled by
    modelled hours / 8760 if requested, so partial-year runs stay
    comparable.
    """

    arg = self.args["extra_functionality"]["biogas_sh_swfl_co2_cap"]
    links = network.links
    gas_links = links.index[links.bus0 == arg["gas_bus"]]

    if len(gas_links) == 0:
        # E.g. K12/K13 on hydrogen and the reserve boiler on certified
        # biomethane: SWFL burns no natural gas, so there is nothing to cap.
        logger.info(
            f"biogas_sh_swfl_co2_cap: no Link draws from the natural-gas "
            f"bus {arg['gas_bus']!r}; SWFL burns no fossil gas, cap skipped."
        )
        return

    weights = network.snapshot_weightings.generators
    hours = float(weights.loc[snapshots].sum())
    cap = float(arg["max_tco2_per_year"])

    if arg["scale_to_modelled_hours"]:
        cap = cap * hours / 8760.0

    link_p = get_var(network, "Link", "p")
    emissions = 0

    for snapshot in snapshots:
        emissions = emissions + (
            link_p.loc[snapshot, gas_links].sum()
            * float(weights.loc[snapshot])
            * float(arg["emission_factor"])
        )

    define_constraints(
        network,
        emissions,
        "<=",
        cap,
        "Global",
        "biogas_sh_swfl_co2_cap",
    )

    logger.info(
        f"Added the SWFL fossil CO2 cap of {cap:,.0f} t "
        f"over {hours:.0f} h."
    )


def _biogas_sh_swfl_biomass_limit(self, network, snapshots):
    """Only the linopy formulation is implemented for the biomass limit."""
    raise NotImplementedError(
        "The SWFL biomass heat limit (technical.swfl.operating_framework."
        "biomass_heat_limit) is only implemented for linopy."
    )


def _biogas_sh_swfl_biomass_limit_linopy(self, network, snapshots):
    """
    Annual limit on the biomass share of the SWFL district heat.

    heat_efficiency x (fuel drawn by Links from the biomethane and
    raw-biogas buses) <= max_share x heat demand at the SWFL heat bus,
    both summed over the modelled snapshots.
    """

    arg = self.args["extra_functionality"]["biogas_sh_swfl_biomass_limit"]
    links = network.links
    biogenic = links.index[links.bus0.isin(arg["biogenic_buses"])]

    if len(biogenic) == 0:
        logger.warning(
            "biogas_sh_swfl_biomass_limit: no Link draws biomethane or "
            "raw biogas; the limit is not needed."
        )
        return

    weights = network.snapshot_weightings.generators
    loads = network.loads.index[network.loads.bus == arg["heat_bus"]]

    if len(loads) == 0:
        raise ValueError(
            f"biogas_sh_swfl_biomass_limit: no load on heat bus "
            f"{arg['heat_bus']!r}."
        )

    p_set = network.loads_t.p_set.reindex(columns=loads)
    static = network.loads.loc[loads, "p_set"]
    demand = (
        p_set.loc[snapshots].fillna(static).mul(weights.loc[snapshots], axis=0)
    ).sum().sum()

    link_p = get_var(network, "Link", "p")
    biogenic_heat = 0

    for snapshot in snapshots:
        biogenic_heat = biogenic_heat + (
            link_p.loc[snapshot, biogenic].sum()
            * float(weights.loc[snapshot])
            * float(arg["heat_efficiency"])
        )

    define_constraints(
        network,
        biogenic_heat,
        "<=",
        float(arg["max_share"]) * float(demand),
        "Global",
        "biogas_sh_swfl_biomass_limit",
    )

    logger.info(
        f"Added the SWFL biomass heat limit of {arg['max_share']:.0%} "
        f"of {demand:,.0f} MWh heat."
    )


def _biogas_sh_swfl_chp(self, network, snapshots):
    """Only the linopy formulation is implemented for the SWFL CHP coupling."""
    raise NotImplementedError(
        "The coupled SWFL CHP representation (technical.swfl.chp_coupling) "
        "is only implemented for the linopy formulation."
    )


def _biogas_sh_swfl_chp_linopy(self, network, snapshots):
    """
    Couple heat and electricity of the SWFL CHP units (K12, K13).

    The units are modelled like the CHP plants in eTraGo: one electricity
    Link and one heat Link, both fed from the same fuel bus (which receives
    natural gas, biomethane and raw biogas), coupled by two constraints per
    snapshot (Brown et al. 2018, as in add_chp_constraints_linopy):

        back-pressure :  c_m * Q_heat  <=  P_el
        iso-fuel line :  fuel_heat + fuel_el  <=  p_nom of the electric Link

    with  Q_heat = eta_heat * fuel_heat  and  P_el = eta_el * fuel_el.
    The heat-Link efficiency eta_heat = eta_el / c_v is set when the Link is
    created (tools/swfl_real_system.py), not overwritten here.

    The Links are found by carrier and fuel bus because Link names change
    during network clustering. Registered through
    args["extra_functionality"]["biogas_sh_swfl_chp"], filled by
    scenario_config.apply_config_to_args from technical.swfl.chp_coupling.
    """

    arg = self.args["extra_functionality"]["biogas_sh_swfl_chp"]

    units = arg.get("units") or []

    if not units:
        raise ValueError(
            "biogas_sh_swfl_chp is registered without any CHP unit."
        )

    links = network.links
    link_p = get_var(network, "Link", "p")

    for unit in units:

        name = str(unit["name"])
        fuel_bus = str(unit["fuel_bus"])
        c_m = float(unit["c_m"])

        electric = links.index[
            (links.carrier == unit["carrier_el"]) & (links.bus0 == fuel_bus)
        ]
        heat = links.index[
            (links.carrier == unit["carrier_heat"]) & (links.bus0 == fuel_bus)
        ]

        if len(electric) == 0 or len(heat) == 0:
            raise ValueError(
                f"SWFL CHP unit {name!r}: electricity Link "
                f"({unit['carrier_el']}) or heat Link "
                f"({unit['carrier_heat']}) not found on bus {fuel_bus!r}."
            )

        fuel_capacity = float(links.loc[electric, "p_nom"].sum())

        for snapshot in snapshots:

            dispatch_heat = (
                c_m
                * link_p.loc[snapshot, heat]
                * links.loc[heat, "efficiency"]
            ).sum()

            dispatch_elec = (
                link_p.loc[snapshot, electric]
                * links.loc[electric, "efficiency"]
            ).sum()

            define_constraints(
                network,
                (dispatch_heat - dispatch_elec),
                "<=",
                0,
                "Link",
                "swfl_chp_backpressure_" + name + "_" + str(snapshot),
            )

            define_constraints(
                network,
                link_p.loc[snapshot, heat].sum()
                + link_p.loc[snapshot, electric].sum(),
                "<=",
                fuel_capacity,
                "Link",
                "swfl_chp_fuel_" + name + "_" + str(snapshot),
            )

    logger.info(
        "Added SWFL CHP coupling for units: "
        + ", ".join(str(u["name"]) for u in units)
    )


def couple_distribution_links(self, n, snapshots):
    """
    Couple bidirectional distribution grid links such that
    capacity expansion is identical in both directions.

    This ensures that any additional capacity built between
    transmission and distribution grids is shared physically,
    i.e. an expansion of e.g. 10 MW applies to both flow
    directions equally.

    The function automatically detects whether the optimization
    backend is Pyomo or Linopy based on:

        self.args["method"]  ∈ {"pyomo", "linopy"}

    Parameters
    ----------
    n : pypsa.Network
        The PyPSA network instance.

    snapshots : pandas.Index
        Snapshots passed by PyPSA during optimization.
        (Not used directly but required by the interface.)

    Notes
    -----
    • Existing capacities (p_nom) are NOT coupled.
      Only expansion variables are linked.

    • Investment costs should only be assigned to one
      direction of each link pair to avoid double counting.

    • Link pairs are identified via naming convention:

          {bus}_to_distribution_grid
          {bus}_from_distribution_grid

    • Only links with carrier == "distribution_grid"
      are considered.

    Raises
    ------
    ValueError
        If an unknown optimization method is specified.
    """
    # --------------------------------------------------
    # Identify link pairs from the network itself
    # --------------------------------------------------
    links = n.links[n.links.carrier == "distribution_grid"]

    # Build mapping: (bus0, bus1) → link_name
    link_map = {(row.bus0, row.bus1): name for name, row in links.iterrows()}

    # Identify bidirectional pairs
    link_pairs = []

    for (bus0, bus1), fwd_name in link_map.items():

        rev_key = (bus1, bus0)

        if rev_key in link_map:

            rev_name = link_map[rev_key]

            # Avoid double counting pairs
            if (rev_name, fwd_name) not in link_pairs:
                link_pairs.append((fwd_name, rev_name))

    # ==================================================
    # PYOMO BACKEND
    # ==================================================
    if self.args["method"]["formulation"] == "pyomo":

        import pyomo.environ as pyomo

        m = n.model
        m.dist_link_coupling = pyomo.ConstraintList()
        p_nom_min = n.links["p_nom_min"]

        for fwd, rev in link_pairs:

            # Ensure both links are extendable
            if (
                n.links.at[fwd, "p_nom_extendable"]
                and n.links.at[rev, "p_nom_extendable"]
            ):

                m.dist_link_coupling.add(
                    m.link_p_nom[fwd] - p_nom_min.loc[fwd]
                    == m.link_p_nom[rev] - p_nom_min.loc[rev]
                )

    # ==================================================
    # LINOPY BACKEND
    # ==================================================
    elif self.args["method"]["formulation"] == "linopy":

        m = n.model
        p_nom = m.variables["Link-p_nom"]
        p_nom_min = n.links["p_nom_min"]
        for fwd, rev in link_pairs:

            if (
                n.links.at[fwd, "p_nom_extendable"]
                and n.links.at[rev, "p_nom_extendable"]
            ):

                m.add_constraints(
                    p_nom.loc[fwd] - p_nom_min.loc[fwd]
                    == p_nom.loc[rev] - p_nom_min.loc[rev]
                )

    # ==================================================
    # SAFETY CHECK
    # ==================================================
    else:
        raise ValueError(
            f"Unknown optimization method: {self.args['method']['formulation']}"
        )


# ---------------------------------------------------------------------------
#Biogas-SH constraints
# ---------------------------------------------------------------------------

def _get_clustered_biogas_sh_generators(
    network,
    raw_swfl_carrier: str = "biogas_sh_raw_biogas_swfl",
):
    """
    Identify project-specific Biogas.SH generators after clustering.

    Returns four groups:

        1. onsite electricity generators
        2. onsite heat generators
        3. upgraded biomethane generators
        4. direct raw-biogas -> SWFL generators

    Notes
    -----
    Onsite electricity and heat generators may be aggregated during
    electrical clustering.

    Project-specific biomethane generators are identified using both:

        generator name:
            biogas_sh_ch4_<plant_id>

        plant CH4 bus:
            biogas_sh_ch4_bus_<plant_id>

    This also keeps the direct_at_target topology compatible, where the
    generator may sit directly on the public CH4 bus and therefore cannot
    be identified from its bus name alone.

    The direct raw-biogas SWFL supply is identified by its dedicated carrier.
    """

    if network.generators.empty:
        return [], [], [], []

    generators = network.generators

    carrier = (
        generators["carrier"]
        .fillna("")
        .astype(str)
    )

    bus = (
        generators["bus"]
        .fillna("")
        .astype(str)
    )

    name = (
        generators.index
        .astype(str)
    )


    # ==================================================================
    # 1. ONSITE ELECTRICITY
    # ==================================================================
    #
    # Includes both merchant and EEG-supported tranches.
    #
    electricity_mask = carrier.isin(
        [
            "biogas_sh_onsite_el",
            "biogas_sh_onsite_chp_el",
            "biogas_sh_onsite_el_supported",
            "biogas_sh_onsite_chp_el_supported",
        ]
    )


    # ==================================================================
    # 2. ONSITE HEAT
    # ==================================================================

    heat_mask = carrier.eq(
        "biogas_sh_onsite_chp_heat"
    )


    # ==================================================================
    # 3. UPGRADED BIOMETHANE
    # ==================================================================
    #
    # Generator names created in biogas_sh.py:
    #
    #     biogas_sh_ch4_<plant_id>
    #
    # Producer buses:
    #
    #     biogas_sh_ch4_bus_<plant_id>
    #
    # Checking both keeps producer_bus_link and direct_at_target
    # topologies compatible.
    #
    ch4_mask = (
        carrier.eq(
            "CH4_biogas"
        )
        &
        (
            bus.str.startswith(
                "biogas_sh_ch4_bus_"
            )
            |
            name.str.startswith(
                "biogas_sh_ch4_"
            )
        )
    )


    # ==================================================================
    # 4. DIRECT RAW BIOGAS -> SWFL
    # ==================================================================
    #
    # This is already raw-biogas energy and therefore enters the shared
    # resource constraint without eta_upgrade.
    #
    raw_swfl_mask = carrier.eq(
        str(
            raw_swfl_carrier
        )
    )


    electricity_generators = (
        generators.index[
            electricity_mask
        ]
        .astype(str)
        .tolist()
    )


    heat_generators = (
        generators.index[
            heat_mask
        ]
        .astype(str)
        .tolist()
    )


    ch4_generators = (
        generators.index[
            ch4_mask
        ]
        .astype(str)
        .tolist()
    )


    raw_swfl_generators = (
        generators.index[
            raw_swfl_mask
        ]
        .astype(str)
        .tolist()
    )


    return (
        electricity_generators,
        heat_generators,
        ch4_generators,
        raw_swfl_generators,
    )

def _get_clustered_biogas_sh_electricity_tranches(
    network,
):
    """
    Identify merchant and EEG-supported Biogas.SH electricity
    generators after clustering.
    """

    generators = network.generators

    carrier = (
        generators["carrier"]
        .astype(str)
    )

    market_mask = carrier.isin(
        [
            "biogas_sh_onsite_el",
            "biogas_sh_onsite_chp_el",
        ]
    )

    supported_mask = carrier.isin(
        [
            "biogas_sh_onsite_el_supported",
            "biogas_sh_onsite_chp_el_supported",
        ]
    )

    market = (
        generators.index[
            market_mask
        ]
        .astype(str)
        .tolist()
    )

    supported = (
        generators.index[
            supported_mask
        ]
        .astype(str)
        .tolist()
    )

    return market, supported


def _biogas_sh_resource(
    self,
    network,
    snapshots,
):
    """
    Pyomo version of the shared regional Biogas.SH raw-biogas constraint.

    The constraint represents competition for ONE common regional
    raw-biogas resource.

    Resource equation
    -----------------

        onsite electricity / eta_el

      + onsite heat / eta_heat

      + upgraded biomethane / eta_upgrade

      + direct raw biogas to SWFL / eta_raw_swfl

      <= available regional raw biogas


    With the current project assumptions:

        eta_el       = 0.38
        eta_heat     = 0.45
        eta_upgrade  = 0.96
        eta_raw_swfl = 1.00


    Therefore the direct SWFL route consumes raw biogas one-to-one.

    Important
    ---------
    The direct raw-biogas route does not receive an upgrading efficiency
    penalty and is not related to the separated-CO2 sales credit.
    """

    import pandas as pd
    from pyomo.environ import Constraint


    # ==================================================================
    # 1. CONFIGURATION
    # ==================================================================

    arg = self.args[
        "extra_functionality"
    ][
        "biogas_sh_resource"
    ]


    csv_path = arg.get(
        "csv_path"
    )


    if (
        csv_path is None
        or not str(
            csv_path
        ).strip()
    ):

        raise ValueError(
            "Biogas.SH resource constraint requires csv_path."
        )


    df = pd.read_csv(
        csv_path
    )


    eta_el = float(
        arg.get(
            "eta_el",
            0.38,
        )
    )


    eta_heat = float(
        arg.get(
            "eta_heat",
            0.45,
        )
    )


    eta_upgrade = float(
        arg.get(
            "eta_upgrade",
            0.96,
        )
    )


    eta_raw_swfl = float(
        arg.get(
            "eta_raw_swfl",
            1.0,
        )
    )


    raw_swfl_carrier = str(
        arg.get(
            "raw_swfl_generator_carrier",
            "biogas_sh_raw_biogas_swfl",
        )
    ).strip()


    ignore_missing = bool(
        arg.get(
            "ignore_missing_components",
            False,
        )
    )


    # ==================================================================
    # 2. VALIDATE EFFICIENCIES
    # ==================================================================

    efficiencies = {
        "eta_el": eta_el,
        "eta_heat": eta_heat,
        "eta_upgrade": eta_upgrade,
        "eta_raw_swfl": eta_raw_swfl,
    }


    for key, value in efficiencies.items():

        if value <= 0:

            raise ValueError(
                f"Biogas.SH resource efficiency "
                f"{key} must be greater than zero; "
                f"got {value}."
            )


    # Direct raw-biogas delivery has no conversion step; values below 1.0
    # only account for the digester heat of pooled gas (digester_heat).
    if eta_raw_swfl > 1.0 + 1.0e-9:

        raise ValueError(
            "Biogas.SH direct raw-biogas -> SWFL route "
            "needs eta_raw_swfl <= 1.0. "
            f"Received {eta_raw_swfl}."
        )


    # ==================================================================
    # 3. SNAPSHOT WEIGHTS
    # ==================================================================

    snapshots = pd.Index(
        snapshots
    )


    weights = (
        network.snapshot_weightings.generators
        .reindex(
            snapshots
        )
        .astype(float)
    )


    if weights.isna().any():

        missing_snapshots = (
            weights.index[
                weights.isna()
            ]
            .tolist()
        )


        raise ValueError(
            "Missing generator snapshot weights for "
            f"Biogas.SH snapshots: {missing_snapshots}"
        )


    represented_hours = float(
        weights.sum()
    )


    if represented_hours <= 0:

        raise ValueError(
            "The represented number of hours in the "
            "Biogas.SH resource constraint must be positive."
        )


    # ==================================================================
    # 4. REGIONAL RAW-BIOGAS POTENTIAL
    # ==================================================================

    required_column = (
        "raw_biogas_mwh_hs_a"
    )


    if required_column not in df.columns:

        raise ValueError(
            "Biogas.SH CSV is missing required column "
            f"{required_column!r}."
        )


    annual_raw_biogas_mwh = float(
        pd.to_numeric(
            df[
                required_column
            ],
            errors="coerce",
        )
        .fillna(
            0.0
        )
        .clip(
            lower=0.0
        )
        .sum()
    )


    if annual_raw_biogas_mwh <= 0:

        raise ValueError(
            "Annual regional Biogas.SH raw-biogas "
            "potential must be positive."
        )


    # Scale annual resource to the represented optimization period.
    raw_limit_mwh = (
        annual_raw_biogas_mwh
        * represented_hours
        / 8760.0
    )


    # ==================================================================
    # 5. IDENTIFY BIOGAS.SH GENERATORS
    # ==================================================================

    (
        electricity_generators,
        heat_generators,
        ch4_generators,
        raw_swfl_generators,
    ) = _get_clustered_biogas_sh_generators(
        network=network,
        raw_swfl_carrier=raw_swfl_carrier,
    )


    all_generators = (
        electricity_generators
        + heat_generators
        + ch4_generators
        + raw_swfl_generators
    )


    if not all_generators:

        message = (
            "No Biogas.SH generators were found for the "
            "regional raw-biogas resource constraint."
        )


        if ignore_missing:

            print(
                "WARNING: " + message
            )

            return


        raise ValueError(
            message
        )


    # ==================================================================
    # 6. CHECK EXPECTED ROUTES
    # ==================================================================

    biogas_cfg = (
        self.args.get(
            "biogas_sh",
            {},
        )
        or {}
    )


    expect_local = bool(
        biogas_cfg.get(
            "add_local_generation",
            False,
        )
    )


    expect_biomethane = bool(
        biogas_cfg.get(
            "add_gas_grid_generation",
            False,
        )
        or biogas_cfg.get(
            "add_swfl_direct_supply",
            False,
        )
    )


    expect_raw_swfl = bool(
        biogas_cfg.get(
            "add_swfl_raw_biogas_supply",
            False,
        )
    )


    missing_expected = []


    if (
        expect_local
        and not (
            electricity_generators
            or heat_generators
        )
    ):

        missing_expected.append(
            "onsite electricity/heat generators"
        )


    if (
        expect_biomethane
        and not ch4_generators
    ):

        missing_expected.append(
            "Biogas.SH biomethane generators"
        )


    if (
        expect_raw_swfl
        and not raw_swfl_generators
    ):

        missing_expected.append(
            "direct raw-biogas -> SWFL generator"
        )


    if missing_expected:

        message = (
            "Expected Biogas.SH components are missing: "
            + ", ".join(
                missing_expected
            )
        )


        if ignore_missing:

            print(
                "WARNING: " + message
            )

        else:

            raise ValueError(
                message
            )


    # ==================================================================
    # 7. BUILD RAW-BIOGAS RESOURCE EXPRESSION
    # ==================================================================

    model = network.model

    expression = 0


    # ------------------------------------------------------------------
    # Onsite electricity
    # ------------------------------------------------------------------

    for generator in electricity_generators:

        expression += sum(

            model.generator_p[
                generator,
                snapshot,
            ]

            * float(
                weights.loc[
                    snapshot
                ]
            )

            / eta_el

            for snapshot in snapshots
        )


    # ------------------------------------------------------------------
    # Onsite heat
    # ------------------------------------------------------------------

    for generator in heat_generators:

        expression += sum(

            model.generator_p[
                generator,
                snapshot,
            ]

            * float(
                weights.loc[
                    snapshot
                ]
            )

            / eta_heat

            for snapshot in snapshots
        )


    # ------------------------------------------------------------------
    # Upgraded biomethane
    # ------------------------------------------------------------------
    #
    # Generator output is MWh_Hs biomethane.
    #
    # Required raw biogas:
    #
    #     biomethane / eta_upgrade
    #
    for generator in ch4_generators:

        expression += sum(

            model.generator_p[
                generator,
                snapshot,
            ]

            * float(
                weights.loc[
                    snapshot
                ]
            )

            / eta_upgrade

            for snapshot in snapshots
        )


    # ------------------------------------------------------------------
    # Direct raw biogas -> SWFL
    # ------------------------------------------------------------------
    #
    # This Generator already represents raw-biogas energy.
    #
    # There is NO upgrading step:
    #
    #     raw use = output / 1.0
    #
    for generator in raw_swfl_generators:

        expression += sum(

            model.generator_p[
                generator,
                snapshot,
            ]

            * float(
                weights.loc[
                    snapshot
                ]
            )

            / eta_raw_swfl

            for snapshot in snapshots
        )


    # ==================================================================
    # 8. ADD CONSTRAINT
    # ==================================================================

    constraint_name = (
        "biogas_sh_resource_regional"
    )


    # Defensive cleanup in case the function is called twice.
    if hasattr(
        model,
        constraint_name,
    ):

        model.del_component(
            getattr(
                model,
                constraint_name,
            )
        )


    if arg.get("budget_block_hours") is not None:
        raise NotImplementedError(
            "budget_block_hours is only implemented for linopy; set it "
            "to null for pyomo runs."
        )

    setattr(
        model,
        constraint_name,
        Constraint(
            expr=(
                expression == raw_limit_mwh
                if bool(arg.get("use_all_biogas", False))
                else expression <= raw_limit_mwh
            )
        ),
    )


    # ==================================================================
    # 9. DIAGNOSTICS
    # ==================================================================

    print(
        "\nBiogas.SH regional raw-biogas resource constraint"
    )

    print(
        f"  represented hours:          "
        f"{represented_hours:.3f}"
    )

    print(
        f"  annual raw resource:        "
        f"{annual_raw_biogas_mwh:.3f} MWh_Hs/a"
    )

    print(
        f"  period raw resource limit:  "
        f"{raw_limit_mwh:.3f} MWh_Hs"
    )

    print(
        f"  eta onsite electricity:     "
        f"{eta_el:.4f}"
    )

    print(
        f"  eta onsite heat:            "
        f"{eta_heat:.4f}"
    )

    print(
        f"  eta upgrading:              "
        f"{eta_upgrade:.4f}"
    )

    print(
        f"  eta raw SWFL:               "
        f"{eta_raw_swfl:.4f}"
    )

    print(
        f"  onsite electricity gens:    "
        f"{len(electricity_generators)}"
    )

    print(
        f"  onsite heat generators:     "
        f"{len(heat_generators)}"
    )

    print(
        f"  biomethane generators:      "
        f"{len(ch4_generators)}"
    )

    print(
        f"  raw-biogas SWFL generators: "
        f"{len(raw_swfl_generators)}"
    )


def _biogas_sh_window_supported_hours(
    arg,
    network,
    snapshots,
    weights,
    supported_generators,
):
    """Supported full-load hours available in the optimised snapshots.

    Without eligible-hour information the annual hours are scaled by the
    represented share of the year. With the sliding premium the annual
    hours are split in proportion to the eligible hours (supported tranche
    available) that the snapshots contain, so a rolling-horizon window with
    many low-price hours gets a smaller share of the allowance.
    """

    supported_hours_per_year = float(
        arg.get(
            "supported_hours_per_year",
            0.0,
        )
    )

    eligible_hours_per_year = arg.get(
        "eligible_hours_per_year"
    )

    if not eligible_hours_per_year:
        return (
            supported_hours_per_year
            * float(weights.sum())
            / 8760.0
        )

    availability = get_as_dense(
        network,
        "Generator",
        "p_max_pu",
        snapshots,
    )[supported_generators].mean(axis=1)

    eligible_hours = float(
        (availability * weights).sum()
    )

    return (
        supported_hours_per_year
        * eligible_hours
        / float(eligible_hours_per_year)
    )


def _biogas_sh_support(
    self,
    network,
    snapshots,
):
    """
    Pyomo constraints for simplified Biogas.SH follow-on EEG.

    Two parallel generator tranches are used:

        merchant electricity
        supported electricity

    The constraints ensure:

    1. Both tranches share the same physical CHP capacity.
    2. Supported electricity is limited to the configured
       equivalent full-load hours.
    """

    import pandas as pd
    from pyomo.environ import ConstraintList

    arg = self.args[
        "extra_functionality"
    ]["biogas_sh_support"]

    if not bool(
        arg.get(
            "active",
            False,
        )
    ):
        return

    supported_hours_per_year = float(
        arg.get(
            "supported_hours_per_year",
            0.0,
        )
    )

    ignore_missing = bool(
        arg.get(
            "ignore_missing_components",
            False,
        )
    )

    (
        market_generators,
        supported_generators,
    ) = (
        _get_clustered_biogas_sh_electricity_tranches(
            network
        )
    )

    if not supported_generators:
        message = (
            "EEG support is active but no supported "
            "Biogas.SH electricity generators were found."
        )

        if ignore_missing:
            print("WARNING: " + message)
            return

        raise ValueError(message)

    snapshots = pd.Index(
        snapshots
    )

    weights = (
        network.snapshot_weightings.generators
        .reindex(snapshots)
        .astype(float)
    )

    if weights.isna().any():
        raise ValueError(
            "Missing snapshot weights in "
            "Biogas.SH support constraint."
        )

    represented_hours = float(
        weights.sum()
    )

    effective_supported_hours = _biogas_sh_window_supported_hours(
        arg,
        network,
        snapshots,
        weights,
        supported_generators,
    )

    # Group generators by clustered AC bus.
    market_by_bus = {}

    for generator in market_generators:
        bus = str(
            network.generators.at[
                generator,
                "bus",
            ]
        )

        market_by_bus.setdefault(
            bus,
            [],
        ).append(
            generator
        )

    supported_by_bus = {}

    for generator in supported_generators:
        bus = str(
            network.generators.at[
                generator,
                "bus",
            ]
        )

        supported_by_bus.setdefault(
            bus,
            [],
        ).append(
            generator
        )

    model = network.model

    model.biogas_sh_shared_chp_capacity = (
        ConstraintList()
    )

    model.biogas_sh_supported_energy = (
        ConstraintList()
    )

    for bus in sorted(
        supported_by_bus
    ):

        supported_ids = (
            supported_by_bus[
                bus
            ]
        )

        market_ids = (
            market_by_bus.get(
                bus,
                [],
            )
        )

        if not market_ids:
            raise ValueError(
                "Supported Biogas.SH electricity exists "
                f"at bus {bus}, but no merchant tranche "
                "was found at the same bus."
            )

        physical_capacity_mw = float(
            network.generators.loc[
                market_ids,
                "p_nom",
            ].sum()
        )

        supported_capacity_mw = float(
            network.generators.loc[
                supported_ids,
                "p_nom",
            ].sum()
        )

        if not np.isclose(
            physical_capacity_mw,
            supported_capacity_mw,
            rtol=1e-6,
            atol=1e-8,
        ):
            raise ValueError(
                "Merchant and supported Biogas.SH CHP "
                f"capacity differ at bus {bus}: "
                f"{physical_capacity_mw} vs "
                f"{supported_capacity_mw} MW."
            )

        # --------------------------------------------------
        # Hourly shared physical CHP capacity
        # --------------------------------------------------
        for snapshot in snapshots:

            model.biogas_sh_shared_chp_capacity.add(

                sum(
                    model.generator_p[
                        generator,
                        snapshot,
                    ]
                    for generator
                    in market_ids
                )

                +

                sum(
                    model.generator_p[
                        generator,
                        snapshot,
                    ]
                    for generator
                    in supported_ids
                )

                <= physical_capacity_mw
            )

        # --------------------------------------------------
        # Supported-energy limit
        # --------------------------------------------------

        # Skipped in the grid stage once onsite electricity is fixed to
        # the market dispatch, which already respected the limit.
        if (
            self.apply_on == "grid_model"
            and arg.get("onsite_fixed_in_grid_stage")
        ):
            continue
        supported_energy = sum(

            model.generator_p[
                generator,
                snapshot,
            ]
            * float(
                weights.loc[
                    snapshot
                ]
            )

            for generator
            in supported_ids

            for snapshot
            in snapshots
        )

        model.biogas_sh_supported_energy.add(

            supported_energy

            <=

            physical_capacity_mw
            * effective_supported_hours
        )

    print(
        "\nBiogas.SH EEG support constraints"
    )

    print(
        f"  supported hours/year:      "
        f"{supported_hours_per_year:.3f}"
    )

    print(
        f"  represented hours:         "
        f"{represented_hours:.3f}"
    )

    print(
        f"  effective support hours:   "
        f"{effective_supported_hours:.3f}"
    )

    print(
        f"  clustered CHP buses:       "
        f"{len(supported_by_bus)}"
    )


def _biogas_sh_support_linopy(
    self,
    network,
    snapshots,
):
    """
    Linopy version of the Biogas.SH follow-on EEG constraints.
    """

    import pandas as pd

    arg = self.args[
        "extra_functionality"
    ]["biogas_sh_support"]

    if not bool(
        arg.get(
            "active",
            False,
        )
    ):
        return

    supported_hours_per_year = float(
        arg.get(
            "supported_hours_per_year",
            0.0,
        )
    )

    (
        market_generators,
        supported_generators,
    ) = (
        _get_clustered_biogas_sh_electricity_tranches(
            network
        )
    )

    if not supported_generators:
        raise ValueError(
            "EEG support is active but no supported "
            "Biogas.SH generators were found."
        )

    snapshots = pd.Index(
        snapshots
    )

    weights = (
        network.snapshot_weightings.generators
        .reindex(snapshots)
        .astype(float)
    )

    represented_hours = float(
        weights.sum()
    )

    effective_supported_hours = _biogas_sh_window_supported_hours(
        arg,
        network,
        snapshots,
        weights,
        supported_generators,
    )

    market_by_bus = {}

    for generator in market_generators:

        bus = str(
            network.generators.at[
                generator,
                "bus",
            ]
        )

        market_by_bus.setdefault(
            bus,
            [],
        ).append(
            generator
        )

    supported_by_bus = {}

    for generator in supported_generators:

        bus = str(
            network.generators.at[
                generator,
                "bus",
            ]
        )

        supported_by_bus.setdefault(
            bus,
            [],
        ).append(
            generator
        )

    gen_p = get_var(
        network,
        "Generator",
        "p",
    )

    for bus_number, bus in enumerate(
        sorted(
            supported_by_bus
        )
    ):

        supported_ids = (
            supported_by_bus[
                bus
            ]
        )

        market_ids = (
            market_by_bus.get(
                bus,
                [],
            )
        )

        if not market_ids:
            raise ValueError(
                f"No merchant CHP tranche at bus {bus}."
            )

        physical_capacity_mw = float(
            network.generators.loc[
                market_ids,
                "p_nom",
            ].sum()
        )

        supported_capacity_mw = float(
            network.generators.loc[
                supported_ids,
                "p_nom",
            ].sum()
        )

        if not np.isclose(
            physical_capacity_mw,
            supported_capacity_mw,
            rtol=1e-6,
            atol=1e-8,
        ):
            raise ValueError(
                "Merchant and supported capacity differ "
                f"at bus {bus}."
            )

        # Hourly capacity.
        for snapshot_number, snapshot in enumerate(
            snapshots
        ):

            lhs = (
                gen_p.loc[
                    snapshot,
                    market_ids,
                ].sum()

                +

                gen_p.loc[
                    snapshot,
                    supported_ids,
                ].sum()
            )

            define_constraints(
                network,
                lhs,
                "<=",
                physical_capacity_mw,
                "Generator",
                (
                    "biogas_sh_shared_chp_"
                    f"{bus_number}_"
                    f"{snapshot_number}"
                ),
            )

        # Skipped in the grid stage once onsite electricity is fixed to
        # the market dispatch, which already respected the limit.
        if (
            self.apply_on == "grid_model"
            and arg.get("onsite_fixed_in_grid_stage")
        ):
            continue

        supported_energy = 0

        for snapshot in snapshots:

            supported_energy = (
                supported_energy

                +

                gen_p.loc[
                    snapshot,
                    supported_ids,
                ].sum()

                * float(
                    weights.loc[
                        snapshot
                    ]
                )
            )

        define_constraints(
            network,
            supported_energy,
            "<=",
            (
                physical_capacity_mw
                * effective_supported_hours
            ),
            "Generator",
            (
                "biogas_sh_supported_energy_"
                f"{bus_number}"
            ),
        )



def _biogas_sh_resource_linopy(
    self,
    network,
    snapshots,
):
    """
    Linopy version of the shared regional Biogas.SH raw-biogas constraint.

    All Biogas.SH utilisation pathways compete for one common regional
    raw-biogas resource:

        onsite electricity / eta_el

      + onsite heat / eta_heat

      + upgraded biomethane / eta_upgrade

      + direct raw biogas -> SWFL / eta_raw_swfl

      <= available regional raw-biogas resource


    Current project efficiencies
    ----------------------------

        eta_el       = 0.38
        eta_heat     = 0.45
        eta_upgrade  = 0.96
        eta_raw_swfl = 1.00


    The direct SWFL route therefore consumes raw-biogas energy one-to-one.
    """

    import pandas as pd


    # ==================================================================
    # 1. CONFIGURATION
    # ==================================================================

    arg = self.args[
        "extra_functionality"
    ][
        "biogas_sh_resource"
    ]


    csv_path = arg.get(
        "csv_path"
    )


    if (
        csv_path is None
        or not str(
            csv_path
        ).strip()
    ):

        raise ValueError(
            "Biogas.SH resource constraint requires csv_path."
        )


    df = pd.read_csv(
        csv_path
    )


    eta_el = float(
        arg.get(
            "eta_el",
            0.38,
        )
    )


    eta_heat = float(
        arg.get(
            "eta_heat",
            0.45,
        )
    )


    eta_upgrade = float(
        arg.get(
            "eta_upgrade",
            0.96,
        )
    )


    eta_raw_swfl = float(
        arg.get(
            "eta_raw_swfl",
            1.0,
        )
    )


    raw_swfl_carrier = str(
        arg.get(
            "raw_swfl_generator_carrier",
            "biogas_sh_raw_biogas_swfl",
        )
    ).strip()


    ignore_missing = bool(
        arg.get(
            "ignore_missing_components",
            False,
        )
    )


    # ==================================================================
    # 2. EFFICIENCY VALIDATION
    # ==================================================================

    efficiencies = {
        "eta_el": eta_el,
        "eta_heat": eta_heat,
        "eta_upgrade": eta_upgrade,
        "eta_raw_swfl": eta_raw_swfl,
    }


    for key, value in efficiencies.items():

        if value <= 0:

            raise ValueError(
                f"Biogas.SH resource efficiency "
                f"{key} must be greater than zero; "
                f"got {value}."
            )


    # No conversion before the SWFL fuel bus; values below 1.0 only account
    # for the digester heat of pooled gas (biogas_sh.digester_heat).
    if eta_raw_swfl > 1.0 + 1.0e-9:

        raise ValueError(
            "Direct raw-biogas -> SWFL needs eta_raw_swfl <= 1.0. "
            f"Received {eta_raw_swfl}."
        )


    # ==================================================================
    # 3. SNAPSHOT WEIGHTS
    # ==================================================================

    snapshots = pd.Index(
        snapshots
    )


    weights = (
        network.snapshot_weightings.generators
        .reindex(
            snapshots
        )
        .astype(float)
    )


    if weights.isna().any():

        missing_snapshots = (
            weights.index[
                weights.isna()
            ]
            .tolist()
        )


        raise ValueError(
            "Missing generator snapshot weights in the "
            "Biogas.SH resource constraint for "
            f"snapshots: {missing_snapshots}"
        )


    represented_hours = float(
        weights.sum()
    )


    if represented_hours <= 0:

        raise ValueError(
            "The represented number of hours in the "
            "Biogas.SH resource constraint must be positive."
        )


    # ==================================================================
    # 4. REGIONAL RAW-BIOGAS RESOURCE
    # ==================================================================

    required_column = (
        "raw_biogas_mwh_hs_a"
    )


    if required_column not in df.columns:

        raise ValueError(
            "Biogas.SH CSV is missing required column "
            f"{required_column!r}."
        )


    annual_raw_biogas_mwh = float(
        pd.to_numeric(
            df[
                required_column
            ],
            errors="coerce",
        )
        .fillna(
            0.0
        )
        .clip(
            lower=0.0
        )
        .sum()
    )


    if annual_raw_biogas_mwh <= 0:

        raise ValueError(
            "Annual regional Biogas.SH raw-biogas "
            "potential must be positive."
        )


    raw_limit_mwh = (
        annual_raw_biogas_mwh
        * represented_hours
        / 8760.0
    )


    # ==================================================================
    # 5. IDENTIFY BIOGAS.SH GENERATORS
    # ==================================================================

    (
        electricity_generators,
        heat_generators,
        ch4_generators,
        raw_swfl_generators,
    ) = _get_clustered_biogas_sh_generators(
        network=network,
        raw_swfl_carrier=raw_swfl_carrier,
    )


    all_generators = (
        electricity_generators
        + heat_generators
        + ch4_generators
        + raw_swfl_generators
    )


    if not all_generators:

        message = (
            "No Biogas.SH generators were found for the "
            "regional raw-biogas resource constraint."
        )


        if ignore_missing:

            print(
                "WARNING: " + message
            )

            return


        raise ValueError(
            message
        )


    # ==================================================================
    # 6. CHECK EXPECTED ROUTES
    # ==================================================================

    biogas_cfg = (
        self.args.get(
            "biogas_sh",
            {},
        )
        or {}
    )


    expect_local = bool(
        biogas_cfg.get(
            "add_local_generation",
            False,
        )
    )


    expect_biomethane = bool(
        biogas_cfg.get(
            "add_gas_grid_generation",
            False,
        )
        or biogas_cfg.get(
            "add_swfl_direct_supply",
            False,
        )
    )


    expect_raw_swfl = bool(
        biogas_cfg.get(
            "add_swfl_raw_biogas_supply",
            False,
        )
    )


    missing_expected = []


    if (
        expect_local
        and not (
            electricity_generators
            or heat_generators
        )
    ):

        missing_expected.append(
            "onsite electricity/heat generators"
        )


    if (
        expect_biomethane
        and not ch4_generators
    ):

        missing_expected.append(
            "Biogas.SH biomethane generators"
        )


    if (
        expect_raw_swfl
        and not raw_swfl_generators
    ):

        missing_expected.append(
            "direct raw-biogas -> SWFL generator"
        )


    if missing_expected:

        message = (
            "Expected Biogas.SH components are missing: "
            + ", ".join(
                missing_expected
            )
        )


        if ignore_missing:

            print(
                "WARNING: " + message
            )

        else:

            raise ValueError(
                message
            )


    # ==================================================================
    # 7. RAW-BIOGAS USE PER SNAPSHOT (MWh_Hs, weighted)
    # ==================================================================
    #
    #   onsite electricity / eta_el + onsite heat / eta_heat
    #   + biomethane / eta_upgrade + raw biogas to SWFL / eta_raw_swfl
    #

    gen_p = get_var(
        network,
        "Generator",
        "p",
    )

    groups = [
        (electricity_generators, eta_el),
        (heat_generators, eta_heat),
        (ch4_generators, eta_upgrade),
        (raw_swfl_generators, eta_raw_swfl),
    ]

    # ==================================================================
    # 8. BUDGET BLOCKS
    # ==================================================================
    #
    # The budget applies to fixed time blocks counted from the first
    # snapshot of the network, not to the whole optimisation window.
    # In the rolling-horizon market stage each window keeps only its first
    # (planning_horizon - overlap) hours; with a whole-window budget the
    # kept hours could use far more gas than the plants produce. Blocks
    # that divide that step line up across windows, so the stitched
    # result respects the budget. The block length also limits how far
    # the gas can be shifted in time (plant and central gas stores).
    # budget_block_hours = None restores one budget per window.

    block_hours = arg.get("budget_block_hours")

    # Grid stage with onsite electricity fixed to the market dispatch: the
    # grid stage samples every n-th hour with weight n, and bursty (flex)
    # CHP dispatch then overstates the onsite use of a block, so a block
    # budget can become infeasible. The fixed units are taken out of the
    # constraint and their market-stage raw-biogas use is subtracted from
    # one whole-period budget for the routes that stay free.
    fixed_el_mwh = (
        arg.get("onsite_fixed_el_mwh")
        if arg.get("onsite_fixed_in_grid_stage")
        else None
    )
    fixed_raw_mwh = 0.0
    if fixed_el_mwh is not None:
        groups = [
            (generators, eta)
            for generators, eta in groups
            if generators is not electricity_generators
        ]
        fixed_raw_mwh = float(fixed_el_mwh) / eta_el
        block_hours = None
        print(
            "  onsite electricity fixed:   "
            f"{float(fixed_el_mwh):.1f} MWh el = {fixed_raw_mwh:.1f} MWh_Hs "
            "raw biogas (market stage), one whole-period budget"
        )

    market = self.args.get("method", {}).get("market_optimization", {}) or {}
    rolling = market.get("rolling_horizon", {}) or {}
    if block_hours is not None and market.get("active") and rolling:
        step = float(rolling["planning_horizon"]) - float(rolling["overlap"])
        if step % float(block_hours) > 1e-9:
            raise ValueError(
                f"budget_block_hours ({block_hours}) must divide the "
                f"rolling-horizon step ({step:g} h)."
            )

    origin = pd.Timestamp(network.snapshots[0])

    if block_hours is None:
        block_of = pd.Series(0, index=snapshots)
    else:
        block_hours = float(block_hours)
        hours_from_origin = (
            (pd.DatetimeIndex(snapshots) - origin).total_seconds() / 3600.0
        )
        block_of = pd.Series(
            (hours_from_origin // block_hours).astype(int),
            index=snapshots,
        )

    use_all = bool(arg.get("use_all_biogas", False))

    # ==================================================================
    # 9. ADD ONE CONSTRAINT PER BLOCK
    # ==================================================================

    n_blocks = 0

    for block, block_snapshots in block_of.groupby(block_of):

        block_snapshots = block_snapshots.index
        block_hours_represented = float(
            weights.loc[block_snapshots].sum()
        )

        expression = 0

        for generators, eta in groups:

            if not generators:
                continue

            for snapshot in block_snapshots:
                expression = (
                    expression
                    + gen_p.loc[snapshot, generators].sum()
                    * float(weights.loc[snapshot])
                    / eta
                )

        define_constraints(
            network,
            expression,
            "==" if use_all else "<=",
            annual_raw_biogas_mwh * block_hours_represented / 8760.0
            - fixed_raw_mwh,
            "Generator",
            f"biogas_sh_resource_regional_{block}",
        )

        n_blocks += 1

    print(
        f"  budget blocks:              {n_blocks} "
        f"({'window' if block_hours is None else f'{block_hours:g} h'})"
    )

    if use_all:
        print("  use_all_biogas: all raw biogas must be used (==)")


    # ==================================================================
    # 13. DIAGNOSTICS
    # ==================================================================

    print(
        "\nBiogas.SH regional raw-biogas resource constraint"
    )

    print(
        f"  represented hours:          "
        f"{represented_hours:.3f}"
    )

    print(
        f"  annual raw resource:        "
        f"{annual_raw_biogas_mwh:.3f} MWh_Hs/a"
    )

    print(
        f"  period raw resource limit:  "
        f"{raw_limit_mwh:.3f} MWh_Hs"
    )

    print(
        f"  eta onsite electricity:     "
        f"{eta_el:.4f}"
    )

    print(
        f"  eta onsite heat:            "
        f"{eta_heat:.4f}"
    )

    print(
        f"  eta upgrading:              "
        f"{eta_upgrade:.4f}"
    )

    print(
        f"  eta raw SWFL:               "
        f"{eta_raw_swfl:.4f}"
    )

    print(
        f"  onsite electricity gens:    "
        f"{len(electricity_generators)}"
    )

    print(
        f"  onsite heat generators:     "
        f"{len(heat_generators)}"
    )

    print(
        f"  biomethane generators:      "
        f"{len(ch4_generators)}"
    )

    print(
        f"  direct raw SWFL generators: "
        f"{len(raw_swfl_generators)}"
    )



def _biogas_sh_support_nmp(
    self,
    network,
    snapshots,
):
    _biogas_sh_support_linopy(
        self,
        network,
        snapshots,
    )
