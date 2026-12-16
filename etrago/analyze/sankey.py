# -*- coding: utf-8 -*-
# Copyright 2016-2026  Flensburg University of Applied Sciences,
# Europa-Universität Flensburg,
# Centre for Sustainable Energy Systems,
# DLR-Institute for Networked Energy Systems

# This program is free software; you can redistribute it and/or
# modify it under the terms of the GNU Affero General Public License as
# published by the Free Software Foundation; either version 3 of the
# License, or (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# File description
"""
sankey.py calculates the energy flows of a solved eTraGo network and draws
them as a Sankey diagram.

The flows run from the supply (generators, imports, ambient heat) to the
energy carriers (electricity, hydrogen, methane, heat), through the conversion
technologies (electrolysis, heat pumps, gas turbines, CHP, ...) to the
demand, exports and losses.

The energy is calculated directly from the time series of the components
(power multiplied by the snapshot weightings), so the functions work on any
solved PyPSA network, also on networks read from exported eTraGo results.

Plotly is needed for the figures only (``pip install plotly``); the flow
tables can be calculated without it.
"""

from collections import defaultdict
import logging

import pandas as pd

logger = logging.getLogger(__name__)

__copyright__ = (
    "Flensburg University of Applied Sciences, "
    "Europa-Universität Flensburg, Centre for Sustainable Energy Systems, "
    "DLR-Institute for Networked Energy Systems"
)
__license__ = "GNU Affero General Public License Version 3 (AGPL-3.0)"
__author__ = "kvolochay"

# Energy carrier of each bus carrier. Buses that only store or shift
# electricity (dsm, BEV batteries, batteries) count as electricity, so that
# chargers and dsm links are treated as transport within one carrier.
BUS_CARRIER = {
    "AC": "Electricity",
    "DC": "Electricity",
    "dsm": "Electricity",
    "Li_ion": "Electricity",
    "Li ion": "Electricity",
    "battery": "Electricity",
    "H2": "Hydrogen",
    "H2_grid": "Hydrogen",
    "H2_saltcavern": "Hydrogen",
    "H2_overground": "Hydrogen",
    "H2_underground": "Hydrogen",
    "CH4": "Methane",
    "central_heat": "District heat",
    "central_heat_store": "District heat",
    "rural_heat": "Individual heat",
    "rural_heat_store": "Individual heat",
    "low_voltage": "Electricity",
    "battery_storage": "Electricity",
    "home_battery": "Electricity",
    "PtH2_extra_bus_waste_heat": "District heat",
}

# Bus carriers of other PyPSA models (e.g. PyPSA-Eur), so that the functions
# can also be used on their networks
BUS_CARRIER.update(
    {
        "low voltage": "Electricity",
        "home battery": "Electricity",
        "EV battery": "Electricity",
        "gas": "Methane",
        "urban central heat": "District heat",
        "urban central water tanks": "District heat",
        "rural heat": "Individual heat",
        "urban decentral heat": "Individual heat",
        "residential rural heat": "Individual heat",
        "services rural heat": "Individual heat",
        "residential urban decentral heat": "Individual heat",
        "services urban decentral heat": "Individual heat",
    }
)

# Buses that carry no energy (CO2 in t): their ports are ignored
NON_ENERGY = {
    "co2",
    "co2 stored",
    "co2 sequestered",
    "process emissions",
    "O2",
    "PtH2_extra_bus_O2",
}

# Readable, aggregated names of generator carriers
SUPPLY = {
    "solar": "Solar PV",
    "solar_rooftop": "Solar PV",
    "wind_onshore": "Wind onshore",
    "wind_offshore": "Wind offshore",
    "run_of_river": "Hydro",
    "reservoir": "Hydro",
    "biomass": "Biomass",
    "central_biomass_CHP": "Biomass",
    "central_biomass_CHP_heat": "Biomass",
    "central_coal_CHP": "Coal and lignite",
    "central_coal_CHP_heat": "Coal and lignite",
    "central_lignite_CHP": "Coal and lignite",
    "central_lignite_CHP_heat": "Coal and lignite",
    "central_oil_CHP": "Oil and others",
    "central_oil_CHP_heat": "Oil and others",
    "central_others_CHP": "Oil and others",
    "central_others_CHP_heat": "Oil and others",
    "industrial_oil_CHP": "Oil and others",
    "industrial_others_CHP": "Oil and others",
    "industrial_coal_CHP": "Coal and lignite",
    "industrial_biomass_CHP": "Biomass",
    "urban_central_biomass_CHP": "Biomass",
    "rural_biomass_boiler": "Biomass",
    "CH4": "Natural gas",
    "CH4_NG": "Natural gas",
    "gas": "Natural gas",
    "CH4_biogas": "Biogas",
    "solar_thermal_collector": "Solar thermal",
    "geo_thermal": "Geothermal",
    "geo thermal": "Geothermal",
    "nuclear": "Nuclear",
    "coal": "Coal and lignite",
    "lignite": "Coal and lignite",
    "oil": "Oil and others",
    "others": "Oil and others",
    "other_non_renewable": "Oil and others",
    "other_renewable": "Other renewables",
    "load shedding": "Energy not served",
    "load_shedding": "Energy not served",
}

# Readable, aggregated names of conversion technologies (link carriers)
CONVERSION = {
    "power_to_H2": "Electrolysis",
    "PtH2_waste_heat": "Electrolysis",
    "H2_to_power": "Hydrogen power plants",
    "CH4_to_H2": "Methane reforming",
    "H2_to_CH4": "Methanation",
    "H2_feedin": "H2 feed-in to gas grid",
    "OCGT": "Gas turbines",
    "central_gas_CHP": "Gas CHP",
    "central_gas_CHP_heat": "Gas CHP",
    "industrial_gas_CHP": "Gas CHP",
    "central_gas_boiler": "Gas boilers",
    "rural_gas_boiler": "Gas boilers",
    "central_heat_pump": "Heat pumps",
    "rural_heat_pump": "Heat pumps",
    "central_resistive_heater": "Resistive heaters",
}

# Readable names of the demand (load carriers)
DEMAND = {
    "AC": "Electricity demand",
    "central_heat": "District heat demand",
    "rural_heat": "Individual heat demand",
    "CH4": "Methane demand",
    "CH4_for_industry": "Industry (methane)",
    "H2_for_industry": "Industry (hydrogen)",
    "H2_hgv_load": "Heavy goods vehicles (H2)",
    "land_transport_EV": "Electric vehicles",
}

COLOURS = {
    "Electricity": "#00658B",
    "Hydrogen": "#2E7D32",
    "Methane": "#8C8C8C",
    "District heat": "#B4501F",
    "Individual heat": "#D9822B",
    "Solar PV": "#F2B705",
    "Solar thermal": "#E8C547",
    "Wind onshore": "#4C9BE8",
    "Wind offshore": "#1F5FA8",
    "Hydro": "#5DADE2",
    "Biomass": "#6B8E23",
    "Biogas": "#8DA34A",
    "Natural gas": "#8C8C8C",
    "Imports": "#7E57C2",
    "Exports": "#7E57C2",
    "Ambient heat": "#E57373",
    "Condensation gain": "#F2B8B5",
    "Energy not served": "#000000",
    "Losses": "#C8D3DA",
    "Storage balance": "#C8D3DA",
    "Negative load shedding": "#000000",
}

_TWH = 1e6  # MWh per TWh


def _network(obj):
    """Return the PyPSA network of an Etrago object or the network itself."""
    return obj.network if hasattr(obj, "network") else obj


def _carrier(network, bus):
    """Energy carrier of a bus, e.g. 'Electricity' for an AC bus."""
    if bus not in network.buses.index:
        return "Electricity"
    car = network.buses.at[bus, "carrier"]
    return BUS_CARRIER.get(car, car)


def _name(mapping, carrier, aggregate):
    if not aggregate:
        return carrier
    return mapping.get(carrier, carrier)


def _weights(network, snapshots):
    w = network.snapshot_weightings.generators
    return w if snapshots is None else w.loc[snapshots]


def energy_flows(
    self, country="DE", aggregate=True, snapshots=None, buses=None
):
    """
    Calculate the energy flows of a solved network for a Sankey diagram.

    Parameters
    ----------
    self : :class:`Etrago` or :class:`pypsa.Network`
        Solved eTraGo object or PyPSA network.
    country : str or None, optional
        Only components at buses of this country are counted; flows on lines
        and links that cross the border are shown as imports and exports.
        None counts the whole network. The default is "DE".
    aggregate : bool, optional
        If True, carriers are grouped into readable technologies (e.g.
        'central_heat_pump' and 'rural_heat_pump' into 'Heat pumps').
        The default is True.
    snapshots : list-like, optional
        Subset of snapshots, e.g. a critical week. The default is all.
    buses : list-like, optional
        Bus names that define the region, e.g. the buses of a focus region
        (see :func:`buses_in_region`). Overrides `country`. Flows to and
        from all other buses are shown as imports and exports.

    Returns
    -------
    pandas.DataFrame
        One row per flow with the columns 'source', 'target', 'source_type',
        'target_type' and 'TWh'. Types are 'supply', 'carrier',
        'conversion' and 'sink'.

    """
    n = _network(self)
    sns = n.snapshots if snapshots is None else snapshots
    w = _weights(n, snapshots)
    flows = defaultdict(float)

    if buses is not None:
        inside = set(buses) & set(n.buses.index)
        if not inside:
            logger.warning("None of the given buses is in the network.")
        country = "region"  # border flows are counted as for a country
    elif country is not None and "country" in n.buses.columns:
        cntry = n.buses.country.replace("", pd.NA)
        if "location" in n.buses.columns:
            # PyPSA-Eur: sector buses take the country of their location
            loc = n.buses.location.map(n.buses.country)
            cntry = cntry.fillna(loc.replace("", pd.NA))
        inside = set(n.buses.index[cntry == country])
        if not inside:
            logger.warning(f"No buses with country '{country}' found.")
    else:
        inside = set(n.buses.index)

    def add(src, tgt, mwh):
        if mwh > 1e-6:
            flows[(src, tgt)] += mwh

    # Generation
    energy_buses = set(n.buses.index[~n.buses.carrier.isin(NON_ENERGY)])
    inside &= energy_buses
    gens = n.generators[n.generators.bus.isin(inside)]
    if len(gens) and not n.generators_t.p.empty:
        energy = n.generators_t.p.loc[sns, gens.index].mul(w, axis=0).sum()
        for gen, mwh in energy.items():
            car = _carrier(n, gens.at[gen, "bus"])
            if mwh < 0:
                # negative load shedding takes energy out of the system
                add(("carrier", car), ("sink", "Negative load shedding"), -mwh)
                continue
            add(
                ("supply", _name(SUPPLY, gens.at[gen, "carrier"], aggregate)),
                ("carrier", car),
                mwh,
            )

    # Demand
    loads = n.loads[n.loads.bus.isin(inside)]
    if len(loads) and not n.loads_t.p.empty:
        energy = n.loads_t.p.loc[sns, loads.index].mul(w, axis=0).sum()
        for load, mwh in energy.items():
            car = loads.at[load, "carrier"] if "carrier" in loads else ""
            if not car:
                car = n.buses.at[loads.at[load, "bus"], "carrier"]
            add(
                ("carrier", _carrier(n, loads.at[load, "bus"])),
                ("sink", _name(DEMAND, car, aggregate)),
                mwh,
            )

    # Links: conversion, transport within one carrier, cross-border flows
    if len(n.links):
        ports = sorted(
            int(c[3:])
            for c in n.links.columns
            if c.startswith("bus") and c[3:].isdigit()
        )
        for link in n.links.index:
            buses, energy = {}, {}
            for k in ports:
                bus = n.links.at[link, f"bus{k}"]
                if bus == "" or pd.isna(bus):
                    continue
                if (
                    bus in n.buses.index
                    and n.buses.at[bus, "carrier"] in NON_ENERGY
                ):
                    continue
                key = f"p{k}"
                buses[k] = bus
                if key in n.links_t and link in n.links_t[key].columns:
                    # positive: withdrawal from the bus, negative: injection
                    energy[k] = n.links_t[key].loc[sns, link]
                elif k > 0 and 0 in energy:
                    # not exported (e.g. all zero or reduced export):
                    # derive from p0 and the efficiency of the port
                    eff = n.links.at[
                        link, "efficiency" + (str(k) if k > 1 else "")
                    ]
                    if key == "p1" and link in n.links_t.efficiency.columns:
                        eff = n.links_t.efficiency.loc[sns, link]
                    energy[k] = -energy[0] * eff
                else:
                    energy[k] = pd.Series(0.0, index=sns)

            ports_in = [k for k in buses if buses[k] in inside]
            if not ports_in:
                continue
            if len(ports_in) < len(buses):
                # crosses the border: count what enters and leaves the region
                for k in ports_in:
                    car = _carrier(n, buses[k])
                    add(
                        ("carrier", car),
                        ("sink", "Exports"),
                        (energy[k].clip(lower=0) * w).sum(),
                    )
                    add(
                        ("supply", "Imports"),
                        ("carrier", car),
                        (-energy[k].clip(upper=0) * w).sum(),
                    )
                continue

            total = {k: (energy[k] * w).sum() for k in buses}
            carriers = {k: _carrier(n, buses[k]) for k in buses}
            withdrawn = sum(v for v in total.values() if v > 0)
            injected = -sum(v for v in total.values() if v < 0)

            if len(set(carriers.values())) == 1:
                # transport or storage charging within one carrier: losses only
                add(
                    ("carrier", carriers[ports[0]]),
                    ("sink", "Losses"),
                    withdrawn - injected,
                )
                continue

            tech = (
                "conversion",
                _name(
                    CONVERSION,
                    n.links.at[link, "carrier"] or "link",
                    aggregate,
                ),
            )
            for k, mwh in total.items():
                if mwh > 0:
                    add(("carrier", carriers[k]), tech, mwh)
                elif mwh < 0:
                    add(tech, ("carrier", carriers[k]), -mwh)
            if withdrawn > injected:
                add(tech, ("sink", "Losses"), withdrawn - injected)
            elif injected > withdrawn:
                # heat pumps: heat from the environment; other technologies
                # with efficiency > 1 (condensing boilers, efficiency on the
                # lower heating value): gain from condensation
                src = (
                    "Ambient heat"
                    if tech[1] == "Heat pumps"
                    else "Condensation gain"
                )
                add(("supply", src), tech, injected - withdrawn)

    # Lines crossing the border (AC)
    if country is not None and len(n.lines) and not n.lines_t.p0.empty:
        b0 = n.lines.bus0.isin(inside)
        b1 = n.lines.bus1.isin(inside)
        for line in n.lines.index[b0 ^ b1]:
            # power leaving the region is positive
            p = (
                n.lines_t.p0.loc[sns, line]
                if b0[line]
                else n.lines_t.p1.loc[sns, line]
            )
            car = _carrier(n, n.lines.at[line, "bus0" if b0[line] else "bus1"])
            add(
                ("carrier", car),
                ("sink", "Exports"),
                (p.clip(lower=0) * w).sum(),
            )
            add(
                ("supply", "Imports"),
                ("carrier", car),
                (-p.clip(upper=0) * w).sum(),
            )

    # Storage: what is not given back counts as storage balance
    for comp, ts in (
        ("storage_units", n.storage_units_t.p),
        ("stores", n.stores_t.p),
    ):
        df = getattr(n, comp)
        df = df[df.bus.isin(inside)]
        if len(df) and not ts.empty:
            energy = ts.loc[sns, df.index].mul(w, axis=0).sum()
            for unit, mwh in energy.items():
                car = _carrier(n, df.at[unit, "bus"])
                if mwh < 0:
                    add(("carrier", car), ("sink", "Storage balance"), -mwh)
                else:
                    add(("supply", "Storage balance"), ("carrier", car), mwh)

    rows = [
        {
            "source": s[1],
            "target": t[1],
            "source_type": s[0],
            "target_type": t[0],
            "TWh": mwh / _TWH,
        }
        for (s, t), mwh in flows.items()
    ]
    return (
        pd.DataFrame(
            rows,
            columns=["source", "target", "source_type", "target_type", "TWh"],
        )
        .sort_values("TWh", ascending=False)
        .reset_index(drop=True)
    )


def check_energy_balance(flows, tolerance=1e-3):
    """
    Check that every energy carrier and conversion node is balanced.

    Parameters
    ----------
    flows : pandas.DataFrame
        Output of :func:`energy_flows`.
    tolerance : float, optional
        Accepted imbalance in TWh. The default is 1e-3.

    Returns
    -------
    pandas.Series
        Inflow minus outflow in TWh for every carrier and conversion node.
        A warning is logged for nodes above the tolerance.

    """
    inflow = flows.groupby(["target_type", "target"]).TWh.sum()
    outflow = flows.groupby(["source_type", "source"]).TWh.sum()
    inflow.index.names = outflow.index.names = ["type", "node"]
    balance = inflow.sub(outflow, fill_value=0)
    balance = balance[
        balance.index.get_level_values("type").isin(["carrier", "conversion"])
    ]
    off = balance[balance.abs() > tolerance]
    if len(off):
        logger.warning(f"Energy balance not closed (TWh):\n{off}")
    return balance


def _rgba(hex_colour, alpha):
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _node_colour(name, node_type):
    if name in COLOURS:
        return COLOURS[name]
    if node_type == "sink":
        return "#333333"
    if node_type == "conversion":
        return "#6D6E70"
    return "#9AA5AB"


# Column of each energy carrier in the diagram: fuels on the left,
# electricity in the middle, the carriers made from electricity on the right.
CARRIER_COLUMN = {"Methane": 1, "Electricity": 3}


def _layout(flow_tables, min_twh):
    """
    Common node order for all diagrams of a comparison.

    Nodes are ordered by column (0 supply, 1 methane, 2 conversion to
    electricity, 3 electricity, 4 other conversion, 5 hydrogen and heat,
    6 demand, exports and losses) and by their largest throughput, so that
    Plotly places them in the same order in every diagram. Also returns
    suggested (x, y) positions, which are not used by default because
    Plotly's own arrangement gives cleaner diagrams.
    """
    size, to_electricity = defaultdict(float), set()
    for f in flow_tables:
        f = f[f.TWh >= min_twh]
        inflow, outflow = defaultdict(float), defaultdict(float)
        for r in f.itertuples():
            s, t = (r.source_type, r.source), (r.target_type, r.target)
            outflow[s] += r.TWh
            inflow[t] += r.TWh
            if r.source_type == "conversion" and r.target == "Electricity":
                to_electricity.add(s)
        for node in set(inflow) | set(outflow):
            size[node] = max(size[node], inflow[node], outflow[node])

    def column(node):
        kind, name = node
        if kind == "supply":
            return 0
        if kind == "sink":
            return 6
        if kind == "carrier":
            return CARRIER_COLUMN.get(name, 5)
        return 2 if node in to_electricity else 4

    nodes = sorted(size, key=lambda k: (column(k), -size[k]))
    pos = {}
    for col in range(7):
        members = [u for u in nodes if column(u) == col]
        if not members:
            continue
        total = sum(size[u] for u in members) or 1
        free = 0.2 if len(members) > 1 else 0
        y = 0.01
        for u in members:
            h = (0.97 - free) * size[u] / total
            pos[u] = (0.001 + 0.998 * col / 6, min(y + h / 2, 0.99))
            y += h + free / max(len(members) - 1, 1)
    return nodes, pos


def _sankey_trace(flows, min_twh, nodes=None, domain=None, pos=None):
    import plotly.graph_objects as go

    flows = flows[flows.TWh >= min_twh]
    if nodes is None:
        nodes, pos = _layout([flows], min_twh)
    idx = {key: i for i, key in enumerate(nodes)}

    def link_colour(row):
        # colour a flow by its energy carrier, otherwise by its source
        if row.source_type == "carrier":
            base = _node_colour(row.source, "carrier")
        elif row.target_type == "carrier":
            base = _node_colour(row.target, "carrier")
        else:
            base = _node_colour(row.source, row.source_type)
        return _rgba(base, 0.45)

    trace = go.Sankey(
        arrangement="snap",
        valueformat=".1f",
        valuesuffix=" TWh",
        node=dict(
            label=[name for _, name in nodes],
            color=[_node_colour(name, t) for t, name in nodes],
            pad=22,
            thickness=16,
            line=dict(width=0),
        ),
        link=dict(
            source=[idx[k] for k in zip(flows.source_type, flows.source)],
            target=[idx[k] for k in zip(flows.target_type, flows.target)],
            value=flows.TWh.tolist(),
            color=[link_colour(r) for r in flows.itertuples()],
        ),
        domain=domain or dict(x=[0, 1], y=[0, 1]),
    )
    return trace, nodes


def _save(fig, filename, flows):
    if not filename:
        return
    if filename.endswith(".html"):
        fig.write_html(filename, include_plotlyjs=True)
    else:
        # png, pdf, svg need the package kaleido
        fig.write_image(filename, width=1400, height=700, scale=2)
    flows.to_csv(filename.rsplit(".", 1)[0] + "_flows.csv", index=False)


def plot_energy_sankey(
    self,
    country="DE",
    aggregate=True,
    snapshots=None,
    min_twh=0.01,
    title=None,
    filename=None,
    show=False,
    buses=None,
):
    """
    Draw the energy flows of a solved network as a Sankey diagram.

    Parameters
    ----------
    self : :class:`Etrago` or :class:`pypsa.Network`
        Solved eTraGo object or PyPSA network.
    country : str or None, optional
        Region shown in the diagram, see :func:`energy_flows`.
        The default is "DE".
    aggregate : bool, optional
        Group carriers into readable technologies. The default is True.
    snapshots : list-like, optional
        Subset of snapshots, e.g. a critical week. The default is all.
    min_twh : float, optional
        Flows below this value (TWh) are not drawn. The default is 0.01.
    title : str, optional
        Title of the figure.
    filename : str, optional
        Saves the figure (.html, or .png/.pdf/.svg with kaleido) and the
        flow table as csv next to it. The default is None.
    show : bool, optional
        Opens the figure. The default is False.
    buses : list-like, optional
        Bus names of a region (e.g. a focus region), overrides `country`.

    Returns
    -------
    plotly.graph_objects.Figure

    """
    import plotly.graph_objects as go

    flows = energy_flows(self, country, aggregate, snapshots, buses)
    check_energy_balance(flows)
    trace, _ = _sankey_trace(flows, min_twh)
    fig = go.Figure(trace)
    fig.update_layout(
        title=dict(
            text=title
            or f"Energy flows{' – ' + country if country else ''} " "(TWh)",
            x=0.01,
        ),
        font=dict(family="Arial", size=13),
        margin=dict(l=10, r=10, t=50, b=10),
        height=650,
    )
    _save(fig, filename, flows)
    if show:
        fig.show()
    return fig


def compare_energy_flows(
    networks, country="DE", aggregate=True, snapshots=None
):
    """
    Table of the energy flows of several networks side by side.

    Parameters
    ----------
    networks : dict
        Name -> :class:`Etrago` or :class:`pypsa.Network`, e.g.
        {"2011": etrago_2011, "2010": etrago_2010}. The first one is the
        reference.
    country, aggregate, snapshots :
        See :func:`energy_flows`.

    Returns
    -------
    pandas.DataFrame
        TWh per flow and network, and the difference of every network to
        the reference.

    """
    tables = {
        name: energy_flows(net, country, aggregate, snapshots)
        .set_index(["source_type", "source", "target_type", "target"])
        .TWh
        for name, net in networks.items()
    }
    df = pd.DataFrame(tables).fillna(0.0)
    ref = list(networks)[0]
    for name in list(networks)[1:]:
        df[f"{name} - {ref}"] = df[name] - df[ref]
    return df.sort_values(ref, ascending=False)


def plot_energy_sankey_comparison(
    networks,
    country="DE",
    aggregate=True,
    snapshots=None,
    min_twh=0.01,
    title=None,
    filename=None,
    show=False,
):
    """
    Draw the Sankey diagrams of two or more networks next to each other,
    with the same nodes in the same order, e.g. two weather years.

    Parameters
    ----------
    networks : dict
        Name -> :class:`Etrago` or :class:`pypsa.Network`. The first one is
        the reference.
    country, aggregate, snapshots, min_twh, title, show :
        See :func:`plot_energy_sankey`.
    filename : str, optional
        Saves the figure and the comparison table (csv) next to it.

    Returns
    -------
    plotly.graph_objects.Figure

    """
    import plotly.graph_objects as go

    names = list(networks)
    flows = {
        name: energy_flows(net, country, aggregate, snapshots)
        for name, net in networks.items()
    }
    for name in names:
        check_energy_balance(flows[name])

    # Same structure in every panel: every flow that is above min_twh in any
    # result is drawn in all of them (a tiny value where it is missing), so
    # Plotly places the nodes in the same order in every panel.
    keys = ["source_type", "source", "target_type", "target"]
    table = pd.concat(
        {n: f.set_index(keys).TWh for n, f in flows.items()}, axis=1
    ).fillna(0.0)
    table = table[table.max(axis=1) >= min_twh]
    totals = {
        n: table[n][table.index.get_level_values(0) == "supply"].sum()
        for n in names
    }
    biggest = max(totals.values()) or 1.0
    eps = biggest * 1e-6
    nodes, pos = _layout(
        [table[n].clip(lower=eps).rename("TWh").reset_index() for n in names],
        0.0,
    )

    # Same scale in every panel: each panel gets a height in proportion to
    # its total supply, so a larger system also looks larger.
    width = 1 / len(names)
    top, full = 0.9, 0.85
    fig = go.Figure()
    for i, name in enumerate(names):
        f = table[name].clip(lower=eps).rename("TWh").reset_index()
        h = full * totals[name] / biggest
        trace, _ = _sankey_trace(
            f,
            0.0,
            nodes=nodes,
            pos=pos,
            domain=dict(
                x=[i * width + 0.01, (i + 1) * width - 0.01],
                y=[top - h, top],
            ),
        )
        fig.add_trace(trace)
        fig.add_annotation(
            x=i * width + width / 2,
            y=1.0,
            xref="paper",
            yref="paper",
            text=f"<b>{name}</b> – supply {totals[name]:,.1f} TWh",
            showarrow=False,
            font=dict(size=15),
        )
    fig.add_annotation(
        x=0.0,
        y=-0.04,
        xref="paper",
        yref="paper",
        xanchor="left",
        showarrow=False,
        font=dict(size=11, color="#5A6677"),
        text="Same node order and same scale in all panels: the height of "
        "each diagram is proportional to its total supply.",
    )
    fig.update_layout(
        title=dict(text=title or "Energy flows (TWh)", x=0.01),
        font=dict(family="Arial", size=12),
        margin=dict(l=10, r=10, t=70, b=40),
        height=900,
        width=max(1000, 800 * len(names)),
    )
    if filename:
        table = compare_energy_flows(networks, country, aggregate, snapshots)
        if filename.endswith(".html"):
            fig.write_html(filename, include_plotlyjs=True)
        else:
            fig.write_image(filename, scale=2)
        table.to_csv(filename.rsplit(".", 1)[0] + "_comparison.csv")
    if show:
        fig.show()
    return fig


def buses_in_region(self, region, carriers=None):
    """
    Buses whose coordinates lie inside a region, e.g. a focus region.

    Parameters
    ----------
    self : :class:`Etrago` or :class:`pypsa.Network`
    region : geopandas.GeoDataFrame, shapely geometry or str
        The region, or the path of a shape file.
    carriers : list-like, optional
        Only buses of these carriers. The default is all.

    Returns
    -------
    pandas.Index
        Bus names, to be passed as `buses` to :func:`energy_flows` and
        :func:`plot_energy_sankey`.

    """
    import geopandas as gpd

    n = _network(self)
    if isinstance(region, str):
        region = gpd.read_file(region)
    if isinstance(region, gpd.GeoDataFrame):
        region = (
            region.to_crs(4326).union_all()
            if hasattr(region, "union_all")
            else region.to_crs(4326).unary_union
        )
    buses = (
        n.buses
        if carriers is None
        else n.buses[n.buses.carrier.isin(carriers)]
    )
    points = gpd.GeoSeries(
        gpd.points_from_xy(buses.x, buses.y), index=buses.index, crs=4326
    )
    return buses.index[points.within(region)]


def plot_energy_sankey_static(
    networks,
    country="DE",
    aggregate=True,
    snapshots=None,
    min_twh=0.01,
    title=None,
    filename=None,
    panel_height=8.0,
):
    """
    Sankey diagrams of one or more results drawn with matplotlib, for
    comparisons: every panel has the same columns, the same order of nodes
    and the same scale (TWh per cm), so a larger flow is also a larger band
    across panels.

    Columns: supply | methane | conversion to electricity | electricity |
    other conversion | hydrogen and heat | demand, exports, losses.

    Parameters
    ----------
    networks : dict or :class:`Etrago` or :class:`pypsa.Network`
        Name -> result, e.g. {"2011": etrago_2011, "2010": etrago_2010};
        a single result is drawn as one panel.
    country, aggregate, snapshots, min_twh :
        See :func:`energy_flows`.
    title : str, optional
        Title of the figure.
    filename : str, optional
        Saves the figure (png, pdf, svg).
    panel_height : float, optional
        Height of the drawing area in inches. The default is 8.

    Returns
    -------
    matplotlib.figure.Figure

    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import PathPatch, Rectangle
    from matplotlib.path import Path

    if not isinstance(networks, dict):
        networks = {"": networks}
    names = list(networks)
    keys = ["source_type", "source", "target_type", "target"]
    flows = {}
    for n, net in networks.items():
        f = energy_flows(net, country, aggregate, snapshots)
        check_energy_balance(f)
        flows[n] = f.set_index(keys).TWh
    table = pd.concat(flows, axis=1).fillna(0.0)
    table = table[table.max(axis=1) >= min_twh]

    to_el = {
        (st, s)
        for st, s, tt, t in table.index
        if st == "conversion" and t == "Electricity"
    }

    def column(node):
        kind, name = node
        if kind == "supply":
            return 0
        if kind == "sink":
            return 6
        if kind == "carrier":
            return CARRIER_COLUMN.get(name, 5)
        return 2 if node in to_el else 4

    # node sizes per panel, and one common order (largest in any panel first)
    size = {}
    for n in names:
        inflow, outflow = defaultdict(float), defaultdict(float)
        for (st, s, tt, t), v in table[n].items():
            outflow[(st, s)] += v
            inflow[(tt, t)] += v
        for node in set(inflow) | set(outflow):
            size[(n, node)] = max(inflow[node], outflow[node])
    all_nodes = {k[1] for k in size}
    biggest = {
        node: max(size.get((n, node), 0.0) for n in names)
        for node in all_nodes
    }
    cols = defaultdict(list)
    for node in sorted(all_nodes, key=lambda k: -biggest[k]):
        cols[column(node)].append(node)
    used_cols = sorted(cols)

    # order the nodes in each column by the mean position of the nodes they
    # are connected to (barycentre), a few sweeps, to reduce crossings
    weight = table.max(axis=1)
    nbrs = defaultdict(list)
    for (st, s, tt, t), w in weight.items():
        nbrs[(st, s)].append(((tt, t), w))
        nbrs[(tt, t)].append(((st, s), w))

    def centres():
        c = {}
        for col in used_cols:
            y = 0.0
            for node in cols[col]:
                c[node] = y + biggest[node] / 2
                y += biggest[node] + 0.03
        return c

    for sweep in range(6):
        c = centres()
        order = used_cols if sweep % 2 == 0 else used_cols[::-1]
        for col in order[1:]:

            def bary(node):
                ws = [(c[m], w) for m, w in nbrs[node] if m in c]
                tot = sum(w for _, w in ws)
                return sum(y * w for y, w in ws) / tot if tot else c[node]

            cols[col].sort(key=bary)
            c = centres()

    # common scale: the fullest column of any panel fills the height
    gap = 0.25  # TWh-equivalent gap is set relative below
    col_sum = max(
        sum(size.get((n, node), 0.0) for node in cols[c])
        for n in names
        for c in used_cols
    )
    max_nodes = max(len(cols[c]) for c in used_cols)
    gap = 0.03 * col_sum  # space between nodes
    scale_height = col_sum + gap * (max_nodes - 1)

    fig, axes = plt.subplots(
        1,
        len(names),
        figsize=(11 * len(names), panel_height + 1.2),
        squeeze=False,
    )
    node_w = 0.012
    for ax, n in zip(axes[0], names):
        ax.set_xlim(-0.02, 1.16)
        ax.set_ylim(scale_height * 1.02, -scale_height * 0.02)
        ax.axis("off")
        # node positions
        pos = {}
        for c in used_cols:
            x = 0.02 + 0.96 * used_cols.index(c) / max(len(used_cols) - 1, 1)
            y = 0.0
            for node in cols[c]:
                h = size.get((n, node), 0.0)
                pos[node] = (x, y, h)
                y += h + gap
        # flows, ordered to reduce crossings
        out_off = defaultdict(float)
        in_off = defaultdict(float)
        links = [
            ((st, s), (tt, t), v)
            for (st, s, tt, t), v in table[n].items()
            if v > 0
        ]
        links.sort(key=lambda lk: (pos[lk[0]][1], pos[lk[1]][1]))
        for src, tgt, v in links:
            x0, y0, _ = pos[src]
            x1, y1, _ = pos[tgt]
            ys = y0 + out_off[src]
            yt = y1 + in_off[tgt]
            out_off[src] += v
            in_off[tgt] += v
            xa, xb = x0 + node_w, x1
            if xb <= xa:  # backward flow (cycle): loop below the panel
                xb = x1
            xm = (xa + xb) / 2
            verts = [
                (xa, ys),
                (xm, ys),
                (xm, yt),
                (xb, yt),
                (xb, yt + v),
                (xm, yt + v),
                (xm, ys + v),
                (xa, ys + v),
                (xa, ys),
            ]
            codes = [
                Path.MOVETO,
                Path.CURVE4,
                Path.CURVE4,
                Path.CURVE4,
                Path.LINETO,
                Path.CURVE4,
                Path.CURVE4,
                Path.CURVE4,
                Path.CLOSEPOLY,
            ]
            if src[0] == "carrier":
                colour = _node_colour(src[1], "carrier")
            elif tgt[0] == "carrier":
                colour = _node_colour(tgt[1], "carrier")
            else:
                colour = _node_colour(src[1], src[0])
            ax.add_patch(
                PathPatch(Path(verts, codes), fc=colour, ec="none", alpha=0.4)
            )
        # nodes and labels
        for node, (x, y, h) in pos.items():
            if h <= 0:
                continue
            ax.add_patch(
                Rectangle(
                    (x, y),
                    node_w,
                    max(h, scale_height * 0.002),
                    fc=_node_colour(node[1], node[0]),
                    ec="none",
                )
            )
            ax.text(
                x + node_w + 0.004,
                y + h / 2,
                f"{node[1]}\n{h:,.2f} TWh",
                va="center",
                ha="left",
                fontsize=7.5,
                linespacing=1.0,
                color="#222222",
                bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.3),
            )
        total = sum(
            v for (st, s, tt, t), v in table[n].items() if st == "supply"
        )
        ax.set_title(
            (
                f"{n}  –  supply {total:,.2f} TWh"
                if n
                else f"supply {total:,.2f} TWh"
            ),
            loc="left",
            fontsize=12,
            fontweight="bold",
        )
    fig.suptitle(title or "Energy flows (TWh)", x=0.01, ha="left", fontsize=14)
    fig.text(
        0.01,
        0.01,
        "Same columns, node order and scale in all panels; values in TWh.",
        fontsize=9,
        color="#5A6677",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    if filename:
        fig.savefig(filename, dpi=200)
    return fig
