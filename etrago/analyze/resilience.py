# -*- coding: utf-8 -*-
# Copyright 2016-2026  Flensburg University of Applied Sciences,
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
"""
Residual load and resilience indicators of solved eTraGo networks.

The functions compare results that differ in weather year or in a
disturbance (e.g. a reduced import capacity) with one set of indicators:

* :func:`residual_load` – electricity demand minus available wind, PV and
  hydro power per snapshot,
* :func:`plot_residual_load_heatmap` – residual load as an hour x day
  heatmap,
* :func:`resilience_indicators` – energy not served, curtailment, residual
  load, renewable droughts, imports, prices, storage use and system cost,
* :func:`plot_resilience_indicators` – the indicators of several results as
  one heatmap.

All functions take an :class:`Etrago` object or a :class:`pypsa.Network`.
Energies are weighted with ``snapshot_weightings.generators``.
"""

import logging
import textwrap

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
__author__ = "kateryna-volochay"

RES_CARRIERS = [
    "solar",
    "solar_rooftop",
    "wind_onshore",
    "wind_offshore",
    "run_of_river",
    "reservoir",
    "onwind",
    "offwind",
    "offwind-ac",
    "offwind-dc",
]

# indicator: (label, unit, +1 if a higher value means more stress)
INDICATORS = {
    "energy_not_served_GWh": ("Energy not served", "GWh", 1),
    "hours_with_load_shedding": ("Hours with load shedding", "h", 1),
    "res_available_GWh": ("RES available", "GWh", -1),
    "res_curtailed_pct": ("RES curtailment", "%", 1),
    "residual_peak_GW": ("Residual load peak", "GW", 1),
    "hours_residual_above_90pct_peak": ("Hours near residual peak", "h", 1),
    "longest_res_drought_h": ("Longest RES drought", "h", 1),
    "net_import_GWh": ("Net import", "GWh", 1),
    "peak_import_GW": ("Peak import", "GW", 1),
    "price_mean_EUR_MWh": ("Mean price", "EUR/MWh", 1),
    "storage_discharge_GWh": ("Storage discharge", "GWh", 1),
    "system_cost_mEUR": ("System cost", "M EUR", 1),
}


def _network(obj):
    return getattr(obj, "network", obj)


def _weights(n):
    w = n.snapshot_weightings
    return w.generators if hasattr(w, "generators") else w


def _domestic(n, country, buses=None):
    if buses is not None:
        return pd.Index(buses).intersection(n.buses.index)
    if country is None or "country" not in n.buses:
        return n.buses.index
    return n.buses.index[n.buses.country == country]


def _longest_run(mask):
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def _res_available(n, gens):
    """Available power (MW) of the renewable generators ``gens``."""
    if gens.empty:
        return pd.DataFrame(index=n.snapshots)
    pnom = gens.p_nom_opt.where(gens.p_nom_opt > 0, gens.p_nom)
    pu = n.generators_t.p_max_pu.reindex(columns=gens.index)
    pu = pu.fillna(gens.p_max_pu)
    return pu.mul(pnom, axis=1)


def residual_load(
    self,
    country="DE",
    buses=None,
    heat_pumps=True,
    res_carriers=None,
):
    """
    Residual load per snapshot in MW: electricity demand minus the
    available power of wind, PV and hydro generators.

    Parameters
    ----------
    country : str or None, optional
        Country whose buses are used (column ``country`` of the buses).
        None uses all buses. The default is "DE".
    buses : list, optional
        Buses of a region; replaces ``country``.
    heat_pumps : bool, optional
        Adds the electricity drawn by heat pumps (links whose carrier
        contains "heat_pump") to the demand. The default is True.
    res_carriers : list, optional
        Generator carriers counted as renewable. The default is
        :data:`RES_CARRIERS`.

    Returns
    -------
    pandas.Series
        Residual load in MW, indexed by snapshot.

    """
    n = _network(self)
    res_carriers = res_carriers or RES_CARRIERS
    inside = _domestic(n, country, buses)
    ac = n.buses.index[(n.buses.carrier == "AC") & n.buses.index.isin(inside)]

    loads = n.loads.index[n.loads.bus.isin(ac)]
    p = n.loads_t.p.reindex(columns=loads, fill_value=0.0)
    if p.abs().to_numpy().sum() == 0:
        p = n.loads_t.p_set.reindex(columns=loads, fill_value=0.0)
        static = n.loads.loc[loads, "p_set"]
        missing = loads.difference(n.loads_t.p_set.columns)
        p[missing] = static[missing].values
    demand = p.sum(axis=1)

    if heat_pumps and len(n.links):
        hp = n.links.index[
            n.links.carrier.str.contains("heat_pump", na=False)
            & n.links.bus0.isin(ac)
        ]
        demand = demand + n.links_t.p0.reindex(columns=hp, fill_value=0.0).sum(
            axis=1
        )

    gens = n.generators[
        n.generators.bus.isin(inside) & n.generators.carrier.isin(res_carriers)
    ]
    return demand - _res_available(n, gens).sum(axis=1)


def plot_residual_load_heatmap(
    self,
    country="DE",
    buses=None,
    heat_pumps=True,
    title=None,
    filename=None,
    ax=None,
    vmax=None,
):
    """
    Residual load as a heatmap: hour of the day on the y-axis, day on the
    x-axis, red for a deficit and blue for a surplus of wind, PV and hydro.

    Parameters
    ----------
    country, buses, heat_pumps :
        See :func:`residual_load`.
    title : str, optional
        Title of the plot.
    filename : str, optional
        Saves the figure.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on.
    vmax : float, optional
        Colour scale limit in GW (the same value for several plots makes
        them comparable). The default is the largest absolute value.

    Returns
    -------
    matplotlib.axes.Axes

    """
    from matplotlib.colors import TwoSlopeNorm
    import matplotlib.pyplot as plt

    rl = residual_load(self, country, buses, heat_pumps) / 1e3
    n = _network(self)
    if len(rl) and (_weights(n) != 1).any():
        logger.warning(
            "Snapshots are weighted (skipped or clustered); the heatmap "
            "shows the remaining snapshots only."
        )
    idx = pd.DatetimeIndex(rl.index)
    table = (
        pd.DataFrame({"gw": rl.values, "day": idx.normalize(), "h": idx.hour})
        .pivot_table(index="h", columns="day", values="gw", aggfunc="mean")
        .reindex(range(24))
    )
    lim = vmax or (np.nanmax(np.abs(table.values)) or 1.0)
    if ax is None:
        _, ax = plt.subplots(figsize=(max(6, 0.12 * table.shape[1] + 3), 4))
    im = ax.imshow(
        table.values,
        aspect="auto",
        origin="lower",
        cmap="RdBu_r",
        norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim),
        interpolation="nearest",
    )
    days = table.columns
    step = max(1, len(days) // 12)
    ax.set_xticks(range(0, len(days), step))
    ax.set_xticklabels(
        [d.strftime("%d %b") for d in days[::step]], rotation=45, ha="right"
    )
    ax.set_yticks([0, 6, 12, 18])
    ax.set_ylabel("hour of the day")
    ax.figure.colorbar(im, ax=ax, label="residual load [GW]")
    ax.set_title(
        title
        or f"Residual load, peak {np.nanmax(rl.values):.2f} GW, "
        f"{int((rl > 0).sum())} snapshots with deficit",
        loc="left",
    )
    if filename:
        ax.figure.savefig(filename, dpi=200, bbox_inches="tight")
    return ax


def resilience_indicators(
    self,
    country="DE",
    buses=None,
    res_carriers=None,
    drought_threshold=0.1,
):
    """
    Resilience indicators of a solved network.

    Structural indicators describe the system, incident indicators how it
    copes with the weather and disturbances of the optimised period.

    Parameters
    ----------
    country : str or None, optional
        Country whose buses form the region. The default is "DE".
    buses : list, optional
        Buses of a region; replaces ``country``.
    res_carriers : list, optional
        Generator carriers counted as renewable. The default is
        :data:`RES_CARRIERS`.
    drought_threshold : float, optional
        A snapshot is part of a renewable drought when the available
        renewable power is below this share of the renewable capacity.
        The default is 0.1.

    Returns
    -------
    pandas.Series
        Indicators, named with their unit (see :data:`INDICATORS`), plus
        ``res_capacity_GW``, ``storage_power_GW``, ``border_capacity_GW``,
        ``el_demand_GWh``, ``res_curtailed_GWh`` and ``import_share_pct``.

    """
    n = _network(self)
    w = _weights(n)
    res_carriers = res_carriers or RES_CARRIERS
    inside = _domestic(n, country, buses)
    ac = n.buses.index[(n.buses.carrier == "AC") & n.buses.index.isin(inside)]
    out = {}

    gens = n.generators[n.generators.bus.isin(inside)]
    p = n.generators_t.p.reindex(columns=gens.index, fill_value=0.0)
    shed = gens.index[
        gens.carrier.str.contains("load.shedding", case=False, regex=True)
    ]
    res = gens[gens.carrier.isin(res_carriers)]
    pnom = res.p_nom_opt.where(res.p_nom_opt > 0, res.p_nom)

    out["res_capacity_GW"] = pnom.sum() / 1e3
    su = n.storage_units[n.storage_units.bus.isin(inside)]
    out["storage_power_GW"] = (
        su.p_nom_opt.where(su.p_nom_opt > 0, su.p_nom).sum() / 1e3
    )

    shed_p = p[shed].sum(axis=1)
    out["energy_not_served_GWh"] = (shed_p * w).sum() / 1e3
    out["hours_with_load_shedding"] = float(((shed_p > 1e-3) * w).sum())

    avail = _res_available(n, res).sum(axis=1)
    disp = p[res.index].sum(axis=1)
    out["res_available_GWh"] = (avail * w).sum() / 1e3
    out["res_curtailed_GWh"] = ((avail - disp).clip(lower=0) * w).sum() / 1e3
    out["res_curtailed_pct"] = (
        100 * out["res_curtailed_GWh"] / out["res_available_GWh"]
        if out["res_available_GWh"]
        else np.nan
    )

    rl = residual_load(n, country, buses, True, res_carriers)
    out["el_demand_GWh"] = ((rl + avail) * w).sum() / 1e3
    out["residual_peak_GW"] = rl.max() / 1e3
    out["hours_residual_above_90pct_peak"] = (
        float(((rl > 0.9 * rl.max()) * w).sum()) if rl.max() > 0 else 0.0
    )
    cap = pnom.sum()
    out["longest_res_drought_h"] = (
        _longest_run((avail < drought_threshold * cap).values)
        * float(w.mean())
        if cap > 0
        else 0.0
    )

    imp = pd.Series(0.0, index=n.snapshots)
    border = 0.0
    for comp in ("lines", "links"):
        df = getattr(n, comp)
        t = getattr(n, comp + "_t")
        if df.empty or t.p0.empty:
            continue
        if comp == "links":
            df = df[df.carrier.isin(["DC", "AC"])]
        b0, b1 = df.bus0.isin(inside), df.bus1.isin(inside)
        into1 = df.index[~b0 & b1]
        into0 = df.index[b0 & ~b1]
        imp += t.p0.reindex(columns=into1, fill_value=0).sum(axis=1)
        imp -= t.p0.reindex(columns=into0, fill_value=0).sum(axis=1)
        nom = "s_nom_opt" if comp == "lines" else "p_nom_opt"
        border += df.loc[into1.union(into0), nom].sum()
    out["border_capacity_GW"] = border / 1e3
    out["net_import_GWh"] = (imp * w).sum() / 1e3
    out["import_share_pct"] = (
        100 * out["net_import_GWh"] / out["el_demand_GWh"]
        if out["el_demand_GWh"]
        else np.nan
    )
    out["peak_import_GW"] = imp.max() / 1e3

    mp = n.buses_t.marginal_price.reindex(columns=ac)
    out["price_mean_EUR_MWh"] = (
        float(mp.mean(axis=1).mean()) if not mp.empty else np.nan
    )

    thr = 0.0
    if not n.storage_units_t.p.empty:
        sp = n.storage_units_t.p.reindex(columns=su.index, fill_value=0)
        thr += (sp.clip(lower=0).sum(axis=1) * w).sum()
    st = n.stores.index[n.stores.bus.isin(inside)]
    if len(st) and not n.stores_t.p.empty:
        sp = n.stores_t.p.reindex(columns=st, fill_value=0)
        thr += (sp.clip(lower=0).sum(axis=1) * w).sum()
    out["storage_discharge_GWh"] = thr / 1e3

    obj = getattr(n, "objective", np.nan)
    # objective of the optimisation (whole model); NaN if the result was
    # loaded from files that do not store it
    out["system_cost_mEUR"] = (obj if obj is not None else np.nan) / 1e6
    return pd.Series(out, dtype=float)


def plot_resilience_indicators(
    results,
    country="DE",
    buses=None,
    indicators=None,
    title=None,
    filename=None,
):
    """
    Resilience indicators of several results as one heatmap: one row per
    result, one column per indicator. The cells show the values; the colour
    shows how a result compares with the others (red = more stress).

    Parameters
    ----------
    results : dict
        Name -> :class:`Etrago` or :class:`pypsa.Network`, e.g.
        {"2011": etrago_2011, "2010": etrago_2010, "2010 D1": ...}.
    country, buses :
        See :func:`resilience_indicators`.
    indicators : list, optional
        Indicators to show (keys of :data:`INDICATORS`). The default is all.
    title : str, optional
        Title of the figure.
    filename : str, optional
        Saves the figure.

    Returns
    -------
    pandas.DataFrame
        The indicators (rows: results).

    """
    from matplotlib.colors import TwoSlopeNorm
    import matplotlib.pyplot as plt

    table = pd.DataFrame(
        {
            name: resilience_indicators(r, country, buses)
            for name, r in results.items()
        }
    ).T
    cols = indicators or [
        c for c in INDICATORS if c in table.columns and table[c].notna().any()
    ]
    t = table[cols]
    sign = pd.Series({c: INDICATORS[c][2] for c in cols})
    sd = t.std(ddof=0).replace(0, np.nan)
    z = ((t - t.mean()) / sd * sign).fillna(0.0)

    fig, ax = plt.subplots(
        figsize=(max(8, 1.25 * len(cols)), 1.0 + 0.55 * len(t))
    )
    ax.imshow(
        z.values,
        cmap="RdBu_r",
        norm=TwoSlopeNorm(vmin=-2, vcenter=0, vmax=2),
        aspect="auto",
    )
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.iloc[i, j]
            ax.text(
                j,
                i,
                "–" if pd.isna(v) else f"{v:,.1f}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if abs(z.iloc[i, j]) > 1.4 else "#222222",
            )
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(
        [
            "\n".join(textwrap.wrap(INDICATORS[c][0], 12))
            + f"\n[{INDICATORS[c][1]}]"
            for c in cols
        ],
        fontsize=8,
    )
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels(t.index)
    ax.tick_params(length=0)
    ax.set_title(title or "Resilience indicators", loc="left", pad=50)
    fig.tight_layout()
    if filename:
        fig.savefig(filename, dpi=200, bbox_inches="tight")
    return table
