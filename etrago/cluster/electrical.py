# -*- coding: utf-8 -*-
# Copyright 2016-2023 Flensburg University of Applied Sciences,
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

# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

# File description for read-the-docs
"""electrical.py defines the methods to cluster power grid networks
spatially for applications within the tool eTraGo."""

import logging
import os

from pypsa import Network
from pypsa.clustering.spatial import (
    aggregatebuses,
    aggregateoneport,
    get_clustering_from_busmap,

)
from six import iteritems
import numpy as np
import pandas as pd
import pypsa.io as io

logger = logging.getLogger(__name__)

if "READTHEDOCS" not in os.environ:

    from etrago.cluster.spatial import (
        ISLAND_MIN_SHARE,
        _with_dc_capacity,
        buses_inside_focus_region,
        busmap_ehv_clustering,
        check_zones_have_clusters,
        clean_network_after_focus_clustering,
        cluster_zones_from_members,
        drop_nan_values,
        exact_focus_kmedoids_clustering,
        export_clustering_results,
        focus_protection_requested,
        focus_weighting,
        group_links,
        kmean_clustering,
        kmedoids_dijkstra_clustering,
        split_focus_buses_from_clustering,
        strategies_buses,
        strategies_generators,
        strategies_lines,
        strategies_one_ports,
        zone_aware_kmedoids_clustering,
    )
    from etrago.tools.market_zones import (
        assign_zone_partitions,
        market_zone_source,
        real_border_capacity,
    )
    from etrago.tools.utilities import set_control_strategies


__copyright__ = (
    "Flensburg University of Applied Sciences, "
    "Europa-Universität Flensburg, "
    "Centre for Sustainable Energy Systems, "
    "DLR-Institute for Networked Energy Systems"
)
__license__ = "GNU Affero General Public License Version 3 (AGPL-3.0)"
__author__ = (
    "MGlauer, MarlonSchlemminger, mariusves, BartelsJ, gnn, lukasoldi, "
    "ulfmueller, lukasol, ClaraBuettner, CarlosEpia, KathiEsterl, "
    "pieterhexen, fwitte, AmeliaNadal, cjbernal071421"
)


# TODO: Workaround because of agg


def _leading(busmap, df):
    """
    Returns a function that computes the leading bus_id for a given mapped
    list of buses.

    Parameters
    -----------
    busmap : dict
        A dictionary that maps old bus_ids to new bus_ids.
    df : pandas.DataFrame
        A DataFrame containing network.buses data. Each row corresponds
        to a unique bus

    Returns
    --------
    leader : function
        A function that returns the leading bus_id for the argument `x`.
    """

    def leader(x):
        ix = busmap[x.index[0]]
        return df.loc[ix, x.name]

    return leader


def adjust_no_electric_network(
    etrago, busmap, cluster_met, apply_on="grid_model"
):
    """
    Adjusts the non-electric network based on the electrical network
    (esp. eHV network), adds the gas buses to the busmap, and creates the
    new buses for the non-electric network.

    Parameters
    ----------
    etrago : Etrago
        An instance of the Etrago class.
    busmap : dict
        A dictionary that maps old bus_ids to new bus_ids.
    cluster_met : str
        A string indicating the clustering method to be used.

    Returns
    -------
    network : pypsa.Network
        Container for all network components of the clustered network.
    busmap : dict
        Maps old bus_ids to new bus_ids including all sectors.

    """

    def find_de_closest(network, bus_ne):
        ac_ehv = network.buses[
            (network.buses.v_nom > 110)
            & (network.buses.carrier == "AC")
            & (network.buses.country == "DE")
        ]

        bus_ne_x = network.buses.loc[bus_ne, "x"]
        bus_ne_y = network.buses.loc[bus_ne, "y"]

        ac_ehv["dist"] = ac_ehv.apply(
            lambda x: ((x.x - bus_ne_x) ** 2 + (x.y - bus_ne_y) ** 2)
            ** (1 / 2),
            axis=1,
        )

        new_ehv_bus = ac_ehv.dist.idxmin()

        return new_ehv_bus

    if apply_on == "grid_model":
        network = etrago.network.copy()
    elif apply_on == "market_model":
        network = etrago.network_tsa.copy()
    else:
        logger.warning(
            """Parameter apply_on must be either 'grid_model' or 'market_model'
            """
        )

    # network2 is supposed to contain all the not electrical or gas buses
    # and links
    # resp: Buses that are aggregated only based on the AC bus they are
    # connected to via a link (carriers in map_carrier)
    network2 = network.copy(with_time=False)

    if etrago.args["scn_name"] == "eGon100RE":
        map_carrier = {
            "dsm": "dsm",
            "O2": "PtH2_O2",
        }
    else:
        if etrago.args["method"]["distribution_grids"]:
            map_carrier = {
                "H2_saltcavern": "power_to_H2",
                "dsm": "dsm",
                "distribution_grid": "distribution_grid",
            }
        else:
            map_carrier = {
                "H2_saltcavern": "power_to_H2",
                "dsm": "dsm",
                "Li ion": "BEV charger",
                "Li_ion": "BEV_charger",
                "O2": "PtH2_O2",
                "rural_heat": "rural_heat_pump",
            }

    # network2 contains all busses that will be clustered only based on AC
    # connection
    network2.buses = network2.buses[
        network2.buses["carrier"].isin(map_carrier.keys())
    ]

    no_elec_conex = []
    # busmap2 defines how the no electrical buses directly connected to AC
    # are going to be clustered
    busmap2 = {}
    # Map crossborder AC buses in case that they were not part of the k-mean
    # clustering
    # Do not apply this part if the function is used for creating the market
    # model. It adds one bus per country, which is not useful in this case.
    if apply_on != "market_model":
        if (etrago.args["network_clustering"]["method"]["per_country"]) & (
            cluster_met in ["kmeans", "kmedoids-dijkstra"]
        ):
            buses_orig = network.buses.copy()
            ac_buses_out = buses_orig[
                (buses_orig["country"] != "DE")
                & (buses_orig["carrier"] == "AC")
            ].dropna(subset=["country", "carrier"])

            for bus_out in ac_buses_out.index:
                busmap2[bus_out] = bus_out

    foreign_hv = network.buses[
        (network.buses.country != "DE")
        & (network.buses.carrier == "AC")
        & (network.buses.v_nom > 110)
    ].index
    busmap3 = pd.DataFrame(columns=["elec_bus", "carrier", "cluster"])
    for bus_ne in network2.buses.index:
        carry = network2.buses.loc[bus_ne, "carrier"]
        busmap3.at[bus_ne, "carrier"] = carry
        try:
            df = network2.links[
                (network2.links["bus1"] == bus_ne)
                & (network2.links["carrier"] == map_carrier[carry])
            ].copy()
            df["elec"] = df["bus0"].isin(busmap.keys())
            bus_hv = df[df["elec"]]["bus0"].iloc[0]
            bus_ehv = busmap[bus_hv]
            if bus_ehv not in foreign_hv:
                busmap3.at[bus_ne, "elec_bus"] = bus_ehv
            else:
                busmap3.at[bus_ne, "elec_bus"] = find_de_closest(
                    network, bus_ne
                )
        except (IndexError, KeyError):
            no_elec_conex.append(bus_ne)
            busmap3.at[bus_ne, "elec_bus"] = bus_ne

    for a, df in busmap3.groupby(["elec_bus", "carrier"]):
        busmap3.loc[df.index, "cluster"] = df.index[0]

    busmap3 = busmap3["cluster"].to_dict()

    if no_elec_conex:
        logger.info(
            f"""There are {len(no_elec_conex)} buses that have no direct
            connection to the electric network: {no_elec_conex}"""
        )

    busmap4 = {}
    if "distribution_grid" in etrago.network.buses.carrier.unique():
        # rural_heat and BEV buses are clustered based on the AC buses
        # connected to their corresponding distribution grid buses
        for carrier in ["rural_heat_pump", "BEV_charger"]:
            links_from_dg_buses = etrago.network.links[
                etrago.network.links.carrier == carrier
            ].copy()

            links_from_dg_buses["to_ac"] = links_from_dg_buses["bus0"].map(
                busmap3
            )
            for bus, df in links_from_dg_buses.groupby("to_ac"):
                cluster_bus = df.bus1.iat[0]
                for new_bus in df.bus1:
                    busmap4[new_bus] = cluster_bus

    heat_store_links = etrago.network.links[
        etrago.network.links.carrier.isin(["rural_heat_store_charger"])
    ].copy()

    busmap5 = {}
    if "distribution_grid" in etrago.network.buses.carrier.unique():
        base_busmap = busmap4
    else:
        base_busmap = busmap3

    heat_store_links["to_ac"] = heat_store_links["bus0"].map(base_busmap)
    for bus, df in heat_store_links.groupby("to_ac"):
        cluster_bus = df.bus1.iat[0]
        for new_bus in df.bus1:
            busmap5[new_bus] = cluster_bus

    # Add the buses not related to AC to the busmap and map them to themself
    for no_ac_bus in network.buses[
        ~network.buses["carrier"].isin(
            np.append(network2.buses.carrier.unique(), "AC")
        )
    ].index:
        busmap2[no_ac_bus] = no_ac_bus
    busmap = {**busmap, **busmap2, **busmap3, **busmap4, **busmap5}

    return network, busmap


def cluster_on_extra_high_voltage(etrago, busmap, with_time=True):
    """
    Main function of the EHV-Clustering approach. Creates a new clustered
    pypsa.Network given a busmap mapping all bus_ids to other bus_ids of the
    same network.

    Parameters
    ----------
    etrago : Etrago
        An instance of the Etrago class
    busmap : dict
        Maps old bus_ids to new bus_ids.
    with_time : bool
        If true time-varying data will also be aggregated.

    Returns
    -------
    network : pypsa.Network
        Container for all network components of the clustered network.
    busmap : dict
        Maps old bus_ids to new bus_ids including all sectors.
    """

    network_c = Network()

    network, busmap = adjust_no_electric_network(
        etrago, busmap, cluster_met="ehv"
    )

    buses = aggregatebuses(
        network,
        busmap,
        {
            "x": _leading(busmap, network.buses),
            "y": _leading(busmap, network.buses),
            "geom": lambda x: np.nan,
            "country": lambda x: "",
        },
    )

    # keep attached lines
    lines = network.lines.copy()
    mask = lines.bus0.isin(buses.index)
    lines = lines.loc[mask, :]

    # keep attached transformer
    transformers = network.transformers.copy()
    mask = transformers.bus0.isin(buses.index)
    transformers = transformers.loc[mask, :]

    io.import_components_from_dataframe(network_c, buses, "Bus")
    io.import_components_from_dataframe(network_c, lines, "Line")
    io.import_components_from_dataframe(network_c, transformers, "Transformer")

    # Dealing with links
    links = network.links.copy()
    dc_links = links[links["carrier"] == "DC"]
    # Discard links connected to buses under 220 kV
    dc_links = dc_links[dc_links.bus0.isin(buses.index)]
    links = links[links["carrier"] != "DC"]

    new_links = (
        links.assign(bus0=links.bus0.map(busmap), bus1=links.bus1.map(busmap))
        .dropna(subset=["bus0", "bus1"])
        .loc[lambda df: df.bus0 != df.bus1]
    )

    new_links = pd.concat([new_links, dc_links])
    new_links["topo"] = np.nan
    io.import_components_from_dataframe(network_c, new_links, "Link")

    if with_time:
        network_c.snapshots = network.snapshots
        network_c.set_snapshots(network.snapshots)
        network_c.snapshot_weightings = network.snapshot_weightings.copy()

        for attr, df in network.lines_t.items():
            mask = df.columns[df.columns.isin(lines.index)]
            df = df.loc[:, mask]
            if not df.empty:
                io.import_series_from_dataframe(network_c, df, "Line", attr)

        for attr, df in network.links_t.items():
            mask = df.columns[df.columns.isin(links.index)]
            df = df.loc[:, mask]
            if not df.empty:
                io.import_series_from_dataframe(network_c, df, "Link", attr)

    # dealing with generators
    # network.generators["weight"] = 1

    for one_port in network.one_port_components.copy():
        if one_port == "Generator":
            custom_strategies = strategies_generators()

        else:
            custom_strategies = strategies_one_ports().get(one_port, {})
        new_df, new_pnl = aggregateoneport(
            network,
            busmap,
            component=one_port,
            with_time=with_time,
            custom_strategies=custom_strategies,
        )
        io.import_components_from_dataframe(network_c, new_df, one_port)
        for attr, df in iteritems(new_pnl):
            io.import_series_from_dataframe(network_c, df, one_port, attr)

    network_c.links, network_c.links_t = group_links(network_c)
    network_c.determine_network_topology()

    return (network_c, busmap)


def delete_ehv_buses_no_lines(network):
    """
    When there are AC buses totally isolated, this function deletes them in
    order to make possible the creation of busmaps based on electrical
    connections and other purposes. Additionally, it throws a warning to
    inform the user in case that any correction should be done.

    Parameters
    ----------
    network : pypsa.network

    Returns
    -------
    None
    """
    lines = network.lines
    buses_ac = network.buses[
        (network.buses.carrier == "AC") & (network.buses.country == "DE")
    ]
    buses_in_lines = set(list(lines.bus0) + list(lines.bus1))
    buses_ac["with_line"] = buses_ac.index.isin(buses_in_lines)
    buses_ac["with_load"] = buses_ac.index.isin(network.loads.bus)
    buses_in_links = list(network.links.bus0) + list(network.links.bus1)
    buses_ac["with_link"] = buses_ac.index.isin(buses_in_links)
    buses_ac["with_gen"] = buses_ac.index.isin(network.generators.bus)

    delete_buses = buses_ac[
        (~buses_ac["with_line"])
        & (~buses_ac["with_load"])
        & (~buses_ac["with_link"])
        & (~buses_ac["with_gen"])
    ].index

    if len(delete_buses):
        logger.info(f"""

                ----------------------- WARNING ---------------------------
                THE FOLLOWING BUSES WERE DELETED BECAUSE THEY WERE ISOLATED:
                    {delete_buses.to_list()}.
                IT IS POTENTIALLY A SIGN OF A PROBLEM IN THE DATASET
                ----------------------- WARNING ---------------------------

                """)

    network.mremove("Bus", delete_buses)

    delete_trafo = network.transformers[
        (network.transformers.bus0.isin(delete_buses))
        | (network.transformers.bus1.isin(delete_buses))
    ].index

    network.mremove("Transformer", delete_trafo)

    delete_sto_units = network.storage_units[
        network.storage_units.bus.isin(delete_buses)
    ].index

    network.mremove("StorageUnit", delete_sto_units)

    return


def ehv_clustering(self):
    """
    Cluster the network based on Extra High Voltage (EHV) grid.

    If 'active' in the `network_clustering_ehv` argument is True, the function
    clusters the network based on the EHV grid.

    Parameters
    ----------
    self: Etrago object pointer
        The object pointer for an Etrago object.

    Returns
    -------
    None
    """

    if self.args["network_clustering_ehv"]["active"]:
        logger.info("Start ehv clustering")

        delete_ehv_buses_no_lines(self.network)

        busmap = busmap_ehv_clustering(self)

        self.network, busmap = cluster_on_extra_high_voltage(
            self, busmap, with_time=True
        )

        self.update_busmap(busmap)
        self.buses_by_country()

        # Drop nan values in timeseries after clustering
        drop_nan_values(self.network)

        logger.info("Network clustered to EHV-grid")


def select_elec_network(etrago, apply_on="grid_model"):
    """
    Selects the electric network based on the clustering settings specified
    in the Etrago object.

    Parameters
    ----------
    etrago : Etrago
        An instance of the Etrago class
    apply_on: str
        gives information about the objective of the output network. If
        "grid_model" is provided, the value assigned in the args for
        ["network_clustering"]["method"]["per_country""] will
        define if the foreign buses will be included in the network.
        If "market_model" is provided, foreign buses will be always included.

    Returns
    -------
    Tuple containing:
        elec_network : pypsa.Network
            Contains the electric network
        n_clusters : int
            number of clusters used in the clustering process.
    """
    if apply_on == "grid_model":
        elec_network = etrago.network.copy()
    elif apply_on == "market_model":
        elec_network = etrago.network_tsa.copy()
    else:
        logger.warning(
            """Parameter apply_on must be either 'grid_model' or 'market_model'
            """
        )
    settings = etrago.args["network_clustering"]["electricity_grid"]

    if apply_on == "grid_model":
        include_foreign = not etrago.args["network_clustering"]["method"][
            "per_country"
        ]
    elif apply_on == "market_model":
        include_foreign = True
    else:
        raise ValueError(
            """Parameter apply_on must be either 'grid_model' or 'market_model'
            """
        )

    if include_foreign:
        elec_network.buses = elec_network.buses[
            elec_network.buses.carrier == "AC"
        ]
        elec_network.links = elec_network.links[
            (elec_network.links.carrier == "AC")
            | (elec_network.links.carrier == "DC")
        ]
        n_clusters = settings["n_clusters"]
    else:
        AC_filter = elec_network.buses.carrier.values == "AC"

        foreign_buses = elec_network.buses[
            (elec_network.buses.country != "DE")
            & (elec_network.buses.carrier == "AC")
        ]

        num_neighboring_country = len(
            foreign_buses[foreign_buses.index.isin(elec_network.loads.bus)]
        )

        elec_network.buses = elec_network.buses[
            AC_filter & (elec_network.buses.country.values == "DE")
        ]
        n_clusters = settings["n_clusters"] - num_neighboring_country

    # Dealing with generators
    elec_network.generators = elec_network.generators[
        elec_network.generators.bus.isin(elec_network.buses.index)
    ]

    for attr in elec_network.generators_t:
        elec_network.generators_t[attr] = elec_network.generators_t[attr].loc[
            :,
            elec_network.generators_t[attr].columns.isin(
                elec_network.generators.index
            ),
        ]

    # Dealing with loads
    elec_network.loads = elec_network.loads[
        elec_network.loads.bus.isin(elec_network.buses.index)
    ]

    for attr in elec_network.loads_t:
        elec_network.loads_t[attr] = elec_network.loads_t[attr].loc[
            :,
            elec_network.loads_t[attr].columns.isin(elec_network.loads.index),
        ]

    # Dealing with storage_units
    elec_network.storage_units = elec_network.storage_units[
        elec_network.storage_units.bus.isin(elec_network.buses.index)
    ]

    for attr in elec_network.storage_units_t:
        elec_network.storage_units_t[attr] = elec_network.storage_units_t[
            attr
        ].loc[
            :,
            elec_network.storage_units_t[attr].columns.isin(
                elec_network.storage_units.index
            ),
        ]

    # Dealing with stores
    elec_network.stores = elec_network.stores[
        elec_network.stores.bus.isin(elec_network.buses.index)
    ]

    for attr in elec_network.stores_t:
        elec_network.stores_t[attr] = elec_network.stores_t[attr].loc[
            :,
            elec_network.stores_t[attr].columns.isin(
                elec_network.stores.index
            ),
        ]

    return elec_network, n_clusters


def unify_foreign_buses(etrago):
    """
    Unifies foreign AC buses into clusters using the k-medoids algorithm with
    Dijkstra distance as a similarity measure.

    Parameters
    ----------
    etrago : Etrago
        An instance of the Etrago class

    Returns
    -------
    busmap_foreign : pd.Series
        A pandas series that maps the foreign buses to their respective
        clusters. The series index is the bus ID and the values are the
        corresponding cluster medoid IDs.
    """
    network = etrago.network.copy(with_time=False)

    foreign_buses = network.buses[
        (network.buses.country != "DE") & (network.buses.carrier == "AC")
    ]
    foreign_buses_load = foreign_buses[
        (foreign_buses.index.isin(network.loads.bus))
        & (foreign_buses.carrier == "AC")
    ]

    lines_col = network.lines.columns
    # The Dijkstra clustering works using the shortest electrical path between
    # buses. In some cases, a bus has just DC connections, which are considered
    # links. Therefore it is necessary to include temporarily the DC links
    # into the lines table.
    dc = network.links[network.links.carrier == "DC"]
    str1 = "DC_"
    dc.index = f"{str1}" + dc.index
    lines_plus_dc = lines_plus_dc = pd.concat([network.lines, dc])
    lines_plus_dc = lines_plus_dc[lines_col]
    lines_plus_dc["carrier"] = "AC"

    busmap_foreign = pd.Series(dtype=str)

    for country, df in foreign_buses.groupby(by="country"):
        weight = df.apply(
            lambda x: 1 if x.name in foreign_buses_load.index else 0,
            axis=1,
        )
        n_clusters = (foreign_buses_load.country == country).sum()

        if n_clusters < len(df):
            (
                busmap_country,
                medoid_idx_country,
            ) = kmedoids_dijkstra_clustering(
                etrago, df, lines_plus_dc, weight, n_clusters
            )
            medoid_idx_country.index = medoid_idx_country.index.astype(str)
            busmap_country = busmap_country.map(medoid_idx_country)
            busmap_foreign = pd.concat([busmap_foreign, busmap_country])
        else:
            for bus in df.index:
                busmap_foreign[bus] = bus

    busmap_foreign.name = "foreign"
    busmap_foreign.index.name = "bus"

    return busmap_foreign


def preprocessing(etrago, apply_on="grid_model"):
    """
    Preprocesses an Etrago object to prepare it for network clustering.

    Parameters
    ----------
    etrago : Etrago
        An instance of the Etrago class
    apply_on : string
        provide information about the objective of the preprocessing. Which
        process is going to use the result. e.g. "grid_model", "market_model".

    Returns
    -------
    network_elec : pypsa.Network
        Container for all network components of the electrical network.
    weight : pandas.Series
        A pandas.Series with the bus weighting data.
    n_clusters : int
        The number of clusters to use for network clustering.
    busmap_foreign : pandas.Series
        The Series object with the foreign bus mapping data.
    """

    if apply_on == "grid_model":
        network = etrago.network
    elif apply_on == "market_model":
        network = etrago.network_tsa
    else:
        logger.warning(
            """Parameter apply_on must be either 'grid_model' or 'market_model'
            """
        )

    settings = etrago.args["network_clustering"]
    # quick fix while bus map loading is not working
    settings["k_elec_busmap"] = False

    # problem our lines have no v_nom. this is implicitly defined by the
    # connected buses:
    network.lines["v_nom"] = network.lines.bus0.map(network.buses.v_nom)

    # adjust the electrical parameters of the lines which are not 380.
    lines_v_nom_b = network.lines.v_nom != 380

    voltage_factor = (network.lines.loc[lines_v_nom_b, "v_nom"] / 380.0) ** 2

    network.lines.loc[lines_v_nom_b, "x"] *= 1 / voltage_factor

    network.lines.loc[lines_v_nom_b, "r"] *= 1 / voltage_factor

    network.lines.loc[lines_v_nom_b, "b"] *= voltage_factor

    network.lines.loc[lines_v_nom_b, "g"] *= voltage_factor

    network.lines.loc[lines_v_nom_b, "v_nom"] = 380.0

    trafo_index = network.transformers.index

    if not trafo_index.empty:
        transformer_voltages = pd.concat(
            [
                network.transformers.bus0.map(network.buses.v_nom),
                network.transformers.bus1.map(network.buses.v_nom),
            ],
            axis=1,
        )

        network.import_components_from_dataframe(
            network.transformers.loc[
                :,
                [
                    "bus0",
                    "bus1",
                    "x",
                    "s_nom",
                    "capital_cost",
                    "sub_network",
                    "s_max_pu",
                    "lifetime",
                    "s_nom_extendable",
                ],
            ]
            .assign(
                x=network.transformers.x
                * (380.0 / transformer_voltages.max(axis=1)) ** 2,
                length=0.001,
                v_nom=380.0,
            )
            .set_index("T" + trafo_index),
            "Line",
        )
        network.lines.carrier = "AC"

        network.transformers.drop(trafo_index, inplace=True)

        for attr in network.transformers_t:
            network.transformers_t[attr] = network.transformers_t[
                attr
            ].reindex(columns=[])
    elif trafo_index.empty:
        logging.info("Your network does not have any transformer")

    network.buses["v_nom"].loc[network.buses.carrier.values == "AC"] = 380.0

    if network.buses.country.isna().any():
        logger.info(f"""

                ----------------------- WARNING ---------------------------
                THE FOLLOWING BUSES HAVE NOT COUNTRY DATA:
                {network.buses[network.buses.country.isna()].index.to_list()}.
                THEY WILL BE ASSIGNED TO GERMANY, BUT IT IS POTENTIALLY A
                SIGN OF A PROBLEM IN THE DATASET.
                ----------------------- WARNING ---------------------------

                """)
        network.buses.country.loc[network.buses.country.isna()] = "DE"

    if settings["electricity_grid"]["k_elec_busmap"] is False:
        busmap_foreign = unify_foreign_buses(etrago)
    else:
        busmap_foreign = pd.Series(name="foreign", dtype=str)

    network_elec, n_clusters = select_elec_network(etrago, apply_on=apply_on)

    if (
        settings["method"]["algorithm"] == "kmedoids-dijkstra"
        or settings["method"]["focus_region"] is not None
    ):
        lines_col = network_elec.lines.columns

        # The Dijkstra clustering works using the shortest electrical path
        # between buses. In some cases, a bus has just DC connections, which
        # are considered links. Therefore it is necessary to include
        # temporarily the DC links into the lines table.
        dc = network.links[network.links.carrier == "DC"]
        str1 = "DC_"
        dc.index = f"{str1}" + dc.index
        lines_plus_dc = lines_plus_dc = pd.concat([network_elec.lines, dc])
        lines_plus_dc = lines_plus_dc[lines_col]
        network_elec.lines = lines_plus_dc.copy()
        network_elec.lines["carrier"] = "AC"

    # weight buses for clustering
    weight = weighting_for_scenario(network=network, save=False)

    return network_elec, weight, n_clusters, busmap_foreign


def postprocessing(
    etrago,
    busmap,
    busmap_foreign,
    medoid_idx=None,
    aggregate_generators_carriers=None,
    aggregate_links=True,
    apply_on="grid_model",
):
    """
    Postprocessing function for network clustering.

    Parameters
    ----------
    etrago : Etrago
        An instance of the Etrago class
    busmap : pandas.Series
        mapping between buses and clusters
    busmap_foreign : pandas.DataFrame
        mapping between foreign buses and clusters
    medoid_idx : pandas.DataFrame
        mapping between cluster indices and medoids

    Returns
    -------
    Tuple containing:
        clustering : pypsa.network
            Network object containing the clustered network
        busmap : pandas.Series
            Updated mapping between buses and clusters
    """
    settings = etrago.args["network_clustering"]["electricity_grid"]
    method = etrago.args["network_clustering"]["method"]["algorithm"]

    # quick fix while bus map loading is not working
    settings["k_ch4_busmap"] = False

    if not settings["k_elec_busmap"]:
        busmap.name = "cluster"
        busmap_elec = pd.DataFrame(busmap.copy(), dtype="string")
        busmap_elec.index.name = "bus"
        busmap_elec = busmap_elec.join(busmap_foreign, how="outer")
        busmap_elec = busmap_elec.join(
            pd.Series(
                medoid_idx.index.values.astype(str),
                medoid_idx,
                name="medoid_idx",
            )
        )

    else:
        logger.info("Import Busmap for spatial clustering")
        busmap_foreign = pd.read_csv(
            settings["k_elec_busmap"],
            dtype={"bus": str, "foreign": str},
            usecols=["bus", "foreign"],
            index_col="bus",
        ).dropna()["foreign"]
        busmap = pd.read_csv(
            settings["k_elec_busmap"],
            usecols=["bus", "cluster"],
            dtype={"bus": str, "cluster": str},
            index_col="bus",
        ).dropna()["cluster"]
        medoid_idx = pd.read_csv(
            settings["k_elec_busmap"],
            usecols=["bus", "medoid_idx"],
            index_col="bus",
        ).dropna()["medoid_idx"]

        medoid_idx = pd.Series(
            medoid_idx.index.values.astype(str), medoid_idx.values.astype(int)
        )

    network, busmap = adjust_no_electric_network(
        etrago, busmap, cluster_met=method, apply_on=apply_on
    )

    # merge busmap for foreign buses with the German buses
    if etrago.args["network_clustering"]["method"]["per_country"] and (
        apply_on == "grid_model"
    ):
        for bus in busmap_foreign.index:
            busmap[bus] = busmap_foreign[bus]
            if bus == busmap_foreign[bus]:
                medoid_idx[bus] = bus
            medoid_idx.index = medoid_idx.index.astype("int")

    aggregate_one_ports = network.one_port_components.copy()
    aggregate_one_ports.discard("Generator")

    clustering = get_clustering_from_busmap(
        network,
        busmap,
        aggregate_generators_weighted=True,
        aggregate_generators_carriers=aggregate_generators_carriers,
        generator_strategies=strategies_generators(),
        one_port_strategies=strategies_one_ports(),
        aggregate_one_ports=aggregate_one_ports,
        bus_strategies=strategies_buses(),
        line_strategies=strategies_lines(),
        line_length_factor=etrago.args["network_clustering"]["method"][
            "line_length_factor"
        ],
    )

    # drop timeseries for links which are non-existant in clustered net anymore
    for attr, df in clustering.network.links_t.items():
        clustering.network.links_t[attr] = df.loc[
            :, df.columns.intersection(clustering.network.links.index)
        ]

    # Drop nan values after clustering
    drop_nan_values(clustering.network)

    if method == "kmedoids-dijkstra":
        for i in clustering.network.buses[
            clustering.network.buses.carrier == "AC"
        ].index:
            cluster = int(i)
            if cluster in medoid_idx.index:
                medoid = str(medoid_idx.loc[cluster])

                clustering.network.buses.at[i, "x"] = etrago.network.buses[
                    "x"
                ].loc[medoid]
                clustering.network.buses.at[i, "y"] = etrago.network.buses[
                    "y"
                ].loc[medoid]

    if aggregate_links:
        clustering.network.links, clustering.network.links_t = group_links(
            clustering.network
        )

    return (clustering, busmap)


def weighting_for_scenario(network, save=None):
    """
    define bus weighting based on generation, load and storage

    Parameters
    ----------
    network : pypsa.network
        Each bus in this network will receive a weight based on the
        generator, load and storages also available in the network object.
    save : str or bool, optional
        If defined, the result of the weighting will be saved in the path
        supplied here. The default is None.

    Returns
    -------
    weight : pandas.series
        Serie with the weight assigned to each bus to perform a k-mean
        clustering.

    """

    def calc_availability_factor(gen):
        """
        Calculate the availability factor for a given generator.

        Parameters
        -----------
        gen : pandas.DataFrame
            A `pypsa.Network.generators` DataFrame.

        Returns
        -------
        cf : float
            The availability factor of the generator.

        Notes
        -----
        Availability factor is defined as the ratio of the average power
        output of the generator over the maximum power output capacity of
        the generator. If the generator is time-dependent, its average power
        output is calculated using the `network.generators_t` DataFrame.
        Otherwise, its availability factor is obtained from the
        `fixed_capacity_fac` dictionary, which contains pre-defined factors
        for fixed capacity generators. If the generator's availability factor
        cannot be found in the dictionary, it is assumed to be 1.

        """
        if gen.name in network.generators_t.p_max_pu.columns:
            cf = network.generators_t["p_max_pu"].loc[:, gen.name].mean()
        else:
            cf = network.generators.loc[gen.name, "p_max_pu"]

        return cf

    weight = pd.Series(
        index=network.buses[network.buses.carrier == "AC"].index, data=1.0
    )

    # Add weighting of generators attached to transmission grid bus
    gen = network.generators[
        (~network.generators.carrier.str.contains("load shedding"))
        & (network.generators.bus.isin(weight.index))
    ][["bus", "carrier", "p_nom"]].copy()
    gen["cf"] = gen.apply(calc_availability_factor, axis=1)
    gen["weight"] = gen["p_nom"] * gen["cf"]
    weight.loc[gen.bus.unique()] += gen.groupby("bus").weight.sum()

    # Add weighting of static storage units attached to transmission grid
    weight.loc[
        network.storage_units.bus[
            network.storage_units.bus.isin(weight.index)
            & ~network.storage_units.p_nom_extendable
        ].unique()
    ] += (
        network.storage_units[
            network.storage_units.bus.isin(weight.index)
            & ~network.storage_units.p_nom_extendable
        ]
        .groupby("bus")
        .p_nom.sum()
    )

    # Add weighting of extendable storage units attached to transmission grid
    weight.loc[
        network.storage_units.bus[
            network.storage_units.bus.isin(weight.index)
            & network.storage_units.p_nom_extendable
        ].unique()
    ] += (
        network.storage_units[
            network.storage_units.bus.isin(weight.index)
            & network.storage_units.p_nom_extendable
        ]
        .groupby("bus")
        .p_nom_min.sum()
    )

    # Add weighting of loads attached to transmission grid
    load = (
        network.loads_t.p_set.mean()
        .groupby(network.loads.bus)
        .sum()
        .reindex(network.buses.index, fill_value=0.0)
    )
    weight.loc[load.index[load.index.isin(weight.index)]] += load[weight.index]

    dg_links = network.links[
        (network.links.carrier == "distribution_grid")
        & (
            network.links.bus0.isin(
                network.buses[network.buses.carrier == "AC"].index.values
            )
        )
    ][["bus0", "bus1"]]

    if not dg_links.empty:
        # Add weighting of generators attached to distribution grid bus
        gen_dg = network.generators[
            (network.generators.carrier != "load shedding")
            & (network.generators.bus.isin(dg_links.bus1))
        ][["bus", "carrier", "p_nom"]].copy()
        gen_dg["cf"] = gen_dg.apply(calc_availability_factor, axis=1)
        gen_dg["weight"] = gen_dg["p_nom"] * gen_dg["cf"]
        gen_dg["bus_tg"] = (
            dg_links.set_index("bus1").loc[gen_dg.bus, "bus0"].values
        )
        weight.loc[gen_dg.bus_tg.unique()] += gen_dg.groupby(
            "bus_tg"
        ).weight.sum()

        # Add weighting of storage units attached to distribution grid bus
        dg_storage = network.storage_units[
            network.storage_units.bus.isin(dg_links.bus1)
        ].copy()
        dg_storage["bus_tg"] = (
            dg_links.set_index("bus1").loc[dg_storage.bus, "bus0"].values
        )
        weight.loc[dg_storage.bus_tg.unique()] += dg_storage.groupby(
            "bus_tg"
        ).p_nom.sum()

        # Add weighting of loads attached to distribution grid
        dg_load = pd.DataFrame(load.loc[dg_links.bus1])
        dg_load["bus_tg"] = (
            dg_links.set_index("bus1").loc[dg_load.index, "bus0"].values
        )
        weight.loc[dg_load["bus_tg"].unique()] += dg_load.groupby("bus_tg")[
            0
        ].sum()

    weight_normed = (
        (weight * (100000.0 / weight.max())).astype(int).clip(lower=1)
    )

    if save:
        weight_normed.to_csv(save)

    return weight_normed


def _island_min_share(settings):
    """Return island_min_share from the settings, checked.

    Parameters
    ----------
    settings : dict
        Settings of network_clustering["electricity_grid"].

    Returns
    -------
    float
        island_min_share, ISLAND_MIN_SHARE if not set.
    """
    value = settings.get("island_min_share", ISLAND_MIN_SHARE)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or value < 0
    ):
        raise ValueError(
            f"island_min_share must be a number >= 0, found {value!r}."
        )
    return value


def _island_rule_share(settings, exact_focus_active):
    """Return island_min_share for exact_focus_kmedoids_clustering().

    The island rule needs exact focus clustering (focus_region and an
    integer n_clusters_focus).

    Parameters
    ----------
    settings : dict
        Settings of network_clustering["electricity_grid"].
    exact_focus_active : bool
        True if exact focus clustering is active.

    Returns
    -------
    float or None
        island_min_share (default ISLAND_MIN_SHARE) if
        island_rule_in_focus is set, otherwise None.
    """
    if not settings.get("island_rule_in_focus", False):
        return None
    if not exact_focus_active:
        raise ValueError(
            "island_rule_in_focus requires exact focus clustering "
            "(focus_region and an integer n_clusters_focus)."
        )
    return _island_min_share(settings)


def _zone_aware_busmap(self, elec_network, weight, n_clusters):
    """Run the zone-aware clustering for run_spatial_clustering().

    Stores the zone per cluster as self.cluster_market_zones and the
    border capacity of the original grid as self.real_border_capacity.
    When export_results_path is set, exports cluster_market_zones.csv,
    real_border_capacity.csv and busmap_zone_aware.csv.

    Parameters
    ----------
    elec_network : pypsa.Network
        Electricity network to be clustered.
    weight : pandas.Series
        Weight per bus.
    n_clusters : int
        Number of German AC clusters.

    Returns
    -------
    busmap : pandas.Series
        Cluster label per bus.
    medoid_idx : pandas.Series
        Medoid bus per cluster label.
    """
    clustering_settings = self.args["network_clustering"]
    method = clustering_settings["method"]
    settings = clustering_settings["electricity_grid"]
    zone_aware = settings["zone_aware"]
    focus_region = method["focus_region"]
    n_clusters_focus = settings.get("n_clusters_focus")

    if zone_aware not in ("config", "overlay"):
        raise ValueError(
            f"zone_aware must be False, 'config' or 'overlay', not "
            f"{zone_aware!r}."
        )
    if method["algorithm"] != "kmedoids-dijkstra":
        raise ValueError(
            "Zone-aware clustering supports only "
            "algorithm='kmedoids-dijkstra'."
        )
    if not method["per_country"]:
        raise ValueError("Zone-aware clustering requires per_country=True.")
    if focus_region and (
        settings["cluster_within_focus"] is not True
        or n_clusters_focus is None
    ):
        raise ValueError(
            "Zone-aware clustering with a focus region requires "
            "cluster_within_focus=True and an integer n_clusters_focus; "
            "the weighted focus region is not supported."
        )

    market_zones = self.args["method"]["market_optimization"]["market_zones"]
    if zone_aware == "config":
        if market_zones == "status_quo":
            raise ValueError(
                "zone_aware='config' needs a zone configuration in "
                "market_zones, not 'status_quo'; use 'overlay' instead."
            )
        configs = [market_zones]
    else:
        configs = list(
            settings.get("zone_aware_configs", ["DE2", "DE3", "DE4", "DE5"])
        )
        if market_zones != "status_quo" and market_zones not in configs:
            logger.warning(
                "market_zones=%s is not among zone_aware_configs %s; the "
                "market stage will use the point-in-polygon assignment.",
                market_zones,
                configs,
            )

    zone_table = assign_zone_partitions(
        elec_network.buses, configs, source=market_zone_source(self.args)
    )
    island_min_share = _island_min_share(settings)

    focus_ids = None
    if focus_region:
        focus_ids = buses_inside_focus_region(self, elec_network, focus_region)
        focus_ids = elec_network.buses.index[
            elec_network.buses.index.isin(focus_ids)
        ]

    logger.info(
        "Zone-aware clustering active (%s, configurations %s, "
        "island_min_share %s).",
        zone_aware,
        configs,
        island_min_share,
    )

    busmap, medoid_idx, bus_info = zone_aware_kmedoids_clustering(
        self,
        elec_network,
        weight,
        n_clusters,
        zone_table,
        focus_ids=focus_ids,
        n_clusters_focus=n_clusters_focus,
        island_min_share=island_min_share,
        connection_component="lines",
    )

    cluster_zones = cluster_zones_from_members(busmap, zone_table, weight)
    check_zones_have_clusters(cluster_zones, zone_table)
    self.cluster_market_zones = cluster_zones
    # Border capacity of the original grid, for
    # interzonal_capacity_compensation in the market stage.
    self.real_border_capacity = real_border_capacity(
        self.network.lines, zone_table
    )

    export_path = self.args.get("export_results_path")
    if export_path:
        os.makedirs(export_path, exist_ok=True)
        cluster_zones.to_csv(
            os.path.join(export_path, "cluster_market_zones.csv")
        )
        self.real_border_capacity.to_csv(
            os.path.join(export_path, "real_border_capacity.csv"),
            index=False,
        )
        bus_table = bus_info.copy()
        bus_table["cluster"] = busmap.reindex(bus_table.index)
        for config in configs:
            bus_table[f"{config}_cluster_zone"] = bus_table["cluster"].map(
                cluster_zones[config]
            )
        bus_table.index.name = "bus_id"
        bus_table.to_csv(os.path.join(export_path, "busmap_zone_aware.csv"))

    return busmap, medoid_idx


def run_spatial_clustering(self):
    """
    Main method for running spatial clustering on the electrical network.
    Allows for clustering based on k-means and k-medoids dijkstra.

    Parameters
    -----------
    self
        The object pointer for an Etrago object containing all relevant
        parameters and data

    Returns
    -------
    None
    """
    # quick fix while bus map loading is not working
    self.args["network_clustering"]["electricity_grid"][
        "k_elec_busmap"
    ] = False

    if self.args["network_clustering"]["electricity_grid"]["active"]:
        if self.args["spatial_disaggregation"] is not None:
            self.disaggregated_network = self.network.copy()
        else:
            self.disaggregated_network = self.network.copy(with_time=False)

        elec_network, weight, n_clusters, busmap_foreign = preprocessing(self)

        clustering_settings = self.args["network_clustering"]
        electricity_settings = clustering_settings["electricity_grid"]

        focus_region = clustering_settings["method"]["focus_region"]

        cluster_within_focus = electricity_settings[
            "cluster_within_focus"
        ]

        n_clusters_focus = electricity_settings.get(
            "n_clusters_focus"
        )

        algorithm = clustering_settings["method"]["algorithm"]

        zone_aware = electricity_settings.get("zone_aware", False)

        exact_focus_clustering_active = (
            bool(focus_region)
            and n_clusters_focus is not None
        )

        island_share = None
        if not zone_aware:
            island_share = _island_rule_share(
                electricity_settings, exact_focus_clustering_active
            )

        if zone_aware or island_share is not None:
            # Islands are attached by line capacity; give the DC links
            # appended in preprocessing() their p_nom.
            elec_network.lines = _with_dc_capacity(
                elec_network.lines, self.network.links
            )

        protected_busmap = pd.Series(dtype=str)
        protected_buses = pd.DataFrame()

        if zone_aware:
            busmap, medoid_idx = _zone_aware_busmap(
                self, elec_network, weight, n_clusters
            )

        elif exact_focus_clustering_active:
            if cluster_within_focus is not True:
                raise ValueError(
                    "Exact focus clustering requires "
                    "cluster_within_focus=True and an integer "
                    "n_clusters_focus."
                )

            if algorithm != "kmedoids-dijkstra":
                raise ValueError(
                    "Exact focus clustering currently supports only "
                    "algorithm='kmedoids-dijkstra'."
                )

            busmap, medoid_idx = exact_focus_kmedoids_clustering(
                self,
                elec_network,
                weight,
                n_clusters,
                focus_region=focus_region,
                n_clusters_focus=n_clusters_focus,
                connection_component="lines",
                island_min_share=island_share,
            )

        elif focus_region and focus_protection_requested(
            cluster_within_focus
        ):
            (
                elec_network,
                weight,
                n_clusters,
                protected_busmap,
                protected_buses,
            ) = split_focus_buses_from_clustering(
                self,
                elec_network,
                weight,
                n_clusters,
                focus_region=focus_region,
                cluster_within=cluster_within_focus,
                connection_component="lines",
            )
            logger.info(
                "AC focus protection active: focus-region buses will "
                "remain unclustered."
            )

        elif focus_region:
            weight = focus_weighting(
                self,
                elec_network,
                weight,
                focus_region=focus_region,
                cluster_within=cluster_within_focus,
                per_country=self.args["network_clustering"]["method"][
                    "per_country"
                ],
                cpu_cores=self.args["network_clustering"]["method"][
                    "cpu_cores"
                ],
            )



        if zone_aware or exact_focus_clustering_active:
            # busmap and medoid_idx were already created above.
            pass

        elif elec_network.buses.empty:
            busmap = pd.Series(dtype=str)
            medoid_idx = pd.Series(dtype=str)

        elif algorithm == "kmeans":
            if not self.args["network_clustering"]["electricity_grid"][
                "k_elec_busmap"
            ]:
                logger.info("Start k-means Clustering AC")

                busmap = kmean_clustering(
                    self, elec_network, weight, n_clusters
                )
                medoid_idx = pd.Series(dtype=str)
            else:
                busmap = pd.Series(dtype=str)
                medoid_idx = pd.Series(dtype=str)

        elif algorithm == "kmedoids-dijkstra":
            if not self.args["network_clustering"]["electricity_grid"][
                "k_elec_busmap"
            ]:
                logger.info("Start k-medoids Dijkstra Clustering AC")

                busmap, medoid_idx = kmedoids_dijkstra_clustering(
                    self,
                    elec_network.buses,
                    elec_network.lines,
                    weight,
                    n_clusters,
                )

            else:
                busmap = pd.Series(dtype=str)
                medoid_idx = pd.Series(dtype=str)

        else:
            raise ValueError(f"Unknown electrical clustering method: {algorithm}")

        if not protected_busmap.empty:
            busmap = pd.concat(
                [busmap.astype(str), protected_busmap.astype(str)]
            )
            busmap = busmap[~busmap.index.duplicated(keep="last")]

            if algorithm == "kmedoids-dijkstra":
                for old_bus, new_bus in protected_busmap.items():
                    try:
                        medoid_idx.loc[int(str(new_bus))] = str(old_bus)
                    except (TypeError, ValueError):
                        logger.warning(
                            "Protected bus %s has a non-numeric identifier; "
                            "its original coordinates are already retained "
                            "through the identity busmap.",
                            old_bus,
                        )

            logger.info(
                "Added %s protected AC buses back to busmap.",
                len(protected_busmap),
            )

        clustering, busmap = postprocessing(
            self, busmap, busmap_foreign, medoid_idx
        )
        self.update_busmap(busmap)

        self.network = clustering.network

        if (
            not protected_busmap.empty
            or exact_focus_clustering_active
            or zone_aware
        ):
            clean_network_after_focus_clustering(self.network)

        self.buses_by_country()

        self.geolocation_buses()

        # The control parameter is overwritten in pypsa's clustering.
        # The function network.determine_network_topology is called,
        # which sets slack bus(es).
        set_control_strategies(self.network)

        logger.info(
            "Electrical network clustered to %s buses with %s. "
            "Protected AC buses: %s.",
            len(self.network.buses[self.network.buses.carrier == "AC"]),
            algorithm,
            len(protected_busmap),
        )

        if self.args["export_results_path"]:
            export_clustering_results(self)