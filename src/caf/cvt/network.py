import logging

import networkx as nx
import geopandas as gpd
import pandas as pd

LOG = logging.getLogger(__name__)


def build_graph(
    network: gpd.GeoDataFrame, a_node_col: str, b_node_col: str, cost_col: str
) -> nx.Graph:

    return nx.from_pandas_edgelist(
        network[[a_node_col, b_node_col, cost_col]], a_node_col, b_node_col, cost_col
    )


def centrality_analysis(
    network: gpd.GeoDataFrame, a_node_col: str, b_node_col: str, cost_col: str
) -> gpd.GeoDataFrame:
    LOG.debug("Building Graph")
    graph = build_graph(network, a_node_col, b_node_col, cost_col)
    LOG.debug("Calculating betweeniewienieness")
    betweeniewienieness = nx.edge_betweenness_centrality(graph, weight=cost_col)
    network["centrality"] = network[[f"centrality_{c}" for c in (a_node_col, b_node_col)]].min(
        axis=1
    )
    network = network.drop(columns=[f"centrality_{c}" for c in (a_node_col, b_node_col)])

    return network
