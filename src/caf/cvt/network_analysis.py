import networkx as nx
import geopandas as gpd
import momepy


def create_graph(network: gpd.GeoDataFrame)->nx.Graph:
    return momepy.gdf_to_nx(network)
     