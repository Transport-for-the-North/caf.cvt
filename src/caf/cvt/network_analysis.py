import geopandas as gpd
import momepy
import networkx as nx


def create_graph(network: gpd.GeoDataFrame) -> nx.Graph:
    return momepy.gdf_to_nx(network)
