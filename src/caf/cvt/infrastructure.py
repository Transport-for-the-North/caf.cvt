"""Module for cleaning transport infrastructure datasets."""

from __future__ import annotations

import dataclasses
import logging
import pathlib  # noqa: TC003 # used in pydantic class definitions

import caf.toolkit as ctk
import geopandas as gpd
import pandas as pd
import pydantic  # noqa: TC002 # used in pydantic class definitions

from caf.cvt import cleaning_funcs, definitions

# LOGGING

LOG = logging.getLogger(__name__)

# MAIN FUNCTIONS


class InfrastructureConfig(ctk.BaseConfig):
    """Configuration for infrastructure data.

    Attributes
    ----------
    road : Road
        Configuration for road infrastructure data.
    rail : Rail
        Configuration for rail infrastructure data.
    other : Other
        Configuration for other infrastructure data.
    """

    road: Road
    rail: Rail
    other: Other


class ModelRoadsEntry(ctk.BaseConfig):
    """Configuration for the transport model road network data.

    Attributes
    ----------
    nodes: pathlib.Path
        Path to the nodes CSV file.
    links: pathlib.Path
        Path to the links CSV file.
    shaped_links: pathlib.Path
        Path to the shaped links shapefile.
    """

    nodes: pathlib.Path
    links: pathlib.Path
    shaped_links: pathlib.Path


class Road(ctk.BaseConfig):
    """Configuration for road infrastructure data."""

    os_road: definitions.ZipFileEntry
    """Configuration for the OS road zip file entry."""
    os_road_lookup: definitions.NestedZipFileEntry
    """Configuration for the nested OS road lookup zip file entry."""
    mm_highways: definitions.ZipFileEntry
    """Configuration for the MasterMap Highways Network zip file entry."""
    noham: pathlib.Path
    """Configuration for the NoHAM road network data."""
    model_roads: ModelRoadsEntry
    """Configuration for the transport model road network data."""

    def os_road_links(
        self,
        raw_input: pathlib.Path,
        boundary: gpd.GeoDataFrame,
        intermediate_path: pathlib.Path,
    ) -> gpd.GeoDataFrame:
        """Read and clean OS Open Roads dataset, then write to file.

        Parameters
        ----------
        raw_input
            Root file path for the inputs.
        boundary
            Boundary of climate change analysis. links outside of boundary will be discarded.
        intermediate_path
            Path to output clean model roads as an intermediate output.

        Returns
        -------
            OS Road Link data.
        """
        LOG.info("Loading OS road links")
        os_road = gpd.read_file(
            self.os_road.path(raw_input),
            mask=boundary,
            columns=[col.value for col in definitions.OSRoadCols],
            layer=definitions.OSRoadCols.get_layer_name(),
        )
        os_road = _populate_os_road_structure(
            os_road,
            gpd.read_file(
                self.mm_highways.path(raw_input),
                columns=[
                    definitions.MasterMapHighwaysCols.ID,
                    definitions.MasterMapHighwaysCols.ROAD_STRUCTURE,
                    definitions.MasterMapHighwaysCols.START_GRADE_SEPARATION,
                    definitions.MasterMapHighwaysCols.END_GRADE_SEPARATION,
                ],
                layer=definitions.MasterMapHighwaysCols.get_layer_name(),
                ignore_geometry=True,
            ),
            self.os_road_lookup.read_csv(
                raw_input,
                usecols=[
                    definitions.OSRoadLookupCols.MASTERMAP_ID,
                    definitions.OSRoadLookupCols.OS_OPEN_ROADS_ID,
                ],
            ),
        )

        len_before_filter = len(os_road)
        os_road = os_road.drop_duplicates(
            subset=[definitions.OSRoadCols.ID, definitions.GEOMETRY_COL]
        )
        os_road = os_road.rename(columns={definitions.OSRoadCols.ID: definitions.ID_COL})
        os_road = os_road.replace(0, definitions.NA_COL)
        os_road = cleaning_funcs.validate_geometries(os_road)
        os_road = cleaning_funcs.clip_to_boundary(os_road, boundary)
        filter_removed = len_before_filter - len(os_road)
        LOG.debug(
            "OS roads filtered - %s of %s (%.1f percent) rows removed",
            filter_removed,
            len_before_filter,
            (filter_removed / len_before_filter) * 100,
        )
        cleaning_funcs.write_to_file(
            os_road,
            intermediate_path,
        )
        return os_road

    def minor_road_links(
        self,
        raw_input: pathlib.Path,
        boundary: gpd.GeoDataFrame,
        intermediate_path: pathlib.Path,
    ) -> gpd.GeoDataFrame:
        """Read and clean minor road links, then write to file."""
        LOG.info("Loading minor road links")

        minor_roads = gpd.read_file(
            self.os_road.path(raw_input),
            layer=definitions.OSRoadCols.get_layer_name(),
            columns=[definitions.OSRoadCols.ROAD_FUNCTION, definitions.GEOMETRY_COL],
            mask=boundary
        )
        minor_roads = minor_roads[minor_roads[definitions.OSRoadCols.ROAD_FUNCTION].isin(
            definitions.OSRoadCols.get_minor_road_functions()
        )]
        minor_roads = minor_roads.to_crs(definitions.BNG_CRS)
        cleaning_funcs.write_to_file(
            minor_roads,
            intermediate_path,
        )
        return minor_roads


    def noham_road_links(
        self,
        raw_input: pathlib.Path,
        boundary: gpd.GeoDataFrame,
        intermediate_path: pathlib.Path,
        road_id_threshold: int,
    ) -> gpd.GeoDataFrame:
        """Read and clean NoHAM network dataset, then write to file.

        Parameters
        ----------
        raw_input
            Root file path for the inputs.
        boundary
            Boundary of climate change analysis. links outside of boundary will be discarded.
        intermediate_path
            Path to output clean model roads as an intermediate output.
        road_id_threshold
            Threshold Id for nodes on links. Filter out values below threshold.
            This is used to remove zone connectors, this will need to be reviewed
            if adapted to an updated model.

        Returns
        -------
            Noham model links.
        """
        LOG.info("Loading NoHAM road links")

        noham_network = gpd.read_file(
            raw_input / self.noham,
            mask=boundary,
            columns=[definitions.NoHAMRoadCols.LINK_ID],
        )
        len_before_filter = len(noham_network)
        noham_network_clean = noham_network.drop_duplicates(
            subset=[definitions.NoHAMRoadCols.LINK_ID, definitions.GEOMETRY_COL]
        )
        noham_network_clean[["a", "b"]] = (
            noham_network_clean[definitions.NoHAMRoadCols.LINK_ID]
            .str.split("_", expand=True)
            .astype(int)
        )
        # Filter out links with a or b less than 10,000 (zone connectors)
        noham_network_clean = noham_network_clean[
            (noham_network_clean["a"] >= road_id_threshold)
            & (noham_network_clean["b"] >= road_id_threshold)
        ]
        noham_network_clean = noham_network_clean.drop(columns=["a", "b"])
        noham_network_clean = noham_network_clean.rename(
            columns={definitions.NoHAMRoadCols.LINK_ID: definitions.ID_COL}
        )
        noham_network_clean = cleaning_funcs.validate_geometries(noham_network_clean)
        noham_network_clipped = cleaning_funcs.clip_to_boundary(noham_network_clean, boundary)
        noham_network_clipped = noham_network_clipped.reset_index(drop=True)
        filter_removed = len_before_filter - len(noham_network_clipped)
        LOG.debug(
            "NoHAM network filtered - %s of %s (%.1f percent) rows removed",
            filter_removed,
            len_before_filter,
            (filter_removed / len_before_filter) * 100,
        )
        cleaning_funcs.write_to_file(
            noham_network_clipped,
            intermediate_path,
        )
        return noham_network_clipped

    def model_road_links(
        self,
        boundary: gpd.GeoDataFrame,
        intermediate_path: pathlib.Path,
    ) -> gpd.GeoDataFrame:
        """Read and clean transport model road network dataset, then write to file.

        Parameters
        ----------
        boundary
            Boundary of climate change analysis. links outside of boundary will be discarded.
        intermediate_path
            Path to output clean model roads as an intermediate output.

        Returns
        -------
            Model road link data.
        """
        LOG.info("Loading model road links")

        nodes = pd.read_csv(self.model_roads.nodes)
        zone_nodes = nodes.loc[nodes["is_zone"] == 1, "id"]

        links = pd.read_csv(self.model_roads.links)
        links = links.rename(columns={"id": "link_id"})
        links_before_filter = len(links)
        links = links[~links["a_node"].isin(zone_nodes) & ~links["b_node"].isin(zone_nodes)]
        LOG.debug("Removed %s zone connectors.", links_before_filter - len(links))
        links = links.merge(
            nodes.rename(columns={"id": "a_node", "easting": "X1", "northing": "Y1"})[
                ["a_node", "X1", "Y1"]
            ],
            on="a_node",
        )
        links = links.merge(
            nodes.rename(columns={"id": "b_node", "easting": "X2", "northing": "Y2"})[
                ["b_node", "X2", "Y2"]
            ],
            on="b_node",
        )

        shaped_links = gpd.read_file(self.model_roads.shaped_links)
        shaped_links = shaped_links.to_crs(definitions.BNG_CRS)
        if len(shaped_links) != len(links):
            LOG.warning(
                "Number of shaped links (%s) does not match number of links (%s).",
                len(shaped_links),
                len(links),
            )

        coord_cols = ["X1", "Y1", "X2", "Y2"]

        for col in coord_cols:
            links[col] = round(links[col].astype(float), 0)
            shaped_links[col] = round(shaped_links[col].astype(float), 0)

        # Join shaped links to links using coordinates
        # This link key assumes (X1, Y1) -> (X2, Y2)
        # is stored the same direction in both datasets.
        # If the link key was defined differently,
        # there will be NaNs after the merge for unmatched links.
        model_roads = links[["link_id", *coord_cols]].merge(
            shaped_links[[*coord_cols, definitions.GEOMETRY_COL]],
            on=coord_cols,
            how="left",
            validate="one_to_one",
        )

        if model_roads[definitions.GEOMETRY_COL].isna().sum() != 0:
            LOG.warning(
                "Some model roads do not have a matching shaped link. Missing geometries: %s",
                model_roads[definitions.GEOMETRY_COL].isna().sum(),
            )

        model_roads = gpd.GeoDataFrame(
            model_roads.drop(columns=coord_cols),
            geometry=definitions.GEOMETRY_COL,
            crs=definitions.BNG_CRS,
        )

        len_before_filter = len(model_roads)
        model_roads = cleaning_funcs.clip_to_boundary(model_roads, boundary)
        LOG.debug(
            "Model roads filtered - %s of %s (%.1f percent) rows removed",
            len_before_filter - len(model_roads),
            len_before_filter,
            ((len_before_filter - len(model_roads)) / len_before_filter) * 100,
        )

        cleaning_funcs.write_to_file(
            model_roads,
            intermediate_path,
        )
        return model_roads


@dataclasses.dataclass
class RailModelShapeFile:
    """Input definition for the rail model shapefile."""

    path: pydantic.FilePath
    """Path to rail link geospatial file. Expects .shp but other formats may work."""
    a_col: str = "A"
    """Name of A Node column in file."""
    b_col: str = "B"
    """Name of B Node column in file"""
    cost_col: str = "DISTANCE"
    """Name of cost column in file."""

    def load(self, boundary: gpd.GeoDataFrame | None = None) -> gpd.GeoDataFrame:
        """Load the rail model links shapefile.

        Parameters
        ----------
        boundary:
            boundary for climate analysis.
            Links outside of boundary will be discarded.

        Returns
        -------
        Rail model link data.
        """
        LOG.info("Loading rail model links.")
        links = gpd.read_file(self.path, mask=boundary)[
            [self.a_col, self.b_col, self.cost_col, "geometry"]
        ]
        links = links.to_crs(definitions.BNG_CRS).rename(
            columns={
                self.a_col: definitions.ModelRailCols.A_NODE,
                self.b_col: definitions.ModelRailCols.B_NODE,
                self.cost_col: definitions.ModelRailCols.COST,
            }
        )
        return links.set_index(
            [definitions.ModelRailCols.A_NODE, definitions.ModelRailCols.B_NODE]
        )


class Rail(ctk.BaseConfig):
    """Configuration for rail infrastructure data."""

    os_rail_links: definitions.ZipFileEntry
    """Configuration for the rail links zip file entry."""
    model_rail_links: RailModelShapeFile | None = None
    """Model rail link geometry input."""

    def get_rail_links(
        self,
        raw_input: pathlib.Path,
        boundary: gpd.GeoDataFrame,
    ) -> RailLinks:
        """Read and clean rail network data from the OS Transport Network.

        Parameters
        ----------
        raw_input
            path to base input directory.
        boundary
            Analytical boundary, any link outside will be discarded.

        Returns
        -------
            Geospatial rail link data.
        """
        rail_links = gpd.read_file(
            self.os_rail_links.path(raw_input),
            mask=boundary,
            columns=[col.value for col in definitions.OSRailCols],
        )
        len_before_filter = len(rail_links)
        rail_links = rail_links[
            rail_links[definitions.OSRailCols.OPERATIONAL_STATUS]
            == definitions.OSRailOperationalStatus.ACTIVE
        ]
        rail_links = rail_links.drop(columns=definitions.OSRailCols.OPERATIONAL_STATUS)
        rail_links = rail_links[
            rail_links[definitions.OSRailCols.TRACK_REPRESENTATION]
            != definitions.OSRailTrackRepresentation.SIDING
        ]
        rail_links = rail_links[
            ~rail_links[definitions.OSRailCols.DESCRIPTION].isin(
                [
                    definitions.OSRailDescription.PRESERVED,
                    definitions.OSRailDescription.FUNICULAR,
                    definitions.OSRailDescription.MINERAL,
                    definitions.OSRailDescription.STATIC_MUSEUM,
                ]
            )
        ]
        rail_links = rail_links.drop_duplicates(
            subset=[definitions.OSRailCols.ID, definitions.GEOMETRY_COL]
        )
        rail_links[definitions.OSRailCols.get_descriptive_cols()] = rail_links[
            definitions.OSRailCols.get_descriptive_cols()
        ].replace(0, definitions.NA_COL)
        rail_links = rail_links.rename(columns={definitions.OSRailCols.ID: definitions.ID_COL})
        rail_links = cleaning_funcs.validate_geometries(rail_links)
        rail_links = cleaning_funcs.clip_to_boundary(rail_links, boundary)
        filter_removed = len_before_filter - len(rail_links)
        LOG.debug(
            "OS Transport Network Rail links filtered - %s of %s (%.1f percent) rows removed",
            filter_removed,
            len_before_filter,
            (filter_removed / len_before_filter) * 100,
        )

        return RailLinks(rail_links)


class Other(ctk.BaseConfig):
    """Configuration for other infrastructure data.

    Attributes
    ----------
    bus_stops : pathlib.Path
        Path to the bus stops data.
    ncn_sustrans : pathlib.Path
        Path to the NCN Sustrans data.
    mastermap_sites: ZipFileEntry
        Configuration for the MasterMap Sites zip file entry.
    mastermap_paths: ZipFileEntry
        Configuration for the MasterMap Paths zip file entry.
    """

    bus_stops: pathlib.Path
    ncn_sustrans: pathlib.Path
    mastermap_sites: definitions.ZipFileEntry
    mastermap_paths: definitions.ZipFileEntry

    def clean_rural_paths(
        self,
        raw_input: pathlib.Path,
        boundary: gpd.GeoDataFrame,
        intermediate_path: pathlib.Path,
    ) -> gpd.GeoDataFrame:
        """Read, clean and extract rural paths from MasterMap Paths dataset.

        Parameters
        ----------
        raw_input
            Base input path directory
        boundary
            Boundary of analysis area.
        intermediate_path
            Path to store intermediate cleaned data.

        Returns
        -------
        gpd.GeoDataFrame
            Geospatial rural paths data.
        """
        rural_paths = gpd.read_file(
            self.mastermap_paths.path(raw_input),
            layer=definitions.MasterMapPaths.get_layer_name(),
            mask=boundary,
            columns=[
                definitions.MasterMapPaths.LENGTH,
                definitions.MasterMapPaths.PROVENANCE,
                definitions.GEOMETRY_COL
            ]
        )

        rural_paths = rural_paths[rural_paths[definitions.MasterMapPaths.PROVENANCE].isin(
            definitions.MasterMapPaths.get_rural_moorland_path_provenance()
        )]

        cleaning_funcs.write_to_file(
            rural_paths,
            intermediate_path,
        )
        return rural_paths


    def clean_mastermap_sites(
        self, raw_input: pathlib.Path, boundary: gpd.GeoDataFrame
    ) -> TransportSites:
        """Read, clean and prepare mastermap sites data for further filtering.

        Parameters
        ----------
        raw_input
            Base input path directory
        boundary
            Boundary of analysis area.

        Returns
        -------
            Geospatial MasterMap site data.
        """
        mm_sites = gpd.read_file(
            self.mastermap_sites.path(raw_input),
            layer=definitions.MasterMapSiteCols.get_layer_name(),
            mask=boundary,
            columns=[col.value for col in definitions.MasterMapSiteCols],
        )
        len_before_filter = len(mm_sites)
        mm_sites = mm_sites[
            mm_sites[definitions.MasterMapSiteCols.FUNCTION_STATUS]
            == definitions.MasterMapFunctionStatus.OPERATIONAL
        ]
        mm_sites = mm_sites.drop(columns=[definitions.MasterMapSiteCols.FUNCTION_STATUS])
        transport_sites = mm_sites[
            mm_sites[definitions.MasterMapSiteCols.FUNCTION_THEME].isin(
                [
                    definitions.MasterMapFunctionTheme.RAIL_TRANSPORT,
                    definitions.MasterMapFunctionTheme.AIR_TRANSPORT,
                    definitions.MasterMapFunctionTheme.ROAD_TRANSPORT,
                    definitions.MasterMapFunctionTheme.WATER_TRANSPORT,
                ]
            )
        ]
        transport_sites = transport_sites.drop_duplicates(
            subset=[definitions.MasterMapSiteCols.ID, definitions.GEOMETRY_COL]
        )
        transport_sites = transport_sites.rename(
            columns={definitions.MasterMapSiteCols.ID: definitions.ID_COL}
        )
        transport_sites[definitions.MasterMapSiteCols.get_descriptive_cols()] = (
            transport_sites[definitions.MasterMapSiteCols.get_descriptive_cols()].fillna(
                definitions.NA_COL
            )
        )
        transport_sites = cleaning_funcs.validate_geometries(transport_sites)
        filter_removed = len_before_filter - len(transport_sites)
        LOG.debug(
            "OS MasterMap sites filtered - %s of %s (%.1f percent) rows removed",
            filter_removed,
            len_before_filter,
            (filter_removed / len_before_filter) * 100,
        )
        return TransportSites(transport_sites)

    def load_bustops(
        self, raw_input: pathlib.Path, boundary: gpd.GeoDataFrame, output_path: pathlib.Path
    ) -> pd.DataFrame:
        """Load bus stop data from the NapTAN dataset.

        Parameters
        ----------
        raw_input
            Root path for the input data.
        boundary
            Boundary to use for climate analysis. Stops outside boundary are discarded.
        output_path
            Path to store the intermediary output.

        Returns
        -------
            Processed and cleaned bus-stops.
        """
        naptan = pd.read_csv(
            raw_input / self.bus_stops,
            usecols=[col.value for col in definitions.NaPTANCols],
        )
        # TODO (DJ): #33 Some areas of NaPTAN are missing, e.g. Cumbria Combined Authority
        # Investigate alternative dataset with full coverage.
        len_before_filter = len(naptan)
        bus_stops = naptan[naptan[definitions.NaPTANCols.STOP_TYPE] == "BCT"]
        bus_stops = bus_stops[bus_stops[definitions.NaPTANCols.STATUS] == "active"]
        bus_stops = gpd.GeoDataFrame(
            bus_stops.copy(),
            geometry=gpd.points_from_xy(
                bus_stops[definitions.NaPTANCols.LONGITUDE],
                bus_stops[definitions.NaPTANCols.LATITUDE],
            ),
            crs="EPSG:4326",
        )
        bus_stops = bus_stops.to_crs(definitions.BNG_CRS)
        bus_stops = bus_stops.drop(
            columns=[
                definitions.NaPTANCols.STOP_TYPE,
                definitions.NaPTANCols.LONGITUDE,
                definitions.NaPTANCols.LATITUDE,
                definitions.NaPTANCols.STATUS,
            ]
        )
        bus_stops = bus_stops.rename(columns=definitions.NaPTANCols.rename_map())
        bus_stops = cleaning_funcs.clip_to_boundary(bus_stops, boundary)
        if bus_stops.empty:
            LOG.warning(
                "No bus stops in source data within boundary",
            )
        filter_removed = len_before_filter - len(bus_stops)
        LOG.debug(
            "NaPTAN filtered to bus stops - %s of %s (%.1f percent) rows removed",
            filter_removed,
            len_before_filter,
            (filter_removed / len_before_filter) * 100,
        )
        cleaning_funcs.write_to_file(bus_stops, output_path)
        return bus_stops

    def national_cycle_network(
        self, raw_input: pathlib.Path, boundary: gpd.GeoDataFrame, output_path: pathlib.Path
    ) -> gpd.GeoDataFrame:
        """Read and clean National Cycle Network data, then write to file.

        Parameters
        ----------
        raw_input
            Root path for the input data.
        boundary
            Boundary to use for climate analysis. Links outside boundary are discarded.
        output_path
            Path to store the intermediary output.

        Returns
        -------
            Processed and cleaned National Cycle Network.
        """
        ncn = gpd.read_file(
            raw_input / self.ncn_sustrans,
            mask=boundary,
            columns=[col.value for col in definitions.NationalCycleNetworkCols],
        )
        len_before_filter = len(ncn)
        ncn = ncn.drop_duplicates(
            subset=[definitions.NationalCycleNetworkCols.ID, definitions.GEOMETRY_COL]
        )
        ncn_cols_replace = [
            col.value
            for col in definitions.NationalCycleNetworkCols
            if col != definitions.NationalCycleNetworkCols.ID
        ]
        ncn[ncn_cols_replace] = ncn[ncn_cols_replace].replace(0, definitions.NA_COL)
        ncn = ncn.rename(columns=definitions.NationalCycleNetworkCols.rename_map())
        ncn = cleaning_funcs.validate_geometries(ncn)
        ncn = cleaning_funcs.clip_to_boundary(ncn, boundary)
        filter_removed = len_before_filter - len(ncn)
        LOG.debug(
            "National Cycle Network filtered - %s of %s (%.1f percent) rows removed",
            filter_removed,
            len_before_filter,
            (filter_removed / len_before_filter) * 100,
        )
        cleaning_funcs.write_to_file(
            ncn,
            output_path,
        )
        return ncn


def _populate_os_road_structure(
    os_road: gpd.GeoDataFrame, mm_highways: gpd.GeoDataFrame, os_road_lookup: pd.DataFrame
) -> gpd.GeoDataFrame:
    """Populate OS road structure column based on MasterMap Highways data."""
    # Filter to only include bridges (grade separation >= 1 and not tunnels)
    mm_highways = mm_highways[
        (
            (mm_highways[definitions.MasterMapHighwaysCols.START_GRADE_SEPARATION] >= 1)
            | (mm_highways[definitions.MasterMapHighwaysCols.END_GRADE_SEPARATION] >= 1)
        )
        & (
            mm_highways[definitions.MasterMapHighwaysCols.ROAD_STRUCTURE]
            != definitions.OSRoadStructure.TUNNEL
        )
    ]
    mm_highways.loc[:, definitions.MasterMapHighwaysCols.ROAD_STRUCTURE] = (
        definitions.OSRoadStructure.BRIDGE
    )

    bridges_in_mm = len(mm_highways)
    os_road_lookup = os_road_lookup[
        os_road_lookup[definitions.OSRoadLookupCols.MASTERMAP_ID].isin(
            mm_highways[definitions.MasterMapHighwaysCols.ID]
        )
    ]
    LOG.info(
        "Bridges in MasterMap missing from OS Road Lookup: %s",
        bridges_in_mm - os_road_lookup[definitions.OSRoadLookupCols.MASTERMAP_ID].nunique(),
    )
    os_road_lookup = os_road_lookup[
        ~os_road_lookup[definitions.OSRoadLookupCols.OS_OPEN_ROADS_ID].isna()
    ]

    # OS Road Lookup contains duplicates,
    # where one MasterMap ID may map to multiple OS Open Roads IDs.
    mm_highways = (
        mm_highways[
            [
                definitions.MasterMapHighwaysCols.ID,
                definitions.MasterMapHighwaysCols.ROAD_STRUCTURE,
            ]
        ]
        .merge(
            os_road_lookup,
            left_on=definitions.MasterMapHighwaysCols.ID,
            right_on=definitions.OSRoadLookupCols.MASTERMAP_ID,
            how="right",
            validate="one_to_many",
        )
        .drop(
            columns=[
                definitions.OSRoadLookupCols.MASTERMAP_ID,
                definitions.MasterMapHighwaysCols.ID,
            ]
        )
        .drop_duplicates(subset=[definitions.OSRoadLookupCols.OS_OPEN_ROADS_ID])
    )

    return (
        os_road.merge(
            mm_highways,
            left_on=definitions.OSRoadCols.ID,
            right_on=definitions.OSRoadLookupCols.OS_OPEN_ROADS_ID,
            how="left",
            suffixes=("_os", "_mm"),
            validate="one_to_one",
        )
        .assign(
            **{
                definitions.OSRoadCols.ROAD_STRUCTURE: lambda df: df[
                    f"{definitions.OSRoadCols.ROAD_STRUCTURE}_os"
                ].combine_first(df[f"{definitions.OSRoadCols.ROAD_STRUCTURE}_mm"])
            }
        )
        .drop(
            columns=[
                definitions.OSRoadLookupCols.OS_OPEN_ROADS_ID,
                f"{definitions.OSRoadCols.ROAD_STRUCTURE}_os",
                f"{definitions.OSRoadCols.ROAD_STRUCTURE}_mm",
            ]
        )
    )


### RAIL


@dataclasses.dataclass
class RailLinks:
    """Stores and processes rail link data."""

    rail_links: gpd.GeoDataFrame
    """Rail link Geometries"""

    def passenger_rail(self, output_path: pathlib.Path) -> gpd.GeoDataFrame:
        """Retrieve passenger rail link data from link data.

        Parameters
        ----------
        output_path
            Path to output passenger rail intermediary output.

        Returns
        -------
            Passenger rail links.
        """
        len_before_filter = len(self.rail_links)
        passenger_rail = self.rail_links[
            self.rail_links[definitions.OSRailCols.RAILWAY_USE].isin(
                [
                    definitions.OSRailRailwayUse.FREIGHT_AND_PASSENGER,
                    definitions.OSRailRailwayUse.PASSENGER,
                ]
            )
        ]
        passenger_rail = passenger_rail[
            passenger_rail[definitions.OSRailCols.DESCRIPTION].isin(
                [
                    definitions.OSRailDescription.MAIN_LINE,
                    definitions.OSRailDescription.MAIN_LINE_AND_TRAM,
                    definitions.OSRailDescription.MAIN_LINE_AND_RAPID_TRANSPORT_SYSTEM,
                ]
            )
        ]
        filter_removed = len_before_filter - len(passenger_rail)
        LOG.debug(
            "Passenger rail links filtered - %s of %s (%.1f percent) rows removed",
            filter_removed,
            len_before_filter,
            (filter_removed / len_before_filter) * 100,
        )
        cleaning_funcs.write_to_file(passenger_rail, output_path)
        return passenger_rail

    def freight_rail(self, output_path: pathlib.Path) -> gpd.GeoDataFrame:
        """Retrieve freight rail link data from link data.

        Parameters
        ----------
        output_path
            Path to output freight rail intermediary output.

        Returns
        -------
            Freight rail links.
        """
        len_before_filter = len(self.rail_links)
        freight_rail = self.rail_links[
            self.rail_links[definitions.OSRailCols.RAILWAY_USE].isin(
                [
                    definitions.OSRailRailwayUse.FREIGHT_AND_PASSENGER,
                    definitions.OSRailRailwayUse.FREIGHT,
                ]
            )
        ]
        filter_removed = len_before_filter - len(freight_rail)
        LOG.debug(
            "Freight rail links filtered - %s of %s (%.1f percent) rows removed",
            filter_removed,
            len_before_filter,
            (filter_removed / len_before_filter) * 100,
        )
        cleaning_funcs.write_to_file(
            freight_rail,
            output_path,
        )
        return freight_rail

    def tram_network(self, output_path: pathlib.Path) -> gpd.GeoDataFrame:
        """Retrieve tram rail link data from link data.

        Parameters
        ----------
        output_path
            Path to output tram rail intermediary output.

        Returns
        -------
            Tram rail links.
        """
        len_before_filter = len(self.rail_links)
        tram_links = self.rail_links[
            self.rail_links[definitions.OSRailCols.RAILWAY_USE].isin(
                [
                    definitions.OSRailRailwayUse.FREIGHT_AND_PASSENGER,
                    definitions.OSRailRailwayUse.PASSENGER,
                ]
            )
        ]
        tram_links = tram_links[
            tram_links[definitions.OSRailCols.DESCRIPTION].isin(
                [
                    definitions.OSRailDescription.TRAM,
                    definitions.OSRailDescription.MAIN_LINE_AND_TRAM,
                ]
            )
        ]
        filter_removed = len_before_filter - len(tram_links)
        LOG.debug(
            "Tram network links filtered - %s of %s (%.1f percent) rows removed",
            filter_removed,
            len_before_filter,
            (filter_removed / len_before_filter) * 100,
        )
        cleaning_funcs.write_to_file(tram_links, output_path)
        return tram_links

    def rapid_transport_network(self, output_path: pathlib.Path) -> gpd.GeoDataFrame:
        """Filter OS rail links for rapid transport network, then write to file."""
        len_before_filter = len(self.rail_links)
        rapid_transport_links = self.rail_links[
            self.rail_links[definitions.OSRailCols.RAILWAY_USE].isin(
                [
                    definitions.OSRailRailwayUse.FREIGHT_AND_PASSENGER,
                    definitions.OSRailRailwayUse.PASSENGER,
                ]
            )
        ]
        rapid_transport_links = rapid_transport_links[
            rapid_transport_links[definitions.OSRailCols.DESCRIPTION].isin(
                [
                    definitions.OSRailDescription.RAPID_TRANSPORT_SYSTEM,
                    definitions.OSRailDescription.MAIN_LINE_AND_RAPID_TRANSPORT_SYSTEM,
                ]
            )
        ]

        filter_removed = len_before_filter - len(rapid_transport_links)
        LOG.debug(
            "Rapid transport links filtered - %s of %s (%.1f percent) rows removed",
            filter_removed,
            len_before_filter,
            (filter_removed / len_before_filter) * 100,
        )
        cleaning_funcs.write_to_file(
            rapid_transport_links,
            output_path,
        )
        return rapid_transport_links


### OTHER


@dataclasses.dataclass
class TransportSites:
    """Stores and processes OS MasterMap transport site data."""

    transport_sites: gpd.GeoDataFrame
    """Transport site geometries."""

    def airports(self, output_path: pathlib.Path) -> gpd.GeoDataFrame:
        """Filter OS MM Sites for airports and write to file.

        Parameters
        ----------
        output_path
            Intermediate output path for airport data

        Returns
        -------
            MasterMap airport sites.
        """
        len_before_filter = len(self.transport_sites)
        air_transport = self.transport_sites[
            self.transport_sites[definitions.MasterMapSiteCols.FUNCTION_THEME]
            == definitions.MasterMapFunctionTheme.AIR_TRANSPORT
        ]
        airports = air_transport[
            air_transport[definitions.MasterMapSiteCols.FUNCTION]
            == definitions.MasterMapFunction.AIRPORT
        ]
        airports = airports.drop(
            columns=[
                definitions.MasterMapSiteCols.FUNCTION_THEME,
                definitions.MasterMapSiteCols.FUNCTION,
                definitions.MasterMapSiteCols.STAKEHOLDER_1,
                definitions.MasterMapSiteCols.STAKEHOLDER_1_ROLE,
                definitions.MasterMapSiteCols.EXTENT_DEFINITION,
                definitions.MasterMapSiteCols.DISTINCTIVE_NAME_3,
                definitions.MasterMapSiteCols.DISTINCTIVE_NAME_4,
            ]
        )
        filter_removed = len_before_filter - len(airports)
        LOG.debug(
            "Transport sites filtered to airports - %s of %s (%.1f percent) rows removed",
            filter_removed,
            len_before_filter,
            (filter_removed / len_before_filter) * 100,
        )
        cleaning_funcs.write_to_file(airports, output_path)
        return airports

    def train_stations(self, output_path: pathlib.Path) -> gpd.GeoDataFrame:
        """Filter OS MM Sites for train stations and write to file.

        Parameters
        ----------
        output_path
            Intermediate output path for train station data

        Returns
        -------
            OS MasterMap train station data.
        """
        len_before_filter = len(self.transport_sites)
        rail_transport = self.transport_sites[
            self.transport_sites[definitions.MasterMapSiteCols.FUNCTION_THEME]
            == definitions.MasterMapFunctionTheme.RAIL_TRANSPORT
        ]
        train_stations = rail_transport[
            rail_transport[definitions.MasterMapSiteCols.FUNCTION].str.contains(
                definitions.MasterMapFunction.RAILWAY_STATION
            )
        ]
        # Stakeholder names use '+' to join multiple stakeholders,
        # e.g. London Underground + Network Rail,
        # So we want to filter for strings containing 'Network Rail'
        train_stations = train_stations[
            (
                train_stations[definitions.MasterMapSiteCols.STAKEHOLDER_1].str.contains(
                    "Network Rail"
                )
            )
        ]
        train_stations = train_stations.drop(
            columns=[
                definitions.MasterMapSiteCols.FUNCTION_THEME,
                definitions.MasterMapSiteCols.DISTINCTIVE_NAME_3,
                definitions.MasterMapSiteCols.DISTINCTIVE_NAME_4,
                definitions.MasterMapSiteCols.STAKEHOLDER_1_ROLE,
            ]
        )
        filter_removed = len_before_filter - len(train_stations)
        LOG.debug(
            "Train stations filtered - %s of %s (%.1f percent) rows removed",
            filter_removed,
            len_before_filter,
            (filter_removed / len_before_filter) * 100,
        )
        cleaning_funcs.write_to_file(
            train_stations,
            output_path,
        )

        return train_stations

    def tram_stations(self, output_path: pathlib.Path) -> gpd.GeoDataFrame:
        """Filter OS MM Sites for tram stations and write to file.

        Parameters
        ----------
        output_path
            Intermediate output path for tram station data

        Returns
        -------
            OS MM Tram station data.
        """
        len_before_filter = len(self.transport_sites)
        rail_transport = self.transport_sites[
            self.transport_sites[definitions.MasterMapSiteCols.FUNCTION_THEME]
            == definitions.MasterMapFunctionTheme.RAIL_TRANSPORT
        ]
        tram_stations = rail_transport[
            rail_transport[definitions.MasterMapSiteCols.FUNCTION].str.contains(
                definitions.MasterMapFunction.TRAM_STATION
            )
        ]
        tram_stations = tram_stations.drop(
            columns=[
                definitions.MasterMapSiteCols.FUNCTION_THEME,
                definitions.MasterMapSiteCols.DISTINCTIVE_NAME_3,
                definitions.MasterMapSiteCols.DISTINCTIVE_NAME_4,
                definitions.MasterMapSiteCols.STAKEHOLDER_1_ROLE,
            ]
        )
        filter_removed = len_before_filter - len(tram_stations)
        LOG.debug(
            "Tram stations filtered - %s of %s (%.1f percent) rows removed",
            filter_removed,
            len_before_filter,
            (filter_removed / len_before_filter) * 100,
        )
        cleaning_funcs.write_to_file(tram_stations, output_path)
        return tram_stations

    def rapid_transport_stations(
        self,
        output_path: pd.DataFrame,
        rapid_transport_stakeholders: list[str],
    ) -> gpd.GeoDataFrame:
        """Filter OS MM Sites for rapid transport stations and write to file.

        Parameters
        ----------
        output_path
            Intermediate output path for rapid transport station data
        rapid_transport_stakeholders
            Stakeholders to filter for.

        Returns
        -------
            OS MM rapid transport station
        """
        len_before_filter = len(self.transport_sites)
        rail_transport = self.transport_sites[
            self.transport_sites[definitions.MasterMapSiteCols.FUNCTION_THEME]
            == definitions.MasterMapFunctionTheme.RAIL_TRANSPORT
        ]
        rapid_transport_stations = rail_transport[
            rail_transport[definitions.MasterMapSiteCols.STAKEHOLDER_1].str.contains(
                "|".join(rapid_transport_stakeholders)
            )
        ]
        rapid_transport_stations = rapid_transport_stations.drop(
            columns=[
                definitions.MasterMapSiteCols.FUNCTION_THEME,
                definitions.MasterMapSiteCols.DISTINCTIVE_NAME_3,
                definitions.MasterMapSiteCols.DISTINCTIVE_NAME_4,
                definitions.MasterMapSiteCols.STAKEHOLDER_1_ROLE,
            ]
        )
        filter_removed = len_before_filter - len(rapid_transport_stations)
        LOG.debug(
            "Rapid transport stations filtered - %s of %s (%.1f percent) rows removed",
            filter_removed,
            len_before_filter,
            (filter_removed / len_before_filter) * 100,
        )
        cleaning_funcs.write_to_file(
            rapid_transport_stations,
            output_path,
        )
        return rapid_transport_stations

    def ferry_terminals(self, output_path: pathlib.Path) -> gpd.GeoDataFrame:
        """Filter OS MM Sites for ferry terminals and write to file.

        Parameters
        ----------
        output_path
            Intermediate output path for ferry terminal data

        Returns
        -------
            OS MM ferry terminals.
        """
        len_before_filter = len(self.transport_sites)
        water_transport = self.transport_sites[
            self.transport_sites[definitions.MasterMapSiteCols.FUNCTION_THEME]
            == definitions.MasterMapFunctionTheme.WATER_TRANSPORT
        ]
        ferry_terminals = water_transport[
            water_transport[definitions.MasterMapSiteCols.FUNCTION].str.contains(
                definitions.MasterMapFunction.FERRY_TERMINAL
            )
        ]
        ferry_terminals = ferry_terminals.drop(
            columns=[
                definitions.MasterMapSiteCols.FUNCTION_THEME,
                definitions.MasterMapSiteCols.DISTINCTIVE_NAME_3,
                definitions.MasterMapSiteCols.DISTINCTIVE_NAME_4,
                definitions.MasterMapSiteCols.STAKEHOLDER_1_ROLE,
            ]
        )
        filter_removed = len_before_filter - len(water_transport)
        LOG.debug(
            "Ferry terminals filtered - %s of %s (%.1f percent) rows removed",
            filter_removed,
            len_before_filter,
            (filter_removed / len_before_filter) * 100,
        )
        cleaning_funcs.write_to_file(
            ferry_terminals,
            output_path,
        )
        return ferry_terminals

    def bus_coach_stations(self, output_path: pathlib.Path) -> gpd.GeoDataFrame:
        """Filter OS MM Sites for bus and coach stations and write to file.

        Parameters
        ----------
        output_path
            Intermediate output path for bus and coach stations data.

        Returns
        -------
            OS MM bus and coach stations.
        """
        len_before_filter = len(self.transport_sites)
        road_transport = self.transport_sites[
            self.transport_sites[definitions.MasterMapSiteCols.FUNCTION_THEME]
            == definitions.MasterMapFunctionTheme.ROAD_TRANSPORT
        ]
        bus_coach_stations = road_transport[
            road_transport[definitions.MasterMapSiteCols.FUNCTION].str.contains(
                "|".join(
                    [
                        definitions.MasterMapFunction.BUS_STATION,
                        definitions.MasterMapFunction.COACH_STATION,
                    ]
                )
            )
        ]
        bus_coach_stations = bus_coach_stations.drop(
            columns=[
                definitions.MasterMapSiteCols.FUNCTION_THEME,
                definitions.MasterMapSiteCols.DISTINCTIVE_NAME_3,
                definitions.MasterMapSiteCols.DISTINCTIVE_NAME_4,
                definitions.MasterMapSiteCols.STAKEHOLDER_1_ROLE,
            ]
        )
        filter_removed = len_before_filter - len(bus_coach_stations)
        LOG.debug(
            "Bus and coach stations filtered - %s of %s (%.1f percent) rows removed",
            filter_removed,
            len_before_filter,
            (filter_removed / len_before_filter) * 100,
        )
        cleaning_funcs.write_to_file(
            bus_coach_stations,
            output_path,
        )
        return bus_coach_stations
