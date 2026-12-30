"""Module for setting up the model configuration."""

import logging
import pathlib
from typing import ClassVar, Self, cast

import caf.toolkit as ctk
import geopandas as gpd
import pydantic

from caf.cvt import definitions
from caf.cvt import infrastructure as infrastructure_
from caf.cvt.definitions import (
    AssetTypes,
    ExtremeWeatherSubHazards,
    FloodingSubHazards,
    GroundStabilitySubHazards,
    MainHazards,
    OSRailStructure,
    OSRoadStructure,
    RiskColumn,
    Scenarios,
)

LOG = logging.getLogger(__name__)
### CONFIG SET UP


# -------------------------
# CATEGORY CONFIG CLASSES
# -------------------------


class PathConfig(ctk.BaseConfig):
    """Configuration for model paths.

    Paths are declared in one registry to avoid a very large number of individual
    properties while keeping the existing public attribute names.
    """

    root: pydantic.DirectoryPath
    raw_input: pydantic.DirectoryPath

    _resolved_paths: dict[str, pathlib.Path] = pydantic.PrivateAttr(default_factory=dict)
    # Keys of PATH SPECS are the attribute names used to access the resolved paths.
    # The tuple values in PATH SPECS are of the form (parent_attr, sub_path, is_dir)
    _PATH_SPECS: ClassVar[dict[str, tuple[str, str, bool]]] = {
        "model_input": ("root", "model input", True),
        "model_interim_output": ("root", "model interim outputs", True),
        "model_output": ("root", "model outputs", True),
        "log": ("root", "logging", True),
        "audit": ("root", "audit", True),
        "infrastructure_model_input": ("model_input", "Infrastructure", True),
        "hazards_model_input": ("model_input", "Hazards", True),
        "demand_model_input": ("model_input", "Demand", True),
        "road_model_input": ("infrastructure_model_input", "Road", True),
        "rail_model_input": ("infrastructure_model_input", "Rail", True),
        "other_model_input": ("infrastructure_model_input", "Other", True),
        "bespoke_model_input": ("model_input", "Bespoke", True),
        "os_road_model_input": ("road_model_input", "os_road.gpkg", False),
        "noham_road_model_input": ("road_model_input", "noham_2023.gpkg", False),
        "model_roads_model_input": ("road_model_input", "model_roads.gpkg", False),
        "passenger_rail_model_input": ("rail_model_input", "passenger_rail_links.gpkg", False),
        "freight_rail_model_input": ("rail_model_input", "freight_rail_links.gpkg", False),
        "airports_model_input": ("other_model_input", "airports.gpkg", False),
        "bus_stops_model_input": ("other_model_input", "bus_stops.gpkg", False),
        "train_stations_model_input": ("other_model_input", "train_stations.gpkg", False),
        "tram_stations_model_input": ("other_model_input", "tram_stations.gpkg", False),
        "rapid_transport_stations_model_input": (
            "other_model_input",
            "rapid_transport_stations.gpkg",
            False,
        ),
        "ferry_terminals_model_input": ("other_model_input", "ferry_terminals.gpkg", False),
        "bus_coach_stations_model_input": (
            "other_model_input",
            "bus_coach_stations.gpkg",
            False,
        ),
        "tram_network_model_input": ("other_model_input", "tram_network.gpkg", False),
        "rapid_transport_network_model_input": (
            "other_model_input",
            "rapid_transport_network.gpkg",
            False,
        ),
        "national_cycle_network_model_input": (
            "other_model_input",
            "national_cycle_network.gpkg",
            False,
        ),
        "nexus_metro_stations_model_input": (
            "bespoke_model_input",
            "nexus_metro_stations.gpkg",
            False,
        ),
        "hazard_model_input": ("model_input", "Hazards", True),
        "extreme_weather_model_input": ("hazard_model_input", "Extreme Weather", True),
        "flooding_model_input": ("hazard_model_input", "Flooding", True),
        "ground_stability_model_input": ("hazard_model_input", "Ground Stability", True),
        "coastal_erosion_model_input": ("hazard_model_input", "Coastal Erosion", True),
        "groundwater_flooding_model_input": (
            "flooding_model_input",
            "groundwater.gpkg",
            False,
        ),
        "freight_demand_model_input": (
            "demand_model_input",
            "freight_network_demand.gpkg",
            False,
        ),
        "noham_demand_model_input": ("demand_model_input", "noham_network_demand.gpkg", False),
        "model_roads_demand_model_input": (
            "demand_model_input",
            "model_roads_demand.gpkg",
            False,
        ),
        "nexus_metro_demand_model_input": (
            "demand_model_input",
            "nexus_metro_demand.gpkg",
            False,
        ),
        "extreme_weather_index_model_interim_output": (
            "model_interim_output",
            "extreme_weather_index.gpkg",
            False,
        ),
        "extreme_heat_index_model_interim_output": (
            "model_interim_output",
            "extreme_heat_index.gpkg",
            False,
        ),
        "cold_weather_index_model_interim_output": (
            "model_interim_output",
            "cold_weather_index.gpkg",
            False,
        ),
        "drought_index_model_interim_output": (
            "model_interim_output",
            "drought_index.gpkg",
            False,
        ),
        "storm_index_model_interim_output": (
            "model_interim_output",
            "storm_index.gpkg",
            False,
        ),
        "wildfire_index_model_interim_output": (
            "model_interim_output",
            "wildfire_index.gpkg",
            False,
        ),
        "fire_weather_index_model_interim_output": (
            "model_interim_output",
            "fire_weather_index.gpkg",
            False,
        ),
        "minor_roads_model_interim_output": (
            "model_interim_output",
            "minor_roads.gpkg",
            False,
        ),
        "mm_paths_model_interim_output": (
            "model_interim_output",
            "mm_paths.gpkg",
            False,
        ),
        "imd_model_interim_output": (
            "model_interim_output",
            "imd_bottom_30.gpkg",
            False,
        ),
        "flooding_risk_vector_overlay_model_interim_output": (
            "model_interim_output",
            "flooding_risk_vector_overlay.gpkg",
            False,
        ),
        "flooding_risk_vector_model_interim_output": (
            "model_interim_output",
            "flooding_risk_vector.gpkg",
            False,
        ),
        "flooding_risk_raster_model_interim_output": (
            "model_interim_output",
            "flooding_risk_raster.tif",
            False,
        ),
        "ground_stability_risk_model_interim_output": (
            "model_interim_output",
            "ground_stability_risk.gpkg",
            False,
        ),
        "coastal_erosion_risk_model_interim_output": (
            "model_interim_output",
            "coastal_erosion_risk.gpkg",
            False,
        ),
        "road_model_output": ("model_output", "Road", True),
        "rail_model_output": ("model_output", "Rail", True),
        "other_model_output": ("model_output", "Other", True),
        "os_road_model_output": ("road_model_output", "OS Road", True),
        "noham_model_output": ("road_model_output", "NoHAM", True),
        "model_roads_model_output": ("road_model_output", "Model Roads", True),
        "passenger_rail_model_output": ("rail_model_output", "Passenger Rail", True),
        "freight_rail_model_output": ("rail_model_output", "Freight Rail", True),
        "train_stations_model_output": ("other_model_output", "Train Stations", True),
        "airports_model_output": ("other_model_output", "Airports", True),
        "bus_coach_stations_model_output": (
            "other_model_output",
            "Bus and Coach Stations",
            True,
        ),
        "bus_stops_model_output": ("other_model_output", "Bus Stops", True),
        "tram_stations_model_output": ("other_model_output", "Tram Stations", True),
        "rapid_transport_stations_model_output": (
            "other_model_output",
            "Rapid Transport Stations",
            True,
        ),
        "ferry_terminals_model_output": ("other_model_output", "Ferry Terminals", True),
        "national_cycle_network_model_output": (
            "other_model_output",
            "National Cycle Network",
            True,
        ),
        "tram_network_model_output": ("other_model_output", "Tram Network", True),
        "rapid_transport_network_model_output": (
            "other_model_output",
            "Rapid Transport Network",
            True,
        ),
        "nexus_metro_links_model_output": ("other_model_output", "Nexus Metro Links", True),
        "nexus_metro_stations_model_output": (
            "other_model_output",
            "Nexus Metro Stations",
            True,
        ),
        "functional_rules_audit": ("audit", "Functional Rules", True),
        "layering_audit": ("audit", "Layering", True),
        "summary_audit": ("audit", "Summary", True),
        "extreme_weather_audit": ("functional_rules_audit", "Extreme Weather", True),
        "flooding_audit": ("functional_rules_audit", "Flooding", True),
        "ground_stability_audit": ("functional_rules_audit", "Ground Stability", True),
        "coastal_erosion_audit": ("functional_rules_audit", "Coastal Erosion", True),
        "extreme_heat_audit": ("extreme_weather_audit", "Extreme Heat Likelihood Index", True),
        "cold_weather_audit": ("extreme_weather_audit", "Cold Weather Likelihood Index", True),
        "storm_audit": ("extreme_weather_audit", "Storm Likelihood Index", True),
        "drought_audit": ("extreme_weather_audit", "Drought Likelihood Index", True),
        "wildfire_audit": ("extreme_weather_audit", "Wildfire Likelihood Index", True),
        "extreme_weather_index_audit": (
            "extreme_weather_audit",
            "Extreme Weather Likelihood Index",
            True,
        ),
        "road_layering_audit": ("layering_audit", "Road", True),
        "rail_layering_audit": ("layering_audit", "Rail", True),
        "other_layering_audit": ("layering_audit", "Other", True),
        "bespoke_layering_audit": ("layering_audit", "Bespoke", True),
        "os_road_layering_audit": ("road_layering_audit", "OS Roads", True),
        "noham_layering_audit": ("road_layering_audit", "NoHAM", True),
        "model_roads_layering_audit": ("road_layering_audit", "Model Roads", True),
        "passenger_rail_layering_audit": ("rail_layering_audit", "Passenger Rail", True),
        "freight_rail_layering_audit": ("rail_layering_audit", "Freight Rail", True),
        "train_stations_layering_audit": ("other_layering_audit", "Train Stations", True),
        "airports_layering_audit": ("other_layering_audit", "Airports", True),
        "bus_coach_stations_layering_audit": (
            "other_layering_audit",
            "Bus and Coach Stations",
            True,
        ),
        "bus_stops_layering_audit": ("other_layering_audit", "Bus Stops", True),
        "tram_stations_layering_audit": ("other_layering_audit", "Tram Stations", True),
        "rapid_transport_stations_layering_audit": (
            "other_layering_audit",
            "Rapid Transport Stations",
            True,
        ),
        "ferry_terminals_layering_audit": ("other_layering_audit", "Ferry Terminals", True),
        "national_cycle_network_layering_audit": (
            "other_layering_audit",
            "National Cycle Network",
            True,
        ),
        "tram_network_layering_audit": ("other_layering_audit", "Tram Network", True),
        "rapid_transport_network_layering_audit": (
            "other_layering_audit",
            "Rapid Transport Network",
            True,
        ),
        "nexus_metro_links_layering_audit": (
            "bespoke_layering_audit",
            "Nexus Metro Links",
            True,
        ),
        "nexus_metro_stations_layering_audit": (
            "bespoke_layering_audit",
            "Nexus Metro Stations",
            True,
        ),
        "road_summary_audit": ("summary_audit", "Road", True),
        "rail_summary_audit": ("summary_audit", "Rail", True),
        "other_summary_audit": ("summary_audit", "Other", True),
        "bespoke_summary_audit": ("summary_audit", "Bespoke", True),
        "os_road_summary_audit": ("road_summary_audit", "OS Roads", True),
        "noham_summary_audit": ("road_summary_audit", "NoHAM", True),
        "model_road_summary_audit": ("road_summary_audit", "Model Roads", True),
        "passenger_rail_summary_audit": ("rail_summary_audit", "Passenger Rail", True),
        "freight_rail_summary_audit": ("rail_summary_audit", "Freight Rail", True),
        "national_cycle_network_summary_audit": (
            "other_summary_audit",
            "National Cycle Network",
            True,
        ),
        "tram_network_summary_audit": ("other_summary_audit", "Tram Network", True),
        "rapid_transport_network_summary_audit": (
            "other_summary_audit",
            "Rapid Transport Network",
            True,
        ),
        "nexus_metro_links_summary_audit": (
            "bespoke_summary_audit",
            "Nexus Metro Links",
            True,
        ),
    }

    def __getattr__(self, name: str) -> pathlib.Path:
        """Resolve configured path attributes lazily."""
        if name.startswith("_"):
            raise AttributeError(f"{type(self).__name__!s} has no attribute {name!r}")
        if name not in self._PATH_SPECS:
            raise AttributeError(f"{type(self).__name__!s} has no attribute {name!r}")
        return self._resolve_path(name)

    def _resolve_path(self, name: str) -> pathlib.Path:
        private_attrs = object.__getattribute__(self, "__pydantic_private__")
        if private_attrs is None or "_resolved_paths" not in private_attrs:
            raise AttributeError(f"{type(self).__name__!s} has no attribute '_resolved_paths'")
        resolved_paths = cast("dict[str, pathlib.Path]", private_attrs["_resolved_paths"])
        if name in resolved_paths:
            return resolved_paths[name]

        parent_name, suffix, is_directory = self._PATH_SPECS[name]
        parent = getattr(self, parent_name)
        path = parent / suffix

        if is_directory:
            path.mkdir(parents=True, exist_ok=True)

        resolved_paths[name] = path
        return path

    def __dir__(self) -> list[str]:
        """Include dynamically resolved path names in dir()."""
        return sorted({*super().__dir__(), *self._PATH_SPECS})

    def flooding_type_scenario_model_input(
        self, flooding_type: FloodingSubHazards, scenario: Scenarios
    ) -> pathlib.Path:
        """Return flooding model input path based on flooding type and scenario."""
        return self.flooding_model_input / f"{flooding_type}_{scenario}.gpkg"

    def flooding_tile_grid_model_interim_output(self, tile_size: int) -> pathlib.Path:
        """Return the path to the flooding tile grid model interim output."""
        return self.model_interim_output / f"flooding_tiles_{tile_size}m.gpkg"

    def geosure_model_input(
        self, geohazard: GroundStabilitySubHazards | None
    ) -> pathlib.Path:
        """Return GeoSure model input path based on the geohazard."""
        if geohazard is not None:
            return self.ground_stability_model_input / f"{geohazard}.gpkg"
        return self.ground_stability_model_input / "geosure.gpkg"

    def national_coastal_erosion_risk_mapping_model_input(self, year: str) -> pathlib.Path:
        """Return national coastal erosion risk mapping model input path."""
        return (
            self.coastal_erosion_model_input
            / f"national_coastal_erosion_risk_mapping_smp_{year}_70CC.gpkg"
        )

    def chess_scape_model_input(self, variable: str, scenario: str) -> pathlib.Path:
        """Return CHESS-SCAPE model input path based on variable and scenario."""
        return self.extreme_weather_model_input / f"{variable}_{scenario}.nc"


class Geographic(ctk.BaseConfig):
    """Configuration for geographic raw input data.

    Attributes
    ----------
    stb_path : pathlib.Path
        Path to the boundary file of all STBs.
    ca_path : pathlib.Path
        Path to the boundary file of all CAs.
    boundary_path : pathlib.Path | None = None
        Path to the specific boundary file of the region which the model is running for.
    lsoa : pathlib.Path
        Path to the LSOA boundary file.
    """

    stb_path: pathlib.Path
    ca_path: pathlib.Path
    boundary_path: pydantic.FilePath | None = None
    lsoa: pathlib.Path

    # Empty yaml values are loaded as strings, so need to convert to None
    @pydantic.field_validator("boundary_path", mode="before")
    @classmethod
    def _empty_to_none(
        cls, v: str | pydantic.FilePath | None
    ) -> str | pydantic.FilePath | None:
        if v == "":
            return None
        return v


class WeatherGenerator(ctk.BaseConfig):
    """Configuration for the weather generator outputs.

    Attributes
    ----------
    hourly_rainfall : pathlib.Path
        Path to the hourly rainfall data.
    """

    hourly_rainfall: pathlib.Path



class PremiumGeoSureEntry(ctk.BaseConfig):
    """Configuration for the premium GeoSure data.

    Attributes
    ----------
    collapsible_deposits : pathlib.Path
        Configuration for collapsible deposits shapefile.
    compressible_ground : pathlib.Path
        Configuration for compressible ground shapefile.
    landslides : pathlib.Path
        Configuration for landslides shapefile.
    running_sands : pathlib.Path
        Configuration for running sands shapefile.
    shrink_swell : pathlib.Path
        Configuration for shrink swell shapefile.
    soluble_rocks : pathlib.Path
        Configuration for soluble rocks shapefile.
    """

    collapsible_deposits: pathlib.Path
    compressible_ground: pathlib.Path
    landslides: pathlib.Path
    running_sands: pathlib.Path
    shrink_swell: pathlib.Path
    soluble_rocks: pathlib.Path


class GeoSureEntry(ctk.BaseConfig):
    """Configuration for GeoSure data.

    Attributes
    ----------
    open: ZipFileEntry
       Configuration for the open GeoSure zip file entry.
    premium: PremiumGeoSureEntry
       Configuration for the premium GeoSure entry.
    """

    open: definitions.ZipFileEntry
    premium: PremiumGeoSureEntry


class GroundStability(ctk.BaseConfig):
    """Configuration for ground stability data.

    Attributes
    ----------
    geosure : GeoSure
        Configuration for GeoSure data.
    """

    geosure: GeoSureEntry


class Flooding(ctk.BaseConfig):
    """Configuration for flooding data.

    Attributes
    ----------
    rivers_sea : pathlib.Path
        Path to the rivers and sea flooding data.
    surface_water : pathlib.Path
        Path to the surface water flooding data.
    groundwater : pathlib.Path
        Path to the groundwater flooding data, if available.
    """

    rivers_sea: pathlib.Path
    surface_water: pathlib.Path
    groundwater: pathlib.Path | None = None

    # Empty yaml values are loaded as strings, so need to convert to None
    @pydantic.field_validator("groundwater", mode="before")
    @classmethod
    def _empty_to_none(cls, v: str) -> str | None:
        if v == "":
            return None
        return v


class HazardsConfig(ctk.BaseConfig):
    """Configuration for hazard data.

    Attributes
    ----------
    coastal_erosion : ZipFileEntry
        Configuration for coastal erosion zip file entry.
    flooding : Flooding
        Configuration for flooding data.
    ground_stability : GroundStability
        Configuration for ground stability data.
    """

    coastal_erosion: definitions.ZipFileEntry
    flooding: Flooding
    ground_stability: GroundStability


class ModelRoadFlowsEntry(ctk.BaseConfig):
    """Configuration for the transport model road flows data.

    Attributes
    ----------
    link_flows: pathlib.Path
        Path to the link flows CSV file.
    ufs: pathlib.Path
        Path to the UFS CSV file.
    annualisation_factors: pathlib.Path
        Path to the annualisation factors CSV file.
    """

    link_flows: pathlib.Path
    ufs: pathlib.Path
    annualisation_factors: pathlib.Path


class DemandConfig(ctk.BaseConfig):
    """Configuration for demand data.

    Attributes
    ----------
    freight_demand : pathlib.Path
        Path to the freight demand data.
    noham_demand : pathlib.Path
        Path to the NoHAM demand data.
    noham_years: dict[str, int]
        Dictionary of years for NoHAM demand scenarios.
    model_road_flows : ModelRoadFlowsEntry
        Configuration for the transport model road flows data.
    nexus: dict[str, pathlib.Path]
        Dictionary of paths for nexus demand data.
    """

    freight_demand: pathlib.Path
    noham_demand: pathlib.Path
    noham_years: dict[str, int]
    model_road_flows: ModelRoadFlowsEntry
    nexus: dict[str, pathlib.Path]


class Socioeconomic(ctk.BaseConfig):
    """Configuration for socioeconomic data.

    Attributes
    ----------
    imd : definitions.ZipFileEntry
        Configuration for the Indices of Multiple Deprivation zip file entry.
    """

    imd: definitions.ZipFileEntry


class Environmental(ctk.BaseConfig):
    """Configuration for environmental data.

    Attributes
    ----------
    land_cover : definitions.ZipFileEntry
        Configuration for the land cover zip file entry.
    """

    land_cover: definitions.ZipFileEntry


class IncidentWeightConfig(ctk.BaseConfig):
    """Configuration for asset hazard weighting incident weights.

    Attributes
    ----------
    incident_share : float
        Weight applied to incident share.
    minutes_share : float
        Weight applied to minutes share.
    cost_share : float
        Weight applied to cost share.
    """

    incident_share: float
    minutes_share: float
    cost_share: float


class AssetHazardWeightingConfig(ctk.BaseConfig):
    """Configuration for asset hazard weighting workflow.

    Attributes
    ----------
    nwr_eastern_path : pathlib.Path
        Path to Network Rail Eastern weather data CSV.
    nwr_northwest_path : pathlib.Path
        Path to Network Rail North West weather data CSV.
    output_path : pathlib.Path
        Output directory for asset hazard weighting results.
    incident_weights : IncidentWeightConfig
        Weights used to calculate rail hazard consequences.
    """

    nwr_eastern_path: pathlib.Path
    nwr_northwest_path: pathlib.Path
    output_path: pathlib.Path
    incident_weights: IncidentWeightConfig


class SwitchConfig(ctk.BaseConfig):
    """Configuration for model switches.

    Attributes
    ----------
    run_data_cleaning : bool
        Whether to run data cleaning.
    run_functional_rules : bool
        Whether to run functional rules.
    run_layering : bool
        Whether to run layering.
    all_roads : bool
        Whether to include all roads in the analysis.
    noham_roads : bool
        Whether to include NoHAM roads in the analysis.
    model_roads : bool
        Whether to include transport model roads in the analysis.
    passenger_rail : bool
        Whether to include passenger rail in the analysis.
    freight_rail : bool
        Whether to include freight rail in the analysis.
    airports : bool
        Whether to include airports in the analysis.
    bus_stops : bool
        Whether to include bus stops in the analysis.
    national_cycle_network : bool
        Whether to include the national cycle network in the analysis.
    train_stations : bool
        Whether to include train stations in the analysis.
    tram_stations : bool
        Whether to include tram stations in the analysis.
    rapid_transport_stations : bool
        Whether to include rapid transport stations in the analysis.
    ferry_terminals : bool
        Whether to include ferry terminals in the analysis.
    bus_coach_stations : bool
        Whether to include bus coach stations in the analysis.
    tram_network : bool
        Whether to include the tram network in the analysis.
    rapid_transport_network : bool
        Whether to include the rapid transport network in the analysis.
    bespoke: bool
        Whether to include bespoke infrastructure data in the analysis.
    extreme_weather : bool
        Whether to include extreme weather hazards in the analysis.
    flooding : bool
        Whether to include flooding hazards in the analysis.
    ground_stability : bool
        Whether to include ground stability hazards in the analysis.
    coastal_erosion : bool
        Whether to include coastal erosion hazards in the analysis.
    compute_flooding_overlay: bool
        Whether to compute the direct flooding overlay.
    flooding_index_raster: bool
        Whether to use the flooding index raster in the analysis.
    ground_stability_premium: bool
        Whether to use the premium version of the ground stability data in the analysis.
    """

    run_data_cleaning: bool
    run_functional_rules: bool
    run_layering: bool

    all_roads: bool
    noham_roads: bool
    model_roads: bool
    passenger_rail: bool
    freight_rail: bool
    airports: bool
    bus_stops: bool
    national_cycle_network: bool
    train_stations: bool
    tram_stations: bool
    rapid_transport_stations: bool
    ferry_terminals: bool
    bus_coach_stations: bool
    tram_network: bool
    rapid_transport_network: bool

    bespoke: bool

    extreme_weather: bool
    flooding: bool
    ground_stability: bool
    coastal_erosion: bool

    compute_flooding_overlay: bool = False
    flooding_index_raster: bool = False
    ground_stability_premium: bool = False

    @pydantic.model_validator(mode="after")
    def _check(self) -> Self:
        if not any([self.run_data_cleaning, self.run_functional_rules, self.run_layering]):
            raise ValueError(
                "At least one of 'run_data_cleaning', 'run_functional_rules' "
                "or 'run_layering' must be True."
            )

        if not any(
            [
                self.all_roads,
                self.noham_roads,
                self.model_roads,
                self.passenger_rail,
                self.freight_rail,
                self.airports,
                self.bus_stops,
                self.national_cycle_network,
                self.train_stations,
                self.tram_stations,
                self.rapid_transport_stations,
                self.ferry_terminals,
                self.bus_coach_stations,
                self.tram_network,
                self.rapid_transport_network,
                self.bespoke,
            ]
        ):
            raise ValueError("At least one infrastructure switch must be True.")

        if not any(
            [self.extreme_weather, self.flooding, self.ground_stability, self.coastal_erosion]
        ):
            raise ValueError("At least one hazard switch must be True.")

        return self


class ChessScapeConfig(ctk.BaseConfig):
    """Configuration for CHESS-SCAPE parameters.

    Attributes
    ----------
    token : str | None = None
        Pre-generated CEDA API token, if available.
    token_expiry : str | None = None
        Expiry date of the pre-generated CEDA API token.
    token_url : str
        URL to obtain the CEDA API token.
    username : str
        Username for CEDA API authentication.
    password : str
        Password for CEDA API authentication.
    max_access_retries : int
        Maximum number of retries for accessing a CHESS-SCAPE dataset.
    sentinel : float
        Sentinel value used in CHESS-SCAPE datasets.
    variables : list[str]
        List of CHESS-SCAPE climate variables to process.
    """

    token: str | None = None
    token_expiry: str | None = None
    token_url: str
    username: str
    password: str
    max_access_retries: int
    sentinel: float
    variables: list[str]

    # Empty yaml values are loaded as strings, so need to convert to None
    @pydantic.field_validator("token", "token_expiry", mode="before")
    @classmethod
    def _empty_to_none(cls, v: str) -> str | None:
        if v == "":
            return None
        return v

class ParameterConfig(ctk.BaseConfig):
    """Configuration for model parameters.

    Attributes
    ----------
    stb : str | None = None
        Name of Sub-National Transport Body to run the tool for (this must exactly match the
        name in the boundary data). Should be empty if running for a CA rather than STB.
    ca : str | None = None
        Name of Combined Authority to run the tool for (this must exactly match the name in the
        boundary data). Should be empty if running for a STB rather than CA.
    user_classes : RoadUserClassConfig
        User class labels for NoHAM and model roads demand processing.
    noham_road_id_threshold : int
        Threshold for NoHAM road IDs.
    score_min : float
        Minimum score for risk calculation.
    score_max : float
        Maximum score for risk calculation.
    chess_scape : ChessScapeConfig
        Configuration for CHESS-SCAPE climate data.
    """

    class RoadUserClassConfig(ctk.BaseConfig):
        """Configuration for road model user classes."""

        # Using pydantic.Field means every config instance gets it's own default list
        # rather than sharing a mutable default across all instances.
        noham: list[str] = pydantic.Field(
            default_factory=lambda: ["uc1", "uc2", "uc3", "uc4", "uc5"]
        )
        model_roads: list[str] = pydantic.Field(
            default_factory=lambda: ["uc1", "uc2", "uc3", "uc4", "uc5", "uc6", "uc7"]
        )

        @staticmethod
        def _normalise_user_class(user_class: str | int) -> str:
            value = str(user_class).strip().lower()
            if value.startswith("uc"):
                suffix = value[2:]
            else:
                suffix = value

            if not suffix.isdigit():
                raise ValueError(
                    f"Invalid user class '{user_class}'. Use values like 'uc1', 'uc2'."
                )
            return f"uc{int(suffix)}"

        @pydantic.field_validator("noham", "model_roads", mode="before")
        @classmethod
        def _validate_user_classes(cls, value: list[str | int]) -> list[str]:
            if not isinstance(value, list) or len(value) == 0:
                raise ValueError("User class lists must be non-empty lists.")

            normalised = [cls._normalise_user_class(v) for v in value]
            if len(set(normalised)) != len(normalised):
                raise ValueError("User class lists must not contain duplicates.")
            return normalised

    stb: str | None = None
    ca: str | None = None
    user_classes: RoadUserClassConfig = pydantic.Field(default_factory=RoadUserClassConfig)
    noham_road_id_threshold: int
    score_min: float
    score_max: float
    chess_scape: ChessScapeConfig

    # Empty yaml values are loaded as strings, so need to convert to None
    @pydantic.field_validator("stb", "ca", mode="before")
    @classmethod
    def _empty_to_none(cls, v: str) -> str | None:
        if v == "":
            return None
        return v

    # TODO (DJ): This should be allowed if boundary file is provided.
    @pydantic.model_validator(mode="after")
    def _check(self) -> Self:
        if not (self.stb is None) ^ (self.ca is None):
            raise ValueError("Exactly one of 'stb' or 'ca' must be provided, but not both.")
        return self


class VulnerabilityModifierScoresConfig(ctk.BaseConfig):
    """Modifier scores for vulnerability categories."""

    very_low: float = 0.8
    low: float = 0.9
    neutral: float = 1.0
    high: float = 1.1
    very_high: float = 1.2

    @pydantic.model_validator(mode="after")
    def _validate_scores(self) -> Self:
        values = [self.very_low, self.low, self.neutral, self.high, self.very_high]
        if any(score <= 0 for score in values):
            raise ValueError("All vulnerability modifier scores must be greater than zero.")
        if not self.very_low <= self.low <= self.neutral <= self.high <= self.very_high:
            raise ValueError(
                "Vulnerability modifier scores must be ordered: "
                "very_low <= low <= neutral <= high <= very_high."
            )
        return self

    @classmethod
    def _normalise_modifier_name(cls, name: str) -> str:
        return name.strip().lower().replace("-", "_").replace(" ", "_")

    def resolve(self, modifier_name: str) -> float:
        """Return the numeric score for a modifier name."""
        mapping = {
            "very_low": self.very_low,
            "low": self.low,
            "neutral": self.neutral,
            "high": self.high,
            "very_high": self.very_high,
        }
        key = self._normalise_modifier_name(modifier_name)
        if key not in mapping:
            raise ValueError(
                f"Invalid vulnerability modifier '{modifier_name}'. "
                "Use one of: very_low, low, neutral, high, very_high."
            )
        return mapping[key]


class RoadStructureVulnerabilityConfig(ctk.BaseConfig):
    """Road structure vulnerability configuration."""

    bridge: dict[str, str]
    tunnel: dict[str, str]


class RailStructureVulnerabilityConfig(ctk.BaseConfig):
    """Rail structure vulnerability configuration."""

    cutting: dict[str, str]
    embankment: dict[str, str]
    under_structure: dict[str, str]
    on_structure: dict[str, str]
    bridge: dict[str, str]
    tunnel: dict[str, str]
    building: dict[str, str]


class StructureVulnerabilityConfig(ctk.BaseConfig):
    """Asset structure vulnerability configuration."""

    modifier_scores: VulnerabilityModifierScoresConfig
    road: RoadStructureVulnerabilityConfig
    rail: RailStructureVulnerabilityConfig

    @classmethod
    def _normalise_hazard_name(cls, name: str) -> str:
        return name.strip().lower().replace("-", "_").replace(" ", "_")

    @classmethod
    def _hazard_lookup(cls) -> dict[str, RiskColumn]:
        """Build accepted hazard-name aliases mapped to RiskColumn enums."""
        hazards = [
            *ExtremeWeatherSubHazards,
            *FloodingSubHazards,
            *GroundStabilitySubHazards,
        ]
        lookup: dict[str, RiskColumn] = {}
        for hazard in hazards:
            hazard_name = hazard.name.lower()
            hazard_value = hazard.value.lower()
            lookup[hazard_name] = hazard
            lookup[hazard_value] = hazard
            lookup[hazard] = hazard
        return lookup

    def _resolve_vulnerability_mapping(
        self, vulnerability_mapping: dict[str, str], asset: str
    ) -> dict[RiskColumn, float]:
        """Parse vulnerability mapping and return risk column to score mapping."""
        lookup = self._hazard_lookup()
        resolved: dict[RiskColumn, float] = {}
        for hazard_name, modifier_name in vulnerability_mapping.items():
            key = self._normalise_hazard_name(hazard_name)
            if key not in lookup:
                raise ValueError(
                    f"Invalid hazard '{hazard_name}' in structure_vulnerability.{asset}."
                )
            hazard_col = lookup[key]
            if hazard_col in resolved:
                raise ValueError(
                    f"Duplicate hazard '{hazard_name}' in structure_vulnerability.{asset}."
                )
            resolved[hazard_col] = self.modifier_scores.resolve(modifier_name)
        return resolved

    @pydantic.model_validator(mode="after")
    def _validate_mappings(self) -> Self:
        road = cast("RoadStructureVulnerabilityConfig", self.road)  # pylint: disable=no-member
        rail = cast("RailStructureVulnerabilityConfig", self.rail)  # pylint: disable=no-member

        self._resolve_vulnerability_mapping(road.bridge, "road.bridge")
        self._resolve_vulnerability_mapping(road.tunnel, "road.tunnel")
        self._resolve_vulnerability_mapping(rail.cutting, "rail.cutting")
        self._resolve_vulnerability_mapping(rail.embankment, "rail.embankment")
        self._resolve_vulnerability_mapping(rail.under_structure, "rail.under_structure")
        self._resolve_vulnerability_mapping(rail.on_structure, "rail.on_structure")
        self._resolve_vulnerability_mapping(rail.bridge, "rail.bridge")
        self._resolve_vulnerability_mapping(rail.tunnel, "rail.tunnel")
        self._resolve_vulnerability_mapping(rail.building, "rail.building")
        return self

    def road_for_structure(self, structure: OSRoadStructure) -> dict[RiskColumn, float]:
        """Return road structure vulnerability modifiers keyed by risk column."""
        road = cast("RoadStructureVulnerabilityConfig", self.road)  # pylint: disable=no-member
        mapping = {
            OSRoadStructure.BRIDGE: road.bridge,
            OSRoadStructure.TUNNEL: road.tunnel,
        }
        return self._resolve_vulnerability_mapping(
            mapping[structure], f"road.{structure.name.lower()}"
        )

    def rail_for_structure(self, structure: OSRailStructure) -> dict[RiskColumn, float]:
        """Return rail structure vulnerability modifiers keyed by risk column."""
        rail = cast("RailStructureVulnerabilityConfig", self.rail)  # pylint: disable=no-member
        mapping = {
            OSRailStructure.CUTTING: rail.cutting,
            OSRailStructure.EMBANKMENT: rail.embankment,
            OSRailStructure.UNDER_STRUCTURE: rail.under_structure,
            OSRailStructure.ON_STRUCTURE: rail.on_structure,
            OSRailStructure.BRIDGE: rail.bridge,
            OSRailStructure.TUNNEL: rail.tunnel,
            OSRailStructure.BUILDING: rail.building,
        }
        return self._resolve_vulnerability_mapping(
            mapping[structure], f"rail.{structure.name.lower()}"
        )

class ExtremeWeatherImportanceWeights(ctk.BaseConfig):
    """Weights for the extreme weather sub-hazards."""

    extreme_heat: float = 0.2
    cold_weather: float = 0.2
    drought: float = 0.2
    storm: float = 0.2
    wildfire: float = 0.2

    def as_mapping(self) -> dict[RiskColumn, float]:
        """Return weights keyed by risk columns."""
        return {
            ExtremeWeatherSubHazards.EXTREME_HEAT: self.extreme_heat,
            ExtremeWeatherSubHazards.COLD_WEATHER: self.cold_weather,
            ExtremeWeatherSubHazards.DROUGHT: self.drought,
            ExtremeWeatherSubHazards.STORM: self.storm,
            ExtremeWeatherSubHazards.WILDFIRE: self.wildfire,
        }



class ExtremeWeatherCompositeConfig(ctk.BaseConfig):
    """Composite settings for extreme weather."""

    method: str = "WLC"
    importance_weights: ExtremeWeatherImportanceWeights
    ordering_weights: list[float] | None = None

    @pydantic.field_validator("method", mode="before")
    @classmethod
    def _normalise_method(cls, value: str) -> str:
        method = str(value).strip().upper()
        if method not in {"WLC", "OWA", "WOWA"}:
            raise ValueError(f"Unsupported composite method '{value}'.")
        return method


class FloodingImportanceWeights(ctk.BaseConfig):
    """Weights for flooding sub-hazards."""

    rivers_sea: float = 0.5
    surface_water: float = 0.5

    def as_mapping(self) -> dict[RiskColumn, float]:
        """Return weights keyed by risk columns."""
        return {
            FloodingSubHazards.RIVERS_SEA: self.rivers_sea,
            FloodingSubHazards.SURFACE_WATER: self.surface_water,
        }


class FloodingCompositeConfig(ctk.BaseConfig):
    """Composite settings for flooding."""

    method: str = "WLC"
    importance_weights: FloodingImportanceWeights
    ordering_weights: list[float] | None = None

    @pydantic.field_validator("method", mode="before")
    @classmethod
    def _normalise_method(cls, value: str) -> str:
        method = str(value).strip().upper()
        if method not in {"WLC", "OWA", "WOWA"}:
            raise ValueError(f"Unsupported composite method '{value}'.")
        return method


class GroundStabilityImportanceWeights(ctk.BaseConfig):
    """Weights for ground stability sub-hazards."""

    collapsible_deposits: float = 0.17
    compressible_ground: float = 0.17
    landslides: float = 0.17
    running_sand: float = 0.17
    shrink_swell: float = 0.16
    soluble_rocks: float = 0.16

    def as_mapping(self) -> dict[RiskColumn, float]:
        """Return weights keyed by risk columns."""
        return {
            GroundStabilitySubHazards.COLLAPSIBLE_DEPOSITS: self.collapsible_deposits,
            GroundStabilitySubHazards.COMPRESSIBLE_GROUND: self.compressible_ground,
            GroundStabilitySubHazards.LANDSLIDES: self.landslides,
            GroundStabilitySubHazards.RUNNING_SAND: self.running_sand,
            GroundStabilitySubHazards.SHRINK_SWELL: self.shrink_swell,
            GroundStabilitySubHazards.SOLUBLE_ROCKS: self.soluble_rocks,
        }


class GroundStabilityCompositeConfig(ctk.BaseConfig):
    """Composite settings for ground stability."""

    method: str = "WLC"
    importance_weights: GroundStabilityImportanceWeights
    ordering_weights: list[float] | None = None

    @pydantic.field_validator("method", mode="before")
    @classmethod
    def _normalise_method(cls, value: str) -> str:
        method = str(value).strip().upper()
        if method not in {"WLC", "OWA", "WOWA"}:
            raise ValueError(f"Unsupported composite method '{value}'.")
        return method


class CoastalErosionCompositeConfig(ctk.BaseConfig):
    """Composite settings for coastal erosion."""

    method: str = "WLC"
    ordering_weights: list[float] | None = None

    @pydantic.field_validator("method", mode="before")
    @classmethod
    def _normalise_method(cls, value: str) -> str:
        method = str(value).strip().upper()
        if method not in {"WLC", "OWA", "WOWA"}:
            raise ValueError(f"Unsupported composite method '{value}'.")
        return method


class MainHazardCompositeConfig(ctk.BaseConfig):
    """Weights for main hazard indices."""

    extreme_weather: ExtremeWeatherCompositeConfig
    flooding: FloodingCompositeConfig
    ground_stability: GroundStabilityCompositeConfig
    coastal_erosion: CoastalErosionCompositeConfig

    def for_main_hazard(
        self, main_hazard: MainHazards
    ) -> dict[RiskColumn, float]:
        """Return sub-hazard weights for a main hazard."""
        extreme_weather = cast("ExtremeWeatherCompositeConfig", self.extreme_weather)  # pylint: disable=no-member
        flooding = cast("FloodingCompositeConfig", self.flooding)  # pylint: disable=no-member
        ground_stability = cast("GroundStabilityCompositeConfig", self.ground_stability)  # pylint: disable=no-member
        mapping: dict[MainHazards, dict[RiskColumn, float]] = {
            MainHazards.EXTREME_WEATHER: extreme_weather.importance_weights.as_mapping(),  # pylint: disable=no-member
            MainHazards.FLOODING: flooding.importance_weights.as_mapping(),  # pylint: disable=no-member
            MainHazards.GROUND_STABILITY: ground_stability.importance_weights.as_mapping(),  # pylint: disable=no-member
            MainHazards.COASTAL_EROSION: {},
        }
        return mapping[main_hazard]

    def settings_for_main_hazard(
            self,
            main_hazard: MainHazards
    ) -> tuple[str, list[float] | None]:
        """Return composite method and optional ordering weights for a main hazard."""
        mapping: dict[MainHazards, tuple[str, list[float] | None]] = {
            MainHazards.EXTREME_WEATHER: (
                self.extreme_weather.method,
                self.extreme_weather.ordering_weights,
            ),
            MainHazards.FLOODING: (
                self.flooding.method,
                self.flooding.ordering_weights,
            ),
            MainHazards.GROUND_STABILITY: (
                self.ground_stability.method,
                self.ground_stability.ordering_weights,
            ),
            MainHazards.COASTAL_EROSION: (
                self.coastal_erosion.method,
                self.coastal_erosion.ordering_weights,
            ),
        }
        return mapping[main_hazard]



class RailExtremeWeatherWeightsConfig(ctk.BaseConfig):
    """Rail-specific override for extreme weather sub-hazard weights."""

    extreme_heat: float = 0.2
    cold_weather: float = 0.21
    drought: float = 0.14
    storm: float = 0.45

    def as_mapping(self) -> dict[RiskColumn, float]:
        """Return rail-specific extreme weather weights keyed by risk columns."""
        return {
            ExtremeWeatherSubHazards.EXTREME_HEAT: self.extreme_heat,
            ExtremeWeatherSubHazards.COLD_WEATHER: self.cold_weather,
            ExtremeWeatherSubHazards.DROUGHT: self.drought,
            ExtremeWeatherSubHazards.STORM: self.storm,
        }


class AssetHazardWeightOverridesConfig(ctk.BaseConfig):
    """Asset-specific hazard weight overrides."""

    rail_extreme_weather: RailExtremeWeatherWeightsConfig


class WeightConfig(ctk.BaseConfig):
    """Configuration for model hazard and index weights."""

    main_hazard_composite: MainHazardCompositeConfig
    asset_hazard_overrides: AssetHazardWeightOverridesConfig

    def main_hazard_weights(
        self, main_hazard: MainHazards
    ) -> dict[RiskColumn, float]:
        """Return sub-hazard weights for a main hazard."""
        configured_main_hazard = cast("MainHazardCompositeConfig", self.main_hazard_composite)  # pylint: disable=no-member
        return configured_main_hazard.for_main_hazard(main_hazard)  # pylint: disable=no-member

    def main_hazard_composite_settings(
        self, main_hazard: MainHazards
    ) -> tuple[str, tuple[float, ...] | None]:
        """Return composite method and optional ordering weights for a main hazard."""
        configured_main_hazard = cast(
            "MainHazardCompositeConfig",
            self.main_hazard_composite,  # pylint: disable=no-member
        )
        method, ordering_weights = configured_main_hazard.settings_for_main_hazard(main_hazard)
        expected_weights = len(self.main_hazard_weights(main_hazard))

        if expected_weights == 0:
            return method, None

        if method in {"OWA", "WOWA"}:
            if ordering_weights is None:
                raise ValueError(
                    f"ordering_weights must be configured for {main_hazard} when method is "
                    f"{method}."
                )
            if len(ordering_weights) != expected_weights:
                raise ValueError(
                    f"{main_hazard} method {method} expects {expected_weights} "
                    f"ordering_weights values, got {len(ordering_weights)}."
                )

        return method, tuple(ordering_weights) if ordering_weights is not None else None


    def asset_hazard_weights(
        self, asset_type: AssetTypes, main_hazard: MainHazards
    ) -> dict[RiskColumn, float]:
        """Return asset-specific hazard weights, falling back to default main hazard."""
        configured_overrides = cast(
            "AssetHazardWeightOverridesConfig",
            self.asset_hazard_overrides,  # pylint: disable=no-member
        )
        if (
            asset_type == AssetTypes.RAIL
            and main_hazard == MainHazards.EXTREME_WEATHER
        ):
            return configured_overrides.rail_extreme_weather.as_mapping()  # pylint: disable=no-member
        return self.main_hazard_weights(main_hazard)



# -------------------------
# MAIN CONFIG
# -------------------------


class Config(ctk.BaseConfig):
    """Main configuration for whole model.

    Attributes
    ----------
    switches : SwitchConfig
        Configuration for model switches.
    parameters: ParameterConfig
        Configuration for model parameters.
    paths : PathConfig
        Configuration for base paths.
    geographic : Geographic
        Configuration for geographic data.
    infrastructure : InfrastructureConfig
        Configuration for infrastructure data.
    hazards : HazardsConfig
        Configuration for hazards data.
    demand : DemandConfig
        Configuration for demand data.
    socioeconomic : Socioeconomic
        Configuration for socioeconomic data.
    environmental: Environmental
        Configuration for environmental data.
    asset_hazard_weighting : AssetHazardWeightingConfig | None
        Configuration for asset hazard weighting workflow.
    structure_vulnerability: StructureVulnerabilityConfig
        Vulnerability modifier definitions for road and rail structures.
    weights: WeightConfig
        Configuration for hazard and index weights.
    """

    switches: SwitchConfig
    parameters: ParameterConfig
    paths: PathConfig
    geographic: Geographic
    infrastructure: infrastructure_.InfrastructureConfig
    hazards: HazardsConfig
    demand: DemandConfig
    socioeconomic: Socioeconomic
    environmental: Environmental
    asset_hazard_weighting: AssetHazardWeightingConfig | None = None
    structure_vulnerability: StructureVulnerabilityConfig
    weights: WeightConfig

    @pydantic.model_validator(mode="after")
    def _set_boundary(self) -> Self:
        """Set internal only parameters."""
        self._boundary_cache: gpd.GeoDataFrame | None = None  # pylint: disable = attribute-defined-outside-init
        return self

    def boundary(self, low_memory: bool = False) -> gpd.GeoDataFrame:
        """Get the boundary for the analysis area.

        If the boundary is cached, this will be returned, rather than
        load from a file.

        Parameters
        ----------
        low_memory, optional
            If False (Default) the boundary is cached which can be returned if
            loaded in again. Otherwise the boundary is not cached and the cache is cleared.

        Returns
        -------
            gpd.GeoDataFrame: The boundary of the analysis area.
        """
        if self._boundary_cache is None:
            boundary = self._read_boundary()
            if not low_memory:
                self._boundary_cache = boundary  # pylint: disable = attribute-defined-outside-init
            return boundary
        if low_memory:
            temp = self._boundary_cache.copy()
            self._boundary_cache = None  # pylint: disable = attribute-defined-outside-init
            return temp
        return self._boundary_cache

    def _read_boundary(self) -> gpd.GeoDataFrame:
        """
        Get the boundary to use for clipping and filtering datasets based on the config.

        Validate the boundary inputs in the config and reads the appropriate boundary file,
        which can either be a bespoke boundary, an STB boundary, or a CA boundary.

        Returns
        -------
        gpd.GeoDataFrame
            The boundary GeoDataFrame to use for clipping and filtering datasets.
        """
        if self.geographic.boundary_path is not None and self.geographic.boundary_path != "":
            LOG.info("Using specific boundary file: %s", self.geographic.boundary_path)
            return gpd.read_file(self.paths.raw_input / self.geographic.boundary_path)

        if self.parameters.stb is not None:
            LOG.info("Using boundary for STB: %s", self.parameters.stb)
            stb_boundaries = gpd.read_file(self.paths.raw_input / self.geographic.stb_path)
            stb_boundary = stb_boundaries[stb_boundaries["stb_name"] == self.parameters.stb]
            stb_boundary = stb_boundary[["stb_name", definitions.GEOMETRY_COL]]
            if stb_boundary.empty:
                raise ValueError(f"No boundary found for STB: '{self.parameters.stb}'")
            return stb_boundary

        if self.parameters.ca is not None:
            LOG.info("Using boundary for CA: %s", self.parameters.ca)
            ca_boundaries = gpd.read_file(self.paths.raw_input / self.geographic.ca_path)
            ca_boundary = ca_boundaries[ca_boundaries["CAUTH25NM"] == self.parameters.ca]
            ca_boundary = ca_boundary[["CAUTH25NM", definitions.GEOMETRY_COL]]
            if ca_boundary.empty:
                raise ValueError(f"No boundary found for CA: '{self.parameters.ca}'")
            return ca_boundary

        raise ValueError(
            "No valid boundary specified in config. "
            "You must provide one of: "
            "`boundary_path`, `stb`, or `ca`."
        )

    def get_boundary_name(self) -> str:
        """
        Get the name of the boundary area from the config.

        Returns
        -------
        str
            The name of the boundary area, either the STB, CA, or "model area" if neither is
            specified.
        """
        if self.parameters.stb:
            return self.parameters.stb
        if self.parameters.ca:
            return self.parameters.ca
        return "model area"
