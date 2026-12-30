"""Definitions and constants for caf.cvt model."""

from __future__ import annotations

import dataclasses
import enum
import pathlib  # noqa: TC003 # used in classes used in pydantic sub-classes.
import zipfile
from typing import TYPE_CHECKING, cast

import caf.toolkit as ctk
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    import openpyxl

# GLOBAL CONSTANTS

BNG_CRS = "EPSG:27700"  # British National Grid CRS, used for Easting/Northing coordinates
WGS84_CRS = "EPSG:4326"  # WGS 84 CRS, used for latitude/longitude coordinates
ID_COL = "id"
NA_COL = "N/A"
GEOMETRY_COL = "geometry"
FLOODING_TILE_SIZE_M = 10000
RASTER_UNAVAILABLE = -9999

# CLASSES


@dataclasses.dataclass
class ZipFileEntry:
    """Configuration for a file within a zip archive.

    Attributes
    ----------
    zip_path : pathlib.Path
        Path to the zip file.
    file_path : pathlib.Path
        Path within the zip file.
    """

    zip_path: pathlib.Path
    file_path: pathlib.Path

    def path(self, root: pathlib.Path | None = None) -> str:
        """Build the path to the zipped file.

        Parameters
        ----------
        root, optional
            If given zip_path is treated as a relative path from root, by default None

        Returns
        -------
            Path to zipped file.
        """
        if root is not None:
            path = root / self.zip_path
        else:
            path = self.zip_path
        return f"zip://{path}!{self.file_path.as_posix()}"


class NestedZipFileEntry(ctk.BaseConfig):
    """Configuration for a nested zip file entry.

    Attributes
    ----------
    outer_zip_path : pathlib.Path
        Path to the outer zip file.
    inner_zip_path : pathlib.Path
        Path to the inner zip file within the outer zip.
    file_path : pathlib.Path
        Path to the file within the inner zip file.
    """

    outer_zip_path: pathlib.Path
    inner_zip_path: pathlib.Path
    file_path: pathlib.Path

    def read_csv(self, root: pathlib.Path | None = None, **kwargs) -> pd.DataFrame:
        """Read CSV from nested file Entry.

        kwargs can be given to be passed to pd.read_csv.

        Parameters
        ----------
        root
            Root that `self.outer_zip_path` is given relative to.

        Returns
        -------
            Data within the CSV.
        """
        if root is not None:
            path = root / self.outer_zip_path
        else:
            path = self.outer_zip_path
        with (
            zipfile.ZipFile(path) as outer,
            outer.open(self.inner_zip_path.as_posix()) as inner_zip_bytes,
            zipfile.ZipFile(inner_zip_bytes) as inner,
            inner.open(self.file_path.as_posix()) as csv_file,
        ):
            return pd.read_csv(
                csv_file,
                **kwargs,
            )


class RiskColumn(enum.StrEnum):
    """Plotting column definition base class."""

    def get_cmap(self) -> ColourMaps:
        """Return the appropriate colormap for a given plotting column."""
        raise NotImplementedError("Subclasses must implement the get_cmap method.")

    @property
    def intensity(self) -> str:
        """Return the column name with the intensity suffix added."""
        return f"{self}_intensity"

    @property
    def frequency(self) -> str:
        """Return the column name with the frequency suffix added."""
        return f"{self}_frequency"

    @property
    def likelihood(self) -> str:
        """Return the column name with the likelihood suffix added."""
        return f"{self}_likelihood"

    @property
    def consequence(self) -> str:
        """Return the column name with the consequence suffix added."""
        return f"{self}_consequence"

    @property
    def risk(self) -> str:
        """Return the column name with the risk suffix added."""
        return f"{self}_risk"

    def for_scenario(self, scenario: Scenarios) -> str:
        """Return the column name for a specific scenario."""
        return f"{self}_{scenario}"


class ClimateDimensions(enum.StrEnum):
    """Definitions for climate data dimensions."""

    TIME = "time"
    Y = "y"
    X = "x"
    LAT = "lat"
    LON = "lon"


class ClimateExposureTypes(enum.StrEnum):
    """Definitions for climate exposure types."""

    INTENSITY = "intensity"
    FREQUENCY = "frequency"


class ExtremeWeatherSubHazards(RiskColumn):
    """Column definitions for extreme weather subhazard layers."""

    EXTREME_HEAT = "extreme_heat"
    COLD_WEATHER = "cold_weather"
    DROUGHT = "drought"
    STORM = "storm"
    WILDFIRE = "wildfire"

    def get_cmap(self) -> ColourMaps:
        """Return the appropriate colormap for a given extreme weather subhazard column."""
        return {
            ExtremeWeatherSubHazards.EXTREME_HEAT: ColourMaps.REDS,
            ExtremeWeatherSubHazards.COLD_WEATHER: ColourMaps.BLUES,
            ExtremeWeatherSubHazards.DROUGHT: ColourMaps.ORANGES,
            ExtremeWeatherSubHazards.STORM: ColourMaps.BLUES,
            ExtremeWeatherSubHazards.WILDFIRE: ColourMaps.REDS,
        }[self]

    # TODO (DJ): Update thresholds based on more rigorous evidence / testing
    # Consider less arbitrary thresholds, use exceedance above an impact threshold?
    # Consult DARe transport specific thresholds
    def get_thresholds(self) -> dict[ClimateExposureTypes, dict[int, float]]:
        """Return the thresholds for the given extreme weather subhazard."""
        return {
            ExtremeWeatherSubHazards.EXTREME_HEAT: {
                ClimateExposureTypes.INTENSITY: {
                    1: 0.0,
                    2: 24.0,
                    3: 26.0,
                    4: 28.0,
                    5: 30.0
                },
                ClimateExposureTypes.FREQUENCY: {
                    1: 0.0,
                    2: 1.0,
                    3: 2.0,
                    4: 4.0,
                    5: 8.0
                }
            },
            # TODO (DJ): Adjust cold weather thresholds, effect is too strong on composite
            # extreme weather index
            ExtremeWeatherSubHazards.COLD_WEATHER: {
                ClimateExposureTypes.INTENSITY: {
                    1: 2.0, # Intensity ranges from -1.58 to -3.73 for current climate
                    2: 1.0, # 0.8 to -2.7 for 2 degree climate
                    3: 0.0, # 1.0 to -1.5 for 4 degree climate
                    4: -1.0,
                    5: -2.0
                },
                ClimateExposureTypes.FREQUENCY: {
                    1: 0.0, # Varies from 3.6 to 10.1 in current climate
                    2: 1.0, # 0.6 to 4.5 in 2 degree climate
                    3: 2.0, # 0.46 to 3.05 in 4 degree climate
                    4: 4.0,
                    5: 8.0
                }
            },
            ExtremeWeatherSubHazards.DROUGHT: {
                ClimateExposureTypes.INTENSITY: {
                    1: -2.0,
                    2: -2.2,
                    3: -2.4,
                    4: -2.6,
                    5: -2.8
                },
                ClimateExposureTypes.FREQUENCY: {
                    1: 0.6, # Based on current scenario values
                    2: 0.8,
                    3: 1.0,
                    4: 1.2,
                    5: 1.4
                }
            },
            ExtremeWeatherSubHazards.STORM: {
                ClimateExposureTypes.INTENSITY: {
                    1: 2.0,
                    2: 1.0,
                    3: 0.0,
                    4: -1.0,
                    5: -2.0
                },
                ClimateExposureTypes.FREQUENCY: {
                    1: 0.0,
                    2: 1.0,
                    3: 2.0,
                    4: 4.0,
                    5: 8.0
                }
            },
            ExtremeWeatherSubHazards.WILDFIRE: { # TODO (DJ): Update thresholds
                ClimateExposureTypes.INTENSITY: {
                    1: 5.0,
                    2: 10.0,
                    3: 17.35,
                    4: 25.0,
                    5: 35.0,
                },
                ClimateExposureTypes.FREQUENCY: {
                    1: 0.0,
                    2: 1.0,
                    3: 2.0,
                    4: 4.0,
                    5: 8.0,
                }
            },
        }[self]


    def get_intensity_quantile(self) -> float:
        """Return the intensity quantile for storm subhazard."""
        return {
            ExtremeWeatherSubHazards.EXTREME_HEAT: 0.99,
            ExtremeWeatherSubHazards.COLD_WEATHER: 0.01,
            ExtremeWeatherSubHazards.DROUGHT: 0.01,
            ExtremeWeatherSubHazards.STORM: 0.99,
            ExtremeWeatherSubHazards.WILDFIRE: 0.99
        }[self]


class FloodingSubHazards(RiskColumn):
    """Column definitions for flooding subhazard layers."""

    RIVERS_SEA = "rivers_sea_flooding"
    SURFACE_WATER = "surface_water_flooding"
    GROUNDWATER = "groundwater_flooding"
    # TODO (DJ): #41 Add groundwater flooding column

    def get_cmap(self) -> ColourMaps:
        """Return the appropriate colormap for a given flooding subhazard column."""
        return ColourMaps.BLUES

    @classmethod
    def get_likelihood_map(cls) -> dict[int | str, float]:
        """Return mapping of flooding risk categories to numerical likelihood values 1-5."""
        return {
            0: 1,  # No risk areas stay at 1
            "Unavailable": np.nan,
            "Very low": 2,  # Less than 0.1% chance of flooding
            "Low": 3,  # 0.1% to 1% chance of flooding
            "Medium": 4,  # 1% to 3.3% chance of flooding
            "High": 5,  # Greater than 3.3% chance of flooding
        }


class GroundStabilitySubHazards(RiskColumn):
    """Column definitions for ground stability subhazard layers."""

    COLLAPSIBLE_DEPOSITS = "collapsible_deposits"
    COMPRESSIBLE_GROUND = "compressible_ground"
    LANDSLIDES = "landslides"
    RUNNING_SAND = "running_sand"
    SHRINK_SWELL = "shrink_swell"
    SOLUBLE_ROCKS = "soluble_rocks"

    def get_cmap(self) -> ColourMaps:
        """Return the appropriate colormap for a given ground stability subhazard column."""
        return ColourMaps.ORANGES


class MainHazards(RiskColumn):
    """Column definitions for main hazard layers."""

    EXTREME_WEATHER = "extreme_weather"
    FLOODING = "flooding"
    GROUND_STABILITY = "ground_stability"
    COASTAL_EROSION = "coastal_erosion"

    def get_cmap(self) -> ColourMaps:
        """Return the appropriate colormap for a given hazard column."""
        cmap_mapping = {
            MainHazards.EXTREME_WEATHER: ColourMaps.REDS,
            MainHazards.FLOODING: ColourMaps.BLUES,
            MainHazards.GROUND_STABILITY: ColourMaps.ORANGES,
            MainHazards.COASTAL_EROSION: ColourMaps.PURPLES,
        }
        return cmap_mapping[self]

    def get_sub_hazards(self) -> list[RiskColumn]:
        """Return a list of sub-hazard columns for the main hazard."""
        sub_hazard_mapping: dict[MainHazards, list[RiskColumn]] = {
            MainHazards.EXTREME_WEATHER: list(ExtremeWeatherSubHazards),
            MainHazards.FLOODING: list(FloodingSubHazards),
            MainHazards.GROUND_STABILITY: list(GroundStabilitySubHazards),
            MainHazards.COASTAL_EROSION: [],
        }
        return sub_hazard_mapping[self]


class FloodingBands(enum.Enum):
    """Enumeration for different flood bands."""

    RIVERS_CURRENT = 0
    RIVERS_FUTURE = 1
    SURFACE_CURRENT = 2
    SURFACE_FUTURE = 3
    FLOODING_CURRENT = 4
    FLOODING_FUTURE = 5

    @classmethod
    def get_band_map(cls) -> dict[RiskColumn, tuple[int, int]]:
        """Return mapping of flooding likelihood cols to their corresponding flooding bands."""
        return {
            FloodingSubHazards.RIVERS_SEA: (
                FloodingBands.RIVERS_CURRENT.value,
                FloodingBands.RIVERS_FUTURE.value,
            ),
            FloodingSubHazards.SURFACE_WATER: (
                FloodingBands.SURFACE_CURRENT.value,
                FloodingBands.SURFACE_FUTURE.value,
            ),
            MainHazards.FLOODING: (
                FloodingBands.FLOODING_CURRENT.value,
                FloodingBands.FLOODING_FUTURE.value,
            ),
        }


class ExtremeHeatSubHazards(RiskColumn):
    """Column definitions for extreme heat subhazard layers."""

    HOT_DAY = "hot_day"
    EXTREME_DAY = "extreme_day"

    def get_cmap(self) -> ColourMaps:
        """Return extreme heat colourmap."""
        return ColourMaps.REDS

    def get_weight(self) -> float:
        """Return the weights for extreme heat subhazard layers."""
        return {
            ExtremeHeatSubHazards.HOT_DAY: 1.0,
            ExtremeHeatSubHazards.EXTREME_DAY: 2.0,
        }[self]


    def get_frequency_threshold(self) -> int:
        """Return the frequency threshold for an extreme heat subhazard."""
        return {
            ExtremeHeatSubHazards.HOT_DAY: 30,
            ExtremeHeatSubHazards.EXTREME_DAY: 35,
        }[self]


class ColdWeatherSubHazards(RiskColumn):
    """Column definitions for cold weather subhazard layers."""

    FROST_DAY = "frost_day"
    ICING_DAY = "icing_day"

    def get_cmap(self) -> ColourMaps:
        """Return cold weather colourmap."""
        return ColourMaps.BLUES

    def get_weight(self) -> float:
        """Return the weights for cold weather subhazard layers."""
        return {
            ColdWeatherSubHazards.FROST_DAY: 1.0,
            ColdWeatherSubHazards.ICING_DAY: 2.0,
        }[self]

    def get_frequency_threshold(self) -> float:
        """Return the frequency threshold for a cold weather subhazard."""
        return {
            ColdWeatherSubHazards.FROST_DAY: 0.0,
            ColdWeatherSubHazards.ICING_DAY: 0.0,
        }[self]


class DroughtSubHazards(RiskColumn):
    """Column definitions for drought subhazard layers."""

    DRY_MONTH = "dry_month"
    VERY_DRY_MONTH = "very_dry_month"
    EXTREMELY_DRY_MONTH = "extremely_dry_month"

    def get_cmap(self) -> ColourMaps:
        """Return drought colourmap."""
        return ColourMaps.ORANGES

    def get_weight(self) -> float:
        """Return the weights for drought subhazard layers."""
        return {
            DroughtSubHazards.DRY_MONTH: 1.0,
            DroughtSubHazards.VERY_DRY_MONTH: 2.0,
            DroughtSubHazards.EXTREMELY_DRY_MONTH: 3.0,
        }[self]

    def get_frequency_threshold(self) -> float:
        """Return the frequency threshold for a drought subhazard."""
        return {
            DroughtSubHazards.DRY_MONTH: -1,
            DroughtSubHazards.VERY_DRY_MONTH: -1.5,
            DroughtSubHazards.EXTREMELY_DRY_MONTH: -2.0,
        }[self]


class StormSubHazards(RiskColumn):
    """Column definitions for storm subhazard layers."""

    PRECIPITATION = "precipitation"
    R10MM = "R10MM"
    R20MM = "R20MM"

    WIND = "wind"
    WINDY_DAY = "windy_day"
    VERY_WINDY_DAY = "very_windy_day"

    def get_cmap(self) -> ColourMaps:
        """Return storm colourmap."""
        return ColourMaps.BLUES

    def get_weight(self) -> float:
        """Return the weights for storm subhazard layers."""
        return {
            StormSubHazards.R10MM: 1.0,
            StormSubHazards.R20MM: 2.0,
            StormSubHazards.WINDY_DAY: 1.0,
            StormSubHazards.VERY_WINDY_DAY: 2.0,
        }[self]

    def get_frequency_threshold(self) -> float:
        """Return the frequency threshold for a storm subhazard."""
        return {
            StormSubHazards.R10MM: 10.0,
            StormSubHazards.R20MM: 20.0,
            StormSubHazards.WINDY_DAY: 8.0,
            StormSubHazards.VERY_WINDY_DAY: 10.0,
        }[self]


    def get_thresholds(self) -> dict[ClimateExposureTypes, dict[int, float]]:
        """Return the thresholds for precipitation and wind subhazards."""
        return { # TODO (DJ): Update thresholds later
            StormSubHazards.PRECIPITATION: {
                ClimateExposureTypes.INTENSITY: {
                    1: 14.0,
                    2: 16.0,
                    3: 18.0,
                    4: 20.0,
                    5: 22.0,
                },
                ClimateExposureTypes.FREQUENCY: {
                    1: 4.0,
                    2: 6.0,
                    3: 8.0,
                    4: 10.0,
                    5: 12.0,
                }
            },
            StormSubHazards.WIND: {
                ClimateExposureTypes.INTENSITY: {
                    1: 8.0,
                    2: 9.0,
                    3: 10.0,
                    4: 11.0,
                    5: 12.0,
                },
                ClimateExposureTypes.FREQUENCY: {
                    1: 4.0,
                    2: 8.0,
                    3: 12.0,
                    4: 16.0,
                    5: 20.0,
                }
            }
        }[self]


class WildfireSubHazards(RiskColumn):
    """Definitions for wildfire subhazards."""

    VERY_HIGH_DANGER = "very_high_danger"
    EXCEPTIONAL_DANGER = "exceptional_danger"
    FIRE_WEATHER_INDEX = "fire_weather_index"
    FUEL_SUSCEPTIBILITY = "fuel_susceptibility"
    IGNITION_POTENTIAL = "ignition_potential"

    def get_cmap(self) -> ColourMaps:
        """Return the appropriate colormap for a wildfire subhazard."""
        return ColourMaps.REDS

    def get_weight(self) -> float:
        """Return the weight for a wildfire subhazard."""
        return {
            WildfireSubHazards.VERY_HIGH_DANGER: 1.0,
            WildfireSubHazards.EXCEPTIONAL_DANGER: 2.0,
        }[self]

    def get_frequency_threshold(self) -> float:
        """Return the frequency threshold for a wildfire subhazard."""
        return {
            WildfireSubHazards.VERY_HIGH_DANGER: 17.35,
            WildfireSubHazards.EXCEPTIONAL_DANGER: 52.36,
        }[self]

    @classmethod
    def get_wildfire_frequency_weights(cls) -> dict[WildfireSubHazards, float]:
        """Return the wildfire frequency weights for a wildfire subhazard."""
        return {
            WildfireSubHazards.FUEL_SUSCEPTIBILITY: 1.0,
            WildfireSubHazards.IGNITION_POTENTIAL: 1.0,
        }

    def get_fuel_susceptibility_map(self) -> dict[int, float]:
        """Return the fuel susceptibility mapping for a wildfire subhazard."""
        return {
            1: 4,  # Broadleaf woodland
            2: 4,  # Coniferous woodland
            3: 1,  # Arable and horticulture
            4: 1,  # Improved grassland
            5: 3,  # Semi-natural grassland
            6: 5,  # Mountain, heath, bog TODO (DJ): Might need more classifications here
            7: 1,  # Saltwater
            8: 1,  # Freshwater
            9: 1,  # Coastal
            10: 1,  # Built-up areas and gardens
        }


class IgnitionPotentialSubHazards(RiskColumn):
    """Definitions for ignition potential subhazards."""

    IMD = "imd"
    MINOR_ROADS = "minor_roads"
    RURAL_MOORLAND_PATHS = "rural_moorland_paths"

    def get_cmap(self) -> ColourMaps:
        """Return the appropriate colormap for an ignition potential subhazard."""
        return ColourMaps.REDS

    def get_thresholds(self) -> dict[int, float]:
        """Return the thresholds for an ignition potential subhazard."""
        return { # TODO (DJ): Calibrate against whole north
            IgnitionPotentialSubHazards.IMD: { # IMD area in m² per 1km cell
                1: 0.0, # none
                2: 50_000.0, # up to 5% of cell
                3: 300_000.0, # up to 30% of cell
                4: 700_000.0, # up to 70% of cell
                5: 1_000_000.0, # up to 100% of cell
            },
            IgnitionPotentialSubHazards.MINOR_ROADS: { # Minor roads length in m per 1km cell
                1: 200.0, # almost none
                2: 3_500.0, # low
                3: 8_000.0, # moderate
                4: 13_000.0, # high
                5: 30_000.0 # very high (above observed max for LCR)
            },
            IgnitionPotentialSubHazards.RURAL_MOORLAND_PATHS: {
                1: 0.0, # none
                2: 100.0, # low
                3: 400.0, # moderate
                4: 1_500.0, # high
                5: 10_000.0 # very high (above observed max for LCR)
            },
        }[self]


    def get_weight(self) -> float:
        """Return the weight for an ignition potential subhazard."""
        return {
            IgnitionPotentialSubHazards.IMD: 0.33,
            IgnitionPotentialSubHazards.MINOR_ROADS: 0.33,
            IgnitionPotentialSubHazards.RURAL_MOORLAND_PATHS: 0.34,
        }[self]


class ConsequenceCols(RiskColumn):
    """Column definitions for consequence layers."""

    CONSEQUENCE = "consequence"

    def get_cmap(self) -> ColourMaps:
        """Return consequence colourmap."""
        return ColourMaps.VIRIDIS


# TODO (DJ): Move scenarios into config so users can toggle on and off
class Scenarios(enum.StrEnum):
    """Column definitions for scenarios."""

    CURRENT = "current"
    FUTURE_2DEG = "future_2deg"
    FUTURE_4DEG = "future_4deg"

    @classmethod
    def scenario_or_column(cls) -> str:
        """Return the name of the scenario column."""
        # TODO (DJ): Fix this to handle multiple future scenarios
        return f"{cls.CURRENT}_or_{cls.FUTURE_2DEG}"

    def get_chess_scape_params(self) -> dict[str, int]:
        """Return the CHESS-SCAPE parameters for the scenario."""
        return {
            Scenarios.CURRENT: {
                "rcp": 85,
                "start_year": 2001,
                "end_year": 2020,
            },
            Scenarios.FUTURE_2DEG: {
                "rcp": 60,
                "start_year": 2061,
                "end_year": 2080,
            },
            Scenarios.FUTURE_4DEG: {
                "rcp": 85,
                "start_year": 2061,
                "end_year": 2080,
            }
        }[self]


class RiskCols(RiskColumn):
    """Column definitions for risk layers."""

    RISK = "risk"

    def get_cmap(self) -> ColourMaps:
        """Return the appropriate colormap for a given risk column."""
        return ColourMaps.VIRIDIS


class UserClassRiskCol(str):
    """String-backed user-class risk column with RiskColumn-like behaviour."""

    def __new__(cls, user_class: str) -> UserClassRiskCol:
        """Create a new UserClassRiskCol for the given user class."""
        return cast("UserClassRiskCol", super().__new__(cls, f"{user_class}_{RiskCols.RISK}"))

    def get_cmap(self) -> ColourMaps:
        """Return the same colormap used for generic risk columns."""
        return RiskCols.RISK.get_cmap()


class TimePeriods(enum.StrEnum):
    """Definitions for time periods."""

    TIME_PERIOD_1 = "TS1"
    TIME_PERIOD_2 = "TS2"
    TIME_PERIOD_3 = "TS3"


class OSRoadStructure(enum.StrEnum):
    """Definitions for OS road structure types."""

    BRIDGE = "Road On Bridge"
    TUNNEL = "Road In Tunnel"


class OSRoadCols(enum.StrEnum):
    """Definitions for OS road columns."""

    ID = "id"
    ROAD_CLASSIFICATION = "road_classification"
    ROAD_FUNCTION = "road_function"
    FORM_OF_WAY = "form_of_way"
    ROAD_CLASSIFICATION_NUMBER = "road_classification_number"
    NAME_1 = "name_1"
    ROAD_STRUCTURE = "road_structure"
    PRIMARY_ROUTE = "primary_route"
    TRUNK_ROAD = "trunk_road"

    @classmethod
    def get_layer_name(cls) -> str:
        """Return the name of the layer for OS roads."""
        return "road_link"

    @classmethod
    def get_minor_road_functions(cls) -> list[str]:
        """Return the list of road functions considered minor roads."""
        return [
            "B Road",
            "Local Access Road",
            "Local Road",
            "Minor Road",
            "Restricted Local Access Road",
            "Secondary Access Road"
        ]


class NoHAMRoadCols(enum.StrEnum):
    """Definitions for NoHAM road columns."""

    LINK_ID = "link_id"


class ModelRailCols(enum.StrEnum):
    """Column Definitions for Model Rail data."""

    A_NODE = "A"
    B_NODE = "B"
    COST = "cost"


class OSRailCols(enum.StrEnum):
    """Definitions for OS rail columns."""

    ID = "osid"
    DESCRIPTION = "description"
    GAUGE = "gauge"
    STRUCTURE = "structure"
    PHYSICAL_LEVEL = "physicallevel"
    RAILWAY_USE = "railwayuse"
    TRACK_REPRESENTATION = "trackrepresentation"
    DIRECTION = "direction"
    OPERATIONAL_STATUS = "operationalstatus"

    @classmethod
    def get_descriptive_cols(cls) -> list[str]:
        """Return a list of the retained descriptive columns for OS rail."""
        return [
            OSRailCols.DESCRIPTION,
            OSRailCols.GAUGE,
            OSRailCols.STRUCTURE,
            OSRailCols.PHYSICAL_LEVEL,
            OSRailCols.RAILWAY_USE,
            OSRailCols.TRACK_REPRESENTATION,
            OSRailCols.DIRECTION,
        ]

    @classmethod
    def rename_map(cls) -> dict[str, str]:
        """Return rename map for OS rail columns."""
        return {
            OSRailCols.PHYSICAL_LEVEL: "physical_level",
            OSRailCols.RAILWAY_USE: "railway_use",
            OSRailCols.TRACK_REPRESENTATION: "track_representation",
        }


class OSRailOperationalStatus(enum.StrEnum):
    """Definitions for values of OS rail operational status."""

    ACTIVE = "Active"
    INACTIVE = "Inactive"


class OSRailDescription(enum.StrEnum):
    """Definitions for values of OS rail description."""

    MAIN_LINE = "Main Line"
    TRAM = "Tram"
    RAPID_TRANSPORT_SYSTEM = "Rapid Transport System"
    MAIN_LINE_AND_TRAM = "Main Line And Tram"
    MAIN_LINE_AND_RAPID_TRANSPORT_SYSTEM = "Main Line And Rapid Transport System"
    PRESERVED = "Preserved"
    FUNICULAR = "Funicular"
    MINERAL = "Mineral"
    STATIC_MUSEUM = "Static Museum"


class OSRailRailwayUse(enum.StrEnum):
    """Definitions for values of OS rail railway use."""

    FREIGHT = "Freight"
    PASSENGER = "Passenger"
    FREIGHT_AND_PASSENGER = "Freight And Passenger"
    MINERAL = "Mineral"
    PRESERVED = "Preserved"
    AMUSEMENT = "Amusement"


class OSRailTrackRepresentation(enum.StrEnum):
    """Definitions for values of OS rail track representation."""

    SIDING = "Siding"
    MULTIPLE_TRACKS = "Multiple Tracks"
    SINGLE_TRACK = "Single Track"


class OSRailGauge(enum.StrEnum):
    """Definitions for values of OS rail gauge."""

    STANDARD = "Standard"
    NARROW = "Narrow"
    BROAD = "Broad"


class OSRailStructure(enum.StrEnum):
    """Definitions for OS rail structure types."""

    CUTTING = "In Cutting"
    EMBANKMENT = "On Embankment"
    UNDER_STRUCTURE = "Under Structure"
    ON_STRUCTURE = "On Structure"
    BRIDGE = "On Bridge"
    TUNNEL = "In Tunnel"
    BUILDING = "In Building"


class OSRailPhysicalLevel(enum.StrEnum):
    """Definitions for OS rail physical levels."""

    SURFACE_LEVEL = "Surface Level"
    UNDERGROUND = "Underground"
    LEVEL_1 = "Level 1"
    LEVEL_2 = "Level 2"


class OSRailDirection(enum.StrEnum):
    """Definitions for OS rail directions."""

    BOTH_DIRECTIONS = "Both Directions"


class NaPTANCols(enum.StrEnum):
    """Column definitions for NaPTAN data."""

    ID = "ATCOCode"
    NAME = "CommonName"
    STREET = "Street"
    LOCALITY = "LocalityName"
    PARENT_LOCALITY = "ParentLocalityName"
    STOP_TYPE = "StopType"
    LONGITUDE = "Longitude"
    LATITUDE = "Latitude"
    STATUS = "Status"

    @classmethod
    def rename_map(cls) -> dict[str, str]:
        """Return mapping of original column names to desired column names for NaPTAN data."""
        return {
            NaPTANCols.ID: ID_COL,
            NaPTANCols.NAME: "name",
            NaPTANCols.STREET: "street",
            NaPTANCols.LOCALITY: "locality",
            NaPTANCols.PARENT_LOCALITY: "parent_locality",
        }


class MasterMapSiteCols(enum.StrEnum):
    """Column definitions for MasterMap sites."""

    ID = "toid"
    FUNCTION_STATUS = "function_status"
    FUNCTION_THEME = "function_theme"
    FUNCTION = "function"
    DISTINCTIVE_NAME_1 = "distinctive_name_1"
    DISTINCTIVE_NAME_2 = "distinctive_name_2"
    DISTINCTIVE_NAME_3 = "distinctive_name_3"
    DISTINCTIVE_NAME_4 = "distinctive_name_4"
    STAKEHOLDER_1 = "stakeholder_1"
    STAKEHOLDER_1_ROLE = "stakeholder_1_role"
    EXTENT_DEFINITION = "extent_definition"
    PERIMETER = "perimeter"
    AREA = "area"

    @classmethod
    def get_layer_name(cls) -> str:
        """Return the name of the layer for MasterMap sites."""
        return "functional_site"

    @classmethod
    def get_descriptive_cols(cls) -> list[str]:
        """Return list of descriptive columns for MasterMap sites."""
        return [
            MasterMapSiteCols.FUNCTION_THEME,
            MasterMapSiteCols.FUNCTION,
            MasterMapSiteCols.DISTINCTIVE_NAME_1,
            MasterMapSiteCols.DISTINCTIVE_NAME_2,
            MasterMapSiteCols.DISTINCTIVE_NAME_3,
            MasterMapSiteCols.DISTINCTIVE_NAME_4,
            MasterMapSiteCols.STAKEHOLDER_1,
            MasterMapSiteCols.STAKEHOLDER_1_ROLE,
            MasterMapSiteCols.EXTENT_DEFINITION,
        ]


class MasterMapFunctionStatus(enum.StrEnum):
    """Function status definitions for MasterMap sites."""

    OPERATIONAL = "Operational"
    OUT_OF_SERVICE = "Out of Service"


class MasterMapFunction(enum.StrEnum):
    """Function definitions for MasterMap sites."""

    RAILWAY_STATION = "Railway Station"
    BUS_STATION = "Bus Station"
    COACH_STATION = "Coach Station"
    TRAM_STATION = "Tram Station"
    FERRY_TERMINAL = "Ferry Terminal"
    AIRPORT = "Airport"


class MasterMapFunctionTheme(enum.StrEnum):
    """Function theme definitions for MasterMap sites."""

    ROAD_TRANSPORT = "Road Transport"
    RAIL_TRANSPORT = "Rail Transport"
    WATER_TRANSPORT = "Water Transport"
    AIR_TRANSPORT = "Air Transport"


class MasterMapPaths(enum.StrEnum):
    """MasterMap paths definitions."""

    LENGTH = "length"
    PROVENANCE = "provenance"

    @classmethod
    def get_layer_name(cls) -> str:
        """Return the name of the layer for MasterMap paths."""
        return "path_link"

    @classmethod
    def get_rural_moorland_path_provenance(cls) -> list[str]:
        """Return the provenance string definitions for rural moorland paths."""
        return [
            "OS Rural And OS Height",
            "OS Moorland And OS Height",
            "OS Moorland And Interpolated OS Height",
            "OS Moorland And Low Confidence OS Height",
            "OS Rural And Low Confidence OS Height",
            "OS Rural And Interpolated OS Height",
        ]


class NationalCycleNetworkCols(enum.StrEnum):
    """Column definitions for the National Cycle Network."""

    ID = "SegmentID"
    DESCRIPTION = "Desc_"
    GREENWAY = "Greenway"
    ROUTE_TYPE = "RouteType"
    ROUTE_NUMBER = "RouteNo"
    LINK_NUMBER = "LinkNo"
    SURFACE = "Surface"
    QUALITY = "Quality"
    LIGHTING = "Lighting"
    ROAD_CLASS = "RoadClass"

    @classmethod
    def rename_map(cls) -> dict[str, str]:
        """Return mapping of column names to standardized names."""
        return {
            NationalCycleNetworkCols.ID: "id",
            NationalCycleNetworkCols.DESCRIPTION: "description",
            NationalCycleNetworkCols.GREENWAY: "greenway",
            NationalCycleNetworkCols.ROUTE_TYPE: "route_type",
            NationalCycleNetworkCols.ROUTE_NUMBER: "route_number",
            NationalCycleNetworkCols.LINK_NUMBER: "link_number",
            NationalCycleNetworkCols.SURFACE: "surface",
            NationalCycleNetworkCols.QUALITY: "quality",
            NationalCycleNetworkCols.LIGHTING: "lighting",
            NationalCycleNetworkCols.ROAD_CLASS: "road_class",
        }


class AssetTypes(enum.StrEnum):
    """Asset Type definitions."""

    ROAD = "road"
    RAIL = "rail"


class MasterMapHighwaysCols(enum.StrEnum):
    """Column definitions for MasterMap Highways."""

    ID = "toid"
    ROAD_STRUCTURE = "road_structure"
    START_GRADE_SEPARATION = "start_grade_separation"
    END_GRADE_SEPARATION = "end_grade_separation"

    @classmethod
    def get_layer_name(cls) -> str:
        """Return the name of the layer for OS roads."""
        return "road_link"


class OSRoadLookupCols(enum.StrEnum):
    """Column definitions for OS Road Lookup."""

    MASTERMAP_ID = "Roadlink_Id"
    OS_OPEN_ROADS_ID = "OSOpenRoads_RoadLinkIdentifier"


class IMD(enum.StrEnum):
    """Index of Multiple Deprivation column definitions."""

    LSOA_CODE = "LSOA code (2021)"
    DECILE = (
        "Index of Multiple Deprivation (IMD) Decile (where 1 is most deprived 10% of LSOAs)"
    )

    @classmethod
    def ignition_upper_bound(cls) -> int:
        """Return the upper bound for ignition potential based on IMD decile."""
        return 3


class LSOA(enum.StrEnum):
    """LSOA column definitions."""

    CODE = "CODE"


class ColourMaps(enum.StrEnum):
    """Matplotlib colour map definitions."""

    GREEN_YELLOW_RED = "RdYlGn_r"
    ORANGES = "Oranges"
    ROYAL_BLUE = "royalblue"
    DARK_ORANGE = "darkorange"
    REDS = "Reds"
    BLUES = "Blues"
    PURPLES = "Purples"
    VIRIDIS = "viridis"


class HexColourCodes(enum.StrEnum):
    """Hex colour code definitions."""

    BLACK = "000000"
    WHITE = "FFFFFF"
    DARK_GREY = "a9a9a9"
    GREY = "808080"
    LIGHT_GREEN = "90ee90"
    PALE_VIOLET_RED = "db7093"
    DARK_BLUE = "00008b"
    TEAL = "008080"
    GOLD = "ffd700"
    DARK_ORANGE = "ff8c00"
    RED = "F8696B"
    DARK_RED = "8b0000"
    GREEN = "63BE7B"
    YELLOW = "FFEB84"


class LikelihoodCategories(enum.StrEnum):
    """Risk category definitions."""

    VERY_HIGH = "Very High"
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"
    VERY_LOW = "Very Low"

    @classmethod
    def get_likelihood_bands(cls) -> dict[LikelihoodCategories, tuple[int, int]]:
        """Return a dictionary of risk bands for each risk category."""
        return {
            LikelihoodCategories.VERY_LOW: (0, 20),
            LikelihoodCategories.LOW: (20, 40),
            LikelihoodCategories.MEDIUM: (40, 60),
            LikelihoodCategories.HIGH: (60, 80),
            LikelihoodCategories.VERY_HIGH: (80, 100),
        }

    @classmethod
    def get_likelihood_band_colours(cls) -> dict[LikelihoodCategories, str]:
        """Return a dictionary of colours for each risk category."""
        return {
            LikelihoodCategories.VERY_LOW: HexColourCodes.DARK_BLUE,
            LikelihoodCategories.LOW: HexColourCodes.TEAL,
            LikelihoodCategories.MEDIUM: HexColourCodes.GOLD,
            LikelihoodCategories.HIGH: HexColourCodes.DARK_ORANGE,
            LikelihoodCategories.VERY_HIGH: HexColourCodes.DARK_RED,
        }


@dataclasses.dataclass
class CellStyle:
    """Cell style definitions for risk summary spreadsheet."""

    fill_colour: str
    text_colour: str
    bold: bool
    border: openpyxl.styles.Border | None



