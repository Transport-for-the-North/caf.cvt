"""Apply functional rules to hazard likelihood datasets, and normalise."""

### LOAD LIBRARIES
import functools
import logging
import pathlib
import warnings
import zipfile

import contextily as ctx
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import shapely
import sklearn
import xarray as xr
import xclim
import xyzservices
from pyogrio.errors import DataLayerError, DataSourceError
from rasterio.features import rasterize
from shapely.geometry import Polygon, box

from caf.cvt import cleaning_funcs, definitions, model_config

plt.switch_backend("Agg")  # Use non-interactive backend for plotting

# LOGGING

LOG = logging.getLogger(__name__)

# FILTER WARNINGS

# This warning is raised in this model where geopandas overlays take place with large spatial
# datasets. Since the model is designed to handle large datasets, and overlays are expected to
# be complex and time-consuming, we can safely ignore this warning. If the processing time
# becomes unreasonably long, it may be worth investigating an alternative approach.
warnings.filterwarnings(
    "ignore",
    message=r".*organizePolygons\(\) received a polygon with more than 100 parts.*",
    category=RuntimeWarning,
)

# MODULE CONSTANTS

_NUM_MATRIX_VARIABLES = 2

_CCRA_RISK_BANDS = {
    1: (1, 2),
    2: (3, 4),
    3: (5, 9),
    4: (10, 16),
    5: (17, 25)
}

_SCORE_BINS = [-np.inf, 1.5, 2.5, 3.5, 4.5, np.inf]
_SCORE_LABELS = [1, 2, 3, 4, 5]

_INDEX_KEY_COLUMNS = [
    definitions.GEOMETRY_COL,
    definitions.ClimateDimensions.X,
    definitions.ClimateDimensions.Y
]

_CHESS_SCAPE_GRID_SIZE_KM = 1

_GROUND_STABILITY_NEAREST_JOIN_MAX_DISTANCE = 1000

_COASTAL_EROSION_YEAR_SCENARIO_MAP = { # TODO (DJ): Update with new scenario definitions
    "2055": definitions.Scenarios.CURRENT,
    "2105": definitions.Scenarios.FUTURE_2DEG
}

_NUM_TILES_DONE = 0
_FLOODING_PIXEL_SIZE_M = 2
_FLOODING_TILE_SIZE_PIXELS = 2048

_KELVIN_TO_CELSIUS_OFFSET = 273.15
_SECONDS_TO_DAYS_MULTIPLIER = 86400  # Number of seconds in a day

_DROUGHT_ACCUMULATION_PERIOD_MONTHS = 6

_PLOT_ALPHA_BASEMAP = 0.7
_PLOT_ALPHA_NO_BASEMAP = 1.0

CARTO_POSITRON_LIGHT = "https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}.png?key="
CARTO_API_KEY = "cb1_2ruq_1_a41dfaf6a0142c853f2d6bf8"


### GENERAL FUNCTIONS

def _drop_lat_lon_coords(
    climate_data: xr.DataArray | xr.Dataset,
) -> xr.DataArray | xr.Dataset:
    """Drop auxiliary lat/lon coordinates while keeping x/y indexed processing."""
    coord_names = [
        coord_name
        for coord_name in [
            definitions.ClimateDimensions.LAT, definitions.ClimateDimensions.LON
        ]
        if coord_name in climate_data.coords and coord_name not in climate_data.dims
    ]
    if not coord_names:
        return climate_data
    return climate_data.reset_coords(names=coord_names, drop=True)


def _calculate_climate_intensity(
    climate_data: xr.DataArray,
    quantile: float,
) -> xr.DataArray:
    """Calculate climate intensity as a percentile over time for each grid cell."""
    if not 0 < quantile < 1:
        raise ValueError("quantile must be between 0 and 1.")
    if (
        definitions.ClimateDimensions.TIME not in climate_data.dims
        or definitions.ClimateDimensions.Y not in climate_data.dims
        or definitions.ClimateDimensions.X not in climate_data.dims
    ):
        raise ValueError("climate_data must include time, y, and x dimensions.")

    # .stack here is appropriate for xarray DataArray rather than .melt
    stacked = climate_data.stack( # noqa: PD013
        spatial_cell=(definitions.ClimateDimensions.Y, definitions.ClimateDimensions.X)
    )
    # .notnull here is appropriate for xarray DataArray rather than .notna
    valid_stacked = stacked.where(
        stacked.notnull().any(dim=definitions.ClimateDimensions.TIME), # noqa: PD004
        drop=True
    )

    if valid_stacked.sizes.get("spatial_cell", 0) == 0: # If no valid cells exist
        return _drop_lat_lon_coords(
            xr.full_like(climate_data.isel(time=0, drop=True), np.nan, dtype=float)
        )

    intensity = valid_stacked.quantile(
        quantile,
        dim=definitions.ClimateDimensions.TIME,
        skipna=True
    )
    # .unstack here is appropriate for xarray DataArray rather than .pivot_table
    intensity = intensity.unstack("spatial_cell")  # noqa: PD010
    intensity = intensity.drop_vars("quantile", errors="ignore")
    return _drop_lat_lon_coords(intensity)


def _calculate_threshold_frequency(
    climate_data: xr.DataArray,
    thresholds: dict[str, float],
    *,
    comparison: str = "above",
) -> xr.Dataset:
    """Calculate average annual threshold-event frequency for each CHESS-SCAPE grid cell."""
    if not thresholds:
        raise ValueError("thresholds must contain at least one threshold.")
    if comparison not in {"above", "below"}:
        raise ValueError("comparison must be either 'above' or 'below'.")
    frequency_data = {}
    # notnull() used instead of notna() for xarray DataArray compatibility
    valid_cells = climate_data.notnull().any(dim=definitions.ClimateDimensions.TIME)  # noqa: PD004

    for metric_name, threshold in thresholds.items():
        if comparison == "above":
            threshold_events = climate_data > threshold
        else:
            threshold_events = climate_data < threshold

        threshold_events = threshold_events.where(
            climate_data.notnull().any(dim=definitions.ClimateDimensions.TIME) # noqa: PD004
        )

        frequency = (
            threshold_events
            .groupby(f"{definitions.ClimateDimensions.TIME}.year")
            .sum(dim=definitions.ClimateDimensions.TIME, skipna=True)
            .mean(dim="year", skipna=True)
        )
        frequency_data[metric_name] = frequency.where(valid_cells)

    return _drop_lat_lon_coords(xr.Dataset(frequency_data))


def _convert_kelvin_to_celsius(temp_da: xr.DataArray) -> xr.DataArray:
    """Convert temperature from Kelvin to Celsius."""
    temp_da = temp_da - _KELVIN_TO_CELSIUS_OFFSET
    temp_da.attrs["units"] = "degC"
    return temp_da

def _convert_precip_to_mm_per_day(precip_da: xr.DataArray) -> xr.DataArray:
    """Convert precipitation from kg m-2 s-1 to mm/day."""
    precip_da = precip_da * _SECONDS_TO_DAYS_MULTIPLIER
    precip_da.attrs["units"] = "mm d-1"
    return precip_da


def _combine_climate_variables(
    climate_data: xr.Dataset,
    variable_weights: dict[str, float],
    output_name: str,
    *,
    normalise_weights: bool = True,
) -> xr.Dataset:
    """Combine weighted climate variables into a single metric variable."""
    if not isinstance(climate_data, xr.Dataset):
        raise TypeError("climate_data must be an xarray.Dataset.")
    if not variable_weights:
        raise ValueError("variable_weights must contain at least one variable.")

    missing_vars = [name for name in variable_weights if name not in climate_data.data_vars]
    if missing_vars:
        missing_vars_str = ", ".join(sorted(missing_vars))
        raise ValueError(f"Variables not found for combination: {missing_vars_str}")

    total_weight = sum(variable_weights.values())
    if normalise_weights and total_weight <= 0:
        raise ValueError("Sum of variable_weights must be greater than 0 when normalising.")

    output = climate_data.copy()
    first_var = next(iter(variable_weights))
    combined = xr.zeros_like(output[first_var], dtype=float)

    for variable_name, weight in variable_weights.items():
        combined = combined + (output[variable_name] * weight)

    if normalise_weights:
        combined = combined / total_weight

    output[output_name] = combined
    return output


def _threshold_classify(
    climate_data: xr.Dataset,
    thresholds: dict[str, dict[int, float]],
    comparison: dict[str, str],
) -> xr.Dataset:
    """Classify climate metric variables into score categories from threshold mappings."""
    classified = xr.Dataset(coords=climate_data.coords)

    for metric_name, class_thresholds in thresholds.items():
        if not class_thresholds:
            raise ValueError(f"Threshold mapping for '{metric_name}' cannot be empty.")
        metric_comparison = comparison.get(metric_name, "above") # Default to "above"
        if metric_comparison not in {"above", "below"}:
            raise ValueError(
                f"comparison for metric '{metric_name}' must be either 'above' or 'below'."
            )

        if metric_name == definitions.ClimateExposureTypes.INTENSITY:
            target_vars = [
                name
                for name in climate_data.data_vars
                if name.endswith(f"_{definitions.ClimateExposureTypes.INTENSITY}")
            ]
        elif metric_name == definitions.ClimateExposureTypes.FREQUENCY:
            target_vars = [
                name
                for name in climate_data.data_vars
                if name.endswith(f"_{definitions.ClimateExposureTypes.FREQUENCY}")
            ]
        else:
            raise ValueError(f"Unknown metric key '{metric_name}' in thresholds mapping.")

        if not target_vars:
            raise ValueError(f"No target variables found for metric key '{metric_name}'.")

        sorted_thresholds = sorted(class_thresholds.items())
        base_class = sorted_thresholds[0][0]

        for variable_name in target_vars:
            data = climate_data[variable_name]
            variable_class = xr.full_like(data, fill_value=np.nan, dtype=float)
            variable_class = xr.where(
                data.notnull(),  # noqa: PD004, notna() unavailable for xr.DataArray
                base_class, # base class
                variable_class
            )
            for class_value, threshold in sorted_thresholds:
                if metric_comparison == "above":
                    variable_class = xr.where(data >= threshold, class_value, variable_class)
                else:
                    variable_class = xr.where(data <= threshold, class_value, variable_class)
            classified[variable_name] = variable_class

    return classified


def ccra_matrix_calculate(
    climate_data: xr.Dataset,
    matrix_variables: list,
    composite_range: tuple[float, float],
    output_name: str,
) -> xr.Dataset:
    """Calculate composite index using CCRA matrix with 1-5 values.

    Calculate a composite index based on the product of two matrix variables, and classify
    it according to predefined risk bands if the composite range is (1, 5).

    Parameters
    ----------
    climate_data: xr.Dataset
        Dataset containing the matrix variables.
    matrix_variables: list
        List of two variable names to be used in the matrix calculation.
    composite_range: tuple[float, float]
        Range of composite index values. Must be either (1, 5) or (1, 25).
    output_name: str
        Name of the output variable in the dataset.

    Returns
    -------
    xr.Dataset
        Dataset with the composite index added as a new variable.
    """
    if not isinstance(climate_data, xr.Dataset):
        raise TypeError("climate_data must be an xarray.Dataset.")

    if len(matrix_variables) != _NUM_MATRIX_VARIABLES:
        raise ValueError("matrix_variables must contain exactly two variable names.")

    if composite_range not in [(1, 5), (1, 25)]:
        raise ValueError("composite_range must be either (1, 5) or (1, 25).")

    # .notnull() is used instead of .notna() since these are xr.DataArray objects
    composite_index = xr.where(
        (
            climate_data[matrix_variables[0]].notnull()  # noqa: PD004
            & climate_data[matrix_variables[1]].notnull()  # noqa: PD004
        ),
        climate_data[matrix_variables[0]] * climate_data[matrix_variables[1]],
        np.nan
    )

    if composite_range == (1, 5):
        for class_value, threshold_range in _CCRA_RISK_BANDS.items():
            composite_index = xr.where(
                (
                    (composite_index >= threshold_range[0])
                    & (composite_index <= threshold_range[1])
                ),
                class_value,
                composite_index
            )

    climate_data[output_name] = composite_index
    return climate_data



def min_max_scaling_pair(
    data: pd.DataFrame,
    pairs: list[tuple[str, str]],
    feature_range: tuple[int, int],
) -> pd.DataFrame:
    """Scale paired columns jointly using Min-Max scaling.

    For each tuple (col_current, col_future) in `pairs`, this function computes a
    single minimum and maximum across the combined values of both columns and
    applies a shared `sklearn.preprocessing.MinMaxScaler` with the provided
    `feature_range`. This ensures the two columns in each pair are scaled
    using the same mapping so they are directly comparable.

    Parameters
    ----------
        data: pd.DataFrame
            DataFrame containing the columns to be scaled.
        pairs: list[Tuple[str, str]])
            List of 2-tuples of column names. Each tuple specifies a pair of
            columns that will share a single scaler.
        feature_range: Tuple[int, int], optional
             Desired range of the transformed data.

    Returns
    -------
    pd.DataFrame:
        The original DataFrame with the specified columns scaled in-place.
    """
    scaler = sklearn.preprocessing.MinMaxScaler(feature_range=feature_range)
    for col_current, col_future in pairs:
        # Combine both columns into one array for global min/max
        combined_values = data[[col_current, col_future]].to_numpy().flatten().reshape(-1, 1)
        combined_values = combined_values[~pd.isna(combined_values)].reshape(-1, 1)

        if combined_values.size == 0:
            raise ValueError(f"No valid values found for pair ({col_current}, {col_future})")

        if data[col_current].notna().sum() == 0:
            raise ValueError(f"{col_current} contains no valid values")
        if data[col_future].notna().sum() == 0:
            raise ValueError(f"{col_future} contains no valid values")

        scaler.fit(combined_values)

        # Transform each column using the same scaler
        data.loc[data[col_current].notna(), col_current] = (
            scaler.transform(data.loc[data[col_current].notna(), [col_current]].to_numpy())
            .clip(*feature_range)
            .flatten()
        )
        data.loc[data[col_future].notna(), col_future] = (
            scaler.transform(data.loc[data[col_future].notna(), [col_future]].to_numpy())
            .clip(*feature_range)
            .flatten()
        )

    return data


def min_max_scaling_pair_raster(
    stack: np.ndarray,
    pairs: list[tuple[int, int]],
    feature_range: tuple[int, int],
) -> np.ndarray:
    """Apply min-max scaling to pairs of raster bands in a stack."""
    out_min, out_max = feature_range

    for current_band, future_band in pairs:
        current = stack[current_band]
        future = stack[future_band]

        combined_min = np.nanmin(np.nanmin(current), np.nanmin(future))
        combined_max = np.nanmax(np.nanmax(current), np.nanmax(future))

        if combined_max == combined_min:
            current_scaled = np.full_like(current, out_min)
            future_scaled = np.full_like(future, out_min)
        else:
            current_scaled = (current - combined_min) / (combined_max - combined_min) * (
                out_max - out_min
            ) + out_min
            future_scaled = (future - combined_min) / (combined_max - combined_min) * (
                out_max - out_min
            ) + out_min

        current_scaled[np.isnan(current)] = np.nan
        future_scaled[np.isnan(future)] = np.nan

        stack[current_band] = current_scaled
        stack[future_band] = future_scaled

    return stack


def _create_ordered_risk_map(
    classes: list[str | int],
    feature_range: tuple[float, float],
) -> dict[str | int, float]:
    """Create an ordered risk map for the given classes and feature range."""
    min_val, max_val = feature_range

    if len(classes) == 1:
        return {classes[0]: min_val}

    step = (max_val - min_val) / (len(classes) - 1)
    return {risk_class: min_val + i * step for i, risk_class in enumerate(classes)}


def _spatial_infill_na_grids(
    hazard_exposure_grid: gpd.GeoDataFrame, variables: list[str]
) -> gpd.GeoDataFrame:
    """Apply spatial infilling to GeoDataFrame on given variables."""
    neighbours = gpd.sjoin(
        hazard_exposure_grid, hazard_exposure_grid, how="left", predicate="touches"
    )  # Find neighbouring grids

    # Calculate the average value of the neighbouring grids
    neighbours_avg = neighbours.groupby(neighbours.index)[
        [f"{var}_right" for var in variables]
    ].mean()

    for var in variables:
        # Set condition as variable is NA
        na_condition = hazard_exposure_grid[var].isna()

        # Fill with neighbour average
        hazard_exposure_grid.loc[na_condition, var] = hazard_exposure_grid.loc[
            na_condition
        ].index.map(neighbours_avg[f"{var}_right"])

    return hazard_exposure_grid


def _nearest_join_infilling(
    hazard_exposure_grid: gpd.GeoDataFrame,
    variables: list[str],
    max_distance: int,
    prev_na_count: int,
) -> gpd.GeoDataFrame:
    """Fill remaining NA values using nearest-join spatial infilling."""
    remaining_na = hazard_exposure_grid[hazard_exposure_grid[variables].isna().any(axis=1)]
    if remaining_na.empty:
        return hazard_exposure_grid

    nearest = gpd.sjoin_nearest(
        remaining_na,
        hazard_exposure_grid.drop(remaining_na.index),
        how="left",
        max_distance=max_distance,
    )

    # Calculate the average value of the neighbouring grids
    nearest_avg = nearest.groupby(nearest.index)[[f"{var}_right" for var in variables]].mean()

    for var in variables:
        na_condition = hazard_exposure_grid[var].isna()
        hazard_exposure_grid.loc[na_condition, var] = hazard_exposure_grid.loc[
            na_condition
        ].index.map(nearest_avg[f"{var}_right"])

    final_remaining = hazard_exposure_grid[variables].isna().sum().sum()
    filled_nearest = prev_na_count - final_remaining

    LOG.debug(
        "Nearest-join infilling with a %sm max distance filled %s NA values; %s remain",
        int(max_distance),
        int(filled_nearest),
        int(final_remaining),
    )

    for var in variables:
        hazard_exposure_grid[var] = hazard_exposure_grid[var].fillna(0)

    LOG.debug("Filled remaining %s NA values with 0", final_remaining)

    return hazard_exposure_grid


def _iterative_spatial_infilling(
    hazard_exposure_grid: gpd.GeoDataFrame,
    variables: list[str],
    max_iterations: int = 10,
    nearest_join_max_distance: int = 5000,
) -> gpd.GeoDataFrame:
    """Apply spatial infilling iteratively to GeoDataFrame on given variables."""
    prev_na_count = None
    total_na_count = hazard_exposure_grid[variables].isna().sum().sum()
    LOG.debug("Spatial infilling %s NA values.", total_na_count)

    for i in range(max_iterations):
        # Count current NA values
        current_na_count = hazard_exposure_grid[variables].isna().sum().sum()

        # Stop if all filled
        if current_na_count == 0:
            LOG.debug("All NA values filled after %s iterations.", i)
            return hazard_exposure_grid

        # Stop if no improvement
        if prev_na_count is not None and current_na_count == prev_na_count:
            LOG.debug(
                "No further improvement after %s iterations using spatial infilling. "
                "Switching to nearest join to fill remaining %s NA values.",
                i,
                current_na_count,
            )
            break

        prev_na_count = current_na_count

        hazard_exposure_grid = _spatial_infill_na_grids(hazard_exposure_grid, variables)

        new_na_count = hazard_exposure_grid[variables].isna().sum().sum()
        filled_this_iter = prev_na_count - new_na_count
        LOG.debug(
            "Iteration %s: filled %s NA values (%s remaining)",
            i + 1,
            int(filled_this_iter),
            int(new_na_count),
        )

    # Fallback: nearest join for remaining NAs
    return _nearest_join_infilling(
        hazard_exposure_grid=hazard_exposure_grid,
        variables=variables,
        max_distance=nearest_join_max_distance,
        prev_na_count=prev_na_count or 0,
    )



def _make_grid_cell(xmin: float, ymin: float, i: int, j: int, cell_size: int) -> Polygon:
    """Create a single grid cell polygon."""
    x0 = xmin + i * cell_size
    y0 = ymin + j * cell_size
    return box(x0, y0, x0 + cell_size, y0 + cell_size)


def _create_grid(
    xmin: float, ymin: float, xmax: float, ymax: float, cell_size: int
) -> gpd.GeoDataFrame:
    """Take bounds and a cell size and return a grid of the given size within the bounds."""
    rows = int(np.ceil((ymax - ymin) / cell_size))
    cols = int(np.ceil((xmax - xmin) / cell_size))

    grid_cells = [
        _make_grid_cell(xmin, ymin, i, j, cell_size) for i in range(cols) for j in range(rows)
    ]
    grid_ids = list(range(len(grid_cells)))
    return gpd.GeoDataFrame({
        "grid_id": grid_ids,
        definitions.GEOMETRY_COL: grid_cells
    }, crs=definitions.BNG_CRS)



def calculate_composite_score(
    risk_data: pd.DataFrame,
    output_col: definitions.RiskColumn,
    method: str = "WLC",
    weights: dict[definitions.RiskColumn, float] | None = None,
    ordering_weights: tuple[float, ...] | None = None
) -> pd.DataFrame:
    """Calculate composite scores using WLC, OWA or WOWA.

    WLC:
        Weighted arithmetic mean using hazard-specific weights.

    OWA:
        Ordered weighted average using rank-based weights.

    WOWA:
        Weighted ordered weighted average combining hazard-specific importance and rank-based
        weights.

    Parameters
    ----------
    risk_data : pd.DataFrame
        DataFrame containing the risk variables for each scenario.
    weights : dict[definitions.RiskColumn, float]
        Dictionary mapping risk columns to their corresponding weights.
    output_col : definitions.RiskColumn
        The name of the output column to store the composite score.
    method : str
        The method to use for calculating the composite score. Options include "WLC"
        (Weighted Linear Combination), "OWA" (Ordered Weighted Averaging), and "WOWA"
        (Weighted Ordered Weighted Averaging).

    Returns
    -------
    pd.DataFrame
        DataFrame with the composite score calculated for each scenario.
    """
    method = method.upper()
    if method not in {"WLC", "OWA", "WOWA"}:
        raise ValueError(f"Unsupported method: {method}")

    hazard_weights = np.array([float(weight) for weight in weights.values()], dtype=float)
    _validate_hazard_weights(hazard_weights)

    if method in {"OWA", "WOWA"}:
        ordering_array = np.array(ordering_weights, dtype=float)
        _validate_ordering_weights(ordering_weights, ordering_array)

    for scenario in definitions.Scenarios:
        score_columns = [f"{col.likelihood}_{scenario}" for col in weights]
        missing_columns = [col for col in score_columns if col not in risk_data.columns]
        if missing_columns:
            raise ValueError(
                f"Missing required score columns for {scenario}: {missing_columns}"
            )

        scenario_values = risk_data[score_columns].to_numpy(dtype=float)
        if np.isnan(scenario_values).any():
            raise ValueError(
                f"Missing risk values found for {scenario}; "
                f"composite scoring requires complete data."
            )

        if method == "WLC":
            scenario_scores = _calculate_wlc_scores(scenario_values, hazard_weights)
        elif method == "OWA":
            scenario_scores = _calculate_owa_scores(scenario_values, ordering_array)
        else:
            scenario_scores = _calculate_wowa_scores(
                scenario_values=scenario_values,
                hazard_weights=hazard_weights,
                ordering_weights=ordering_array,
            )

        risk_data[f"{output_col}_{scenario}"] = scenario_scores

    return risk_data


def _calculate_wlc_scores(
    scenario_values: np.ndarray,
    hazard_weights: np.ndarray,
) -> np.ndarray:
    """Calculate WLC scores for one scenario."""
    normalized_weights = hazard_weights / hazard_weights.sum()
    return scenario_values @ normalized_weights


def _calculate_owa_scores(
    scenario_values: np.ndarray,
    ordering_weights: np.ndarray,
) -> np.ndarray:
    """Calculate OWA scores for one scenario."""
    sorted_values = np.sort(scenario_values, axis=1)[:, ::-1]
    normalized_ordering_weights = ordering_weights / ordering_weights.sum()
    return sorted_values @ normalized_ordering_weights


def _calculate_wowa_scores(
    scenario_values: np.ndarray,
    hazard_weights: np.ndarray,
    ordering_weights: np.ndarray,
) -> np.ndarray:
    """Calculate WOWA scores for one scenario."""
    normalized_hazard_weights = hazard_weights / hazard_weights.sum()
    normalized_ordering_weights = ordering_weights / ordering_weights.sum()

    scores = np.empty(scenario_values.shape[0], dtype=float)
    for idx, row_values in enumerate(scenario_values):
        order = np.argsort(row_values)[::-1]
        sorted_values = row_values[order]
        sorted_importance_weights = normalized_hazard_weights[order]

        # Importance weights p must sum to 1
        cumulative_importance = np.concatenate(([0.0], np.cumsum(sorted_importance_weights)))
        # Build monotone quantifier phi from OWA rank-weights on equally spaced positions
        quantifier_x = np.linspace(0.0, 1.0, len(normalized_ordering_weights) + 1)
        quantifier_y = np.concatenate(([0.0], np.cumsum(normalized_ordering_weights)))
        phi_at_cumulative_importance = np.interp(
            cumulative_importance,
            quantifier_x,
            quantifier_y,
        )
        # Effective weights are phi(P_i) - phi(P_{i-1})
        effective_weights = np.diff(phi_at_cumulative_importance)

        scores[idx] = np.dot(sorted_values, effective_weights)

    return scores


def _validate_ordering_weights(
        ordering_weights: np.ndarray,
        ordering_array: np.ndarray
    ) -> None:
    """Validate ordering weights for OWA and WOWA calculation."""
    if ordering_weights is None:
        raise ValueError("ordering_weights must be provided.")
    if np.isnan(ordering_array).any():
        raise ValueError("ordering_weights must not contain missing values.")
    if np.any(ordering_array < 0):
        raise ValueError("ordering_weights must be non-negative.")
    if not np.isclose(ordering_array.sum(), 1):
        raise ValueError("ordering_weights must sum to 1.")


def _validate_hazard_weights(hazard_weights: np.ndarray) -> None:
    """Validate hazard weights for composite score calculation."""
    if np.isnan(hazard_weights).any():
        raise ValueError("Hazard weights must not contain missing values.")
    if np.any(hazard_weights < 0):
        raise ValueError("All hazard weights must be non-negative.")
    if np.isclose(hazard_weights.sum(), 0):
        raise ValueError("At least one hazard weight must be greater than zero.")


def _overlay_and_clean(
    *hazard_layers: gpd.GeoDataFrame,
    target_crs: str,
    how: str = "union",
) -> gpd.GeoDataFrame:
    """Overlay any number of GeoDataFrames with a union (default), then clean to polygons."""
    clean_layers: list[gpd.GeoDataFrame] = []
    for i, hazard_data in enumerate(hazard_layers):
        if hazard_data is None or len(hazard_data) == 0:
            continue
        if hazard_data.crs is None:
            raise ValueError(f"Layer {i} has no CRS. Set one first.")
        if hazard_data.crs != target_crs:
            hazard_data_clean = hazard_data.to_crs(target_crs)
        else:
            hazard_data_clean = hazard_data

        clean_layers.append(hazard_data_clean)

    if not clean_layers:
        return gpd.GeoDataFrame(geometry=[], crs=target_crs)

    # Sequential union overlay (reduce) keeping all geometry data
    hazard_overlay = clean_layers[0]
    for clean_hazard in clean_layers[1:]:
        hazard_overlay = gpd.overlay(
            hazard_overlay, clean_hazard, how=how, keep_geom_type=False
        )

        # Drop non-area geometries
        geom_types = hazard_overlay.geometry.type
        num_points = (geom_types == "Point").sum() + (geom_types == "MultiPoint").sum()
        num_lines = (geom_types == "LineString").sum() + (
            geom_types == "MultiLineString"
        ).sum()
        hazard_overlay = hazard_overlay[
            (geom_types.isin(["Polygon", "MultiPolygon", "GeometryCollection"]))
        ]
        hazard_overlay = cleaning_funcs.validate_geometries(hazard_overlay)
        hazard_overlay = hazard_overlay.reset_index(drop=True)
        LOG.debug(
            "Overlay dropped %s points and %s lines, and kept %s area geometries",
            int(num_points),
            int(num_lines),
            len(hazard_overlay),
        )

        # Standardise to polygons
        hazard_overlay = cleaning_funcs.explode_to_polygons(hazard_overlay)

        # Ensure correct CRS
        hazard_overlay = hazard_overlay.set_crs(target_crs, allow_override=True)

    return hazard_overlay


def plot_choropleth(
    risk_data: gpd.GeoDataFrame,
    column: str | definitions.RiskColumn,
    title: str,
    out_path: pathlib.Path,
    *,
    feature_range: tuple[int, int],
    linewidth: float = 0.1,
    edgecolor: str | None = "black",
    basemap_source: xyzservices.TileProvider | str | None = None,
    cmap_column: definitions.RiskColumn | None = None,
) -> None:
    """Plot a choropleth map of the given column in the risk data.

    For a given column, this function plots two choropleth maps side by side: one for each
    scenario. The maps are saved to the specified output path.

    Parameters
    ----------
    risk_data : gpd.GeoDataFrame
        GeoDataFrame containing the risk data to plot.
    column : str | definitions.RiskColumn
        Base column name (without scenario suffix), or a RiskColumn.
    title : str
        The title for the plots.
    out_path : pathlib.Path
        The path to save the output plot.
    feature_range : tuple[int, int]
        The range of values to use for the color scale.
    linewidth : float, optional
        The width of the lines between polygons, by default 0.1.
    edgecolor : str | None, optional
        The color of the edges of the polygons, by default "black".
    basemap_source : xyzservices.TileProvider | str | None, optional
        The source for the basemap tiles. If none, no basemap is added. By default None.
    cmap_column : definitions.RiskColumn | None, optional
        RiskColumn used to derive colormap when `column` is passed as string.

    Returns
    -------
    None
    """
    if basemap_source is not None:
        risk_data = risk_data.to_crs(epsg=3857)

    if isinstance(column, definitions.RiskColumn):
        column_base = str(column)
        cmap = column.get_cmap()
    else:
        if cmap_column is None:
            raise ValueError("cmap_column is required when column is passed as a string.")
        column_base = column
        cmap = cmap_column.get_cmap()

    _fig, ax = plt.subplots(1, len(definitions.Scenarios), figsize=(16, 8))
    score_labels = list(range(feature_range[0], feature_range[1] + 1))
    score_bins = [feature_range[0] - 0.5] + [s + 0.5 for s in score_labels]
    discrete_cmap = plt.get_cmap(cmap, len(score_labels))

    for axis, scenario in zip(
        ax,
        [
            definitions.Scenarios.CURRENT,
            definitions.Scenarios.FUTURE_2DEG,
            definitions.Scenarios.FUTURE_4DEG
        ],
        strict=False
    ):
        scenario_col = f"{column_base}_{scenario}"
        plot_data = risk_data[[scenario_col, definitions.GEOMETRY_COL]].copy()
        plot_data["class"] = pd.cut(
            plot_data[scenario_col],
            bins=score_bins,
            labels=score_labels,
            include_lowest=True,
        )
        plot_data.plot(
            column="class",
            cmap=discrete_cmap,
            categorical=True,
            linewidth=linewidth,
            ax=axis,
            edgecolor=edgecolor,
            legend=True,
            legend_kwds={"title": "Score"},
            missing_kwds={"color": "lightgrey", "label": "No data"},
            alpha=_PLOT_ALPHA_BASEMAP
            if basemap_source is not None
            else _PLOT_ALPHA_NO_BASEMAP,
        )
        if basemap_source is not None:
            ctx.add_basemap(axis, source=basemap_source)
        axis.set_title(f"{title} - {scenario.title()}")
        axis.set_axis_off()

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def _plot_raster_choropleth(
    raster: np.ndarray,
    column: definitions.RiskColumn,
    *,
    band_current: int,
    band_future: int,
    title: str,
    out_path: pathlib.Path,
    feature_range: tuple[int, int],
) -> None:
    """Plot a raster choropleth for the current and future bands."""
    fig, ax = plt.subplots(1, 2, figsize=(16, 8))

    cmap = column.get_cmap()

    im = {}
    for axis, band_title, band in (
        (ax[0], definitions.Scenarios.CURRENT.title(), band_current),
        (ax[1], definitions.Scenarios.FUTURE_2DEG.title(), band_future),
    ):
        im[band] = axis.imshow(
            raster[band], cmap=cmap, vmin=feature_range[0], vmax=feature_range[1]
        )
        axis.set_title(f"{title} - {band_title}")
        axis.set_axis_off()
    fig.colorbar(im[band_current], ax=ax)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def _validate_index(
    index: gpd.GeoDataFrame,
    index_vars: list[str | definitions.RiskColumn],
    feature_range: tuple[int, int]
) -> None:
    """Validate a given index."""
    na_counts = index.isna().sum()
    if na_counts.any():
        LOG.warning("Index contains missing values: \n%s", na_counts[na_counts > 0])

    for scenario in definitions.Scenarios:
        for var in index_vars:
            col = f"{var}_{scenario}"
            if col not in index.columns:
                raise ValueError(f"Missing column: {col}")
            valid_values = index[col].dropna()
            if not valid_values.between(feature_range[0], feature_range[1]).all():
                raise ValueError(
                    f"{var.replace('_', ' ').title()} for {scenario} "
                    f"contains values outside {feature_range[0]}-{feature_range[1]}."
                )
            if not valid_values.isin(range(feature_range[0], feature_range[1] + 1)).all():
                raise ValueError(
                    f"{var.replace('_', ' ').title()} for {scenario} "
                    f"contains non-integer values within "
                    f"{feature_range[0]}-{feature_range[1]}."
                )


def _validate_raster_index_tile(
    index_tile: np.ndarray, feature_range: tuple[float, float]
) -> None:
    """Validate a given raster index."""
    valid_mask = np.isfinite(index_tile)

    if not valid_mask.any():
        LOG.debug("Raster index tile contains no valid values.")
        return

    min_val = index_tile[valid_mask].min()
    max_val = index_tile[valid_mask].max()

    if min_val < feature_range[0] or max_val > feature_range[1]:
        raise ValueError(
            f"Raster index contains values outside {feature_range[0]}-{feature_range[1]}."
        )


def _audit_index(
    index: gpd.GeoDataFrame | np.ndarray,
    index_vars: list[str | definitions.RiskColumn],
    out_path: pathlib.Path,
    feature_range: tuple[int, int],
    cmap_column: definitions.RiskColumn | None = None,
) -> None:
    """Audit a given index."""
    out_path.mkdir(parents=True, exist_ok=True)

    for var in index_vars:
        if isinstance(var, definitions.RiskColumn):
            title_var = str(var)
            plot_cmap_column = None
        else:
            title_var = var
            plot_cmap_column = cmap_column
        # Plot Choropleth Maps for each variable
        plot_choropleth(
            risk_data=index,
            column=var,
            title=f"{title_var.replace('_', ' ').title()}",
            out_path=out_path / f"{var}_choropleth.png",
            feature_range=feature_range,
            basemap_source=CARTO_POSITRON_LIGHT + CARTO_API_KEY,
            cmap_column=plot_cmap_column,
        )


def _audit_raster_index(
    index: np.ndarray,
    index_vars: list[definitions.RiskColumn],
    out_path: pathlib.Path,
    feature_range: tuple[int, int],
) -> None:
    """Audit a given raster index."""
    out_path.mkdir(parents=True, exist_ok=True)

    for var in index_vars:
        band_current, band_future = definitions.FloodingBands.get_band_map()[var]
        # Plot Choropleth Maps for each variable
        _plot_raster_choropleth(
            raster=index,
            column=var,
            band_current=band_current,
            band_future=band_future,
            title=f"{var.replace('_', ' ').title()}",
            out_path=out_path / f"{var}_choropleth.png",
            feature_range=feature_range,
        )


def _rasterize_flooding_layer(
    flooding_layer: gpd.GeoDataFrame,
    *,
    risk_column: str,
    transform: rasterio.transform.Affine,
    width: int,
    height: int,
) -> np.ndarray:
    """Convert a flooding layer into a raster array."""
    flooding_risk = flooding_layer.copy()

    shapes = list(zip(flooding_risk.geometry, flooding_risk[risk_column], strict=False))
    return rasterize(
        shapes,
        out_shape=(height, width),
        transform=transform,
        fill=0,
        dtype="float32",
        all_touched=False,  # only take values if cell center is within the polygon
    )


# FUNCTIONAL RULES


def apply_functional_rules(config: model_config.Config, boundary: gpd.GeoDataFrame) -> None:
    """
    Apply functional rules to hazard datasets and spatially combine to generate risk indices.

    Create extreme weather, flooding, ground stability, and coastal erosion risk indices by
    combining spatially, either on a shared grid or via spatial overlay. Uses functional rules
    to normalise and classify risk levels.

    Parameters
    ----------
    config : Config
        Main config for the model, containing paths and settings.
    boundary : GeoDataFrame
        Boundary of the study area used for spatial operations.
    """
    if config.switches.extreme_weather:
        _extreme_weather_index(config, boundary)
    if config.switches.flooding:
        _flooding_index(config, boundary)
    if config.switches.ground_stability:
        _ground_stability_index(config)
    if config.switches.coastal_erosion:
        _coastal_erosion_index(config)


## HAZARDS

### EXTREME WEATHER


def _extreme_weather_index(config: model_config.Config, boundary: gpd.GeoDataFrame) -> None:
    """Combine extreme heat, cold weather, drought and storm indexes into a single index."""
    LOG.info("Calculating extreme weather risk index...")
    if pathlib.Path.exists(config.paths.extreme_heat_index_model_interim_output):
        LOG.info("Loading extreme heat index from file.")
        extreme_heat = gpd.read_file(config.paths.extreme_heat_index_model_interim_output)
    else:
        extreme_heat = _extreme_heat_index(config, boundary)

    if pathlib.Path.exists(config.paths.cold_weather_index_model_interim_output):
        LOG.info("Loading cold weather index from file.")
        cold_weather = gpd.read_file(config.paths.cold_weather_index_model_interim_output)
    else:
        cold_weather = _cold_weather_index(config, boundary)

    if pathlib.Path.exists(config.paths.drought_index_model_interim_output):
        LOG.info("Loading drought index from file.")
        drought = gpd.read_file(config.paths.drought_index_model_interim_output)
    else:
        drought = _drought_index(config, boundary)

    if pathlib.Path.exists(config.paths.storm_index_model_interim_output):
        LOG.info("Loading storm index from file.")
        storm = gpd.read_file(config.paths.storm_index_model_interim_output)
    else:
        storm = _storm_index(config, boundary)

    if pathlib.Path.exists(config.paths.wildfire_index_model_interim_output):
        LOG.info("Loading wildfire index from file.")
        wildfire = gpd.read_file(config.paths.wildfire_index_model_interim_output)
    else:
        wildfire = _wildfire_index(config, boundary)


    LOG.info("Combining extreme heat, cold weather, drought and storm indexes.")
    extreme_weather_index = functools.reduce(
        lambda left, right: left.merge(
            right,
            on=_INDEX_KEY_COLUMNS,
            how="inner",
            validate="one_to_one"
        ),
        [extreme_heat, cold_weather, drought, storm, wildfire]
    )

    method, ordering_weights = (
        config.weights.main_hazard_composite_settings(definitions.MainHazards.EXTREME_WEATHER)
    )

    extreme_weather_index = calculate_composite_score(
        extreme_weather_index,
        output_col=definitions.MainHazards.EXTREME_WEATHER.likelihood,
        method=method,
        weights=config.weights.main_hazard_weights(definitions.MainHazards.EXTREME_WEATHER),
        ordering_weights=ordering_weights,
    )


    for scenario in definitions.Scenarios:
        col = f"{definitions.MainHazards.EXTREME_WEATHER.likelihood}_{scenario}"
        extreme_weather_index[col] = pd.cut(
            extreme_weather_index[col],
            bins=_SCORE_BINS,
            labels=_SCORE_LABELS,
            include_lowest=True,
        ).astype(int)

    _validate_index(
        index=extreme_weather_index,
        index_vars=[definitions.MainHazards.EXTREME_WEATHER.likelihood],
        feature_range=(1, 5)
    )

    _audit_index(
        index=extreme_weather_index,
        index_vars=[definitions.MainHazards.EXTREME_WEATHER.likelihood],
        out_path=config.paths.extreme_weather_audit,
        feature_range=(1, 5),
        cmap_column=definitions.MainHazards.EXTREME_WEATHER
    )

    cleaning_funcs.write_to_file(
        data=extreme_weather_index,
        output_path=config.paths.extreme_weather_index_model_interim_output
    )

    LOG.info("Extreme weather risk index calculation complete.")


#### EXTREME HEAT


def _extreme_heat_index(
    config: model_config.Config,
    boundary: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Calculate extreme heat index using high temperature intensity and frequency."""
    LOG.info("Calculating extreme heat index...")
    extreme_heat_index = gpd.GeoDataFrame(geometry=[], crs=definitions.BNG_CRS)
    for scenario in definitions.Scenarios:
        LOG.info("Processing scenario: %s", scenario)
        with xr.open_dataset(
            config.paths.chess_scape_model_input("tasmax", scenario)
        ) as tasmax:
            # TODO (DJ): Retain all aggregations in final dataset, e.g. 99th percentile
            tasmax_data = _convert_kelvin_to_celsius(tasmax["tasmax"])
            # Intensity is a period-wide percentile
            intensity = _calculate_climate_intensity(
                tasmax_data,
                quantile=definitions.ExtremeWeatherSubHazards.EXTREME_HEAT.get_intensity_quantile(),
            )
            # Frequency is annualised, then averaged across the 20 year period
            frequency = _calculate_threshold_frequency(
                tasmax_data,
                thresholds={
                    definitions.ExtremeHeatSubHazards.HOT_DAY.frequency:
                        definitions.ExtremeHeatSubHazards.HOT_DAY.get_frequency_threshold(),
                    definitions.ExtremeHeatSubHazards.EXTREME_DAY.frequency:
                      definitions.ExtremeHeatSubHazards.EXTREME_DAY.get_frequency_threshold(),
                },
                comparison="above",
            )
            tasmax_agg = xr.Dataset(
                data_vars={
                    definitions.ExtremeWeatherSubHazards.EXTREME_HEAT.intensity: intensity,
                    definitions.ExtremeHeatSubHazards.HOT_DAY.frequency:
                        frequency[definitions.ExtremeHeatSubHazards.HOT_DAY.frequency],
                    definitions.ExtremeHeatSubHazards.EXTREME_DAY.frequency:
                        frequency[definitions.ExtremeHeatSubHazards.EXTREME_DAY.frequency],
                }
            )
            tasmax_agg = _combine_climate_variables(
                tasmax_agg,
                variable_weights={
                    definitions.ExtremeHeatSubHazards.HOT_DAY.frequency:
                    definitions.ExtremeHeatSubHazards.HOT_DAY.get_weight(),
                    definitions.ExtremeHeatSubHazards.EXTREME_DAY.frequency:
                     definitions.ExtremeHeatSubHazards.EXTREME_DAY.get_weight(),
                },
                output_name=definitions.ExtremeWeatherSubHazards.EXTREME_HEAT.frequency,
            )

            tasmax_classified = _threshold_classify(
                tasmax_agg,
                thresholds=definitions.ExtremeWeatherSubHazards.EXTREME_HEAT.get_thresholds(),
                comparison={
                    definitions.ClimateExposureTypes.INTENSITY: "above",
                    definitions.ClimateExposureTypes.FREQUENCY: "above"
                }
            )

            extreme_heat_index_ds = ccra_matrix_calculate(
                tasmax_classified,
                matrix_variables=[
                    definitions.ExtremeWeatherSubHazards.EXTREME_HEAT.intensity,
                    definitions.ExtremeWeatherSubHazards.EXTREME_HEAT.frequency
                ],
                composite_range=(1, 5),
                output_name=definitions.ExtremeWeatherSubHazards.EXTREME_HEAT.likelihood
            )

        extreme_heat_index_df = extreme_heat_index_ds.to_dataframe().reset_index()

        extreme_heat_index_df[definitions.GEOMETRY_COL] = [
            cleaning_funcs.convert_point_to_grid(int(x), int(y), size=1000)
            for x, y in zip(
                extreme_heat_index_df[definitions.ClimateDimensions.X],
                extreme_heat_index_df[definitions.ClimateDimensions.Y],
                strict=False
            )
        ]

        extreme_heat_index_gdf = gpd.GeoDataFrame(
            extreme_heat_index_df,
            geometry=definitions.GEOMETRY_COL,
            crs=definitions.BNG_CRS
        )

        extreme_heat_index_gdf = extreme_heat_index_gdf.drop(
            columns=[
                # TODO (DJ): Consider keeping all calculation contributing columns
                definitions.ExtremeHeatSubHazards.HOT_DAY.frequency,
                definitions.ExtremeHeatSubHazards.EXTREME_DAY.frequency
            ],
            errors="ignore"
        )

        len_before_filter = len(extreme_heat_index_gdf)
        extreme_heat_index_gdf = extreme_heat_index_gdf[
            extreme_heat_index_gdf.geometry.intersects(boundary.geometry.iloc[0])
        ]
        LOG.debug(
            "Clipped extreme heat index to boundary: %s grid squares removed.",
            len_before_filter - len(extreme_heat_index_gdf)
        )

        extreme_heat_index_gdf = _iterative_spatial_infilling(
            extreme_heat_index_gdf,
            variables=[
                definitions.ExtremeWeatherSubHazards.EXTREME_HEAT.intensity,
                definitions.ExtremeWeatherSubHazards.EXTREME_HEAT.frequency,
                definitions.ExtremeWeatherSubHazards.EXTREME_HEAT.likelihood
            ],
        ).round() # Round averaged values to nearest int, rounding down when exactly halfway

        rename_cols = {
            col: f"{col}_{scenario}"
            for col in extreme_heat_index_gdf.columns
            if col not in _INDEX_KEY_COLUMNS
        }

        extreme_heat_index_gdf = extreme_heat_index_gdf.rename(columns=rename_cols)

        if extreme_heat_index.empty:
            extreme_heat_index = extreme_heat_index_gdf.copy()
        else:
            extreme_heat_index = extreme_heat_index.merge(
                extreme_heat_index_gdf,
                on=_INDEX_KEY_COLUMNS,
                how="inner",
                validate="one_to_one"
            )


    _validate_index(
        extreme_heat_index,
        index_vars=[
            definitions.ExtremeWeatherSubHazards.EXTREME_HEAT.intensity,
            definitions.ExtremeWeatherSubHazards.EXTREME_HEAT.frequency,
            definitions.ExtremeWeatherSubHazards.EXTREME_HEAT.likelihood
        ],
        feature_range=(1, 5)
    )

    _audit_index(
        extreme_heat_index,
        index_vars=[
            definitions.ExtremeWeatherSubHazards.EXTREME_HEAT.intensity,
            definitions.ExtremeWeatherSubHazards.EXTREME_HEAT.frequency,
            definitions.ExtremeWeatherSubHazards.EXTREME_HEAT.likelihood
        ],
        out_path=config.paths.extreme_heat_audit,
        feature_range=(1, 5),
        cmap_column=definitions.ExtremeWeatherSubHazards.EXTREME_HEAT,
    )

    extreme_heat_index.to_file(
        config.paths.extreme_heat_index_model_interim_output,
        driver="GPKG"
    )

    return extreme_heat_index


#### COLD WEATHER

def _cold_weather_index(
    config: model_config.Config,
    boundary: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Calculate cold weather index using low temperature intensity and frequency."""
    LOG.info("Calculating cold weather index...")
    cold_weather_index = gpd.GeoDataFrame(geometry=[], crs=definitions.BNG_CRS)
    for scenario in definitions.Scenarios:
        LOG.info("Processing scenario: %s", scenario)
        with (
            xr.open_dataset(
                config.paths.chess_scape_model_input("tasmin", scenario)
            ) as tasmin,
            xr.open_dataset(
                config.paths.chess_scape_model_input("tasmax", scenario)
            ) as tasmax,
        ):
            # TODO (DJ): Retain all aggregations in final dataset, e.g. 1st percentile
            tasmin_data = _convert_kelvin_to_celsius(tasmin["tasmin"])
            tasmax_data = _convert_kelvin_to_celsius(tasmax["tasmax"])
            # Intensity is a period-wide percentile
            intensity = _calculate_climate_intensity(
                tasmin_data,
                quantile=definitions.ExtremeWeatherSubHazards.COLD_WEATHER.get_intensity_quantile(),
            )
            # Frequency is annualised, then averaged across the 20 year period
            # Want to calculate frost days, when min temp doesn't exceed 0°C
            # and icing days, when max temp doesn't exceed 0°C
            frost_frequency = _calculate_threshold_frequency(
                tasmin_data,
                thresholds={
                    definitions.ColdWeatherSubHazards.FROST_DAY.frequency:
                        definitions.ColdWeatherSubHazards.FROST_DAY.get_frequency_threshold(),
                },
                comparison="below",
            )

            icing_frequency = _calculate_threshold_frequency(
                tasmax_data,
                thresholds={
                    definitions.ColdWeatherSubHazards.ICING_DAY.frequency:
                        definitions.ColdWeatherSubHazards.ICING_DAY.get_frequency_threshold(),
                },
                comparison="below",
            )

            frequency = xr.merge([frost_frequency, icing_frequency])

            tasmin_agg = xr.Dataset(
                data_vars={
                    definitions.ExtremeWeatherSubHazards.COLD_WEATHER.intensity: intensity,
                    definitions.ColdWeatherSubHazards.FROST_DAY.frequency:
                    frequency[definitions.ColdWeatherSubHazards.FROST_DAY.frequency],
                    definitions.ColdWeatherSubHazards.ICING_DAY.frequency:
                    frequency[definitions.ColdWeatherSubHazards.ICING_DAY.frequency],
                }
            )

            tasmin_agg = _combine_climate_variables(
                tasmin_agg,
                variable_weights={
                    definitions.ColdWeatherSubHazards.FROST_DAY.frequency:
                    definitions.ColdWeatherSubHazards.FROST_DAY.get_weight(),
                    definitions.ColdWeatherSubHazards.ICING_DAY.frequency:
                    definitions.ColdWeatherSubHazards.ICING_DAY.get_weight(),
                },
                output_name=definitions.ExtremeWeatherSubHazards.COLD_WEATHER.frequency,
            )

            tasmin_classified = _threshold_classify(
                tasmin_agg,
                thresholds=definitions.ExtremeWeatherSubHazards.COLD_WEATHER.get_thresholds(),
                comparison={
                    definitions.ClimateExposureTypes.INTENSITY: "below",
                    definitions.ClimateExposureTypes.FREQUENCY: "above",
                },
            )

            cold_weather_index_ds = ccra_matrix_calculate(
                tasmin_classified,
                matrix_variables=[
                    definitions.ExtremeWeatherSubHazards.COLD_WEATHER.intensity,
                    definitions.ExtremeWeatherSubHazards.COLD_WEATHER.frequency
                ],
                composite_range=(1, 5),
                output_name=definitions.ExtremeWeatherSubHazards.COLD_WEATHER.likelihood
            )

        cold_weather_index_df = cold_weather_index_ds.to_dataframe().reset_index()

        cold_weather_index_df[definitions.GEOMETRY_COL] = [
            cleaning_funcs.convert_point_to_grid(int(x), int(y), size=1000)
            for x, y in zip(
                cold_weather_index_df[definitions.ClimateDimensions.X],
                cold_weather_index_df[definitions.ClimateDimensions.Y],
                strict=False
            )
        ]

        cold_weather_index_gdf = gpd.GeoDataFrame(
            cold_weather_index_df,
            geometry=definitions.GEOMETRY_COL,
            crs=definitions.BNG_CRS
        )

        cold_weather_index_gdf = cold_weather_index_gdf.drop(
            columns=[
                # TODO (DJ): Consider keeping all calculation contributing columns
                definitions.ColdWeatherSubHazards.FROST_DAY.frequency,
                definitions.ColdWeatherSubHazards.ICING_DAY.frequency
            ],
            errors="ignore"
        )

        len_before_filter = len(cold_weather_index_gdf)
        cold_weather_index_gdf = cold_weather_index_gdf[
            cold_weather_index_gdf.geometry.intersects(boundary.geometry.iloc[0])
        ]
        LOG.debug(
            "Clipped cold weather index to boundary: %s grid squares removed.",
            len_before_filter - len(cold_weather_index_gdf)
        )

        cold_weather_index_gdf = _iterative_spatial_infilling(
            cold_weather_index_gdf,
            variables=[
                definitions.ExtremeWeatherSubHazards.COLD_WEATHER.intensity,
                definitions.ExtremeWeatherSubHazards.COLD_WEATHER.frequency,
                definitions.ExtremeWeatherSubHazards.COLD_WEATHER.likelihood
            ],
        ).round() # Round averaged values to nearest int, rounding down when exactly halfway


        rename_cols = {
            col: f"{col}_{scenario}"
            for col in cold_weather_index_gdf.columns
            if col not in _INDEX_KEY_COLUMNS
        }

        cold_weather_index_gdf = cold_weather_index_gdf.rename(columns=rename_cols)

        if cold_weather_index.empty:
            cold_weather_index = cold_weather_index_gdf.copy()
        else:
            cold_weather_index = cold_weather_index.merge(
                cold_weather_index_gdf,
                on=_INDEX_KEY_COLUMNS,
                how="inner",
                validate="one_to_one"
            )


    _validate_index(
        cold_weather_index,
        index_vars=[
            definitions.ExtremeWeatherSubHazards.COLD_WEATHER.intensity,
            definitions.ExtremeWeatherSubHazards.COLD_WEATHER.frequency,
            definitions.ExtremeWeatherSubHazards.COLD_WEATHER.likelihood
        ],
        feature_range=(1, 5)
    )

    _audit_index(
        cold_weather_index,
        index_vars=[
            definitions.ExtremeWeatherSubHazards.COLD_WEATHER.intensity,
            definitions.ExtremeWeatherSubHazards.COLD_WEATHER.frequency,
            definitions.ExtremeWeatherSubHazards.COLD_WEATHER.likelihood
        ],
        out_path=config.paths.cold_weather_audit,
        feature_range=(1, 5),
        cmap_column=definitions.ExtremeWeatherSubHazards.COLD_WEATHER,
    )

    cold_weather_index.to_file(
        config.paths.cold_weather_index_model_interim_output,
        driver="GPKG"
    )

    return cold_weather_index

#### DROUGHT


def _drought_index(
    config: model_config.Config,
    boundary: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Calculate drought index using SPEI and drought frequency and intensity."""
    LOG.info("Calculating drought index.")
    drought_index = gpd.GeoDataFrame(geometry=[], crs=definitions.BNG_CRS)
    spei_fitting_params = None

    for scenario in definitions.Scenarios:
        LOG.info("Processing scenario: %s", scenario)
        with (
            xr.open_dataset(
                config.paths.chess_scape_model_input("tasmin", scenario)
            ) as tasmin,
            xr.open_dataset(
                config.paths.chess_scape_model_input("tasmax", scenario)
            ) as tasmax,
            xr.open_dataset(
                config.paths.chess_scape_model_input("pr", scenario)
            ) as precipitation,
        ):
            tasmin_da = _convert_kelvin_to_celsius(tasmin["tasmin"])
            tasmax_da = _convert_kelvin_to_celsius(tasmax["tasmax"])
            precipitation_da = _convert_precip_to_mm_per_day(precipitation["pr"])

            spei_da, spei_fitting_params = _calculate_spei(
                tasmin=tasmin_da,
                tasmax=tasmax_da,
                precipitation=precipitation_da,
                scenario=scenario,
                spei_fitting_params=spei_fitting_params
            )

            drought_intensity = _calculate_climate_intensity(
                climate_data=spei_da,
                quantile=definitions.ExtremeWeatherSubHazards.DROUGHT.get_intensity_quantile()
            )

            drought_frequency = _calculate_threshold_frequency(
                climate_data=spei_da,
                thresholds={
                    definitions.DroughtSubHazards.DRY_MONTH.frequency:
                        definitions.DroughtSubHazards.DRY_MONTH.get_frequency_threshold(),
                    definitions.DroughtSubHazards.VERY_DRY_MONTH.frequency:
                        definitions.DroughtSubHazards.VERY_DRY_MONTH.get_frequency_threshold(),
                    definitions.DroughtSubHazards.EXTREMELY_DRY_MONTH.frequency:
                        definitions.DroughtSubHazards.EXTREMELY_DRY_MONTH.get_frequency_threshold()
                },
                comparison="below"
            )

            drought_agg = xr.Dataset(
                data_vars={
                    definitions.ExtremeWeatherSubHazards.DROUGHT.intensity: drought_intensity,
                    definitions.DroughtSubHazards.DRY_MONTH.frequency:
                        drought_frequency[definitions.DroughtSubHazards.DRY_MONTH.frequency],
                    definitions.DroughtSubHazards.VERY_DRY_MONTH.frequency:
                        drought_frequency[definitions.DroughtSubHazards.VERY_DRY_MONTH.frequency],
                    definitions.DroughtSubHazards.EXTREMELY_DRY_MONTH.frequency:
                        drought_frequency[definitions.DroughtSubHazards.EXTREMELY_DRY_MONTH.frequency],
                }
            )

            drought_agg = _combine_climate_variables(
                drought_agg,
                variable_weights={
                    definitions.DroughtSubHazards.DRY_MONTH.frequency:
                    definitions.DroughtSubHazards.DRY_MONTH.get_weight(),
                    definitions.DroughtSubHazards.VERY_DRY_MONTH.frequency:
                     definitions.DroughtSubHazards.VERY_DRY_MONTH.get_weight(),
                    definitions.DroughtSubHazards.EXTREMELY_DRY_MONTH.frequency:
                     definitions.DroughtSubHazards.EXTREMELY_DRY_MONTH.get_weight(),
                },
                output_name=definitions.ExtremeWeatherSubHazards.DROUGHT.frequency,
            )

            # Combine into single drought index
            drought_classified = _threshold_classify(
                drought_agg,
                thresholds=definitions.ExtremeWeatherSubHazards.DROUGHT.get_thresholds(),
                comparison={
                    definitions.ClimateExposureTypes.INTENSITY: "below",
                    definitions.ClimateExposureTypes.FREQUENCY: "above",
                },
            )

            drought_index_ds = ccra_matrix_calculate(
                drought_classified,
                matrix_variables=[
                    definitions.ExtremeWeatherSubHazards.DROUGHT.intensity,
                    definitions.ExtremeWeatherSubHazards.DROUGHT.frequency
                ],
                composite_range=(1, 5),
                output_name=definitions.ExtremeWeatherSubHazards.DROUGHT.likelihood
            )


        drought_index_df = drought_index_ds.to_dataframe().reset_index()

        drought_index_df[definitions.GEOMETRY_COL] = [
            cleaning_funcs.convert_point_to_grid(int(x), int(y), size=1000)
            for x, y in zip(
                drought_index_df[definitions.ClimateDimensions.X],
                drought_index_df[definitions.ClimateDimensions.Y],
                strict=False
            )
        ]

        drought_index_gdf = gpd.GeoDataFrame(
            drought_index_df,
            geometry=definitions.GEOMETRY_COL,
            crs=definitions.BNG_CRS
        )

        drought_index_gdf = drought_index_gdf.drop(
            columns=[
                # TODO (DJ): Consider keeping all calculation contributing columns
                definitions.DroughtSubHazards.DRY_MONTH.frequency,
                definitions.DroughtSubHazards.VERY_DRY_MONTH.frequency,
                definitions.DroughtSubHazards.EXTREMELY_DRY_MONTH.frequency
            ],
            errors="ignore"
        )

        len_before_filter = len(drought_index_gdf)
        drought_index_gdf = drought_index_gdf[
            drought_index_gdf.geometry.intersects(boundary.geometry.iloc[0])
        ]
        LOG.debug(
            "Clipped drought index to boundary: %s grid squares removed.",
            len_before_filter - len(drought_index_gdf)
        )

        drought_index_gdf = _iterative_spatial_infilling(
                drought_index_gdf,
                variables=[
                    definitions.ExtremeWeatherSubHazards.DROUGHT.intensity,
                    definitions.ExtremeWeatherSubHazards.DROUGHT.frequency,
                    definitions.ExtremeWeatherSubHazards.DROUGHT.likelihood
                ],
        ).round() # Round averaged values to nearest int, rounding down when exactly halfway

        rename_cols = {
            col: f"{col}_{scenario}"
            for col in drought_index_gdf.columns
            if col not in _INDEX_KEY_COLUMNS
        }

        drought_index_gdf = drought_index_gdf.rename(columns=rename_cols)

        if drought_index.empty:
            drought_index = drought_index_gdf.copy()
        else:
            drought_index = drought_index.merge(
                drought_index_gdf,
                on=_INDEX_KEY_COLUMNS,
                how="inner",
                validate="one_to_one"
            )

    _validate_index(
        drought_index,
        index_vars=[
            definitions.ExtremeWeatherSubHazards.DROUGHT.intensity,
            definitions.ExtremeWeatherSubHazards.DROUGHT.frequency,
            definitions.ExtremeWeatherSubHazards.DROUGHT.likelihood
        ],
        feature_range=(1, 5)
    )

    _audit_index(
        drought_index,
        index_vars=[
            definitions.ExtremeWeatherSubHazards.DROUGHT.intensity,
            definitions.ExtremeWeatherSubHazards.DROUGHT.frequency,
            definitions.ExtremeWeatherSubHazards.DROUGHT.likelihood
        ],
        out_path=config.paths.drought_audit,
        feature_range=(1, 5),
        cmap_column=definitions.ExtremeWeatherSubHazards.DROUGHT,
    )

    drought_index.to_file(
        config.paths.drought_index_model_interim_output,
        driver="GPKG"
    )

    return drought_index


def _calculate_spei(
    tasmin: xr.DataArray,
    tasmax: xr.DataArray,
    precipitation: xr.DataArray,
    scenario: definitions.Scenarios,
    spei_fitting_params: xr.DataArray | None
) -> tuple[xr.DataArray, xr.DataArray]:
    """Calculate the Standardized Precipitation-Evapotranspiration Index (SPEI)."""
    tasmin_da, tasmax_da, precipitation_da = xr.align(
        tasmin,
        tasmax,
        precipitation,
        join="exact",
    )

    pet = xclim.compute.potential_evapotranspiration(
        tasmin=tasmin_da,
        tasmax=tasmax_da,
        lat=tasmin_da.lat,
        method="hargreaves85",
    )
    pet = xclim.core.units.convert_units_to(pet, "mm d-1", context="hydro")

    # Calculate SPEI
    climatic_water_balance = precipitation_da - pet
    climatic_water_balance.attrs["units"] = "mm d-1"
    monthly_climatic_water_balance = (
        climatic_water_balance
        .resample(time="MS")
        .sum(skipna=True, min_count=1)
    )

    calibration_years = scenario.get_chess_scape_params()
    calibration_period = slice(
        f"{calibration_years['start_year']}-01-01",
        f"{calibration_years['end_year']}-12-30",
    )
    if spei_fitting_params is None:
        LOG.debug("Calibrating SPEI fitting parameters for the current scenario.")
        if scenario != definitions.Scenarios.CURRENT:
            raise ValueError(
                "SPEI fitting parameters must be calibrated on the current scenario "
                "before processing future scenarios."
            )

        calibration_wb = monthly_climatic_water_balance.sel(
            {definitions.ClimateDimensions.TIME: calibration_period}
        )
        # TODO (DJ): Investigate warning message RuntimeWarning overflow encountered
        # TODO (DJ): Is there a way to make this process quicker? Currently takes 8 hours
        # for North
        spei_fitting_params = xclim.compute.stats.standardized_index_fit_params(
            da=calibration_wb,
            freq=None, # Skip frequency resampling
            window=_DROUGHT_ACCUMULATION_PERIOD_MONTHS, # Rolling accumulation window
            dist="fisk", # Optimal for SPEI calculations
            method="ML", # Maximum likelihood estimation of parameters
        )

    LOG.debug("Calculating SPEI for %s scenario.", scenario)
    spei = xclim.indicators.atmos.standardized_precipitation_evapotranspiration_index(
        wb=monthly_climatic_water_balance,
        params=spei_fitting_params,
        freq=None, # Skip frequency resampling
        window=_DROUGHT_ACCUMULATION_PERIOD_MONTHS, # Rolling accumulation window
        dist="fisk", # Optimal for SPEI calculations
        method="ML", # Maximum likelihood estimation of parameters
    )["spei"]
    logging.getLogger().handlers = [] # Retain original logging setup

    return spei, spei_fitting_params


#### STORMS

def _storm_index(
    config: model_config.Config,
    boundary: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Calculate storm index using wind and precipitation intensity and frequency."""
    LOG.info("Calculating storm index.")
    storm_index = gpd.GeoDataFrame(geometry=[], crs=definitions.BNG_CRS)

    for scenario in definitions.Scenarios:
        LOG.info("Processing scenario %s", scenario)
        with (
            xr.open_dataset(
                config.paths.chess_scape_model_input("pr", scenario)
            ) as precipitation, # Daily mean precipitation (kg m-2 s-2)
            xr.open_dataset(
                config.paths.chess_scape_model_input("sfcWind", scenario)
            ) as wind, # Daily mean wind speed (m/s)
        ):
            precipitation_da = precipitation["pr"] * _SECONDS_TO_DAYS_MULTIPLIER
            wind_da = wind["sfcWind"]

            precipitation_intensity = _calculate_climate_intensity(
                climate_data=precipitation_da,
                quantile=definitions.ExtremeWeatherSubHazards.STORM.get_intensity_quantile(),
            )

            precipitation_frequency = _calculate_threshold_frequency(
                climate_data=precipitation_da,
                thresholds={
                    definitions.StormSubHazards.R10MM.frequency:
                        definitions.StormSubHazards.R10MM.get_frequency_threshold(),
                    definitions.StormSubHazards.R20MM.frequency:
                        definitions.StormSubHazards.R20MM.get_frequency_threshold()
                },
                comparison="above"
            )

            precipitation_agg = xr.Dataset(
                data_vars={
                    definitions.StormSubHazards.PRECIPITATION.intensity:
                        precipitation_intensity,
                    definitions.StormSubHazards.R10MM.frequency:
                        precipitation_frequency[definitions.StormSubHazards.R10MM.frequency],
                    definitions.StormSubHazards.R20MM.frequency:
                        precipitation_frequency[definitions.StormSubHazards.R20MM.frequency],
                }
            )

            precipitation_agg = _combine_climate_variables(
                precipitation_agg,
                variable_weights={
                    definitions.StormSubHazards.R10MM.frequency:
                        definitions.StormSubHazards.R10MM.get_weight(),
                    definitions.StormSubHazards.R20MM.frequency:
                     definitions.StormSubHazards.R20MM.get_weight(),
                },
                output_name=definitions.StormSubHazards.PRECIPITATION.frequency,
            )

            # Combine into single precipitation index
            precipitation_classified = _threshold_classify(
                precipitation_agg,
                thresholds=definitions.StormSubHazards.PRECIPITATION.get_thresholds(),
                comparison={
                    definitions.ClimateExposureTypes.INTENSITY: "above",
                    definitions.ClimateExposureTypes.FREQUENCY: "above",
                }
            )

            precipitation_index_ds = ccra_matrix_calculate(
                precipitation_classified,
                matrix_variables=[
                    definitions.StormSubHazards.PRECIPITATION.intensity,
                    definitions.StormSubHazards.PRECIPITATION.frequency
                ],
                composite_range=(1, 5),
                output_name=definitions.StormSubHazards.PRECIPITATION.likelihood
            )

            wind_intensity = _calculate_climate_intensity(
                climate_data=wind_da,
                quantile=definitions.ExtremeWeatherSubHazards.STORM.get_intensity_quantile(),
            )

            wind_frequency = _calculate_threshold_frequency(
                climate_data=wind_da,
                thresholds={
                    definitions.StormSubHazards.WINDY_DAY.frequency:
                        definitions.StormSubHazards.WINDY_DAY.get_frequency_threshold(),
                    definitions.StormSubHazards.VERY_WINDY_DAY.frequency:
                        definitions.StormSubHazards.VERY_WINDY_DAY.get_frequency_threshold()
                },
                comparison="above"
            )

            wind_agg = xr.Dataset(
                data_vars={
                    definitions.StormSubHazards.WIND.intensity:
                        wind_intensity,
                    definitions.StormSubHazards.WINDY_DAY.frequency:
                        wind_frequency[definitions.StormSubHazards.WINDY_DAY.frequency],
                    definitions.StormSubHazards.VERY_WINDY_DAY.frequency:
                        wind_frequency[definitions.StormSubHazards.VERY_WINDY_DAY.frequency],
                }
            )

            wind_agg = _combine_climate_variables(
                wind_agg,
                variable_weights={
                    definitions.StormSubHazards.WINDY_DAY.frequency:
                        definitions.StormSubHazards.WINDY_DAY.get_weight(),
                    definitions.StormSubHazards.VERY_WINDY_DAY.frequency:
                     definitions.StormSubHazards.VERY_WINDY_DAY.get_weight(),
                },
                output_name=definitions.StormSubHazards.WIND.frequency,
            )

            # Combine into single wind index
            wind_classified = _threshold_classify(
                wind_agg,
                thresholds=definitions.StormSubHazards.WIND.get_thresholds(),
                comparison={
                    definitions.ClimateExposureTypes.INTENSITY: "above",
                    definitions.ClimateExposureTypes.FREQUENCY: "above",
                }
            )

            wind_index_ds = ccra_matrix_calculate(
                wind_classified,
                matrix_variables=[
                    definitions.StormSubHazards.WIND.intensity,
                    definitions.StormSubHazards.WIND.frequency
                ],
                composite_range=(1, 5),
                output_name=definitions.StormSubHazards.WIND.likelihood
            )

            storm_index_ds = xr.Dataset(
                data_vars={
                    definitions.StormSubHazards.PRECIPITATION.likelihood:
                        precipitation_index_ds[definitions.StormSubHazards.PRECIPITATION.likelihood],
                    definitions.StormSubHazards.WIND.likelihood:
                        wind_index_ds[definitions.StormSubHazards.WIND.likelihood],
                }
            )

            storm_index_ds = ccra_matrix_calculate(
                storm_index_ds,
                matrix_variables=[
                    definitions.StormSubHazards.PRECIPITATION.likelihood,
                    definitions.StormSubHazards.WIND.likelihood
                ],
                composite_range=(1, 5),
                output_name=definitions.ExtremeWeatherSubHazards.STORM.likelihood
            )

        storm_index_df = storm_index_ds.to_dataframe().reset_index()

        storm_index_df[definitions.GEOMETRY_COL] = [
            cleaning_funcs.convert_point_to_grid(int(x), int(y), size=1000)
            for x, y in zip(
                storm_index_df[definitions.ClimateDimensions.X],
                storm_index_df[definitions.ClimateDimensions.Y],
                strict=False
            )
        ]

        storm_index_gdf = gpd.GeoDataFrame(
            storm_index_df,
            geometry=definitions.GEOMETRY_COL,
            crs=definitions.BNG_CRS
        )

        len_before_filter = len(storm_index_gdf)
        storm_index_gdf = storm_index_gdf[
            storm_index_gdf.geometry.intersects(boundary.geometry.iloc[0])
        ]
        LOG.debug(
            "Clipped storm index to boundary: %s grid squares removed.",
            len_before_filter - len(storm_index_gdf)
        )

        storm_index_gdf = _iterative_spatial_infilling(
                storm_index_gdf,
                variables=[
                    definitions.StormSubHazards.PRECIPITATION.likelihood,
                    definitions.StormSubHazards.WIND.likelihood,
                    definitions.ExtremeWeatherSubHazards.STORM.likelihood
                ],
        ).round() # Round averaged values to nearest int, rounding down when exactly halfway

        rename_cols = {
            col: f"{col}_{scenario}"
            for col in storm_index_gdf.columns
            if col not in _INDEX_KEY_COLUMNS
        }

        storm_index_gdf = storm_index_gdf.rename(columns=rename_cols)

        if storm_index.empty:
            storm_index = storm_index_gdf.copy()
        else:
            storm_index = storm_index.merge(
                storm_index_gdf,
                on=_INDEX_KEY_COLUMNS,
                how="inner",
                validate="one_to_one"
            )

    _validate_index(
        storm_index,
        index_vars=[
            definitions.StormSubHazards.PRECIPITATION.likelihood,
            definitions.StormSubHazards.WIND.likelihood,
            definitions.ExtremeWeatherSubHazards.STORM.likelihood
        ],
        feature_range=(1, 5)
    )

    _audit_index(
        storm_index,
        index_vars=[
            definitions.StormSubHazards.PRECIPITATION.likelihood,
            definitions.StormSubHazards.WIND.likelihood,
            definitions.ExtremeWeatherSubHazards.STORM.likelihood
        ],
        out_path=config.paths.storm_audit,
        feature_range=(1, 5),
        cmap_column=definitions.ExtremeWeatherSubHazards.STORM,
    )

    storm_index.to_file(
        config.paths.storm_index_model_interim_output,
        driver="GPKG"
    )

    return storm_index


#### WILDFIRES

def _wildfire_index(
    config: model_config.Config, boundary: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Calculate the wildfire index using the Canadian Fire Weather Index."""
    LOG.info("Calculating wildfire index...")
    if pathlib.Path.exists(config.paths.fire_weather_index_model_interim_output):
        fwi_index = gpd.read_file(config.paths.fire_weather_index_model_interim_output)
    else:
        fwi_index = gpd.GeoDataFrame(geometry=[], crs=definitions.BNG_CRS)
        for scenario in definitions.Scenarios:
            LOG.info("Processing scenario: %s", scenario)
            with (
                xr.open_dataset(
                    config.paths.chess_scape_model_input("tasmax", scenario)
                ) as tasmax,
                xr.open_dataset(
                    config.paths.chess_scape_model_input("tasmin", scenario)
                ) as tasmin,
                xr.open_dataset(
                    config.paths.chess_scape_model_input("pr", scenario)
                ) as precipitation,
                xr.open_dataset(
                    config.paths.chess_scape_model_input("sfcWind", scenario)
                ) as wind,
                xr.open_dataset(
                    config.paths.chess_scape_model_input("hurs", scenario)
                ) as rel_humidity,
            ):
                tasmax_da = _convert_kelvin_to_celsius(tasmax["tasmax"])
                tasmin_da = _convert_kelvin_to_celsius(tasmin["tasmin"])
                precipitation_da = _convert_precip_to_mm_per_day(precipitation["pr"])
                wind_da = wind["sfcWind"]
                rel_humidity_da = rel_humidity["hurs"]

                fwi = _calculate_fwi(
                    tasmax=tasmax_da,
                    tasmin=tasmin_da,
                    precipitation=precipitation_da,
                    wind=wind_da,
                    rel_humidity=rel_humidity_da,
                )

                fwi_intensity = _calculate_climate_intensity(
                    climate_data=fwi,
                    quantile=definitions.ExtremeWeatherSubHazards.WILDFIRE.get_intensity_quantile(),
                )

                fwi_frequency = _calculate_threshold_frequency(
                    climate_data=fwi,
                    thresholds={
                        definitions.WildfireSubHazards.VERY_HIGH_DANGER.frequency:
                            definitions.WildfireSubHazards.VERY_HIGH_DANGER.get_frequency_threshold(),
                        definitions.WildfireSubHazards.EXCEPTIONAL_DANGER.frequency:
                            definitions.WildfireSubHazards.EXCEPTIONAL_DANGER.get_frequency_threshold(),
                    },
                    comparison="above",
                )

                fwi_agg = xr.Dataset(
                    data_vars={
                        definitions.WildfireSubHazards.FIRE_WEATHER_INDEX.intensity:
                            fwi_intensity,
                        definitions.WildfireSubHazards.VERY_HIGH_DANGER.frequency:
                            fwi_frequency[definitions.WildfireSubHazards.VERY_HIGH_DANGER.frequency],
                        definitions.WildfireSubHazards.EXCEPTIONAL_DANGER.frequency:
                            fwi_frequency[definitions.WildfireSubHazards.EXCEPTIONAL_DANGER.frequency],
                    }
                )

                fwi_agg = _combine_climate_variables(
                    fwi_agg,
                    variable_weights={
                        definitions.WildfireSubHazards.VERY_HIGH_DANGER.frequency:
                        definitions.WildfireSubHazards.VERY_HIGH_DANGER.get_weight(),
                        definitions.WildfireSubHazards.EXCEPTIONAL_DANGER.frequency:
                        definitions.WildfireSubHazards.EXCEPTIONAL_DANGER.get_weight(),
                    },
                    output_name=definitions.WildfireSubHazards.FIRE_WEATHER_INDEX.frequency,
                )

                fwi_classified = _threshold_classify(
                    fwi_agg,
                    thresholds=definitions.ExtremeWeatherSubHazards.WILDFIRE.get_thresholds(),
                    comparison={
                        definitions.ClimateExposureTypes.INTENSITY: "above",
                        definitions.ClimateExposureTypes.FREQUENCY: "above",
                    },
                )

                fwi_index_ds = ccra_matrix_calculate(
                    fwi_classified,
                    matrix_variables=[
                        definitions.WildfireSubHazards.FIRE_WEATHER_INDEX.intensity,
                        definitions.WildfireSubHazards.FIRE_WEATHER_INDEX.frequency
                    ],
                    composite_range=(1, 5),
                    output_name=definitions.WildfireSubHazards.FIRE_WEATHER_INDEX.likelihood,
                )


            fwi_index_df = fwi_index_ds.to_dataframe().reset_index()

            fwi_index_df[definitions.GEOMETRY_COL] = [
                cleaning_funcs.convert_point_to_grid(
                    int(x),
                    int(y),
                    size=_CHESS_SCAPE_GRID_SIZE_KM * 1000
                )
                for x, y in zip(
                    fwi_index_df[definitions.ClimateDimensions.X],
                    fwi_index_df[definitions.ClimateDimensions.Y],
                    strict=False
                )
            ]

            fwi_index_gdf = gpd.GeoDataFrame(
                fwi_index_df,
                geometry=definitions.GEOMETRY_COL,
                crs=definitions.BNG_CRS
            )

            fwi_index_gdf = fwi_index_gdf.drop(
                columns=[
                    # TODO (DJ): Consider keeping all calculation contributing columns
                    definitions.WildfireSubHazards.VERY_HIGH_DANGER.frequency,
                    definitions.WildfireSubHazards.EXCEPTIONAL_DANGER.frequency,
                ],
                errors="ignore"
            )

            len_before_filter = len(fwi_index_gdf)
            fwi_index_gdf = fwi_index_gdf[
                fwi_index_gdf.geometry.intersects(boundary.geometry.iloc[0])
            ]
            LOG.debug(
                "Clipped wildfire index to boundary: %s grid squares removed.",
                len_before_filter - len(fwi_index_gdf)
            )

            fwi_index_gdf = _iterative_spatial_infilling(
                fwi_index_gdf,
                variables=[
                    definitions.WildfireSubHazards.FIRE_WEATHER_INDEX.intensity,
                    definitions.WildfireSubHazards.FIRE_WEATHER_INDEX.frequency,
                    definitions.WildfireSubHazards.FIRE_WEATHER_INDEX.likelihood,
                ],
            ).round() # Round averaged values to nearest int, rounding down when exactly half

            rename_cols = {
                col: f"{col}_{scenario}"
                for col in fwi_index_gdf.columns
                if col not in _INDEX_KEY_COLUMNS
            }

            fwi_index_gdf = fwi_index_gdf.rename(columns=rename_cols)

            if fwi_index.empty:
                fwi_index = fwi_index_gdf.copy()
            else:
                fwi_index = fwi_index.merge(
                    fwi_index_gdf,
                    on=_INDEX_KEY_COLUMNS,
                    how="inner",
                    validate="one_to_one"
                )


    fuel_susceptibility = _calculate_fuel_susceptibility(
        config=config,
        reference_grid=fwi_index[[
            definitions.ClimateDimensions.X,
            definitions.ClimateDimensions.Y,
            definitions.GEOMETRY_COL
        ]],
    )

    fuel_susceptibility.to_file(
        "D:/Climate Vulnerability Tool/Localisation/v3 - NPR/Data/model interim outputs"
        "/fuel_susceptibility.gpkg",
        driver="GPKG"
    )

    ignition_potential = _calculate_ignition_potential(
        config=config,
        reference_grid=fwi_index[[
            definitions.ClimateDimensions.X,
            definitions.ClimateDimensions.Y,
            definitions.GEOMETRY_COL
        ]],
    )

    ignition_potential.to_file(
        "D:/Climate Vulnerability Tool/Localisation/v3 - NPR/Data/model interim outputs/" \
        "ignition_potential.gpkg",
        driver="GPKG"
    )

    wildfire_index = functools.reduce(
        lambda left, right: left.merge(
            right,
            on=_INDEX_KEY_COLUMNS,
            how="inner",
            validate="one_to_one"
        ),
        [fwi_index, fuel_susceptibility, ignition_potential]
    )

    for scenario in definitions.Scenarios:
        wildfire_index[f"{definitions.WildfireSubHazards.FUEL_SUSCEPTIBILITY}_{scenario}"] = (
            wildfire_index[definitions.WildfireSubHazards.FUEL_SUSCEPTIBILITY]
        )
        wildfire_index[f"{definitions.WildfireSubHazards.IGNITION_POTENTIAL}_{scenario}"] = (
            wildfire_index[definitions.WildfireSubHazards.IGNITION_POTENTIAL]
        )
        wildfire_index[
            f"{definitions.ExtremeWeatherSubHazards.WILDFIRE.intensity}_{scenario}"
        ] = fwi_index[
                f"{definitions.WildfireSubHazards.FWI.likelihood}_{scenario}"
            ]

    wildfire_index = calculate_composite_score(
        wildfire_index,
        output_col=definitions.ExtremeWeatherSubHazards.WILDFIRE.frequency,
        method="WLC",
        weights=definitions.WildfireSubHazards.get_wildfire_frequency_weights()
    )

    wildfire_index[definitions.ExtremeWeatherSubHazards.WILDFIRE.frequency] = pd.cut(
        wildfire_index[definitions.ExtremeWeatherSubHazards.WILDFIRE.frequency],
        bins=_SCORE_BINS,
        labels=_SCORE_LABELS,
        include_lowest=True,
    ).astype(int)

    wildfire_index = ccra_matrix_calculate(
        wildfire_index,
        matrix_variables=[
            definitions.ExtremeWeatherSubHazards.WILDFIRE.intensity,
            definitions.ExtremeWeatherSubHazards.WILDFIRE.frequency,
        ],
        composite_range=(1, 5),
        output_name=definitions.ExtremeWeatherSubHazards.WILDFIRE.likelihood
    )

    # TODO (DJ): Assign likelihood 1 to areas with no fuel susceptibility, i.e. urban etc
    wildfire_index.loc[
        wildfire_index[definitions.WildfireSubHazards.FUEL_SUSCEPTIBILITY] == 1,
        definitions.ExtremeWeatherSubHazards.WILDFIRE.likelihood
    ] = 1

    _validate_index(
        wildfire_index,
        index_vars=[
            definitions.ExtremeWeatherSubHazards.WILDFIRE.intensity,
            definitions.ExtremeWeatherSubHazards.WILDFIRE.frequency,
            definitions.ExtremeWeatherSubHazards.WILDFIRE.likelihood
        ],
        feature_range=(1, 5),
    )

    _audit_index(
        wildfire_index,
        index_vars=[
            definitions.ExtremeWeatherSubHazards.WILDFIRE.intensity,
            definitions.ExtremeWeatherSubHazards.WILDFIRE.frequency,
            definitions.ExtremeWeatherSubHazards.WILDFIRE.likelihood
        ],
        out_path=config.paths.wildfire_audit,
        feature_range=(1, 5),
        cmap_column=definitions.ExtremeWeatherSubHazards.WILDFIRE,
    )

    wildfire_index.to_file(
        config.paths.wildfire_index_model_interim_output,
        driver="GPKG"
    )

    return wildfire_index


def _calculate_fwi(
    *,
    tasmax: xr.DataArray,
    tasmin: xr.DataArray,
    precipitation: xr.DataArray,
    wind: xr.DataArray,
    rel_humidity: xr.DataArray,
) -> xr.DataArray:
    """Calculate the Canadian Fire Weather Index (FWI)."""
    tas_noon = tasmin + (tasmax - tasmin) * 0.75
    tas_noon.attrs["units"] = "degC"
    tas_noon.attrs["standard_name"] = "air_temperature"

    pr_noon = (
        precipitation
        .shift({definitions.ClimateDimensions.TIME: 1})
        .fillna(0.0)
        * 0.5 + precipitation * 0.5
    )
    pr_noon.attrs["units"] = "mm d-1"

    # TODO (DJ): Explicit assumption about noon wind speed

    cffwis = xclim.indicators.atmos.cffwis_indices(
        tas=tas_noon,
        pr=pr_noon,
        sfcWind=wind, # Assuming daily mean wind speed = noon wind speed
        hurs=rel_humidity, # Assuming daily mean relative humidity = noon relative humidity
        lat=tas_noon.lat,
        season_method="WF93", # Wotton & Flannigan style
        overwintering=True, # Ensure the FWI calculation accounts for winter conditions
        dry_start="CFS", # Canadian Forest Service
    )

    return cffwis["fwi"]



def _calculate_fuel_susceptibility(
    config: model_config.Config,
    reference_grid: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Calculate 1-5 fuel susceptibility from 1km dominant aggregate land cover."""
    LOG.info("Calculating fuel susceptibility...")
    fuel_susceptibility = reference_grid.copy()

    with rasterio.open(
        config.environmental.land_cover.path(config.paths.raw_input)
    ) as src:
        if src.crs is None:
            raise ValueError("Land cover raster has no CRS")
        if src.crs.to_string() != definitions.BNG_CRS:
            raise ValueError(
                f"Land cover raster CRS must be {definitions.BNG_CRS}, got {src.crs}"
            )

        xy = list(
            zip(
                fuel_susceptibility[definitions.ClimateDimensions.X],
                fuel_susceptibility[definitions.ClimateDimensions.Y],
                strict=False,
            )
        )
        sampled = np.array([val[0] for val in src.sample(xy)], dtype=float)

        nodata = src.nodata
        if nodata is not None:
            sampled[sampled == nodata] = np.nan

    fuel_susceptibility[definitions.WildfireSubHazards.FUEL_SUSCEPTIBILITY] = (
        pd.Series(sampled, index=fuel_susceptibility.index)
        .map(
            definitions.WildfireSubHazards.FUEL_SUSCEPTIBILITY.get_fuel_susceptibility_map()
        )
    )

    return fuel_susceptibility


def _calculate_ignition_potential(
    config: model_config.Config,
    reference_grid: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Calculate the ignition potential based on proximity to IMD and footpaths."""
    LOG.info("Calculating ignition potential...")
    # TODO (DJ): Use distance relationships rather than coincidence, more robust and like
    # Moors for the Future report
    ignition_grid = _get_variable_coincidence(
        data_or_path=(
            config.paths.imd_model_interim_output
            if pathlib.Path.exists(config.paths.imd_model_interim_output)
            else _imd_bottom_30(
                raw_input_path=config.paths.raw_input,
                imd_zip=config.socioeconomic.imd,
                lsoa_path=config.paths.raw_input / config.geographic.lsoa,
                boundary=config.boundary(),
                output_path=config.paths.imd_model_interim_output
            )
        ),
        reference_grid=reference_grid,
        agg_type="area_m2",
        variable_name=definitions.IgnitionPotentialSubHazards.IMD
    )

    ignition_grid = _get_variable_coincidence(
        data_or_path=(
            config.paths.minor_roads_model_interim_output
            if pathlib.Path.exists(config.paths.minor_roads_model_interim_output)
            else config.infrastructure.road.minor_road_links(
                config.paths.raw_input,
                config.boundary(),
                config.paths.minor_roads_model_interim_output
            )
        ),
        reference_grid=ignition_grid,
        agg_type="length_m",
        variable_name=definitions.IgnitionPotentialSubHazards.MINOR_ROADS,
    )

    ignition_grid = _get_variable_coincidence(
        data_or_path=(
            config.paths.mm_paths_model_interim_output
            if pathlib.Path.exists(config.paths.mm_paths_model_interim_output)
            else config.infrastructure.other.clean_rural_paths(
                config.paths.raw_input,
                config.boundary(),
            )
        ),
        reference_grid=ignition_grid,
        agg_type="length_m",
        variable_name=definitions.IgnitionPotentialSubHazards.RURAL_MOORLAND_PATHS,
    )

    ignition_grid[
        definitions.IgnitionPotentialSubHazards.IMD
    ] = _classify_ignition_potential(
        ignition_grid[f"{definitions.IgnitionPotentialSubHazards.IMD}_area_m2"],
        definitions.IgnitionPotentialSubHazards.IMD.get_thresholds()
    )

    ignition_grid[
        definitions.IgnitionPotentialSubHazards.MINOR_ROADS
    ] = _classify_ignition_potential(
        ignition_grid[f"{definitions.IgnitionPotentialSubHazards.MINOR_ROADS}_length_m"],
        definitions.IgnitionPotentialSubHazards.MINOR_ROADS.get_thresholds()
    )
    ignition_grid[
        definitions.IgnitionPotentialSubHazards.RURAL_MOORLAND_PATHS
    ] = _classify_ignition_potential(
        ignition_grid[f"{definitions.IgnitionPotentialSubHazards.RURAL_MOORLAND_PATHS}_length_m"],
        definitions.IgnitionPotentialSubHazards.RURAL_MOORLAND_PATHS.get_thresholds()
    )

    ignition_grid[definitions.WildfireSubHazards.IGNITION_POTENTIAL] = (
        ignition_grid[definitions.IgnitionPotentialSubHazards.IMD]
        * definitions.IgnitionPotentialSubHazards.IMD.get_weight()
        + ignition_grid[definitions.IgnitionPotentialSubHazards.MINOR_ROADS]
        * definitions.IgnitionPotentialSubHazards.MINOR_ROADS.get_weight()
        + ignition_grid[definitions.IgnitionPotentialSubHazards.RURAL_MOORLAND_PATHS]
        * definitions.IgnitionPotentialSubHazards.RURAL_MOORLAND_PATHS.get_weight()
    )

    ignition_grid[definitions.WildfireSubHazards.IGNITION_POTENTIAL] = pd.cut(
        ignition_grid[definitions.WildfireSubHazards.IGNITION_POTENTIAL],
        bins=_SCORE_BINS,
        labels=_SCORE_LABELS,
        include_lowest=True,
    ).astype(int)

    return ignition_grid


def _get_variable_coincidence(
    data_or_path: gpd.GeoDataFrame | pathlib.Path,
    reference_grid: gpd.GeoDataFrame,
    agg_type: str, # Aggregation type, either "area_m2" or "length_m"
    variable_name: str,
) -> gpd.GeoDataFrame:
    """Load and combine geospatial data with reference grid to aggregate area/length."""
    if isinstance(data_or_path, pathlib.Path):
        data = gpd.read_file(data_or_path)
    elif isinstance(data_or_path, gpd.GeoDataFrame):
        data = data_or_path
    else:
        raise TypeError("data_or_path must be either pathlib.Path or gpd.GeoDataFrame")

    data_intersection = gpd.overlay(
        reference_grid,
        data[[definitions.GEOMETRY_COL]],
        how="intersection",
        keep_geom_type=False,
    )
    if agg_type == "area_m2":
        data_intersection["metric"] = data_intersection.geometry.area
    elif agg_type == "length_m":
        data_intersection["metric"] = data_intersection.geometry.length
    else:
        raise ValueError("agg_type must be either 'area_m2' or 'length_m'")

    data_by_cell = (
        data_intersection
        .groupby([definitions.ClimateDimensions.X, definitions.ClimateDimensions.Y])["metric"]
        .sum()
        .rename(f"{variable_name}_{agg_type}")
    ).reset_index()

    ignition_grid = reference_grid.merge(
        data_by_cell,
        on=[definitions.ClimateDimensions.X, definitions.ClimateDimensions.Y],
        how="left",
    )
    ignition_grid[f"{variable_name}_{agg_type}"] = (
        ignition_grid[f"{variable_name}_{agg_type}"].fillna(0.0)
    )
    return ignition_grid


def _imd_bottom_30(
    raw_input_path: pathlib.Path,
    imd_zip: definitions.ZipFileEntry,
    lsoa_path: pathlib.Path,
    boundary: gpd.GeoDataFrame,
    output_path: pathlib.Path
) -> gpd.GeoDataFrame:
    """Read IMD and LSOA data and return the bottom 30% IMD areas as a GeoDataFrame."""
    with zipfile.ZipFile(
        raw_input_path / imd_zip.zip_path
    ) as zf, zf.open(imd_zip.file_path.as_posix()) as f:
        imd = pd.read_csv(
            f,
            usecols=[definitions.IMD.LSOA_CODE, definitions.IMD.DECILE]
        )


    # Most deprived areas most likely to have high pop density, minimal accessible greenspace
    # and less mobility, hence highest ignition risk
    imd_bottom_30 = imd[imd[definitions.IMD.DECILE] <= definitions.IMD.ignition_upper_bound()]
    lsoa = gpd.read_file(
        lsoa_path,
        columns=[definitions.LSOA.CODE, definitions.GEOMETRY_COL],
        mask=boundary
    )
    imd_bottom_30 = imd_bottom_30.merge(
        lsoa,
        left_on=definitions.IMD.LSOA_CODE,
        right_on=definitions.LSOA.CODE,
        how="inner",
    )
    imd_bottom_30 = gpd.GeoDataFrame(
        imd_bottom_30,
        geometry=definitions.GEOMETRY_COL,
        crs=lsoa.crs,
    )

    imd_bottom_30 = imd_bottom_30.to_crs(definitions.BNG_CRS)
    imd_bottom_30.to_file(output_path)
    return imd_bottom_30


def _classify_ignition_potential(
    metric: pd.Series,
    thresholds: dict[int, float],
) -> pd.Series:
    """Classify ignition potential based on thresholds."""
    scores = pd.Series(1, index=metric.index, dtype="int8")
    lower = 0.0
    for cls, upper in sorted(thresholds.items(), key=lambda x: x[0]):
        mask = (metric > lower) & (metric <= upper)
        scores.loc[mask] = int(cls)
        lower = float(upper)

    return scores

### FLOODING


def _flooding_index(
    config: model_config.Config, boundary: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Calculate the flooding index, either raster or vector methods based on configuration."""
    # TODO (DJ): #41 Add groundwater flooding into index calculation when acquired.
    flooding_paths = {
        f"{flooding_type}_flooding_likelihood_{scenario}": (
            config.paths.flooding_type_scenario_model_input(flooding_type, scenario)
        )
        for flooding_type in [
            definitions.FloodingTypes.RIVERS_SEA,
            definitions.FloodingTypes.SURFACE_WATER
        ]
        for scenario in definitions.Scenarios
    }

    if config.switches.flooding_index_raster:
        _flooding_index_raster(config, flooding_paths)
    else:
        _flooding_index_vector(config, boundary, flooding_paths)


def _flooding_index_raster(
    config: model_config.Config,
    flooding_paths: dict[str, pathlib.Path],
) -> gpd.GeoDataFrame:
    """Calculate the flooding index using raster data."""
    LOG.info("Calculating flooding index using raster data.")
    _rasterize_and_stack_tiled(
        flooding_paths,
        config.paths.flooding_risk_raster_model_interim_output,
        feature_range=(config.parameters.score_min, config.parameters.score_max),
        flooding_weights=config.weights.main_hazard_weights(definitions.MainHazards.FLOODING),
    )
    LOG.info("Flooding risk index calculation complete.")


def _get_raster_metadata(
    flood_layers: dict[str, gpd.GeoDataFrame],
) -> dict[str, int | rasterio.Affine]:
    """Retrieve metadata needed for rasterizing."""
    all_bounds = np.array(
        [
            flood_layers[
                f"{definitions.FloodingSubHazards.RIVERS_SEA}_{definitions.Scenarios.CURRENT}"
            ].total_bounds,
            flood_layers[
                f"{definitions.FloodingSubHazards.RIVERS_SEA}_{definitions.Scenarios.FUTURE_2DEG}"
            ].total_bounds,
            flood_layers[
                f"{definitions.FloodingSubHazards.SURFACE_WATER}_{definitions.Scenarios.CURRENT}"
            ].total_bounds,
            flood_layers[
                f"{definitions.FloodingSubHazards.SURFACE_WATER}_{definitions.Scenarios.FUTURE_2DEG}"
            ].total_bounds,
        ]
    )

    minx = all_bounds[:, 0].min()
    miny = all_bounds[:, 1].min()
    maxx = all_bounds[:, 2].max()
    maxy = all_bounds[:, 3].max()

    minx_snapped = np.floor(minx / _FLOODING_PIXEL_SIZE_M) * _FLOODING_PIXEL_SIZE_M
    miny_snapped = np.floor(miny / _FLOODING_PIXEL_SIZE_M) * _FLOODING_PIXEL_SIZE_M
    maxx_snapped = np.ceil(maxx / _FLOODING_PIXEL_SIZE_M) * _FLOODING_PIXEL_SIZE_M
    maxy_snapped = np.ceil(maxy / _FLOODING_PIXEL_SIZE_M) * _FLOODING_PIXEL_SIZE_M

    width = int((maxx_snapped - minx_snapped) / _FLOODING_PIXEL_SIZE_M)
    height = int((maxy_snapped - miny_snapped) / _FLOODING_PIXEL_SIZE_M)

    transform = rasterio.transform.from_origin(
        minx_snapped, maxy_snapped, _FLOODING_PIXEL_SIZE_M, _FLOODING_PIXEL_SIZE_M
    )

    return {
        "height": height,
        "width": width,
        "transform": transform,
    }


def _rasterize_and_stack_tiled(
    flooding_paths: dict[str, pathlib.Path],
    output_path: pathlib.Path,
    feature_range: tuple[float, float],
    flooding_weights: dict[definitions.RiskColumn, float],
) -> None:
    """Rasterize and stack flood layers using a tiled approach."""
    flooding_layers = _read_and_map_flooding_layers(flooding_paths)

    scaling_params = _flooding_raster_min_max(flooding_layers)

    col_band_map = {}
    for col, (current_band, future_band) in definitions.FloodingBands.get_band_map().items():
        col_band_map[f"{col}_{definitions.Scenarios.CURRENT}"] = current_band
        col_band_map[f"{col}_{definitions.Scenarios.FUTURE_2DEG}"] = future_band

    raster_metadata = _get_raster_metadata(flooding_layers)

    # Create output raster
    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        width=raster_metadata["width"],
        height=raster_metadata["height"],
        count=len(definitions.FloodingBands),
        dtype="float32",
        nodata=np.nan,
        crs=definitions.BNG_CRS,
        transform=raster_metadata["transform"],
        tiled=True,
        blockxsize=1024,
        blockysize=1024,
    ) as dst:
        for row_start in range(0, raster_metadata["height"], _FLOODING_TILE_SIZE_PIXELS):
            for col_start in range(0, raster_metadata["width"], _FLOODING_TILE_SIZE_PIXELS):
                LOG.debug(
                    "Processing tile at row %s out of %s, col %s out of %s",
                    row_start,
                    raster_metadata["height"],
                    col_start,
                    raster_metadata["width"],
                )
                _process_raster_flooding_tile(
                    col_start=col_start,
                    row_start=row_start,
                    raster_metadata=raster_metadata,
                    flooding_layers=flooding_layers,
                    scaling_params=scaling_params,
                    col_band_map=col_band_map,
                    feature_range=feature_range,
                    flooding_weights=flooding_weights,
                    dst=dst,
                )


def _read_and_map_flooding_layers(
    flooding_paths: dict[str, pathlib.Path],
) -> dict[str, gpd.GeoDataFrame]:
    flooding_layers = {}
    for flooding_layer_name, flooding_path in flooding_paths.items():
        flooding_layers[flooding_layer_name] = gpd.read_file(flooding_path)
        flooding_layers[flooding_layer_name][flooding_layer_name] = flooding_layers[
            flooding_layer_name
        ][flooding_layer_name].map(definitions.FloodingSubHazards.get_likelihood_map())
    return flooding_layers


def _process_raster_flooding_tile(
    col_start: int,
    row_start: int,
    *,
    raster_metadata: dict[str, int | rasterio.Affine],
    flooding_layers: dict[str, gpd.GeoDataFrame],
    scaling_params: dict[definitions.FloodingSubHazards, tuple[float, float]],
    col_band_map: dict[str, int],
    feature_range: tuple[float, float],
    flooding_weights: dict[definitions.RiskColumn, float],
    dst: rasterio.io.DatasetWriter,
) -> None:
    window = rasterio.windows.Window(
        col_start,
        row_start,
        width=min(_FLOODING_TILE_SIZE_PIXELS, raster_metadata["width"] - col_start),
        height=min(_FLOODING_TILE_SIZE_PIXELS, raster_metadata["height"] - row_start),
    )

    tile_transform = rasterio.windows.transform(window, raster_metadata["transform"])

    tile_stack = np.full(
        (len(definitions.FloodingBands), window.height, window.width), np.nan, dtype="float32"
    )

    for flooding_layer_name, flooding_layer in flooding_layers.items():
        # Rasterize each flooding layer
        LOG.debug("Rasterizing flooding layer: %s", flooding_layer_name)
        tile_stack = _rasterize_write_flooding_layer(
            flooding_layer=flooding_layer,
            flooding_layer_name=flooding_layer_name,
            window=window,
            raster_metadata=raster_metadata,
            scaling_params=scaling_params,
            feature_range=feature_range,
            col_band_map=col_band_map,
            tile_stack=tile_stack,
            dst=dst,
            tile_transform=tile_transform,
        )

    _calculate_composite_flooding_raster(
        tile_stack=tile_stack,
        feature_range=feature_range,
        flooding_weights=flooding_weights,
        dst=dst,
        window=window,
    )


def _rasterize_write_flooding_layer(
    flooding_layer: gpd.GeoDataFrame,
    flooding_layer_name: str,
    *,
    window: rasterio.windows.Window,
    raster_metadata: dict,
    scaling_params: dict,
    feature_range: tuple[float, float],
    col_band_map: dict[str, int],
    tile_stack: np.ndarray,
    dst: rasterio.io.DatasetWriter,
    tile_transform: rasterio.Affine,
) -> np.ndarray:
    """Rasterize a single flooding layer, write to file, and update the tile stack."""
    flooding_type = (
        flooding_layer_name # TODO (DJ): Update to work with multiple scenarios
        .replace(f"_{definitions.Scenarios.CURRENT}", "")
        .replace(f"_{definitions.Scenarios.FUTURE_2DEG}", "")
    )
    tile_geom = shapely.geometry.box(
        *(rasterio.windows.bounds(window, raster_metadata["transform"]))
    )
    flooding_layer_tile = flooding_layer[flooding_layer.intersects(tile_geom)].copy()
    if flooding_layer_tile.empty:
        return tile_stack

    flooding_layer_tile[flooding_layer_name] = (  # Min-max scaling
        (flooding_layer_tile[flooding_layer_name] - scaling_params[flooding_type][0])
        / (scaling_params[flooding_type][1] - scaling_params[flooding_type][0])
    )
    flooding_layer_tile[flooding_layer_name] = (
        flooding_layer_tile[flooding_layer_name] * (feature_range[1] - feature_range[0])
        + feature_range[0]
    )

    band = col_band_map[flooding_layer_name]

    tile = _rasterize_flooding_layer(
        flooding_layer=flooding_layer_tile,
        risk_column=flooding_layer_name,
        transform=tile_transform,
        width=window.width,
        height=window.height,
    )

    tile_stack[band] = tile

    _validate_raster_index_tile(tile, feature_range)

    if np.isnan(tile).any():
        tile[np.isnan(tile)] = definitions.RASTER_UNAVAILABLE

    dst.write(tile, indexes=band + 1, window=window)

    return tile_stack


def _calculate_composite_flooding_raster(
    tile_stack: np.ndarray,
    feature_range: tuple[float, float],
    flooding_weights: dict[definitions.RiskColumn, float],
    dst: rasterio.io.DatasetWriter,
    window: rasterio.windows.Window,
) -> None:
    """Calculate and write the composite flooding raster for the current tile."""
    if np.isnan(tile_stack).all():
        return

    rivers_current_tile = tile_stack[definitions.FloodingBands.RIVERS_CURRENT.value]
    rivers_future_tile = tile_stack[definitions.FloodingBands.RIVERS_FUTURE.value]
    surface_current_tile = tile_stack[definitions.FloodingBands.SURFACE_CURRENT.value]
    surface_future_tile = tile_stack[definitions.FloodingBands.SURFACE_FUTURE.value]

    composite_current = (
        rivers_current_tile * flooding_weights[definitions.FloodingSubHazards.RIVERS_SEA]
        + surface_current_tile * flooding_weights[
            definitions.FloodingSubHazards.SURFACE_WATER
        ]
    )

    composite_future = (
        rivers_future_tile * flooding_weights[definitions.FloodingSubHazards.RIVERS_SEA]
        + surface_future_tile * flooding_weights[
            definitions.FloodingSubHazards.SURFACE_WATER
        ]
    )

    _validate_raster_index_tile(composite_current, feature_range)
    _validate_raster_index_tile(composite_future, feature_range)

    if np.isnan(composite_current).any():
        composite_current[np.isnan(composite_current)] = definitions.RASTER_UNAVAILABLE
    if np.isnan(composite_future).any():
        composite_future[np.isnan(composite_future)] = definitions.RASTER_UNAVAILABLE

    dst.write(
        composite_current,
        indexes=definitions.FloodingBands.FLOODING_CURRENT.value + 1,
        window=window
    )
    dst.write(
        composite_future,
        indexes=definitions.FloodingBands.FLOODING_FUTURE.value + 1,
        window=window
    )


def _flooding_raster_min_max(
    flooding_layers: dict[str, gpd.GeoDataFrame],
) -> dict[definitions.FloodingSubHazards, tuple[float, float]]:
    scaling_params = {}
    for risk_col in definitions.FloodingSubHazards:
        combined_min = min(
            flooding_layers[f"{risk_col}_{definitions.Scenarios.CURRENT}"][
                f"{risk_col}_{definitions.Scenarios.CURRENT}"
            ].min(),
            flooding_layers[f"{risk_col}_{definitions.Scenarios.FUTURE_2DEG}"][
                f"{risk_col}_{definitions.Scenarios.FUTURE_2DEG}"
            ].min(),
        )
        combined_max = max(
            flooding_layers[f"{risk_col}_{definitions.Scenarios.CURRENT}"][
                f"{risk_col}_{definitions.Scenarios.CURRENT}"
            ].max(),
            flooding_layers[f"{risk_col}_{definitions.Scenarios.FUTURE_2DEG}"][
                f"{risk_col}_{definitions.Scenarios.FUTURE_2DEG}"
            ].max(),
        )
        scaling_params[risk_col] = (combined_min, combined_max)

    return scaling_params


def _flooding_index_vector(
    config: model_config.Config,
    boundary: gpd.GeoDataFrame,
    flooding_paths: dict[str, pathlib.Path],
) -> gpd.GeoDataFrame:
    """Overlay all four flooding datasets using a tiled chunking method."""
    # If the direct tiled overlay hasn't been done yet, do it
    if config.switches.compute_flooding_overlay:
        LOG.info("Combining all four flooding datasets...")

        _tile_polygon_flooding_overlay(
            config,
            boundary,
            flooding_paths,
            crs=definitions.BNG_CRS,
            tile_size_m=definitions.FLOODING_TILE_SIZE_M,
        )

    # Read the direct overlay result, and filter to region
    # Eventually want to rename the layer to 'flooding_overlay'
    LOG.info("Reading flooding overlay...")
    try:
        flooding_risk = gpd.read_file(
            config.paths.flooding_risk_vector_overlay_model_interim_output,
            mask=boundary,
            layer="flooding_overlay",
        )
    except DataLayerError:
        LOG.warning(
            "Layer 'flooding_overlay' not found, falling back to 'flood_overlay' layer."
        )
        flooding_risk = gpd.read_file(
            config.paths.flooding_risk_vector_overlay_model_interim_output,
            mask=boundary,
            layer="flood_overlay",
        )
    except DataSourceError:
        LOG.warning(
            "Flooding Risk overlay not found at %s \n Falling back to default overlay.",
            config.paths.flooding_risk_vector_overlay_model_interim_output,
        )
        flooding_risk = gpd.read_file(
            config.paths.flooding_risk_vector_overlay_model_interim_output,
            mask=boundary,
            layer="flood_overlay",
        )

    LOG.info("Applying functional rules to flooding overlay...")

    # Fill NA values with very low risk since no data means very low risk in the data
    flooding_risk = flooding_risk.fillna(
        definitions.FloodingSubHazards.get_likelihood_map()["Very low"]
    )

    # Map original risk categories to numeric scores
    for col in [
        f"{definitions.FloodingSubHazards.RIVERS_SEA}_{definitions.Scenarios.CURRENT}",
        f"{definitions.FloodingSubHazards.RIVERS_SEA}_{definitions.Scenarios.FUTURE_2DEG}",
        f"{definitions.FloodingSubHazards.SURFACE_WATER}_{definitions.Scenarios.CURRENT}",
        f"{definitions.FloodingSubHazards.SURFACE_WATER}_{definitions.Scenarios.FUTURE_2DEG}",
    ]:
        flooding_risk[col] = (
            flooding_risk[col].map(definitions.FloodingSubHazards.get_likelihood_map()).astype(float)
        )

    feature_range = (config.parameters.score_min, config.parameters.score_max)
    flooding_risk = min_max_scaling_pair(
        flooding_risk,
        [
            (
                f"{definitions.FloodingSubHazards.RIVERS_SEA}_{definitions.Scenarios.CURRENT}",
                f"{definitions.FloodingSubHazards.RIVERS_SEA}_{definitions.Scenarios.FUTURE_2DEG}",
            ),
            (
                f"{definitions.FloodingSubHazards.SURFACE_WATER}_{definitions.Scenarios.CURRENT}",
                f"{definitions.FloodingSubHazards.SURFACE_WATER}_{definitions.Scenarios.FUTURE_2DEG}",
            ),
        ],
        feature_range,
    )

    flooding_risk = calculate_composite_score(
        flooding_risk,
        config.weights.main_hazard_weights(definitions.MainHazards.FLOODING),
        definitions.MainHazards.FLOODING,
    )

    _validate_index(
        flooding_risk,
        [*definitions.FloodingSubHazards, definitions.MainHazards.FLOODING],
        feature_range,
    )

    feature_range = (config.parameters.score_min, config.parameters.score_max)
    _audit_index(
        flooding_risk,
        [*definitions.FloodingSubHazards, definitions.MainHazards.FLOODING],
        config.paths.flooding_audit,
        feature_range,
    )

    cleaning_funcs.write_to_file(
        flooding_risk,
        config.paths.flooding_risk_vector_model_interim_output,
    )

    LOG.info("Flooding risk index calculation complete.")


def _tile_polygon_flooding_overlay(
    config: model_config.Config,
    boundary: gpd.GeoDataFrame,
    layer_paths: dict[str, pathlib.Path],
    crs: str,
    tile_size_m: int = 5000,
) -> None:
    """Chunked polygon-polygon overlay using a tile grid."""
    LOG.info("Computing chunked flooding overlay...")
    # Create tiles
    tiles = _create_flooding_tiles(config, boundary, tile_size_m)

    # Prepare output GPKG
    layer_name = "flooding_overlay"
    first_write = _NUM_TILES_DONE == 0

    # For each tile, do spatial filtering and run overlay and clean
    for tile_idx, tile in tiles.iterrows():
        if tile_idx + 1 <= _NUM_TILES_DONE:
            continue
        LOG.debug("Tile %s/%s starting overlay", tile_idx + 1, len(tiles))

        tile_overlay = _process_flooding_overlay_tile(
            tile=tile, layer_paths=layer_paths, crs=crs
        )

        # If there are no resulting geometries, skip to the next tile
        if tile_overlay is None:
            continue

        cleaning_funcs.write_to_file(
            tile_overlay,
            config.paths.flooding_risk_vector_overlay_model_interim_output,
            mode="w" if first_write else "a",
            layer=layer_name,
        )
        first_write = False

        LOG.debug("Tile %s wrote %s geometries.", tile_idx + 1, len(tile_overlay))

    LOG.info(
        "Chunked overlay completed. Output written to %s",
        config.paths.flooding_risk_vector_overlay_model_interim_output,
    )


def _create_flooding_tiles(
    config: model_config.Config, boundary: gpd.GeoDataFrame, tile_size_m: int
) -> gpd.GeoDataFrame:
    """Create flooding tiles to be used in chunked overlay."""
    xmin, ymin, xmax, ymax = boundary.total_bounds
    tiles = _create_grid(xmin, ymin, xmax, ymax, tile_size_m)
    tiles = tiles[tiles.geometry.intersects(boundary.geometry.iloc[0])].copy()
    tiles = tiles.reset_index(drop=True)
    tiles["tile_id"] = range(len(tiles))
    cleaning_funcs.write_to_file(
        tiles, config.paths.flooding_tile_grid_model_interim_output(tile_size_m)
    )
    return tiles


def _process_flooding_overlay_tile(
    *, tile: gpd.GeoSeries, layer_paths: dict[str, pathlib.Path], crs: str
) -> gpd.GeoDataFrame | None:
    """Process flooding overlay for a single tile."""
    tile_geom = tile.geometry
    tile_bbox = tile_geom.bounds
    tile_gdf = gpd.GeoDataFrame(geometry=[tile_geom], crs=crs)

    layer_subsets: list[gpd.GeoDataFrame] = []

    for _, layer_path in layer_paths.items():
        layer_sub = gpd.read_file(layer_path, bbox=tile_bbox)
        if layer_sub.empty:
            continue

        layer_sub = gpd.overlay(layer_sub, tile_gdf, how="intersection")
        if layer_sub.empty:
            return None

        layer_subsets.append(layer_sub)

    if not layer_subsets:
        return None

    tile_overlay = _overlay_and_clean(*layer_subsets, target_crs=crs, how="union")

    if tile_overlay.empty:
        return None

    expected_cols = []
    for scenario in definitions.Scenarios:
        for flood_risk in definitions.FloodingSubHazards:
            expected_cols.append(f"{flood_risk}_{scenario}")
            if f"{flood_risk}_{scenario}" not in tile_overlay.columns:
                tile_overlay[f"{flood_risk}_{scenario}"] = None

    return tile_overlay[[*expected_cols, definitions.GEOMETRY_COL]]


### GROUND STABILITY


def _ground_stability_index(config: model_config.Config) -> None:
    """Combine GeoSure risk into a single index, using a spatial overlay."""
    LOG.info("Calculating ground stability risk index...")
    feature_range = (config.parameters.score_min, config.parameters.score_max)
    if config.switches.ground_stability_premium:
        geosure_layers = {}
        for geosure_hazard in definitions.GroundStabilitySubHazards:
            geosure_layers[geosure_hazard] = gpd.read_file(
                config.paths.geosure_model_input(geosure_hazard)
            )

        ground_stability = _overlay_and_clean(
            geosure_layers[definitions.GroundStabilitySubHazards.COLLAPSIBLE_DEPOSITS],
            geosure_layers[definitions.GroundStabilitySubHazards.COMPRESSIBLE_GROUND],
            geosure_layers[definitions.GroundStabilitySubHazards.LANDSLIDES],
            geosure_layers[definitions.GroundStabilitySubHazards.RUNNING_SAND],
            geosure_layers[definitions.GroundStabilitySubHazards.SHRINK_SWELL],
            geosure_layers[definitions.GroundStabilitySubHazards.SOLUBLE_ROCKS],
            target_crs=definitions.BNG_CRS,
        )

        # Convert risk columns from A-E to numeric scores
        risk_score_map = _create_ordered_risk_map(
            classes=["A", "B", "C", "D", "E"], feature_range=feature_range
        )
        for col in definitions.GroundStabilitySubHazards:
            ground_stability[f"{col}_{definitions.Scenarios.CURRENT}"] = ground_stability[
                f"{col}_{definitions.Scenarios.CURRENT}"
            ].map(risk_score_map)
            ground_stability[f"{col}_{definitions.Scenarios.FUTURE_2DEG}"] = ground_stability[
                f"{col}_{definitions.Scenarios.FUTURE_2DEG}"
            ].map(risk_score_map)

        ground_stability = _iterative_spatial_infilling(
            ground_stability,
            [
                f"{col}_{definitions.Scenarios.CURRENT}"
                for col in definitions.GroundStabilitySubHazards
            ]
            + [
                f"{col}_{definitions.Scenarios.FUTURE_2DEG}"
                for col in definitions.GroundStabilitySubHazards
            ],
            _GROUND_STABILITY_NEAREST_JOIN_MAX_DISTANCE,
        )
    else:
        ground_stability = gpd.read_file(config.paths.geosure_model_input(None))

        risk_score_map = _create_ordered_risk_map(
            classes=[1, 2, 3], feature_range=feature_range
        )
        for col in definitions.GroundStabilitySubHazards:
            ground_stability[f"{col}_{definitions.Scenarios.CURRENT}"] = ground_stability[
                f"{col}_{definitions.Scenarios.CURRENT}"
            ].map(risk_score_map)
            ground_stability[f"{col}_{definitions.Scenarios.FUTURE_2DEG}"] = ground_stability[
                f"{col}_{definitions.Scenarios.FUTURE_2DEG}"
            ].map(risk_score_map)

    ground_stability = calculate_composite_score(
        ground_stability,
        config.weights.main_hazard_weights(definitions.MainHazards.GROUND_STABILITY),
        definitions.MainHazards.GROUND_STABILITY,
    )

    _validate_index(
        ground_stability,
        [
            *definitions.GroundStabilitySubHazards,
            definitions.MainHazards.GROUND_STABILITY
        ],
        feature_range,
    )

    _audit_index(
        ground_stability,
        [
            *definitions.GroundStabilitySubHazards,
            definitions.MainHazards.GROUND_STABILITY
        ],
        config.paths.ground_stability_audit,
        feature_range,
    )

    cleaning_funcs.write_to_file(
        ground_stability,
        config.paths.ground_stability_risk_model_interim_output,
    )

    LOG.info("Ground stability risk index calculation complete.")


### COASTAL EROSION


def _coastal_erosion_index(config: model_config.Config) -> None:
    """Combine erosion and ground stability risk into single index using a spatial overlay."""
    LOG.info("Calculating coastal erosion risk index...")
    coastal_erosion_risk = {}
    for year, scenario in _COASTAL_EROSION_YEAR_SCENARIO_MAP.items():
        coastal_erosion_risk[scenario] = gpd.read_file(
            config.paths.national_coastal_erosion_risk_mapping_model_input(year)
        )
        if coastal_erosion_risk[scenario].empty:
            LOG.warning(
                "NCERM layer is empty for scenario %s. "
                "Coastal erosion risk will be 0 everywhere.",
                scenario,
            )
            # Create an empty file for the coastal erosion risk index
            if scenario == definitions.Scenarios.CURRENT:
                continue
            cleaning_funcs.write_to_file(
                gpd.GeoDataFrame(
                    columns=[
                        f"{definitions.MainHazards.COASTAL_EROSION}_{definitions.Scenarios.CURRENT}",
                        f"{definitions.MainHazards.COASTAL_EROSION}_{definitions.Scenarios.FUTURE_2DEG}",
                        definitions.GEOMETRY_COL,
                    ],  # Empty GeoDataFrame
                    geometry=definitions.GEOMETRY_COL,
                    crs=definitions.BNG_CRS,
                ),
                config.paths.coastal_erosion_risk_model_interim_output,
            )
            return

        coastal_erosion_risk[scenario][
            definitions.MainHazards.COASTAL_EROSION
        ] = (
            config.parameters.score_max
        )

        coastal_erosion_risk[scenario] = coastal_erosion_risk[scenario].rename(
            columns={
                f"{definitions.MainHazards.COASTAL_EROSION}": (
                    f"{definitions.MainHazards.COASTAL_EROSION}_{scenario}"
                )
            }
        )

    coastal_erosion_risk = _overlay_and_clean(
        coastal_erosion_risk[definitions.Scenarios.CURRENT],
        coastal_erosion_risk[definitions.Scenarios.FUTURE_2DEG],
        target_crs=definitions.BNG_CRS,
    )

    # Check that both columns exist
    current_col = (
        f"{definitions.MainHazards.COASTAL_EROSION}_{definitions.Scenarios.CURRENT}"
    )
    future_col = (
        f"{definitions.MainHazards.COASTAL_EROSION}_{definitions.Scenarios.FUTURE_2DEG}"
    )
    if current_col not in coastal_erosion_risk.columns:
        coastal_erosion_risk[current_col] = 0
    if future_col not in coastal_erosion_risk.columns:
        coastal_erosion_risk[future_col] = 0

    # NA values indicate areas with 0 risk, so we fill them with 0 before further processing.
    num_na = coastal_erosion_risk.isna().sum()
    coastal_erosion_risk = coastal_erosion_risk.fillna(0)
    LOG.debug(
        "Infilled \n %s NA values with 0 where there is no risk in coastal erosion index.",
        num_na,
    )

    coastal_erosion_risk = gpd.GeoDataFrame(
        coastal_erosion_risk,
        geometry=definitions.GEOMETRY_COL
    )
    coastal_erosion_risk = coastal_erosion_risk[
        [
            f"{definitions.MainHazards.COASTAL_EROSION}_{definitions.Scenarios.CURRENT}",
            f"{definitions.MainHazards.COASTAL_EROSION}_{definitions.Scenarios.FUTURE_2DEG}",
            definitions.GEOMETRY_COL,
        ]
    ]

    feature_range = (config.parameters.score_min, config.parameters.score_max)
    _validate_index(
        coastal_erosion_risk,
        [definitions.MainHazards.COASTAL_EROSION],
        feature_range
    )

    _audit_index(
        coastal_erosion_risk,
        [definitions.MainHazards.COASTAL_EROSION],
        config.paths.coastal_erosion_audit,
        feature_range,
    )

    cleaning_funcs.write_to_file(
        coastal_erosion_risk,
        config.paths.coastal_erosion_risk_model_interim_output,
    )

    LOG.info("Coastal erosion risk index calculation complete.")




