"""Apply functional rules to hazard likelihood datasets, and normalise."""

### LOAD LIBRARIES
import logging
import pathlib
import warnings
from functools import reduce

import contextily as ctx
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import shapely
import sklearn
import xarray as xr
import xyzservices
from pyogrio.errors import DataLayerError, DataSourceError
from rasterio.features import rasterize
from shapely.geometry import Polygon, box

from caf.cvt import cleaning_funcs, model_config
from caf.cvt.definitions import (
    BNG_CRS,
    FLOODING_TILE_SIZE_M,
    GEOMETRY_COL,
    RASTER_UNAVAILABLE,
    DroughtCols,
    ExtremeColdCols,
    ExtremeWeatherLikelihoodCols,
    FloodingBands,
    FloodingLikelihoodCols,
    FloodingTypes,
    GroundStabilityLikelihoodCols,
    MainHazardLikelihoodCols,
    RiskColumn,
    Scenarios,
    StormCols,
)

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

_INTENSITY_QUANTILE = 0.99

_HOT_DAY_THRESHOLD_C = 30
_EXTREME_DAY_THRESHOLD_C = 35

_EXTREME_COLD_RISK_THRESHOLD = 0

_WIND_SPEED_RISK_THRESHOLD_LOWER = 13.4  # 30 mph in m/s (should not exceed upper threshold)
_WIND_SPEED_RISK_THRESHOLD_UPPER = 20.1  # 45 mph in m/s (should not exceed 25)
_EXTREME_WIND_MAX = 25

_CCRA_RISK_BANDS = {
    1: (1, 2),
    2: (3, 4),
    3: (5, 9),
    4: (10, 16),
    5: (17, 25)

}

_DROUGHT_NEAREST_JOIN_MAX_DISTANCE = 10000

_STORM_NEAREST_JOIN_MAX_DISTANCE = 5000

_EXTREME_WEATHER_NEAREST_JOIN_MAX_DISTANCE = 10000

_GROUND_STABILITY_NEAREST_JOIN_MAX_DISTANCE = 1000

_COASTAL_EROSION_YEAR_SCENARIO_MAP = {"2055": Scenarios.CURRENT, "2105": Scenarios.FUTURE}

_NUM_TILES_DONE = 0
_FLOODING_PIXEL_SIZE_M = 2
_FLOODING_TILE_SIZE_PIXELS = 2048
_KELVIN_TO_CELSIUS_OFFSET = 273.15

_PLOT_ALPHA_BASEMAP = 0.7
_PLOT_ALPHA_NO_BASEMAP = 1.0

CARTO_POSITRON_LIGHT = "https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}.png?key="
CARTO_API_KEY = "cb1_2ruq_1_a41dfaf6a0142c853f2d6bf8"


### GENERAL FUNCTIONS


def _calculate_climate_intensity(
    climate_data: xr.DataArray,
    quantile: float = 0.99,
) -> xr.DataArray:
    """Calculate climate intensity as a percentile over time for each grid cell."""
    if not 0 < quantile < 1:
        raise ValueError("quantile must be between 0 and 1.")
    if (
        "time" not in climate_data.dims
        or "y" not in climate_data.dims
        or "x" not in climate_data.dims
    ):
        raise ValueError("climate_data must include time, y, and x dimensions.")

    # .stack here is appropriate for xarray DataArray rather than .melt
    stacked = climate_data.stack(spatial_cell=("y", "x"))  # noqa: PD013
    # .notnull here is appropriate for xarray DataArray rather than .notna
    valid_stacked = stacked.where(stacked.notnull().any(dim="time"), drop=True)  # noqa: PD004

    if valid_stacked.sizes.get("spatial_cell", 0) == 0: # If no valid cells exist
        return xr.full_like(climate_data.isel(time=0, drop=True), np.nan, dtype=float)

    intensity = valid_stacked.quantile(quantile, dim="time", skipna=True)
    # .unstack here is appropriate for xarray DataArray rather than .pivot_table
    intensity = intensity.unstack("spatial_cell")  # noqa: PD010
    return intensity.drop_vars("quantile", errors="ignore")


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
    valid_cells = climate_data.notnull().any(dim="time")  # noqa: PD004

    for metric_name, threshold in thresholds.items():
        if comparison == "above":
            threshold_events = climate_data > threshold
        else:
            threshold_events = climate_data < threshold

        threshold_events = threshold_events.where(climate_data.notnull())  # noqa: PD004

        frequency = threshold_events.groupby("time.year").sum(dim="time", skipna=True).mean(
            dim="year", skipna=True
        )
        frequency_data[metric_name] = frequency.where(valid_cells)

    return xr.Dataset(frequency_data)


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
) -> xr.Dataset:
    """Classify climate metric variables into score categories from threshold mappings."""
    classified = xr.Dataset(coords=climate_data.coords)

    for metric_name, class_thresholds in thresholds.items():
        if not class_thresholds:
            raise ValueError(f"Threshold mapping for '{metric_name}' cannot be empty.")

        if metric_name in climate_data.data_vars:
            target_vars = [metric_name]
        elif metric_name == "intensity":
            target_vars = [
                name for name in climate_data.data_vars if name.endswith("_intensity")
            ]
        elif metric_name == "frequency":
            target_vars = [
                name for name in climate_data.data_vars if name.endswith("_frequency")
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
                variable_class = xr.where(data >= threshold, class_value, variable_class)
            classified[f"{variable_name}_class"] = variable_class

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
    return gpd.GeoDataFrame({"grid_id": grid_ids, GEOMETRY_COL: grid_cells}, crs=BNG_CRS)


def _merge_on_key(
    df_list: list[pd.DataFrame], grid: gpd.GeoDataFrame, key: str
) -> gpd.GeoDataFrame:
    """Merge dataframes into single dataframe on common key, then merge onto a common grid."""
    # Check whether the dataframes list is empty:
    if not df_list:
        raise ValueError("dfs must contain at least one DataFrame")
    # Check whether the merge key is present in the DataFrames
    missing = [i for i, df in enumerate(df_list) if key not in df.columns]
    if missing:
        raise KeyError(f"Merge key '{key}' missing in dfs at positions {missing}.")
    # Check whether the merge key is present in the grid to merge onto
    if key not in grid.columns:
        raise KeyError(f"Merge key '{key}' missing in grid.")
    merged = reduce(lambda left, right: left.merge(right, on=key, how="outer"), df_list)
    merged_df = merged.merge(grid, on=key, how="left", validate="one_to_many")
    return gpd.GeoDataFrame(merged_df, geometry=GEOMETRY_COL, crs=grid.crs)


def _calculate_risk_threshold(
    risk_data: pd.DataFrame,
    base_col: str,
    output_col: str,
    threshold: int,
    invert: bool = False,
) -> pd.DataFrame:
    """Calculate risk level of a given column based on a threshold."""
    for scenario in Scenarios:
        col_name = f"{base_col}_{scenario}"
        out_name = f"{output_col}_{scenario}"

        if invert:
            risk_data[out_name] = np.where(
                risk_data[col_name] > threshold, 0, threshold - risk_data[col_name]
            )
        else:
            risk_data[out_name] = np.where(
                risk_data[col_name] < threshold, 0, risk_data[col_name] - threshold
            )

    return risk_data


def calculate_composite_score(
    risk_data: pd.DataFrame, weights: dict[RiskColumn, float], output_col: RiskColumn
) -> pd.DataFrame:
    """Calculate composite score given a dataframe with variables and corresponding weights."""
    for scenario in Scenarios:
        risk_data[f"{output_col}_{scenario}"] = sum(
            risk_data[f"{col}_{scenario}"] * weight for col, weight in weights.items()
        )

    return risk_data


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
    column: RiskColumn,
    title: str,
    out_path: pathlib.Path,
    *,
    feature_range: tuple[int, int],
    linewidth: float = 0.1,
    edgecolor: str | None = "black",
    basemap_source: xyzservices.TileProvider | str | None = None,
) -> None:
    """Plot a choropleth map of the given column in the risk data.

    For a given column, this function plots two choropleth maps side by side: one for each
    scenario. The maps are saved to the specified output path.

    Parameters
    ----------
    risk_data : gpd.GeoDataFrame
        GeoDataFrame containing the risk data to plot.
    column : RiskColumn
        The column to plot, which should be a subclass of RiskColumn.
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

    Returns
    -------
    None
    """
    if basemap_source is not None:
        risk_data = risk_data.to_crs(epsg=3857)

    cmap = column.get_cmap()

    _fig, ax = plt.subplots(1, 2, figsize=(16, 8))

    for axis, scenario in zip(ax, [Scenarios.CURRENT, Scenarios.FUTURE], strict=False):
        risk_data.plot(
            column=f"{column}_{scenario}",
            cmap=cmap,
            linewidth=linewidth,
            ax=axis,
            edgecolor=edgecolor,
            legend=True,
            vmin=feature_range[0],
            vmax=feature_range[1],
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
    column: RiskColumn,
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
        (ax[0], Scenarios.CURRENT.title(), band_current),
        (ax[1], Scenarios.FUTURE.title(), band_future),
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
    index: gpd.GeoDataFrame, index_vars: list[RiskColumn], feature_range: tuple[int, int]
) -> None:
    """Validate a given index."""
    na_counts = index.isna().sum()
    if na_counts.any():
        LOG.warning("Index contains missing values: \n%s", na_counts[na_counts > 0])

    for scenario in Scenarios:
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
    index_vars: list[RiskColumn],
    out_path: pathlib.Path,
    feature_range: tuple[int, int],
) -> None:
    """Audit a given index."""
    out_path.mkdir(parents=True, exist_ok=True)

    for var in index_vars:
        # Plot Choropleth Maps for each variable
        plot_choropleth(
            risk_data=index,
            column=var,
            title=f"{var.replace('_', ' ').title()}",
            out_path=out_path / f"{var}_choropleth.png",
            feature_range=feature_range,
            basemap_source=CARTO_POSITRON_LIGHT + CARTO_API_KEY,
        )


def _audit_raster_index(
    index: np.ndarray,
    index_vars: list[RiskColumn],
    out_path: pathlib.Path,
    feature_range: tuple[int, int],
) -> None:
    """Audit a given raster index."""
    out_path.mkdir(parents=True, exist_ok=True)

    for var in index_vars:
        band_current, band_future = FloodingBands.get_band_map()[var]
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
        _extreme_weather_index(config)
    if config.switches.flooding:
        _flooding_index(config, boundary)
    if config.switches.ground_stability:
        _ground_stability_index(config)
    if config.switches.coastal_erosion:
        _coastal_erosion_index(config)


## HAZARDS

### EXTREME WEATHER


def _extreme_weather_index(config: model_config.Config) -> None:
    """Combine extreme heat, extreme cold, drought and storm indexes into a single index."""
    LOG.info("Calculating extreme weather risk index...")
    extreme_heat = _extreme_heat_index(config, "tasmax")
    extreme_cold = _extreme_cold_index(config)
    drought = _drought_index(config)
    storm = _storm_index(config)

    LOG.info("Combining extreme heat, extreme cold, drought and storm indexes.")
    extreme_heat_cold = extreme_heat[
        [
            "grid_id",
            "part",
            f"{ExtremeWeatherLikelihoodCols.EXTREME_HEAT}_{Scenarios.CURRENT}",
            f"{ExtremeWeatherLikelihoodCols.EXTREME_HEAT}_{Scenarios.FUTURE}",
        ]
    ].merge(
        extreme_cold[
            [
                "grid_id",
                "part",
                f"{ExtremeWeatherLikelihoodCols.EXTREME_COLD}_{Scenarios.CURRENT}",
                f"{ExtremeWeatherLikelihoodCols.EXTREME_COLD}_{Scenarios.FUTURE}",
                GEOMETRY_COL,
            ]
        ],
        on=["grid_id", "part"],
        how="inner",
    )

    extreme_heat_cold = gpd.GeoDataFrame(
        extreme_heat_cold, geometry=GEOMETRY_COL, crs=BNG_CRS
    )
    extreme_heat_cold = extreme_heat_cold.drop(columns=["grid_id", "part"])

    extreme_weather_risk = _overlay_and_clean(
        extreme_heat_cold,
        drought[
            [
                f"{ExtremeWeatherLikelihoodCols.DROUGHT}_{Scenarios.CURRENT}",
                f"{ExtremeWeatherLikelihoodCols.DROUGHT}_{Scenarios.FUTURE}",
                GEOMETRY_COL,
            ]
        ],
        storm[
            [
                f"{ExtremeWeatherLikelihoodCols.STORM}_{Scenarios.CURRENT}",
                f"{ExtremeWeatherLikelihoodCols.STORM}_{Scenarios.FUTURE}",
                GEOMETRY_COL,
            ]
        ],
        target_crs=BNG_CRS,
    )

    extreme_weather_risk = _iterative_spatial_infilling(
        extreme_weather_risk,
        [
            f"{ExtremeWeatherLikelihoodCols.EXTREME_HEAT}_{Scenarios.CURRENT}",
            f"{ExtremeWeatherLikelihoodCols.EXTREME_HEAT}_{Scenarios.FUTURE}",
            f"{ExtremeWeatherLikelihoodCols.EXTREME_COLD}_{Scenarios.CURRENT}",
            f"{ExtremeWeatherLikelihoodCols.EXTREME_COLD}_{Scenarios.FUTURE}",
            f"{ExtremeWeatherLikelihoodCols.DROUGHT}_{Scenarios.CURRENT}",
            f"{ExtremeWeatherLikelihoodCols.DROUGHT}_{Scenarios.FUTURE}",
            f"{ExtremeWeatherLikelihoodCols.STORM}_{Scenarios.CURRENT}",
            f"{ExtremeWeatherLikelihoodCols.STORM}_{Scenarios.FUTURE}",
        ],
        _EXTREME_WEATHER_NEAREST_JOIN_MAX_DISTANCE,
    )

    extreme_weather_risk = calculate_composite_score(
        extreme_weather_risk,
        config.weights.main_hazard_weights(MainHazardLikelihoodCols.EXTREME_WEATHER),
        MainHazardLikelihoodCols.EXTREME_WEATHER,
    )

    feature_range = (config.parameters.score_min, config.parameters.score_max)

    extreme_weather_risk = gpd.GeoDataFrame(
        extreme_weather_risk, geometry=GEOMETRY_COL, crs=BNG_CRS
    )

    _validate_index(
        extreme_weather_risk,
        [*ExtremeWeatherLikelihoodCols, MainHazardLikelihoodCols.EXTREME_WEATHER],
        feature_range,
    )

    _audit_index(
        extreme_weather_risk,
        [*ExtremeWeatherLikelihoodCols, MainHazardLikelihoodCols.EXTREME_WEATHER],
        config.paths.extreme_weather_index_audit,
        feature_range,
    )

    cleaning_funcs.write_to_file(
        extreme_weather_risk,
        config.paths.extreme_weather_risk_model_interim_output,
    )

    LOG.info("Extreme weather risk index calculation complete.")


#### EXTREME HEAT


def _extreme_heat_index(
    config: model_config.Config, variable: str,
) -> gpd.GeoDataFrame:
    """Combine several datasets into extreme heat index by merging on their hazard grid."""
    LOG.info("Calculating extreme heat index...")
    extreme_heat_index = gpd.GeoDataFrame(geometry=[], crs=BNG_CRS)
    for scenario in [
        Scenarios.CURRENT,
        f"{Scenarios.FUTURE}_2deg",
        f"{Scenarios.FUTURE}_4deg"
    ]:
        LOG.info("Processing scenario: %s", scenario)
        with xr.open_dataset(
            config.paths.chess_scape_model_input(variable, scenario)
        ) as tasmax:
            # TODO (DJ): Retain all aggregations in final dataset, e.g. 99th percentile
            tasmax_data = tasmax[variable] - _KELVIN_TO_CELSIUS_OFFSET
            # Intensity is a period-wide percentile
            intensity = _calculate_climate_intensity(
                tasmax_data,
                quantile=_INTENSITY_QUANTILE,
            )
            # Frequency is annualised, then averaged across the 20 year period
            frequency = _calculate_threshold_frequency(
                tasmax_data,
                thresholds={
                    "hot_day_frequency": _HOT_DAY_THRESHOLD_C,
                    "extreme_day_frequency": _EXTREME_DAY_THRESHOLD_C,
                },
                comparison="above",
            )
            tasmax_agg = xr.Dataset(
                data_vars={
                    "extreme_heat_intensity": intensity,
                    "hot_day_frequency": frequency["hot_day_frequency"],
                    "extreme_day_frequency": frequency["extreme_day_frequency"],
                }
            )
            tasmax_agg = _combine_climate_variables(
                tasmax_agg,
                variable_weights={
                    "hot_day_frequency": 1,
                    "extreme_day_frequency": 2,
                },
                output_name="extreme_heat_frequency",
            )
            # TODO (DJ): Update thresholds later, lead to overly conservative classification
            # Consider less arbitrary thresholds, use exceedance above an impact threshold?
            # Consult DARe transport specific thresholds
            thresholds = {
                "extreme_heat_intensity": { # 99th percentile thresholds
                    1: 0.0,
                    2: 24.0,
                    3: 26.0,
                    4: 28.0,
                    5: 30.0
                },
                "extreme_heat_frequency": {
                    1: 0,
                    2: 1,
                    3: 2,
                    4: 4,
                    5: 8
                }
            }

            tasmax_classified = _threshold_classify(
                tasmax_agg,
                thresholds=thresholds
            )

            extreme_heat_index_ds = ccra_matrix_calculate(
                tasmax_classified,
                matrix_variables=[
                    "extreme_heat_intensity_class",
                    "extreme_heat_frequency_class"
                ],
                composite_range=(1, 5),
                output_name="extreme_heat_likelihood"
            )

        extreme_heat_index_df = extreme_heat_index_ds.to_dataframe().reset_index()

        extreme_heat_index_df = extreme_heat_index_df[
            extreme_heat_index_df["extreme_heat_likelihood"].notna()
        ].reset_index(drop=True)

        extreme_heat_index_df["geometry"] = [
            cleaning_funcs.convert_point_to_grid(int(x), int(y), size=1000)
            for x, y in zip(
                extreme_heat_index_df["x"], extreme_heat_index_df["y"], strict=False
            )
        ]
        extreme_heat_index_gdf = gpd.GeoDataFrame(
            extreme_heat_index_df,
            geometry="geometry",
            crs="EPSG:27700"
        )

        extreme_heat_index_gdf = extreme_heat_index_gdf.drop(
            columns=["quantile", "x", "y"],
            errors="ignore"
        )

        extreme_heat_index_gdf.columns = [
            f"{col}_{scenario}"
            for col in extreme_heat_index_gdf.columns
            if col != "geometry"
        ] + ["geometry"]

        if extreme_heat_index.empty:
            extreme_heat_index = extreme_heat_index_gdf.copy()
        else:
            extreme_heat_index = extreme_heat_index.merge(
                extreme_heat_index_gdf,
                on=["geometry"],
                how="inner",
                validate="one_to_one"
            )

    extreme_heat_index.to_file(
        "D:/Climate Vulnerability Tool/Localisation/v3 - NPR/Data/model interim output/extreme_heat_index.gpkg",
        driver="GPKG"
    )

    return extreme_heat_index


#### EXTREME COLD


def _extreme_cold_index(
    config: model_config.Config, hazard_grid: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Combine several datasets into extreme cold index by merging on their hazard grid."""
    LOG.info("Calculating extreme cold index...")
    temp_min = pd.read_csv(config.paths.winter_min_temperature_model_input)
    frost = pd.read_csv(config.paths.frost_days_model_input)
    icing = pd.read_csv(config.paths.icing_days_model_input)

    extreme_cold = _merge_on_key([temp_min, frost, icing], hazard_grid, "grid_id")

    extreme_cold = _calculate_risk_threshold(
        extreme_cold,
        ExtremeColdCols.MIN_TEMP_WINTER,
        ExtremeColdCols.MIN_TEMP_WINTER,
        _EXTREME_COLD_RISK_THRESHOLD,
        invert=True,
    )

    feature_range = (config.parameters.score_min, config.parameters.score_max)
    extreme_cold = min_max_scaling_pair(
        extreme_cold,
        [
            (
                f"{ExtremeColdCols.MIN_TEMP_WINTER}_{Scenarios.CURRENT}",
                f"{ExtremeColdCols.MIN_TEMP_WINTER}_{Scenarios.FUTURE}",
            ),
            (
                f"{ExtremeColdCols.FROST_DAYS}_{Scenarios.CURRENT}",
                f"{ExtremeColdCols.FROST_DAYS}_{Scenarios.FUTURE}",
            ),
            (
                f"{ExtremeColdCols.ICING_DAYS}_{Scenarios.CURRENT}",
                f"{ExtremeColdCols.ICING_DAYS}_{Scenarios.FUTURE}",
            ),
        ],
        feature_range,
    )

    extreme_cold = calculate_composite_score(
        extreme_cold,
        config.weights.extreme_weather_sub_hazard_weights(
            ExtremeWeatherLikelihoodCols.EXTREME_COLD
        ),
        ExtremeWeatherLikelihoodCols.EXTREME_COLD,
    )

    extreme_cold = min_max_scaling_pair(
        extreme_cold,
        [
            (
                f"{ExtremeWeatherLikelihoodCols.EXTREME_COLD}_{Scenarios.CURRENT}",
                f"{ExtremeWeatherLikelihoodCols.EXTREME_COLD}_{Scenarios.FUTURE}",
            )
        ],
        feature_range,
    )

    extreme_cold = gpd.GeoDataFrame(extreme_cold, geometry=GEOMETRY_COL, crs=hazard_grid.crs)

    _validate_index(
        extreme_cold,
        [*ExtremeColdCols, ExtremeWeatherLikelihoodCols.EXTREME_COLD],
        feature_range,
    )

    _audit_index(
        extreme_cold,
        [*ExtremeColdCols, ExtremeWeatherLikelihoodCols.EXTREME_COLD],
        config.paths.extreme_cold_audit,
        feature_range,
    )

    LOG.info("Extreme cold index calculation complete.")
    return extreme_cold


#### DROUGHT


def _drought_index(
    config: model_config.Config, hazard_grid: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Combine several datasets into single drought index with spatial overlay."""
    LOG.info("Calculating drought index...")
    drought = gpd.read_file(config.paths.drought_severity_index_model_input)
    precip_sum = pd.read_csv(config.paths.summer_precipitation_model_input)

    precip_sum_grid = precip_sum.merge(hazard_grid, on="grid_id")
    precip_sum_gdf = gpd.GeoDataFrame(
        precip_sum_grid, geometry=GEOMETRY_COL, crs=hazard_grid.crs
    )
    precip_sum_gdf = precip_sum_gdf[
        [
            f"{DroughtCols.PRECIP_SUMMER}_{Scenarios.CURRENT}",
            f"{DroughtCols.PRECIP_SUMMER}_{Scenarios.FUTURE}",
            GEOMETRY_COL,
        ]
    ]

    drought_risk = _overlay_and_clean(precip_sum_gdf, drought, target_crs=BNG_CRS)

    drought_risk = _iterative_spatial_infilling(
        drought_risk,
        [
            f"{DroughtCols.PRECIP_SUMMER}_{Scenarios.CURRENT}",
            f"{DroughtCols.PRECIP_SUMMER}_{Scenarios.FUTURE}",
            f"{DroughtCols.DROUGHT_SEVERITY_INDEX}_{Scenarios.CURRENT}",
            f"{DroughtCols.DROUGHT_SEVERITY_INDEX}_{Scenarios.FUTURE}",
        ],
        _DROUGHT_NEAREST_JOIN_MAX_DISTANCE,
    )

    drought_risk = drought_risk[
        [
            f"{DroughtCols.DROUGHT_SEVERITY_INDEX}_{Scenarios.CURRENT}",
            f"{DroughtCols.DROUGHT_SEVERITY_INDEX}_{Scenarios.FUTURE}",
            f"{DroughtCols.PRECIP_SUMMER}_{Scenarios.CURRENT}",
            f"{DroughtCols.PRECIP_SUMMER}_{Scenarios.FUTURE}",
            GEOMETRY_COL,
        ]
    ]

    feature_range = (config.parameters.score_min, config.parameters.score_max)
    drought_risk = min_max_scaling_pair(
        drought_risk,
        [
            (
                f"{DroughtCols.DROUGHT_SEVERITY_INDEX}_{Scenarios.CURRENT}",
                f"{DroughtCols.DROUGHT_SEVERITY_INDEX}_{Scenarios.FUTURE}",
            ),
            (
                f"{DroughtCols.PRECIP_SUMMER}_{Scenarios.CURRENT}",
                f"{DroughtCols.PRECIP_SUMMER}_{Scenarios.FUTURE}",
            ),
        ],
        feature_range,
    )

    # Reverse the polarity for precipitation
    drought_risk[f"{DroughtCols.PRECIP_SUMMER}_{Scenarios.CURRENT}"] = (
        config.parameters.score_max
        - drought_risk[f"{DroughtCols.PRECIP_SUMMER}_{Scenarios.CURRENT}"]
    )
    drought_risk[f"{DroughtCols.PRECIP_SUMMER}_{Scenarios.FUTURE}"] = (
        config.parameters.score_max
        - drought_risk[f"{DroughtCols.PRECIP_SUMMER}_{Scenarios.FUTURE}"]
    )

    drought_risk = calculate_composite_score(
        drought_risk,
        config.weights.extreme_weather_sub_hazard_weights(
            ExtremeWeatherLikelihoodCols.DROUGHT
        ),
        ExtremeWeatherLikelihoodCols.DROUGHT,
    )

    drought_risk = min_max_scaling_pair(
        drought_risk,
        [
            (
                f"{ExtremeWeatherLikelihoodCols.DROUGHT}_{Scenarios.CURRENT}",
                f"{ExtremeWeatherLikelihoodCols.DROUGHT}_{Scenarios.FUTURE}",
            )
        ],
        feature_range,
    )

    drought_risk = gpd.GeoDataFrame(drought_risk, geometry=GEOMETRY_COL, crs=BNG_CRS)

    feature_range = (config.parameters.score_min, config.parameters.score_max)
    _validate_index(
        drought_risk, [*DroughtCols, ExtremeWeatherLikelihoodCols.DROUGHT], feature_range
    )

    _audit_index(
        drought_risk,
        [*DroughtCols, ExtremeWeatherLikelihoodCols.DROUGHT],
        config.paths.drought_audit,
        feature_range,
    )

    LOG.info("Drought index calculation complete.")
    return drought_risk


#### STORMS


def _storm_index(
    config: model_config.Config, hazard_grid: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Combine several datasets into a single storm index with a spatial overlay."""
    LOG.info("Calculating storm index...")
    precip_win = pd.read_csv(config.paths.winter_precipitation_model_input)
    rain_days = gpd.read_file(config.paths.rain_days_model_input)
    wind_spd = gpd.read_file(config.paths.wind_speed_model_input)
    wdr = gpd.read_file(config.paths.wind_driven_rain_model_input)

    precip_win_grid = precip_win.merge(
        hazard_grid, on="grid_id", how="left", validate="one_to_many"
    )
    precip_win_gdf = gpd.GeoDataFrame(
        precip_win_grid, geometry=GEOMETRY_COL, crs=hazard_grid.crs
    )
    precip_win_gdf = precip_win_gdf[
        [
            f"{StormCols.PRECIP_WINTER}_{Scenarios.CURRENT}",
            f"{StormCols.PRECIP_WINTER}_{Scenarios.FUTURE}",
            GEOMETRY_COL,
        ]
    ]

    storm_risk = _overlay_and_clean(
        wind_spd,
        rain_days,
        precip_win_gdf,
        wdr,
        target_crs=BNG_CRS,
    )

    storm_risk = storm_risk[
        [
            f"{StormCols.RAIN_DAYS}_{Scenarios.CURRENT}",
            f"{StormCols.PRECIP_WINTER}_{Scenarios.CURRENT}",
            f"{StormCols.PRECIP_WINTER}_{Scenarios.FUTURE}",
            f"{StormCols.WIND_SPEED}_{Scenarios.CURRENT}",
            f"{StormCols.WIND_SPEED}_{Scenarios.FUTURE}",
            f"{StormCols.EXCEEDANCE_DAYS}_{Scenarios.CURRENT}",
            f"{StormCols.EXCEEDANCE_DAYS}_{Scenarios.FUTURE}",
            f"{StormCols.WIND_DRIVEN_RAIN_INDEX}_{Scenarios.CURRENT}",
            f"{StormCols.WIND_DRIVEN_RAIN_INDEX}_{Scenarios.FUTURE}",
            GEOMETRY_COL,
        ]
    ]

    storm_risk = _iterative_spatial_infilling(
        storm_risk,
        [
            f"{StormCols.RAIN_DAYS}_{Scenarios.CURRENT}",
            f"{StormCols.PRECIP_WINTER}_{Scenarios.CURRENT}",
            f"{StormCols.PRECIP_WINTER}_{Scenarios.FUTURE}",
            f"{StormCols.WIND_SPEED}_{Scenarios.CURRENT}",
            f"{StormCols.WIND_SPEED}_{Scenarios.FUTURE}",
            f"{StormCols.EXCEEDANCE_DAYS}_{Scenarios.CURRENT}",
            f"{StormCols.EXCEEDANCE_DAYS}_{Scenarios.FUTURE}",
            f"{StormCols.WIND_DRIVEN_RAIN_INDEX}_{Scenarios.CURRENT}",
            f"{StormCols.WIND_DRIVEN_RAIN_INDEX}_{Scenarios.FUTURE}",
        ],
        _STORM_NEAREST_JOIN_MAX_DISTANCE,
    )

    storm_risk[f"{StormCols.WIND_SPEED}_{Scenarios.CURRENT}"] = storm_risk[
        f"{StormCols.WIND_SPEED}_{Scenarios.CURRENT}"
    ].apply(_wind_risk_scaled)
    storm_risk[f"{StormCols.WIND_SPEED}_{Scenarios.FUTURE}"] = storm_risk[
        f"{StormCols.WIND_SPEED}_{Scenarios.FUTURE}"
    ].apply(_wind_risk_scaled)

    feature_range = (config.parameters.score_min, config.parameters.score_max)
    storm_risk = min_max_scaling_pair(
        storm_risk,
        [
            (
                f"{StormCols.WIND_SPEED}_{Scenarios.CURRENT}",
                f"{StormCols.WIND_SPEED}_{Scenarios.FUTURE}",
            ),
            (
                f"{StormCols.PRECIP_WINTER}_{Scenarios.CURRENT}",
                f"{StormCols.PRECIP_WINTER}_{Scenarios.FUTURE}",
            ),
            (
                f"{StormCols.EXCEEDANCE_DAYS}_{Scenarios.CURRENT}",
                f"{StormCols.EXCEEDANCE_DAYS}_{Scenarios.FUTURE}",
            ),
            (
                f"{StormCols.WIND_DRIVEN_RAIN_INDEX}_{Scenarios.CURRENT}",
                f"{StormCols.WIND_DRIVEN_RAIN_INDEX}_{Scenarios.FUTURE}",
            ),
        ],
        feature_range,
    )

    # Scale rain days on its own, then duplicate
    scaler = sklearn.preprocessing.MinMaxScaler(feature_range=feature_range)
    storm_risk[f"{StormCols.RAIN_DAYS}_{Scenarios.CURRENT}"] = scaler.fit_transform(
        storm_risk[[f"{StormCols.RAIN_DAYS}_{Scenarios.CURRENT}"]]
    ).clip(*feature_range)
    storm_risk[f"{StormCols.RAIN_DAYS}_{Scenarios.FUTURE}"] = storm_risk[
        f"{StormCols.RAIN_DAYS}_{Scenarios.CURRENT}"
    ].clip(*feature_range)

    storm_risk = calculate_composite_score(
        storm_risk,
        config.weights.extreme_weather_sub_hazard_weights(ExtremeWeatherLikelihoodCols.STORM),
        ExtremeWeatherLikelihoodCols.STORM,
    )

    storm_risk = min_max_scaling_pair(
        storm_risk,
        [
            (
                f"{ExtremeWeatherLikelihoodCols.STORM}_{Scenarios.CURRENT}",
                f"{ExtremeWeatherLikelihoodCols.STORM}_{Scenarios.FUTURE}",
            )
        ],
        feature_range,
    )

    storm_risk = gpd.GeoDataFrame(storm_risk, geometry=GEOMETRY_COL, crs=BNG_CRS)

    _validate_index(
        storm_risk, [*StormCols, ExtremeWeatherLikelihoodCols.STORM], feature_range
    )

    _audit_index(
        storm_risk,
        [*StormCols, ExtremeWeatherLikelihoodCols.STORM],
        config.paths.storm_audit,
        feature_range,
    )

    LOG.info("Storm index calculation complete.")
    return storm_risk


def _wind_risk_scaled(speed_metres_per_second: float) -> float:
    """Calculate wind risk value given a wind speed, based on classification rule."""
    if speed_metres_per_second < _WIND_SPEED_RISK_THRESHOLD_LOWER:
        return 0
    if speed_metres_per_second <= _WIND_SPEED_RISK_THRESHOLD_UPPER:
        return (speed_metres_per_second - _WIND_SPEED_RISK_THRESHOLD_LOWER) / (
            _WIND_SPEED_RISK_THRESHOLD_UPPER - _WIND_SPEED_RISK_THRESHOLD_LOWER
        )  # Scale to 0 - 1
    return 1 + (speed_metres_per_second - _WIND_SPEED_RISK_THRESHOLD_UPPER) / (
        _EXTREME_WIND_MAX - _WIND_SPEED_RISK_THRESHOLD_UPPER
    )  # Scale beyond 1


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
        for flooding_type in [FloodingTypes.RIVERS_SEA, FloodingTypes.SURFACE_WATER]
        for scenario in Scenarios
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
        flooding_weights=config.weights.main_hazard_weights(MainHazardLikelihoodCols.FLOODING),
    )
    LOG.info("Flooding risk index calculation complete.")


def _get_raster_metadata(
    flood_layers: dict[str, gpd.GeoDataFrame],
) -> dict[str, int | rasterio.Affine]:
    """Retrieve metadata needed for rasterizing."""
    all_bounds = np.array(
        [
            flood_layers[
                f"{FloodingLikelihoodCols.RIVERS_SEA}_{Scenarios.CURRENT}"
            ].total_bounds,
            flood_layers[
                f"{FloodingLikelihoodCols.RIVERS_SEA}_{Scenarios.FUTURE}"
            ].total_bounds,
            flood_layers[
                f"{FloodingLikelihoodCols.SURFACE_WATER}_{Scenarios.CURRENT}"
            ].total_bounds,
            flood_layers[
                f"{FloodingLikelihoodCols.SURFACE_WATER}_{Scenarios.FUTURE}"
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
    flooding_weights: dict[RiskColumn, float],
) -> None:
    """Rasterize and stack flood layers using a tiled approach."""
    flooding_layers = _read_and_map_flooding_layers(flooding_paths)

    scaling_params = _flooding_raster_min_max(flooding_layers)

    col_band_map = {}
    for col, (current_band, future_band) in FloodingBands.get_band_map().items():
        col_band_map[f"{col}_{Scenarios.CURRENT}"] = current_band
        col_band_map[f"{col}_{Scenarios.FUTURE}"] = future_band

    raster_metadata = _get_raster_metadata(flooding_layers)

    # Create output raster
    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        width=raster_metadata["width"],
        height=raster_metadata["height"],
        count=len(FloodingBands),
        dtype="float32",
        nodata=np.nan,
        crs=BNG_CRS,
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
        ][flooding_layer_name].map(FloodingLikelihoodCols.get_likelihood_map())
    return flooding_layers


def _process_raster_flooding_tile(
    col_start: int,
    row_start: int,
    *,
    raster_metadata: dict[str, int | rasterio.Affine],
    flooding_layers: dict[str, gpd.GeoDataFrame],
    scaling_params: dict[FloodingLikelihoodCols, tuple[float, float]],
    col_band_map: dict[str, int],
    feature_range: tuple[float, float],
    flooding_weights: dict[RiskColumn, float],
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
        (len(FloodingBands), window.height, window.width), np.nan, dtype="float32"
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
    flooding_type = flooding_layer_name.replace(f"_{Scenarios.CURRENT}", "").replace(
        f"_{Scenarios.FUTURE}", ""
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
        tile[np.isnan(tile)] = RASTER_UNAVAILABLE

    dst.write(tile, indexes=band + 1, window=window)

    return tile_stack


def _calculate_composite_flooding_raster(
    tile_stack: np.ndarray,
    feature_range: tuple[float, float],
    flooding_weights: dict[RiskColumn, float],
    dst: rasterio.io.DatasetWriter,
    window: rasterio.windows.Window,
) -> None:
    """Calculate and write the composite flooding raster for the current tile."""
    if np.isnan(tile_stack).all():
        return

    rivers_current_tile = tile_stack[FloodingBands.RIVERS_CURRENT.value]
    rivers_future_tile = tile_stack[FloodingBands.RIVERS_FUTURE.value]
    surface_current_tile = tile_stack[FloodingBands.SURFACE_CURRENT.value]
    surface_future_tile = tile_stack[FloodingBands.SURFACE_FUTURE.value]

    composite_current = (
        rivers_current_tile * flooding_weights[FloodingLikelihoodCols.RIVERS_SEA]
        + surface_current_tile * flooding_weights[FloodingLikelihoodCols.SURFACE_WATER]
    )

    composite_future = (
        rivers_future_tile * flooding_weights[FloodingLikelihoodCols.RIVERS_SEA]
        + surface_future_tile * flooding_weights[FloodingLikelihoodCols.SURFACE_WATER]
    )

    _validate_raster_index_tile(composite_current, feature_range)
    _validate_raster_index_tile(composite_future, feature_range)

    if np.isnan(composite_current).any():
        composite_current[np.isnan(composite_current)] = RASTER_UNAVAILABLE
    if np.isnan(composite_future).any():
        composite_future[np.isnan(composite_future)] = RASTER_UNAVAILABLE

    dst.write(
        composite_current, indexes=FloodingBands.FLOODING_CURRENT.value + 1, window=window
    )
    dst.write(composite_future, indexes=FloodingBands.FLOODING_FUTURE.value + 1, window=window)


def _flooding_raster_min_max(
    flooding_layers: dict[str, gpd.GeoDataFrame],
) -> dict[FloodingLikelihoodCols, tuple[float, float]]:
    scaling_params = {}
    for risk_col in FloodingLikelihoodCols:
        combined_min = min(
            flooding_layers[f"{risk_col}_{Scenarios.CURRENT}"][
                f"{risk_col}_{Scenarios.CURRENT}"
            ].min(),
            flooding_layers[f"{risk_col}_{Scenarios.FUTURE}"][
                f"{risk_col}_{Scenarios.FUTURE}"
            ].min(),
        )
        combined_max = max(
            flooding_layers[f"{risk_col}_{Scenarios.CURRENT}"][
                f"{risk_col}_{Scenarios.CURRENT}"
            ].max(),
            flooding_layers[f"{risk_col}_{Scenarios.FUTURE}"][
                f"{risk_col}_{Scenarios.FUTURE}"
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
            crs=BNG_CRS,
            tile_size_m=FLOODING_TILE_SIZE_M,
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
        FloodingLikelihoodCols.get_likelihood_map()["Very low"]
    )

    # Map original risk categories to numeric scores
    for col in [
        f"{FloodingLikelihoodCols.RIVERS_SEA}_{Scenarios.CURRENT}",
        f"{FloodingLikelihoodCols.RIVERS_SEA}_{Scenarios.FUTURE}",
        f"{FloodingLikelihoodCols.SURFACE_WATER}_{Scenarios.CURRENT}",
        f"{FloodingLikelihoodCols.SURFACE_WATER}_{Scenarios.FUTURE}",
    ]:
        flooding_risk[col] = (
            flooding_risk[col].map(FloodingLikelihoodCols.get_likelihood_map()).astype(float)
        )

    feature_range = (config.parameters.score_min, config.parameters.score_max)
    flooding_risk = min_max_scaling_pair(
        flooding_risk,
        [
            (
                f"{FloodingLikelihoodCols.RIVERS_SEA}_{Scenarios.CURRENT}",
                f"{FloodingLikelihoodCols.RIVERS_SEA}_{Scenarios.FUTURE}",
            ),
            (
                f"{FloodingLikelihoodCols.SURFACE_WATER}_{Scenarios.CURRENT}",
                f"{FloodingLikelihoodCols.SURFACE_WATER}_{Scenarios.FUTURE}",
            ),
        ],
        feature_range,
    )

    flooding_risk = calculate_composite_score(
        flooding_risk,
        config.weights.main_hazard_weights(MainHazardLikelihoodCols.FLOODING),
        MainHazardLikelihoodCols.FLOODING,
    )

    _validate_index(
        flooding_risk,
        [*FloodingLikelihoodCols, MainHazardLikelihoodCols.FLOODING],
        feature_range,
    )

    feature_range = (config.parameters.score_min, config.parameters.score_max)
    _audit_index(
        flooding_risk,
        [*FloodingLikelihoodCols, MainHazardLikelihoodCols.FLOODING],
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
    for scenario in Scenarios:
        for flood_risk in FloodingLikelihoodCols:
            expected_cols.append(f"{flood_risk}_{scenario}")
            if f"{flood_risk}_{scenario}" not in tile_overlay.columns:
                tile_overlay[f"{flood_risk}_{scenario}"] = None

    return tile_overlay[[*expected_cols, GEOMETRY_COL]]


### GROUND STABILITY


def _ground_stability_index(config: model_config.Config) -> None:
    """Combine GeoSure risk into a single index, using a spatial overlay."""
    LOG.info("Calculating ground stability risk index...")
    feature_range = (config.parameters.score_min, config.parameters.score_max)
    if config.switches.ground_stability_premium:
        geosure_layers = {}
        for geosure_hazard in GroundStabilityLikelihoodCols:
            geosure_layers[geosure_hazard] = gpd.read_file(
                config.paths.geosure_model_input(geosure_hazard)
            )

        ground_stability = _overlay_and_clean(
            geosure_layers[GroundStabilityLikelihoodCols.COLLAPSIBLE_DEPOSITS],
            geosure_layers[GroundStabilityLikelihoodCols.COMPRESSIBLE_GROUND],
            geosure_layers[GroundStabilityLikelihoodCols.LANDSLIDES],
            geosure_layers[GroundStabilityLikelihoodCols.RUNNING_SAND],
            geosure_layers[GroundStabilityLikelihoodCols.SHRINK_SWELL],
            geosure_layers[GroundStabilityLikelihoodCols.SOLUBLE_ROCKS],
            target_crs=BNG_CRS,
        )

        # Convert risk columns from A-E to numeric scores
        risk_score_map = _create_ordered_risk_map(
            classes=["A", "B", "C", "D", "E"], feature_range=feature_range
        )
        for col in GroundStabilityLikelihoodCols:
            ground_stability[f"{col}_{Scenarios.CURRENT}"] = ground_stability[
                f"{col}_{Scenarios.CURRENT}"
            ].map(risk_score_map)
            ground_stability[f"{col}_{Scenarios.FUTURE}"] = ground_stability[
                f"{col}_{Scenarios.FUTURE}"
            ].map(risk_score_map)

        ground_stability = _iterative_spatial_infilling(
            ground_stability,
            [f"{col}_{Scenarios.CURRENT}" for col in GroundStabilityLikelihoodCols]
            + [f"{col}_{Scenarios.FUTURE}" for col in GroundStabilityLikelihoodCols],
            _GROUND_STABILITY_NEAREST_JOIN_MAX_DISTANCE,
        )
    else:
        ground_stability = gpd.read_file(config.paths.geosure_model_input(None))

        risk_score_map = _create_ordered_risk_map(
            classes=[1, 2, 3], feature_range=feature_range
        )
        for col in GroundStabilityLikelihoodCols:
            ground_stability[f"{col}_{Scenarios.CURRENT}"] = ground_stability[
                f"{col}_{Scenarios.CURRENT}"
            ].map(risk_score_map)
            ground_stability[f"{col}_{Scenarios.FUTURE}"] = ground_stability[
                f"{col}_{Scenarios.FUTURE}"
            ].map(risk_score_map)

    ground_stability = calculate_composite_score(
        ground_stability,
        config.weights.main_hazard_weights(MainHazardLikelihoodCols.GROUND_STABILITY),
        MainHazardLikelihoodCols.GROUND_STABILITY,
    )

    _validate_index(
        ground_stability,
        [*GroundStabilityLikelihoodCols, MainHazardLikelihoodCols.GROUND_STABILITY],
        feature_range,
    )

    _audit_index(
        ground_stability,
        [*GroundStabilityLikelihoodCols, MainHazardLikelihoodCols.GROUND_STABILITY],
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
            if scenario == Scenarios.CURRENT:
                continue
            cleaning_funcs.write_to_file(
                gpd.GeoDataFrame(
                    columns=[
                        f"{MainHazardLikelihoodCols.COASTAL_EROSION}_{Scenarios.CURRENT}",
                        f"{MainHazardLikelihoodCols.COASTAL_EROSION}_{Scenarios.FUTURE}",
                        GEOMETRY_COL,
                    ],  # Empty GeoDataFrame
                    geometry=GEOMETRY_COL,
                    crs=BNG_CRS,
                ),
                config.paths.coastal_erosion_risk_model_interim_output,
            )
            return

        coastal_erosion_risk[scenario][MainHazardLikelihoodCols.COASTAL_EROSION] = (
            config.parameters.score_max
        )

        coastal_erosion_risk[scenario] = coastal_erosion_risk[scenario].rename(
            columns={
                f"{MainHazardLikelihoodCols.COASTAL_EROSION}": (
                    f"{MainHazardLikelihoodCols.COASTAL_EROSION}_{scenario}"
                )
            }
        )

    coastal_erosion_risk = _overlay_and_clean(
        coastal_erosion_risk[Scenarios.CURRENT],
        coastal_erosion_risk[Scenarios.FUTURE],
        target_crs=BNG_CRS,
    )

    # Check that both columns exist
    current_col = f"{MainHazardLikelihoodCols.COASTAL_EROSION}_{Scenarios.CURRENT}"
    future_col = f"{MainHazardLikelihoodCols.COASTAL_EROSION}_{Scenarios.FUTURE}"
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

    coastal_erosion_risk = gpd.GeoDataFrame(coastal_erosion_risk, geometry=GEOMETRY_COL)
    coastal_erosion_risk = coastal_erosion_risk[
        [
            f"{MainHazardLikelihoodCols.COASTAL_EROSION}_{Scenarios.CURRENT}",
            f"{MainHazardLikelihoodCols.COASTAL_EROSION}_{Scenarios.FUTURE}",
            GEOMETRY_COL,
        ]
    ]

    feature_range = (config.parameters.score_min, config.parameters.score_max)
    _validate_index(
        coastal_erosion_risk, [MainHazardLikelihoodCols.COASTAL_EROSION], feature_range
    )

    _audit_index(
        coastal_erosion_risk,
        [MainHazardLikelihoodCols.COASTAL_EROSION],
        config.paths.coastal_erosion_audit,
        feature_range,
    )

    cleaning_funcs.write_to_file(
        coastal_erosion_risk,
        config.paths.coastal_erosion_risk_model_interim_output,
    )

    LOG.info("Coastal erosion risk index calculation complete.")
