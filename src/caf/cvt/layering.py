"""Intersect infrastructure with hazard layers to assign risk scores to infrastructure."""

import logging
import pathlib
from typing import cast

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterstats import zonal_stats

from caf.cvt import (
    cleaning_funcs,
    definitions,
    demand_cleaning,
    functional_rules,
    model_config,
    network,
    risk_summary,
)
from caf.cvt.definitions import (
    BNG_CRS,
    GEOMETRY_COL,
    ID_COL,
    RASTER_UNAVAILABLE,
    AssetTypes,
    ConsequenceCols,
    ExtremeWeatherLikelihoodCols,
    FloodingBands,
    FloodingLikelihoodCols,
    GroundStabilityLikelihoodCols,
    MainHazardLikelihoodCols,
    NationalCycleNetworkCols,
    OSRailCols,
    OSRailStructure,
    OSRoadCols,
    OSRoadStructure,
    RiskCols,
    RiskColumn,
    Scenarios,
    UserClassRiskCol,
)

LOG = logging.getLogger(__name__)

_CONSEQUENCE_WEIGHT = 0.5

_METRO_STATION_BUFFER_SIZE_M = 25

_INFRASTRUCTURE_BUFFER_SIZE_M = 0.01

# GENERAL FUNCTIONS


def _get_user_class_risk_cols(user_classes: list[str]) -> list[RiskColumn]:
    """Return risk columns for the configured user classes plus total risk."""
    return [cast("RiskColumn", UserClassRiskCol(uc)) for uc in user_classes] + [RiskCols.RISK]


def _aggregate_hazard_likelihood(series: pd.Series) -> float | None:
    """Aggregate hazard likelihood by taking max value, returning NaN if any are missing."""
    if series.isna().any():
        return np.nan
    return series.max()


def _flooding_likelihood_statistic(values: np.ma.MaskedArray) -> float | None:
    values = values.compressed()
    if len(values) == 0:
        return 0
    if np.any(values == RASTER_UNAVAILABLE):
        return np.nan
    return values.max()


def _infrastructure_flooding_likelihood_raster(
    infrastructure_with_likelihood: gpd.GeoDataFrame,
    flooding_path: pathlib.Path,
) -> gpd.GeoDataFrame:
    """Calculate flooding likelihood for infrastructure using a rasterized flooding layer."""
    bounds = infrastructure_with_likelihood.bounds
    zero_width_height = (bounds["maxx"] == bounds["minx"]) | (bounds["maxy"] == bounds["miny"])
    infrastructure_buffered = infrastructure_with_likelihood.copy()
    infrastructure_buffered.loc[zero_width_height, GEOMETRY_COL] = infrastructure_buffered.loc[
        zero_width_height, GEOMETRY_COL
    ].buffer(_INFRASTRUCTURE_BUFFER_SIZE_M)
    for col, (current_band, future_band) in FloodingBands.get_band_map().items():
        for scenario, band in {
            Scenarios.CURRENT: current_band,
            Scenarios.FUTURE: future_band,
        }.items():
            stats = zonal_stats(
                infrastructure_buffered,
                flooding_path,
                band=band + 1,
                add_stats={"flooding_likelihood": _flooding_likelihood_statistic},
                all_touched=True,
                nodata=-999,
            )

            infrastructure_with_likelihood[f"{col}_{scenario}"] = [
                stat["flooding_likelihood"] for stat in stats
            ]

    return infrastructure_with_likelihood


def _intersect_infrastructure_hazard_likelihood(
    infrastructure_data: gpd.GeoDataFrame,
    hazards_dict: dict[MainHazardLikelihoodCols, gpd.GeoDataFrame],
    config: model_config.Config,
) -> gpd.GeoDataFrame:
    """Intersect infrastructure with hazard likelihood layers.

    Spatially combine infrastructure with hazard layers using an intersection spatial join,
    then calculate hazard likelihood score as the max value of the intersection. Return merged
    GeoDataFrame with hazard score columns added.
    """
    infrastructure_with_likelihood = infrastructure_data.copy()

    for hazard_name, hazard_data in hazards_dict.items():
        LOG.debug("Intersecting infrastructure with hazard: %s", hazard_name)
        if (
            hazard_name == MainHazardLikelihoodCols.FLOODING
            and config.switches.flooding_index_raster
        ):
            infrastructure_with_likelihood = _infrastructure_flooding_likelihood_raster(
                infrastructure_with_likelihood,
                flooding_path=(config.paths.flooding_risk_raster_model_interim_output),
            )
            continue
        # Spatial join to find intersections with hazards
        hazard_gdf_match = hazard_data.to_crs(infrastructure_with_likelihood.crs)  # Match CRS
        intersections = gpd.sjoin(
            infrastructure_with_likelihood,
            hazard_gdf_match,
            how="left",
            predicate="intersects",
        )

        # Identify likelihood/risk score columns
        score_column_pattern = rf"(?:likelihood|risk|consequence)_(?:{'|'.join(Scenarios)})$"
        likelihood_columns = hazard_gdf_match.columns[
            hazard_gdf_match.columns.str.contains(score_column_pattern, case=False, regex=True)
        ]

        # Calculate hazard likelihood per infrastructure segment as max intersection value,
        # returning NaN if any values are missing.
        agg = intersections.groupby(intersections.index)[likelihood_columns].agg(
            _aggregate_hazard_likelihood
        )

        # Find which infrastructure segments intersect with any hazard
        intersected_agg = intersections.groupby(intersections.index)["index_right"].apply(
            lambda x: x.notna().any()
        )

        # Merge back into main DataFrame
        infrastructure_with_likelihood = infrastructure_with_likelihood.join(agg, how="left")
        infrastructure_with_likelihood = infrastructure_with_likelihood.join(
            intersected_agg.rename("matched")
        )

        # Infill 0 where infrastructure segments did not intersect with any hazard
        for col in likelihood_columns:
            infrastructure_with_likelihood.loc[
                ~infrastructure_with_likelihood["matched"], col
            ] = 0

        infrastructure_with_likelihood = infrastructure_with_likelihood.drop(columns="matched")

    return infrastructure_with_likelihood


def _reshape_for_scenarios(
    risk_data: gpd.GeoDataFrame, id_col: str, risk_cols_order: list[RiskColumn]
) -> gpd.GeoDataFrame:
    """Reshape dataframe by adding a current/future column to distinguish identical rows."""
    # Identify risk and descriptive columns
    risk_cols = [
        col
        for col in risk_data.columns
        if col.endswith((f"_{Scenarios.CURRENT}", f"_{Scenarios.FUTURE}"))
    ]
    descriptive_cols = [
        col
        for col in risk_data.columns
        if col not in risk_cols and col not in (id_col, GEOMETRY_COL)
    ]

    # Fill NA values in descriptive columns
    risk_data[descriptive_cols] = risk_data[descriptive_cols].fillna("N/A")

    # Separate geometry for later
    geometry = risk_data[[id_col, GEOMETRY_COL]].copy()

    # Melt only risk columns
    melted = risk_data.melt(
        id_vars=[id_col, *descriptive_cols],
        value_vars=risk_cols,
        var_name="variable",
        value_name="value",
    )

    # Extract scenario and clean variable names
    scenario_pattern = rf"_({'|'.join(Scenarios)})$"
    scenario_col = Scenarios.scenario_or_column()
    melted[scenario_col] = (
        melted["variable"]
        .str.extract(scenario_pattern)[0]
        .map({s: s.title() for s in Scenarios})
    )
    melted["variable"] = melted["variable"].str.replace(scenario_pattern, "", regex=True)

    # Pivot back so each risk variable becomes a column
    reshaped = (
        melted.set_index([id_col, scenario_col, *descriptive_cols, "variable"])["value"]  # noqa: PD010 ignore preference for pivot_table, need to keep NA rows
        .unstack("variable")
        .reset_index()
    )

    # Reorder risk columns based on original order
    reshaped = reshaped[[id_col, scenario_col, *descriptive_cols, *risk_cols_order]]

    # Merge geometry back
    reshaped_gdf = reshaped.merge(geometry, on=id_col)
    return gpd.GeoDataFrame(reshaped_gdf, geometry=GEOMETRY_COL, crs=risk_data.crs)


def _prepare_model_output(
    risk_data: gpd.GeoDataFrame,
    drop_cols: list[str],
    rename_map: dict[str, str],
    risk_cols_order: list[RiskColumn],
) -> gpd.GeoDataFrame:
    """Perform standard cleaning operations on risk data to prepare for model output."""
    risk_data = risk_data.drop(columns=drop_cols)
    risk_data = risk_data.drop_duplicates(subset=[GEOMETRY_COL])
    risk_data = risk_data.rename(columns=rename_map)
    risk_data = risk_data.to_crs(BNG_CRS)
    len_before_reshape = len(risk_data)
    risk_data = _reshape_for_scenarios(risk_data, ID_COL, risk_cols_order)
    if len(risk_data) != (len_before_reshape * 2):
        raise ValueError("Reshape did not double the number of rows.")
    risk_data[risk_cols_order] = risk_data[risk_cols_order].round(1)
    return risk_data.rename(columns={col: f"{col}_score" for col in risk_cols_order})


def _split_csv_shapefile(
    gdf: gpd.GeoDataFrame,
    id_col: str,
    out_path_no_suffix: pathlib.Path,
) -> None:
    """Split GeoDataFrame into a CSV and Shapefile, then write to file.

    Separates GeoDataFrame into a dataframe with an ID and attributes, and a Shapefile with an
    ID and geometry, then writes them to file.
    """
    # Separate spatial and attribute data
    spatial_gdf = gdf[[id_col, GEOMETRY_COL]].copy()
    attribute_df = gdf.drop(columns=[GEOMETRY_COL])

    # Remove duplicates from spatial data
    spatial_gdf = spatial_gdf.drop_duplicates()

    # Save to file
    cleaning_funcs.write_to_file(spatial_gdf, out_path_no_suffix.with_suffix(".shp"))
    cleaning_funcs.write_to_file(attribute_df, out_path_no_suffix.with_suffix(".csv"))


def _audit_infrastructure_risk(
    infrastructure_risk: gpd.GeoDataFrame,
    infrastructure_name: str,
    cols: list[RiskColumn],
    audit_path: pathlib.Path,
    *,
    feature_range: tuple[int, int],
    linewidth: float = 0.5,
) -> None:
    """Plot choropleth maps for infrastructure risk."""
    for risk_col in cols:
        functional_rules.plot_choropleth(
            risk_data=infrastructure_risk,
            column=risk_col,
            title=f"{infrastructure_name} {risk_col.replace('_', ' ').title()}",
            out_path=audit_path / f"{risk_col}_choropleth.png",
            linewidth=linewidth,
            edgecolor=None,
            feature_range=feature_range,
            basemap_source=(
                functional_rules.CARTO_POSITRON_LIGHT + functional_rules.CARTO_API_KEY
            ),
        )


def _get_risk_weights(hazards: list[str]) -> dict[str, float]:
    """Generate risk weights from consequence and hazard likelihood."""
    risk_weights = {"consequence": _CONSEQUENCE_WEIGHT}

    # Divide remaining weight equally amongst hazards
    hazard_weight = (1 - _CONSEQUENCE_WEIGHT) / len(hazards)
    for hazard in hazards:
        risk_weights[hazard] = hazard_weight
    return risk_weights


def _get_main_hazard_modifiers(
    vulnerabilities: dict[RiskColumn, float],
    config: model_config.Config,
) -> dict[MainHazardLikelihoodCols, float]:
    """Get main hazard modifiers from sub-hazard modifiers."""
    modifiers = {}
    for main_hazard in MainHazardLikelihoodCols:
        weights = config.weights.main_hazard_weights(main_hazard)
        relevant_weights = {
            hazard: weight for hazard, weight in weights.items() if hazard in vulnerabilities
        }

        if not relevant_weights:
            continue

        modifier = (
            sum(  # Calculate weighted contribution of hazards with explicit modifier
                vulnerabilities[hazard] * weight for hazard, weight in relevant_weights.items()
            )
            +  # Calculate contribution of unspecified hazards
            (1 - sum(relevant_weights.values()))
        )

        modifiers[main_hazard] = modifier

    return modifiers


def _apply_asset_vulnerability(
    risk_data: gpd.GeoDataFrame,
    structure_enum: type[OSRoadStructure] | type[OSRailStructure],
    structure_col: str,
    feature_range: tuple[int, int],
    config: model_config.Config,
) -> gpd.GeoDataFrame:
    """Apply asset vulnerability modifiers to risk data."""
    for structure in structure_enum:
        mask = risk_data[structure_col] == structure
        if structure_enum is OSRoadStructure:
            vulnerabilities = config.structure_vulnerability.road_for_structure(
                cast("OSRoadStructure", structure)
            )
        else:
            vulnerabilities = config.structure_vulnerability.rail_for_structure(
                cast("OSRailStructure", structure)
            )

        for hazard, modifier in vulnerabilities.items():
            risk_cols = [col for col in risk_data.columns if hazard in col]
            for risk_col in risk_cols:
                dtype = risk_data[risk_col].dtype
                risk_data.loc[mask, risk_col] = (
                    (risk_data.loc[mask, risk_col] * modifier)
                    .clip(lower=feature_range[0], upper=feature_range[1])
                    .astype(dtype)
                )

        main_hazard_modifiers = _get_main_hazard_modifiers(vulnerabilities, config)
        for main_hazard, modifier in main_hazard_modifiers.items():
            risk_cols = [
                f"{main_hazard}_{scenario}"
                for scenario in Scenarios
                if f"{main_hazard}_{scenario}" in risk_data.columns
            ]
            for risk_col in risk_cols:
                dtype = risk_data[risk_col].dtype
                risk_data.loc[mask, risk_col] = (
                    (risk_data.loc[mask, risk_col] * modifier)
                    .clip(lower=feature_range[0], upper=feature_range[1])
                    .astype(dtype)
                )
    return risk_data


def _apply_asset_hazard_weighting(
    asset_risk: gpd.GeoDataFrame,
    asset_type: AssetTypes,
    hazards: dict[MainHazardLikelihoodCols, gpd.GeoDataFrame],
    config: model_config.Config,
) -> gpd.GeoDataFrame:
    """Recalculate main hazard likelihood scores based on sub likelihood scores and weights."""
    for main_hazard in hazards:
        weights = config.weights.asset_hazard_weights(asset_type, main_hazard)
        if main_hazard == MainHazardLikelihoodCols.COASTAL_EROSION:
            # Special case since sub hazards not included for coastal erosion
            continue
        asset_risk = functional_rules.calculate_composite_score(
            asset_risk,
            weights,
            main_hazard,
        )
    return asset_risk


# LAYERING


def layering(config: model_config.Config) -> None:
    """
    Layer infrastructure with hazard likelihood to assign scores to each asset.

    Read in hazard layers from functional rules output, then spatially intersect with
    infrastructure layers to assign hazard likelihood to each piece of infrastructure, and
    calculate risk for relevant data.

    Parameters
    ----------
    config : Config
        Main config for the model, containing paths and settings.
    """
    hazard_layers = _read_hazard_layers(config)

    risk_cols = []

    if config.switches.extreme_weather:
        risk_cols.extend(
            [MainHazardLikelihoodCols.EXTREME_WEATHER, *ExtremeWeatherLikelihoodCols]
        )

    if config.switches.flooding:
        risk_cols.extend([MainHazardLikelihoodCols.FLOODING, *FloodingLikelihoodCols])

    if config.switches.ground_stability:
        risk_cols.extend(
            [MainHazardLikelihoodCols.GROUND_STABILITY, *GroundStabilityLikelihoodCols]
        )

    if config.switches.coastal_erosion:
        risk_cols.extend([MainHazardLikelihoodCols.COASTAL_EROSION])

    _infrastructure_layering(config, hazard_layers, risk_cols)


## HAZARD LAYERS


def _read_hazard_layers(
    config: model_config.Config,
) -> dict[MainHazardLikelihoodCols, gpd.GeoDataFrame]:
    """Read and clean hazard layers, and return them in a dictionary."""
    hazard_layers = {}
    if config.switches.extreme_weather:
        LOG.info("Reading extreme weather layer.")
        hazard_layers[MainHazardLikelihoodCols.EXTREME_WEATHER] = gpd.read_file(
            config.paths.extreme_weather_risk_model_interim_output
        )
    if config.switches.flooding:
        LOG.info("Reading flooding layer.")
        if config.switches.flooding_index_raster:
            # Only path is needed if using the raster flooding index
            hazard_layers[MainHazardLikelihoodCols.FLOODING] = gpd.GeoDataFrame()
        else:
            hazard_layers[MainHazardLikelihoodCols.FLOODING] = gpd.read_file(
                config.paths.flooding_risk_vector_model_interim_output
            )
    if config.switches.ground_stability:
        LOG.info("Reading ground stability layer.")
        hazard_layers[MainHazardLikelihoodCols.GROUND_STABILITY] = gpd.read_file(
            config.paths.ground_stability_risk_model_interim_output
        )
    if config.switches.coastal_erosion:
        LOG.info("Reading coastal erosion layer.")
        hazard_layers[MainHazardLikelihoodCols.COASTAL_EROSION] = gpd.read_file(
            config.paths.coastal_erosion_risk_model_interim_output
        )
    return hazard_layers


## INFRASTRUCTURE-HAZARD LAYERING


def _infrastructure_layering(
    config: model_config.Config,
    hazard_layers: dict[MainHazardLikelihoodCols, gpd.GeoDataFrame],
    risk_cols: list[RiskColumn],
) -> None:
    """Layer roads, rail, and other infrastructure with hazards."""
    _get_road_risk(config, hazard_layers, risk_cols)
    _get_rail_risk(config, hazard_layers, risk_cols)
    _get_other_risk(config, hazard_layers, risk_cols)
    _get_bespoke_risk(config, hazard_layers, risk_cols)


### ROAD


def _get_road_risk(
    config: model_config.Config,
    hazard_layers: dict[MainHazardLikelihoodCols, gpd.GeoDataFrame],
    risk_cols: list[RiskColumn],
) -> None:
    """Layer OS Open Roads, NoHAM, and Transport Model roads with hazards to assign risk."""
    road_risk_enabled = any(
        [config.switches.all_roads, config.switches.noham_roads, config.switches.model_roads]
    )
    if road_risk_enabled:
        LOG.info("Calculating road risk...")
        if config.switches.all_roads:
            _os_open_road_risk(
                config,
                config.infrastructure.road.os_road_links(
                    config.paths.raw_input, config.boundary(), config.paths.os_road_model_input
                ),
                hazard_layers,
                risk_cols,
            )
        if config.switches.noham_roads:
            _noham_road_risk(
                config,
                demand_cleaning.clean_noham_flows(
                    config,
                    config.infrastructure.road.noham_road_links(
                        config.paths.raw_input,
                        config.boundary(),
                        config.paths.noham_road_model_input,
                        config.constants.noham_road_id_threshold,
                    ),
                ),
                hazard_layers,
                risk_cols,
            )
        if config.switches.model_roads:
            _model_road_risk(
                config,
                demand_cleaning.clean_model_road_flows(
                    config,
                    config.infrastructure.road.model_road_links(
                        config.boundary(),
                        config.paths.model_road_model_input,
                    ),
                ),
                hazard_layers,
                risk_cols,
            )
        LOG.info("Road risk calculation complete.")


#### OS Open Roads


def _os_open_road_risk(
    config: model_config.Config,
    os_road: gpd.GeoDataFrame,
    hazard_layers: dict[MainHazardLikelihoodCols, gpd.GeoDataFrame],
    risk_cols: list[RiskColumn],
) -> None:
    """Intersect OS Road infrastructure with hazards, clean output, and write to file."""
    LOG.info("Layering OS Open Roads with hazard likelihood...")

    if os_road.empty:
        LOG.warning("OS Open Roads layer is empty. Skipping.")
        return

    os_road_risk = _intersect_infrastructure_hazard_likelihood(os_road, hazard_layers, config)

    os_road_risk = _apply_asset_hazard_weighting(
        os_road_risk, AssetTypes.ROAD, hazards=hazard_layers, config=config
    )

    os_road_risk = _apply_asset_vulnerability(
        os_road_risk,
        structure_enum=OSRoadStructure,
        structure_col=OSRoadCols.ROAD_STRUCTURE,
        feature_range=(config.constants.score_min, config.constants.score_max),
        config=config,
    )

    risk_summary.create_risk_summary(
        config,
        asset_risk=os_road_risk,
        risk_cols=risk_cols,
        descriptive_cols=[
            OSRoadCols.ROAD_CLASSIFICATION,
            OSRoadCols.ROAD_FUNCTION,
            OSRoadCols.FORM_OF_WAY,
            OSRoadCols.ROAD_CLASSIFICATION_NUMBER,
            OSRoadCols.ROAD_STRUCTURE,
            OSRoadCols.PRIMARY_ROUTE,
            OSRoadCols.TRUNK_ROAD,
        ],
        out_path=config.paths.os_road_summary_audit,
        out_filename="OS Roads Risk Summary.xlsx",
    )

    _audit_infrastructure_risk(
        os_road_risk,
        "All Roads",
        risk_cols,
        config.paths.os_road_layering_audit,
        feature_range=(config.constants.score_min, config.constants.score_max),
    )

    output_filename = "os_road_risk"

    cleaning_funcs.write_to_file(
        os_road_risk,
        config.paths.os_road_model_output / f"{output_filename}.gpkg",
    )

    os_road_risk = _prepare_model_output(
        risk_data=os_road_risk,
        drop_cols=[],
        rename_map={},
        risk_cols_order=risk_cols,
    )

    _split_csv_shapefile(
        os_road_risk, ID_COL, config.paths.os_road_model_output / output_filename
    )
    LOG.info("Finished layering OS Open Roads with hazard likelihood.")


#### NoHAM Roads


def _noham_road_risk(
    config: model_config.Config,
    noham_net_flows: gpd.GeoDataFrame,
    hazard_layers: dict[MainHazardLikelihoodCols, gpd.GeoDataFrame],
    risk_cols: list[RiskColumn],
) -> None:
    """Get NoHAM road risk and write to file.

    Intersect NoHAM with hazards, calculate risk, clean output, and
    write to file.
    """
    LOG.info("Layering NoHAM with hazard likelihood and calculating risk...")

    if noham_net_flows.empty:
        LOG.warning("NoHAM network flows layer is empty. Skipping.")
        return

    noham_risk = _intersect_infrastructure_hazard_likelihood(
        noham_net_flows, hazard_layers, config
    )

    noham_risk = _apply_asset_hazard_weighting(
        noham_risk, AssetTypes.ROAD, hazards=hazard_layers, config=config
    )

    feature_range = (config.constants.score_min, config.constants.score_max)
    noham_risk = _noham_risk_index(
        noham_risk, feature_range, config.parameters.user_classes.noham
    )

    risk_output_cols = [
        *risk_cols,
        *_get_user_class_risk_cols(config.parameters.user_classes.noham),
    ]

    risk_summary.create_risk_summary(
        config,
        asset_risk=noham_risk,
        risk_cols=risk_output_cols,
        descriptive_cols=[],
        out_path=config.paths.noham_summary_audit,
        out_filename="NoHAM Roads Risk Summary.xlsx",
    )

    _audit_infrastructure_risk(
        noham_risk,
        "NoHAM Roads",
        risk_output_cols,
        config.paths.noham_layering_audit,
        feature_range=feature_range,
    )

    output_filename = "noham_risk"

    cleaning_funcs.write_to_file(
        noham_risk,
        config.paths.noham_model_output / f"{output_filename}.gpkg",
    )

    noham_risk = _prepare_model_output(
        risk_data=noham_risk,
        drop_cols=[],
        rename_map={},
        risk_cols_order=risk_output_cols,
    )

    _split_csv_shapefile(noham_risk, ID_COL, config.paths.noham_model_output / output_filename)

    LOG.info("Finished layering NoHAM with hazard likelihood and risk.")


def _noham_risk_index(
    noham: gpd.GeoDataFrame, feature_range: tuple[int, int], user_classes: list[str]
) -> gpd.GeoDataFrame:
    """Normalise NoHAM demand, then calculate risk."""
    noham = _normalise_uc_demand(noham, feature_range, user_classes)
    noham = _normalise_total_demand(noham, feature_range)
    return _calculate_noham_risk(noham, user_classes)


def _normalise_uc_demand(
    noham: pd.DataFrame, feature_range: tuple[int, int], user_classes: list[str]
) -> pd.DataFrame:
    """Normalise NoHAM demand for each user class individually."""
    pairs = [
        (f"{uc}_total_{Scenarios.CURRENT}", f"{uc}_total_{Scenarios.FUTURE}")
        for uc in user_classes
    ]

    noham = functional_rules.min_max_scaling_pair(noham, pairs, feature_range)

    rename_map = {
        col: col.replace("total", "demand")
        for uc in user_classes
        for col in [f"{uc}_total_{Scenarios.CURRENT}", f"{uc}_total_{Scenarios.FUTURE}"]
    }
    return noham.rename(columns=rename_map)


def _normalise_total_demand(
    noham: pd.DataFrame, feature_range: tuple[int, int]
) -> pd.DataFrame:
    """Normalise NoHAM demand across all user classes combined."""
    pairs = [(f"all_vehs_total_{Scenarios.CURRENT}", f"all_vehs_total_{Scenarios.FUTURE}")]
    noham = functional_rules.min_max_scaling_pair(noham, pairs, feature_range)
    return noham.rename(
        columns={
            f"all_vehs_total_{Scenarios.CURRENT}": f"demand_{Scenarios.CURRENT}",
            f"all_vehs_total_{Scenarios.FUTURE}": f"demand_{Scenarios.FUTURE}",
        }
    )


def _calculate_noham_risk(noham: pd.DataFrame, user_classes: list[str]) -> pd.DataFrame:
    """Calculate NoHAM risk score for each user class, and for all vehicles."""
    risk_cols = [
        col
        for col in MainHazardLikelihoodCols
        if f"{col}_{Scenarios.CURRENT}" in noham.columns
    ]

    hazards = [col.base_name for col in risk_cols]
    risk_weights = _get_risk_weights(hazards)

    for scenario in Scenarios:
        hazard_component = sum(
            noham[f"{risk_col}_{scenario}"] * risk_weights[risk_col.base_name]
            for risk_col in risk_cols
        )
        for uc in user_classes:
            consequence_component = (
                noham[f"{uc}_demand_{scenario}"] * risk_weights["consequence"]
            )
            noham[f"{uc}_{RiskCols.RISK}_{scenario}"] = (
                consequence_component + hazard_component
            )

        consequence_component = noham[f"demand_{scenario}"] * risk_weights["consequence"]
        noham[f"{RiskCols.RISK}_{scenario}"] = consequence_component + hazard_component

    demand_cols = [col for col in noham.columns if "demand" in col]
    return noham.drop(columns=demand_cols)


#### TRANSPORT MODEL ROADS


def _model_road_risk(
    config: model_config.Config,
    model_net_flows: gpd.GeoDataFrame,
    hazard_layers: dict[MainHazardLikelihoodCols, gpd.GeoDataFrame],
    risk_cols: list[RiskColumn],
) -> None:
    """Get transport model road risk and write to file.

    Intersect transport model roads with hazards, calculate risk, clean
    output, and write to file.
    """
    LOG.info("Layering transport model roads with hazard likelihood and calculating risk...")
    if model_net_flows.empty:
        LOG.warning("Transport model network flows layer is empty. Skipping.")
        return

    model_road_risk = _intersect_infrastructure_hazard_likelihood(
        model_net_flows, hazard_layers, config
    )

    model_road_risk = _apply_asset_hazard_weighting(
        model_road_risk, AssetTypes.ROAD, hazards=hazard_layers, config=config
    )

    # TODO (DJ): (#26) Apply asset-specific vulnerability modifiers for model roads.

    feature_range = (config.constants.score_min, config.constants.score_max)
    model_road_risk = _model_road_risk_index(
        model_road_risk, feature_range, config.parameters.user_classes.model_roads
    )

    risk_output_cols = [
        *risk_cols,
        *_get_user_class_risk_cols(config.parameters.user_classes.model_roads),
    ]

    risk_summary.create_risk_summary(
        config,
        asset_risk=model_road_risk,
        risk_cols=risk_output_cols,
        descriptive_cols=[],
        out_path=config.paths.model_road_summary_audit,
        out_filename="Model Roads Risk Summary.xlsx",
    )

    _audit_infrastructure_risk(
        model_road_risk,
        "Model Roads",
        risk_output_cols,
        config.paths.model_roads_layering_audit,
        feature_range=feature_range,
    )

    output_filename = "model_road_risk"

    cleaning_funcs.write_to_file(
        model_road_risk,
        config.paths.model_roads_model_output / f"{output_filename}.gpkg",
    )

    model_road_risk = _prepare_model_output(
        risk_data=model_road_risk,
        drop_cols=[],
        rename_map={"link_id": "id"},
        risk_cols_order=risk_output_cols,
    )

    _split_csv_shapefile(
        model_road_risk, "id", config.paths.model_roads_model_output / output_filename
    )

    LOG.info("Finished layering transport model roads with hazard likelihood and risk.")


def _model_road_risk_index(
    model_road_risk: gpd.GeoDataFrame, feature_range: tuple[int, int], user_classes: list[str]
) -> gpd.GeoDataFrame:
    """Normalise transport model road demand, then calculate risk."""
    # First, normalise demand for each user class individually and for total demand
    model_road_risk = functional_rules.min_max_scaling_pair(
        data=model_road_risk,
        pairs=[(f"demand_{Scenarios.CURRENT}", f"demand_{Scenarios.FUTURE}")]
        + [
            (f"{uc}_demand_{Scenarios.CURRENT}", f"{uc}_demand_{Scenarios.FUTURE}")
            for uc in user_classes
        ],
        feature_range=feature_range,
    )

    # Then, calculate risk for each user class and for total demand
    return _calculate_model_road_risk(model_road_risk, user_classes)


def _calculate_model_road_risk(
    model_road_risk: pd.DataFrame, user_classes: list[str]
) -> pd.DataFrame:
    """Calculate transport model risk score for each user class, and for all vehicles."""
    risk_cols = [
        col
        for col in MainHazardLikelihoodCols
        if f"{col}_{Scenarios.CURRENT}" in model_road_risk.columns
    ]

    hazards = [col.base_name for col in risk_cols]
    risk_weights = _get_risk_weights(hazards)

    for scenario in Scenarios:
        hazard_component = sum(
            model_road_risk[f"{risk_col}_{scenario}"] * risk_weights[risk_col.base_name]
            for risk_col in risk_cols
        )
        for uc in user_classes:
            consequence_component = (
                model_road_risk[f"{uc}_demand_{scenario}"] * risk_weights["consequence"]
            )
            model_road_risk[f"{uc}_{RiskCols.RISK}_{scenario}"] = (
                consequence_component + hazard_component
            )

        consequence_component = (
            model_road_risk[f"demand_{scenario}"] * risk_weights["consequence"]
        )
        model_road_risk[f"{RiskCols.RISK}_{scenario}"] = (
            consequence_component + hazard_component
        )

    demand_cols = [col for col in model_road_risk.columns if "demand" in col]
    return model_road_risk.drop(columns=demand_cols)


### RAIL


def _get_rail_risk(
    config: model_config.Config,
    hazard_layers: dict[MainHazardLikelihoodCols, gpd.GeoDataFrame],
    risk_cols: list[RiskColumn],
) -> None:
    """Layer passenger rail and freight rail network with hazard to assign risk."""
    if config.switches.rail_model:
        LOG.info("Calculating model rail risk")
        _rail_model_risk(
            config,
            demand_cleaning.clean_model_rail_demand(
                config.infrastructure.rail.rail_model_links.load(config.boundary()),
                config.demand.rail_model_demand.load(config.boundary()),
            ),
            config.infrastructure.rail.rail_model_links.descriptive_cols,
            hazard_layers,
            risk_cols,
        )

    rail_risk_enabled = any(
        [
            config.switches.passenger_rail,
            config.switches.freight_rail,
            config.switches.tram_network,
            config.switches.rapid_transport_network,
        ]
    )
    if rail_risk_enabled:
        LOG.info("Calculating rail risk...")
        links = config.infrastructure.rail.get_rail_links(
            config.paths.raw_input, config.boundary()
        )
        if config.switches.passenger_rail:
            _passenger_rail_risk(
                config,
                links.passenger_rail(
                    config.paths.passenger_rail_model_input,
                ),
                hazard_layers,
                risk_cols,
            )
        if config.switches.freight_rail:
            _freight_rail_risk(
                config,
                demand_cleaning.clean_freight_demand(
                    config,
                    config.boundary(),
                    links.freight_rail(config.paths.freight_rail_model_input),
                ),
                hazard_layers,
                risk_cols,
            )
        if config.switches.tram_network:
            _tram_network_risk(
                config,
                links.tram_network(config.paths.tram_network_model_input),
                hazard_layers,
                risk_cols,
            )
        if config.switches.rapid_transport_network:
            _rapid_transport_network_risk(
                config,
                links.rapid_transport_network(
                    config.paths.rapid_transport_network_model_input,
                ),
                hazard_layers,
                risk_cols,
            )
        LOG.info("Rail risk calculation complete.")


#### Passenger Rail


def _passenger_rail_risk(
    config: model_config.Config,
    passenger_rail_network: gpd.GeoDataFrame,
    hazard_layers: dict[MainHazardLikelihoodCols, gpd.GeoDataFrame],
    risk_cols: list[RiskColumn],
) -> None:
    """Intersect passenger rail network with hazard to assign risk, clean and write to file."""
    LOG.info("Layering passenger rail network with hazard likelihood...")

    if passenger_rail_network.empty:
        LOG.warning("Passenger rail network layer is empty. Skipping.")
        return

    passenger_rail_network_risk = _intersect_infrastructure_hazard_likelihood(
        passenger_rail_network, hazard_layers, config
    )

    passenger_rail_network_risk = _apply_asset_hazard_weighting(
        passenger_rail_network_risk, AssetTypes.RAIL, hazards=hazard_layers, config=config
    )

    passenger_rail_network_risk = _apply_asset_vulnerability(
        passenger_rail_network_risk,
        structure_enum=OSRailStructure,
        structure_col=OSRailCols.STRUCTURE,
        feature_range=(config.constants.score_min, config.constants.score_max),
        config=config,
    )

    risk_summary.create_risk_summary(
        config,
        asset_risk=passenger_rail_network_risk,
        risk_cols=risk_cols,
        descriptive_cols=OSRailCols.get_descriptive_cols(),
        out_path=config.paths.passenger_rail_summary_audit,
        out_filename="Passenger Rail Risk Summary.xlsx",
    )

    _audit_infrastructure_risk(
        passenger_rail_network_risk,
        "Passenger Rail",
        risk_cols,
        config.paths.passenger_rail_layering_audit,
        linewidth=1.0,
        feature_range=(config.constants.score_min, config.constants.score_max),
    )

    output_filename = "passenger_rail_network_risk"

    cleaning_funcs.write_to_file(
        passenger_rail_network_risk,
        config.paths.passenger_rail_model_output / f"{output_filename}.gpkg",
    )

    passenger_rail_network_risk = _prepare_model_output(
        risk_data=passenger_rail_network_risk,
        drop_cols=[],
        rename_map=OSRailCols.rename_map(),
        risk_cols_order=risk_cols,
    )

    _split_csv_shapefile(
        passenger_rail_network_risk,
        ID_COL,
        config.paths.passenger_rail_model_output / output_filename,
    )

    LOG.info("Finished layering passenger rail network with hazard likelihood.")


def _rail_model_risk(
    config: model_config.Config,
    rail_network: gpd.GeoDataFrame,
    descriptive_cols: list[str],
    hazard_layers: dict[MainHazardLikelihoodCols, gpd.GeoDataFrame],
    risk_cols: list[RiskColumn],
) -> None:
    """Intersect passenger rail network with hazard to assign risk, clean and write to file."""
    LOG.info("Layering rail model network with hazard likelihood...")
    if rail_network.empty:
        LOG.warning("Rail model network layer is empty. Skipping.")
        return

    rail_model_network_risk = _intersect_infrastructure_hazard_likelihood(
        rail_network, hazard_layers, config
    )

    rail_model_network_risk = _apply_asset_hazard_weighting(
        rail_model_network_risk, AssetTypes.RAIL, hazards=hazard_layers, config=config
    )

    risk_summary.create_risk_summary(
        config,
        asset_risk=rail_model_network_risk,
        risk_cols=risk_cols,
        descriptive_cols={col: col.lower() for col in descriptive_cols},
        out_path=config.paths.rail_model_summary_audit,
        out_filename="Rail Model Risk Summary.xlsx",
    )

    _audit_infrastructure_risk(
        rail_model_network_risk,
        "Rail Model",
        risk_cols,
        config.paths.rail_model_layering_audit,
        linewidth=1.0,
        feature_range=(config.constants.score_min, config.constants.score_max),
    )

    output_filename = "rail_model_network_risk"

    cleaning_funcs.write_to_file(
        rail_model_network_risk,
        config.paths.model_rail_model_output / f"{output_filename}.gpkg",
    )

    rail_model_network_risk = _prepare_model_output(
        risk_data=rail_model_network_risk.reset_index(),
        drop_cols=[definitions.ModelRailCols.A_NODE, definitions.ModelRailCols.B_NODE],
        rename_map={definitions.ModelRailCols.ID_COL: ID_COL},
        risk_cols_order=risk_cols,
    )

    _split_csv_shapefile(
        rail_model_network_risk,
        ID_COL,
        config.paths.model_rail_model_output / output_filename,
    )

    LOG.info("Finished layering passenger rail network with hazard likelihood.")


#### Freight Rail


def _freight_rail_risk(
    config: model_config.Config,
    freight_rail_network: gpd.GeoDataFrame,
    hazard_layers: dict[MainHazardLikelihoodCols, gpd.GeoDataFrame],
    risk_cols: list[RiskColumn],
) -> None:
    """Calculate freight rail risk and write to file.

    Intersect freight network with hazard likelihood, calculate risk, clean and write to
    file.
    """
    LOG.info("Layering freight rail network with hazard likelihood and calculating risk...")

    if freight_rail_network.empty:
        LOG.warning("Freight rail network layer is empty. Skipping.")
        return

    freight_rail_network_risk = _intersect_infrastructure_hazard_likelihood(
        freight_rail_network, hazard_layers, config
    )

    freight_rail_network_risk = _apply_asset_hazard_weighting(
        freight_rail_network_risk, AssetTypes.RAIL, hazards=hazard_layers, config=config
    )

    feature_range = (config.constants.score_min, config.constants.score_max)

    freight_rail_network_risk = _apply_asset_vulnerability(
        freight_rail_network_risk,
        structure_enum=OSRailStructure,
        structure_col=OSRailCols.STRUCTURE,
        feature_range=feature_range,
        config=config,
    )

    freight_rail_network_risk = _freight_risk_index(freight_rail_network_risk, feature_range)

    # Set the correct CRS
    freight_rail_network_risk = freight_rail_network_risk.set_crs(BNG_CRS, allow_override=True)

    risk_summary.create_risk_summary(
        config,
        asset_risk=freight_rail_network_risk,
        risk_cols=risk_cols,
        descriptive_cols=OSRailCols.get_descriptive_cols(),
        out_path=config.paths.freight_rail_summary_audit,
        out_filename="Freight Rail Risk Summary.xlsx",
    )

    _audit_infrastructure_risk(
        freight_rail_network_risk,
        "Freight Rail",
        [*risk_cols, RiskCols.RISK],
        config.paths.freight_rail_layering_audit,
        linewidth=1.0,
        feature_range=feature_range,
    )

    output_filename = "freight_rail_network_risk"

    cleaning_funcs.write_to_file(
        freight_rail_network_risk,
        config.paths.freight_rail_model_output / f"{output_filename}.gpkg",
    )

    freight_rail_network_risk = _prepare_model_output(
        risk_data=freight_rail_network_risk,
        drop_cols=[
            "dij_id",
            "distance",
        ],
        rename_map=OSRailCols.rename_map(),
        risk_cols_order=[*risk_cols, RiskCols.RISK],
    )

    _split_csv_shapefile(
        freight_rail_network_risk,
        ID_COL,
        config.paths.freight_rail_model_output / output_filename,
    )
    LOG.info("Finished layering freight rail network with hazard likelihood and risk.")


def _freight_risk_index(
    freight_rail_network_risk: gpd.GeoDataFrame, feature_range: tuple[int, int]
) -> gpd.GeoDataFrame:
    """Calculate risk using freight demand data and hazard likelihood."""
    freight_rail_network_risk = functional_rules.min_max_scaling_pair(
        freight_rail_network_risk,
        [(f"demand_{Scenarios.CURRENT}", f"demand_{Scenarios.FUTURE}")],
        feature_range,
    )

    freight_rail_network_risk = _calculate_freight_risk(freight_rail_network_risk)

    return gpd.GeoDataFrame(freight_rail_network_risk, geometry=GEOMETRY_COL, crs="EPSG:4326")


def _calculate_freight_risk(freight_data: pd.DataFrame) -> pd.DataFrame:
    """Calculate composite risk score for current and future years."""
    risk_cols = [
        col
        for col in MainHazardLikelihoodCols
        if f"{col}_{Scenarios.CURRENT}" in freight_data.columns
    ]

    hazards = [col.base_name for col in risk_cols]
    risk_weights = _get_risk_weights(hazards)

    for scenario in Scenarios:
        consequence_component = (
            freight_data[f"demand_{scenario}"] * risk_weights["consequence"]
        )
        hazard_component = sum(
            freight_data[f"{risk_col}_{scenario}"] * risk_weights[risk_col.base_name]
            for risk_col in risk_cols
        )

        freight_data[f"{RiskCols.RISK}_{scenario}"] = consequence_component + hazard_component

    demand_cols = [col for col in freight_data.columns if "demand" in col]
    return freight_data.drop(columns=demand_cols)


### OTHER


def _get_other_risk(
    config: model_config.Config,
    hazard_layers: dict[MainHazardLikelihoodCols, gpd.GeoDataFrame],
    risk_cols: list[RiskColumn],
) -> None:
    """Layer other infrastructure with hazards to assign risk."""
    if config.switches.bus_stops:
        _bus_stops_risk(
            config,
            config.infrastructure.other.load_bustops(
                config.paths.raw_input,
                config.boundary(),
                config.paths.bus_stops_model_input,
            ),
            hazard_layers,
            risk_cols,
        )

    if config.switches.national_cycle_network:
        _national_cycle_network_risk(
            config,
            config.infrastructure.other.national_cycle_network(
                config.paths.raw_input,
                config.boundary(),
                config.paths.national_cycle_network_model_input,
            ),
            hazard_layers,
            risk_cols,
        )

    other_risk_enabled = any(
        [
            config.switches.train_stations,
            config.switches.airports,
            config.switches.bus_coach_stations,
            config.switches.tram_stations,
            config.switches.rapid_transport_stations,
            config.switches.ferry_terminals,
        ]
    )
    if other_risk_enabled:
        LOG.info("Calculating risk for other infrastructure...")
        sites = config.infrastructure.other.clean_mastermap_sites(
            config.paths.raw_input, config.boundary()
        )
        if config.switches.train_stations:
            _train_stations_risk(
                config,
                sites.train_stations(config.paths.train_stations_model_input),
                hazard_layers,
                risk_cols,
            )
        if config.switches.airports:
            _airports_risk(
                config,
                sites.airports(config.paths.airports_model_input),
                hazard_layers,
                risk_cols,
            )
        if config.switches.bus_coach_stations:
            _bus_coach_stations_risk(
                config,
                sites.bus_coach_stations(config.paths.bus_coach_stations_model_input),
                hazard_layers,
                risk_cols,
            )
        if config.switches.tram_stations:
            _tram_stations_risk(
                config,
                sites.tram_stations(config.paths.tram_stations_model_input),
                hazard_layers,
                risk_cols,
            )
        if config.switches.rapid_transport_stations:
            _rapid_transport_stations_risk(
                config,
                sites.rapid_transport_stations(
                    config.paths.rapid_transport_stations_model_input,
                    config.constants.rapid_transport_stakeholders,
                ),
                hazard_layers,
                risk_cols,
            )
        if config.switches.ferry_terminals:
            _ferry_terminals_risk(
                config,
                sites.ferry_terminals(config.paths.ferry_terminals_model_input),
                hazard_layers,
                risk_cols,
            )

        LOG.info("Risk calculation for other infrastructure complete.")


def _buffer_geometry(infrastructure: gpd.GeoDataFrame, buffer_size_m: int) -> gpd.GeoDataFrame:
    """Buffers the geometries of a given GeoDataFrame to a given size in metres."""
    infrastructure = infrastructure.to_crs(BNG_CRS)
    infrastructure[GEOMETRY_COL] = infrastructure.buffer(buffer_size_m)
    return infrastructure


#### Train Stations


def _train_stations_risk(
    config: model_config.Config,
    train_stations: gpd.GeoDataFrame,
    hazard_layers: dict[MainHazardLikelihoodCols, gpd.GeoDataFrame],
    risk_cols: list[RiskColumn],
) -> None:
    """Get train station risk and write to file.

    Buffer train stations, then intersect with hazard likelihood, clean output,
    and write to file.
    """
    LOG.info("Layering train stations with hazard likelihood...")
    train_stations = gpd.read_file(config.paths.train_stations_model_input)

    if train_stations.empty:
        LOG.warning("Train stations layer is empty. Skipping.")
        return

    train_stations_risk = _intersect_infrastructure_hazard_likelihood(
        train_stations, hazard_layers, config
    )

    _audit_infrastructure_risk(
        train_stations_risk,
        "Train Stations",
        risk_cols,
        config.paths.train_stations_layering_audit,
        feature_range=(config.constants.score_min, config.constants.score_max),
    )

    output_filename = "train_stations_risk"

    cleaning_funcs.write_to_file(
        train_stations_risk,
        config.paths.train_stations_model_output / f"{output_filename}.gpkg",
    )

    train_stations_risk = _prepare_model_output(
        risk_data=train_stations_risk,
        drop_cols=[],
        rename_map={},
        risk_cols_order=risk_cols,
    )

    _split_csv_shapefile(
        train_stations_risk,
        ID_COL,
        config.paths.train_stations_model_output / output_filename,
    )
    LOG.info("Finished layering train stations with hazard likelihood.")


#### Airports


def _airports_risk(
    config: model_config.Config,
    airports: gpd.GeoDataFrame,
    hazard_layers: dict[MainHazardLikelihoodCols, gpd.GeoDataFrame],
    risk_cols: list[RiskColumn],
) -> None:
    """Get airport risk and write to file.

    Intersect airports with hazard likelihood, clean output, and write to file.
    """
    LOG.info("Layering airports with hazard likelihood...")

    if airports.empty:
        LOG.warning("Airports layer is empty. Skipping.")
        return

    airports_risk = _intersect_infrastructure_hazard_likelihood(
        airports, hazard_layers, config
    )

    _audit_infrastructure_risk(
        airports_risk,
        "Airports",
        risk_cols,
        config.paths.airports_layering_audit,
        feature_range=(config.constants.score_min, config.constants.score_max),
    )

    output_filename = "airports_risk"

    cleaning_funcs.write_to_file(
        airports_risk,
        config.paths.airports_model_output / f"{output_filename}.gpkg",
    )

    airports_risk = _prepare_model_output(
        risk_data=airports_risk,
        drop_cols=[],
        rename_map={},
        risk_cols_order=risk_cols,
    )

    _split_csv_shapefile(
        airports_risk,
        ID_COL,
        config.paths.airports_model_output / output_filename,
    )
    LOG.info("Finished layering airports with hazard likelihood.")


#### Bus and Coach Stations


def _bus_coach_stations_risk(
    config: model_config.Config,
    bus_coach_stations: gpd.GeoDataFrame,
    hazard_layers: dict[MainHazardLikelihoodCols, gpd.GeoDataFrame],
    risk_cols: list[RiskColumn],
) -> None:
    """Get bus and coach station risk and write to file."""
    LOG.info("Layering bus and coach stations with hazard likelihood...")

    if bus_coach_stations.empty:
        LOG.warning("Bus and coach stations layer is empty. Skipping.")
        return

    bus_coach_stations_risk = _intersect_infrastructure_hazard_likelihood(
        bus_coach_stations, hazard_layers, config
    )

    _audit_infrastructure_risk(
        bus_coach_stations_risk,
        "Bus and Coach Stations",
        risk_cols,
        config.paths.bus_coach_stations_layering_audit,
        feature_range=(config.constants.score_min, config.constants.score_max),
    )

    output_filename = "bus_coach_stations_risk"

    cleaning_funcs.write_to_file(
        bus_coach_stations_risk,
        config.paths.bus_coach_stations_model_output / f"{output_filename}.gpkg",
    )

    bus_coach_stations_risk = _prepare_model_output(
        risk_data=bus_coach_stations_risk,
        drop_cols=[],
        rename_map={},
        risk_cols_order=risk_cols,
    )

    _split_csv_shapefile(
        bus_coach_stations_risk,
        ID_COL,
        config.paths.bus_coach_stations_model_output / output_filename,
    )
    LOG.info("Finished layering bus and coach stations with hazard likelihood.")


#### Bus Stops


def _bus_stops_risk(
    config: model_config.Config,
    bus_stops: gpd.GeoDataFrame,
    hazard_layers: dict[MainHazardLikelihoodCols, gpd.GeoDataFrame],
    risk_cols: list[RiskColumn],
) -> None:
    """Intersect bus stops with hazard likelihood, clean output, and write to file."""
    LOG.info("Layering bus stops with hazard likelihood...")

    if bus_stops.empty:
        LOG.warning("Bus stops layer is empty. Skipping.")
        return

    bus_stops_risk = _intersect_infrastructure_hazard_likelihood(
        bus_stops, hazard_layers, config
    )

    _audit_infrastructure_risk(
        bus_stops_risk,
        "Bus Stops",
        risk_cols,
        config.paths.bus_stops_layering_audit,
        feature_range=(config.constants.score_min, config.constants.score_max),
    )

    output_filename = "bus_stops_risk"

    cleaning_funcs.write_to_file(
        bus_stops_risk,
        config.paths.bus_stops_model_output / f"{output_filename}.gpkg",
    )

    bus_stops_risk = _prepare_model_output(
        risk_data=bus_stops_risk,
        drop_cols=[],
        rename_map={},
        risk_cols_order=risk_cols,
    )

    _split_csv_shapefile(
        bus_stops_risk,
        ID_COL,
        config.paths.bus_stops_model_output / output_filename,
    )
    LOG.info("Finished layering bus stops with hazard likelihood.")


#### Tram Stations


def _tram_stations_risk(
    config: model_config.Config,
    tram_stations: gpd.GeoDataFrame,
    hazard_layers: dict[MainHazardLikelihoodCols, gpd.GeoDataFrame],
    risk_cols: list[RiskColumn],
) -> None:
    """Get tram station risk and write to file.

    Buffer tram stations, then intersect with hazard likelihood, clean output,
    and write to file.
    """
    LOG.info("Layering tram stations with hazard likelihood...")

    if tram_stations.empty:
        LOG.warning("Tram stations layer is empty. Skipping.")
        return

    tram_stations_risk = _intersect_infrastructure_hazard_likelihood(
        tram_stations, hazard_layers, config
    )

    _audit_infrastructure_risk(
        tram_stations_risk,
        "Tram Stations",
        risk_cols,
        config.paths.tram_stations_layering_audit,
        feature_range=(config.constants.score_min, config.constants.score_max),
    )

    output_filename = "tram_stations_risk"

    cleaning_funcs.write_to_file(
        tram_stations_risk,
        config.paths.tram_stations_model_output / f"{output_filename}.gpkg",
    )

    tram_stations_risk = _prepare_model_output(
        risk_data=tram_stations_risk,
        drop_cols=[],
        rename_map={},
        risk_cols_order=risk_cols,
    )

    _split_csv_shapefile(
        tram_stations_risk,
        ID_COL,
        config.paths.tram_stations_model_output / output_filename,
    )
    LOG.info("Finished layering tram stations with hazard likelihood.")


#### Rapid Transport Stations


def _rapid_transport_stations_risk(
    config: model_config.Config,
    rapid_transport_stations: gpd.GeoDataFrame,
    hazard_layers: dict[MainHazardLikelihoodCols, gpd.GeoDataFrame],
    risk_cols: list[RiskColumn],
) -> None:
    """Get rapid transport station risk and write to file.

    Buffer rapid transport stations, then intersect with hazard likelihood, clean output,
    and write to file.
    """
    LOG.info("Layering rapid transport stations with hazard likelihood...")

    if rapid_transport_stations.empty:
        LOG.warning("Rapid transport stations layer is empty. Skipping.")
        return

    rapid_transport_stations_risk = _intersect_infrastructure_hazard_likelihood(
        rapid_transport_stations, hazard_layers, config
    )

    _audit_infrastructure_risk(
        rapid_transport_stations_risk,
        "Rapid Transport Stations",
        risk_cols,
        config.paths.rapid_transport_stations_layering_audit,
        feature_range=(config.constants.score_min, config.constants.score_max),
    )

    output_filename = "rapid_transport_stations_risk"

    cleaning_funcs.write_to_file(
        rapid_transport_stations_risk,
        config.paths.rapid_transport_stations_model_output / f"{output_filename}.gpkg",
    )

    rapid_transport_stations_risk = _prepare_model_output(
        risk_data=rapid_transport_stations_risk,
        drop_cols=[],
        rename_map={},
        risk_cols_order=risk_cols,
    )

    _split_csv_shapefile(
        rapid_transport_stations_risk,
        ID_COL,
        config.paths.rapid_transport_stations_model_output / output_filename,
    )
    LOG.info("Finished layering rapid transport stations with hazard likelihood.")


#### Ferry Terminals


def _ferry_terminals_risk(
    config: model_config.Config,
    ferry_terminals: gpd.GeoDataFrame,
    hazard_layers: dict[MainHazardLikelihoodCols, gpd.GeoDataFrame],
    risk_cols: list[RiskColumn],
) -> None:
    """Get ferry terminal risk and write to file."""
    LOG.info("Layering ferry terminals with hazard likelihood...")

    if ferry_terminals.empty:
        LOG.warning("Ferry terminals layer is empty. Skipping.")
        return

    ferry_terminals_risk = _intersect_infrastructure_hazard_likelihood(
        ferry_terminals, hazard_layers, config
    )

    _audit_infrastructure_risk(
        ferry_terminals_risk,
        "Ferry Terminals",
        risk_cols,
        config.paths.ferry_terminals_layering_audit,
        feature_range=(config.constants.score_min, config.constants.score_max),
    )

    output_filename = "ferry_terminals_risk"

    cleaning_funcs.write_to_file(
        ferry_terminals_risk,
        config.paths.ferry_terminals_model_output / f"{output_filename}.gpkg",
    )

    ferry_terminals_risk = _prepare_model_output(
        risk_data=ferry_terminals_risk,
        drop_cols=[],
        rename_map={},
        risk_cols_order=risk_cols,
    )

    _split_csv_shapefile(
        ferry_terminals_risk,
        ID_COL,
        config.paths.ferry_terminals_model_output / output_filename,
    )
    LOG.info("Finished layering ferry terminals with hazard likelihood.")


#### National Cycle Network


def _national_cycle_network_risk(
    config: model_config.Config,
    ncn: gpd.GeoDataFrame,
    hazard_layers: dict[MainHazardLikelihoodCols, gpd.GeoDataFrame],
    risk_cols: list[RiskColumn],
) -> None:
    """Get National Cycle Network (NCN) risk and write to file."""
    LOG.info("Layering national cycle network with hazard likelihood...")

    if ncn.empty:
        LOG.warning("National Cycle Network layer is empty. Skipping.")
        return

    ncn_risk = _intersect_infrastructure_hazard_likelihood(ncn, hazard_layers, config)

    risk_summary.create_risk_summary(
        config,
        asset_risk=ncn_risk,
        risk_cols=risk_cols,
        descriptive_cols=[
            name for name in NationalCycleNetworkCols.rename_map().values() if name != ID_COL
        ],
        out_path=config.paths.national_cycle_network_summary_audit,
        out_filename="National Cycle Network Risk Summary.xlsx",
    )

    _audit_infrastructure_risk(
        ncn_risk,
        "National Cycle Network",
        risk_cols,
        config.paths.national_cycle_network_layering_audit,
        feature_range=(config.constants.score_min, config.constants.score_max),
    )

    output_filename = "national_cycle_network_risk"

    cleaning_funcs.write_to_file(
        ncn_risk,
        config.paths.national_cycle_network_model_output / f"{output_filename}.gpkg",
    )

    ncn_risk = _prepare_model_output(
        risk_data=ncn_risk,
        drop_cols=[],
        rename_map={},
        risk_cols_order=risk_cols,
    )

    _split_csv_shapefile(
        ncn_risk,
        ID_COL,
        config.paths.national_cycle_network_model_output / output_filename,
    )
    LOG.info("Finished layering national cycle network with hazard likelihood.")


#### Tram Network


def _tram_network_risk(
    config: model_config.Config,
    tram_network: gpd.GeoDataFrame,
    hazard_layers: dict[MainHazardLikelihoodCols, gpd.GeoDataFrame],
    risk_cols: list[RiskColumn],
) -> None:
    """Get tram network risk and write to file.

    Intersect tram network with hazard likelihood, clean output, then write to file.
    """
    LOG.info("Layering tram network with hazard likelihood...")

    if tram_network.empty:
        LOG.warning("Tram network layer is empty. Skipping.")
        return

    tram_risk = _intersect_infrastructure_hazard_likelihood(
        tram_network, hazard_layers, config
    )

    tram_risk = _apply_asset_vulnerability(
        tram_risk,
        structure_enum=OSRailStructure,
        structure_col=OSRailCols.STRUCTURE,
        feature_range=(config.constants.score_min, config.constants.score_max),
        config=config,
    )

    risk_summary.create_risk_summary(
        config,
        asset_risk=tram_risk,
        risk_cols=risk_cols,
        descriptive_cols=OSRailCols.get_descriptive_cols(),
        out_path=config.paths.tram_network_summary_audit,
        out_filename="Tram Network Risk Summary.xlsx",
    )

    _audit_infrastructure_risk(
        tram_risk,
        "Tram Network",
        risk_cols,
        config.paths.tram_network_layering_audit,
        linewidth=1.0,
        feature_range=(config.constants.score_min, config.constants.score_max),
    )

    output_filename = "tram_network_risk"

    cleaning_funcs.write_to_file(
        tram_risk,
        config.paths.tram_network_model_output / f"{output_filename}.gpkg",
    )

    tram_risk = _prepare_model_output(
        risk_data=tram_risk,
        drop_cols=[],
        rename_map=OSRailCols.rename_map(),
        risk_cols_order=risk_cols,
    )

    _split_csv_shapefile(
        tram_risk,
        ID_COL,
        config.paths.tram_network_model_output / output_filename,
    )
    LOG.info("Finished layering tram network with hazard likelihood.")


#### Rapid Transport Network


def _rapid_transport_network_risk(
    config: model_config.Config,
    rapid_transport: gpd.GeoDataFrame,
    hazard_layers: dict[MainHazardLikelihoodCols, gpd.GeoDataFrame],
    risk_cols: list[RiskColumn],
) -> None:
    """Get rapid transport network risk and write to file.

    Intersect rapid transport network with hazard likelihood, clean output, then write to file.
    """
    LOG.info("Layering rapid transport network with hazard likelihood...")

    if rapid_transport.empty:
        LOG.warning("Rapid transport network layer is empty. Skipping.")
        return

    rapid_transport_risk = _intersect_infrastructure_hazard_likelihood(
        rapid_transport, hazard_layers, config
    )

    feature_range = (config.constants.score_min, config.constants.score_max)

    rapid_transport_risk = _apply_asset_vulnerability(
        rapid_transport_risk,
        structure_enum=OSRailStructure,
        structure_col=OSRailCols.STRUCTURE,
        feature_range=feature_range,
        config=config,
    )

    risk_summary.create_risk_summary(
        config,
        asset_risk=rapid_transport_risk,
        risk_cols=risk_cols,
        descriptive_cols=OSRailCols.get_descriptive_cols(),
        out_path=config.paths.rapid_transport_network_summary_audit,
        out_filename="Rapid Transport Network Risk Summary.xlsx",
    )

    _audit_infrastructure_risk(
        rapid_transport_risk,
        "Rapid Transport Network",
        risk_cols,
        config.paths.rapid_transport_network_layering_audit,
        feature_range=feature_range,
    )

    output_filename = "rapid_transport_network_risk"

    cleaning_funcs.write_to_file(
        rapid_transport_risk,
        config.paths.rapid_transport_network_model_output / f"{output_filename}.gpkg",
    )

    rapid_transport_risk = _prepare_model_output(
        risk_data=rapid_transport_risk,
        drop_cols=[],
        rename_map=OSRailCols.rename_map(),
        risk_cols_order=risk_cols,
    )

    _split_csv_shapefile(
        rapid_transport_risk,
        ID_COL,
        config.paths.rapid_transport_network_model_output / output_filename,
    )
    LOG.info("Finished layering rapid transport network with hazard likelihood.")


### BESPOKE


def _get_bespoke_risk(
    config: model_config.Config,
    hazard_layers: dict[MainHazardLikelihoodCols, gpd.GeoDataFrame],
    risk_cols: list[RiskColumn],
) -> None:
    """Get bespoke infrastructure risk and write to file."""
    any_bespoke = any(
        [
            config.switches.bespoke,
        ]
    )
    if any_bespoke:
        LOG.info("Calculating bespoke infrastructure risk...")
        _nexus_metro_links_risk(config, hazard_layers, risk_cols)
        _nexus_metro_stations_risk(config, hazard_layers, risk_cols)
        LOG.info("Risk calculation for bespoke infrastructure completed.")


def _nexus_metro_links_risk(
    config: model_config.Config,
    hazard_layers: dict[MainHazardLikelihoodCols, gpd.GeoDataFrame],
    risk_cols: list[RiskColumn],
) -> None:
    """Calculate Nexus Metro bespoke infrastructure risk and write to file."""
    LOG.info("Calculating Nexus Metro bespoke infrastructure risk...")
    metro_link_flows = gpd.read_file(config.paths.nexus_metro_demand_model_input)

    if metro_link_flows.empty:
        LOG.warning("Nexus Metro links layer is empty. Skipping.")
        return

    metro_link_flows = metro_link_flows.rename(
        columns={"id": "nexus_id", "metro_link_id": "id"}
    )

    metro_links_risk = _intersect_infrastructure_hazard_likelihood(
        metro_link_flows, hazard_layers, config
    )

    feature_range = (config.constants.score_min, config.constants.score_max)

    metro_links_risk = _metro_risk_index(metro_links_risk, feature_range)

    risk_summary.create_risk_summary(
        config,
        asset_risk=metro_links_risk,
        risk_cols=risk_cols,
        descriptive_cols=["Ownership", "extension"],
        out_path=config.paths.nexus_metro_links_summary_audit,
        out_filename="Nexus Metro Network Risk Summary.xlsx",
    )

    _audit_infrastructure_risk(
        metro_links_risk,
        "Nexus Metro Links",
        risk_cols,
        config.paths.nexus_metro_links_layering_audit,
        feature_range=feature_range,
    )

    output_filename = "nexus_metro_links_risk"

    cleaning_funcs.write_to_file(
        metro_links_risk,
        config.paths.nexus_metro_links_model_output / f"{output_filename}.gpkg",
    )

    metro_links_risk = _prepare_model_output(
        risk_data=metro_links_risk,
        drop_cols=[],
        rename_map={},
        risk_cols_order=[*risk_cols, ConsequenceCols.CONSEQUENCE, RiskCols.RISK],
    )

    _split_csv_shapefile(
        metro_links_risk,
        ID_COL,
        config.paths.nexus_metro_links_model_output / output_filename,
    )
    LOG.info("Finished calculating Nexus Metro bespoke infrastructure risk.")


def _metro_risk_index(
    metro_risk: gpd.GeoDataFrame, feature_range: tuple[int, int]
) -> gpd.GeoDataFrame:
    """Normalise metro link demand, then calculate risk."""
    # First, normalise demand
    metro_risk = functional_rules.min_max_scaling_pair(
        data=metro_risk,
        pairs=[(f"demand_{Scenarios.CURRENT}", f"demand_{Scenarios.FUTURE}")],
        feature_range=feature_range,
    )

    # Then, calculate risk for total demand
    metro_risk = _calculate_metro_risk(metro_risk)
    return metro_risk.rename(
        columns={
            f"demand_{Scenarios.CURRENT}": (
                f"{ConsequenceCols.CONSEQUENCE}_{Scenarios.CURRENT}"
            ),
            f"demand_{Scenarios.FUTURE}": (
                f"{ConsequenceCols.CONSEQUENCE}_{Scenarios.FUTURE}"
            ),
        }
    )


def _calculate_metro_risk(metro_risk: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Calculate metro risk score for total demand."""
    risk_cols = [
        col
        for col in MainHazardLikelihoodCols
        if f"{col}_{Scenarios.CURRENT}" in metro_risk.columns
    ]

    hazards = [col.base_name for col in risk_cols]
    risk_weights = _get_risk_weights(hazards)

    for scenario in Scenarios:
        hazard_component = sum(
            metro_risk[f"{risk_col}_{scenario}"] * risk_weights[risk_col.base_name]
            for risk_col in risk_cols
        )

        consequence_component = metro_risk[f"demand_{scenario}"] * risk_weights["consequence"]
        metro_risk[f"{RiskCols.RISK}_{scenario}"] = consequence_component + hazard_component

    return metro_risk


def _nexus_metro_stations_risk(
    config: model_config.Config,
    hazard_layers: dict[MainHazardLikelihoodCols, gpd.GeoDataFrame],
    risk_cols: list[RiskColumn],
) -> None:
    """Calculate Nexus Metro stations bespoke infrastructure risk and write to file."""
    LOG.info("Calculating Nexus Metro stations bespoke infrastructure risk...")
    metro_stations = gpd.read_file(config.paths.nexus_metro_stations_model_input)

    if metro_stations.empty:
        LOG.warning("Nexus Metro stations layer is empty. Skipping.")
        return

    metro_stations = _buffer_geometry(metro_stations, _METRO_STATION_BUFFER_SIZE_M)

    metro_stations_risk = _intersect_infrastructure_hazard_likelihood(
        metro_stations, hazard_layers, config
    )

    feature_range = (config.constants.score_min, config.constants.score_max)

    _audit_infrastructure_risk(
        metro_stations_risk,
        "Nexus Metro Stations",
        risk_cols,
        config.paths.nexus_metro_stations_layering_audit,
        feature_range=feature_range,
    )

    output_filename = "nexus_metro_stations_risk"

    cleaning_funcs.write_to_file(
        metro_stations_risk,
        config.paths.nexus_metro_stations_model_output / f"{output_filename}.gpkg",
    )

    metro_stations_risk = _prepare_model_output(
        risk_data=metro_stations_risk,
        drop_cols=[],
        rename_map={},
        risk_cols_order=risk_cols,
    )

    _split_csv_shapefile(
        metro_stations_risk,
        ID_COL,
        config.paths.nexus_metro_stations_model_output / output_filename,
    )
    LOG.info("Finished calculating Nexus Metro stations bespoke infrastructure risk.")
