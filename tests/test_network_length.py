"""Regression tests for network length export attributes."""

import pathlib

import geopandas as gpd
import pandas as pd
import pytest
from geopandas.testing import assert_geodataframe_equal
from shapely.geometry import LineString, MultiLineString, Point, Polygon

from caf.cvt import cleaning_funcs, layering
from caf.cvt.definitions import BNG_CRS, Scenarios


@pytest.mark.parametrize(
    ("geometry", "expected"),
    [
        (LineString([(0, 0), (100, 0)]), 100),
        (LineString([(0, 0), (3, 4)]), 5),
        (
            MultiLineString(
                [
                    [(0, 0), (30, 0)],
                    [(100, 0), (100, 40)],
                ]
            ),
            70,
        ),
        (LineString([(0, 0), (10.49, 0)]), 10),
        (LineString([(0, 0), (10.50, 0)]), 10),
        (LineString([(0, 0), (11.50, 0)]), 12),
        (LineString([(0, 0), (10.51, 0)]), 11),
        (LineString(), 0),
        (MultiLineString(), 0),
    ],
)
def test_network_length(
    geometry: LineString | MultiLineString,
    expected: int,
) -> None:
    """Calculate rounded lengths for line and multipart geometry."""
    network = gpd.GeoDataFrame(
        {"id": [1]},
        geometry=[geometry],
        crs=BNG_CRS,
    )

    result = layering._add_network_length(network)

    assert result["length_m"].tolist() == [expected]
    assert pd.api.types.is_integer_dtype(result["length_m"])


@pytest.mark.parametrize(
    "geometry",
    [
        None,
        Point(0, 0),
        Polygon([(0, 0), (10, 0), (10, 10), (0, 0)]),
    ],
)
def test_invalid_geometry(
    geometry: Point | Polygon | None,
) -> None:
    """Reject missing and unsupported network geometries."""
    network = gpd.GeoDataFrame(
        {"id": [1]},
        geometry=[geometry],
        crs=BNG_CRS,
    )

    with pytest.raises(ValueError):
        layering._add_network_length(network)


def test_missing_crs() -> None:
    """Reject geometries without a known coordinate reference system."""
    network = gpd.GeoDataFrame(
        {"id": [1]},
        geometry=[LineString([(0, 0), (100, 0)])],
    )

    with pytest.raises(ValueError):
        layering._add_network_length(network)


def test_geographic_crs() -> None:
    """Measure projected lengths without changing the original CRS."""
    projected = gpd.GeoDataFrame(
        {"id": [1]},
        geometry=[LineString([(300000, 300000), (301000, 300000)])],
        crs=BNG_CRS,
    )
    network = projected.to_crs("EPSG:4326")

    result = layering._add_network_length(network)

    assert result["length_m"].tolist() == [1000]
    assert result.crs == network.crs
    assert result.geometry.equals(network.geometry)


def test_preserves_input() -> None:
    """Preserve existing geometry, attributes, index and input data."""
    network = gpd.GeoDataFrame(
        {"id": [1, 2], "risk": [2.1, 3.5]},
        geometry=[
            LineString([(0, 0), (100, 0)]),
            LineString([(0, 0), (200, 0)]),
        ],
        index=[7, 3],
        crs=BNG_CRS,
    )
    original = network.copy(deep=True)

    result = layering._add_network_length(network)

    assert_geodataframe_equal(network, original)
    assert_geodataframe_equal(
        result.drop(columns="length_m"),
        original,
    )
    assert result["length_m"].tolist() == [100, 200]


def test_empty_dataset() -> None:
    """Return an empty integer length column for an empty network."""
    network = gpd.GeoDataFrame(
        {"id": []},
        geometry=[],
        crs=BNG_CRS,
    )

    result = layering._add_network_length(network)

    assert result.empty
    assert "length_m" in result.columns
    assert pd.api.types.is_integer_dtype(result["length_m"])


def test_mixed_line_geometries() -> None:
    """Measure single and multipart lines within the same dataset."""
    network = gpd.GeoDataFrame(
        {"id": [1, 2]},
        geometry=[
            LineString([(0, 0), (100, 0)]),
            MultiLineString([[(0, 0), (30, 0)], [(50, 0), (90, 0)]]),
        ],
        crs=BNG_CRS,
    )

    result = layering._add_network_length(network)

    assert result["length_m"].tolist() == [100, 70]


def test_mixed_unsupported_geometry() -> None:
    """Reject unsupported features in an otherwise valid network."""
    network = gpd.GeoDataFrame(
        {"id": [1, 2]},
        geometry=[
            LineString([(0, 0), (100, 0)]),
            Point(0, 0),
        ],
        crs=BNG_CRS,
    )

    with pytest.raises(ValueError):
        layering._add_network_length(network)


def test_non_finite_length() -> None:
    """Reject a line whose calculated length is not finite."""
    network = gpd.GeoDataFrame(
        {"id": [1]},
        geometry=[LineString([(0, 0), (float("inf"), 0)])],
        crs=BNG_CRS,
    )

    with pytest.raises(ValueError):
        layering._add_network_length(network)


@pytest.fixture
def export_network() -> gpd.GeoDataFrame:
    """Construct a synthetic network with scenario-specific risk values."""
    return gpd.GeoDataFrame(
        {
            "id": [1, 2],
            "description": ["Road A", "Road B"],
            f"risk_{Scenarios.CURRENT}": [2.1, 3.2],
            f"risk_{Scenarios.FUTURE}": [3.4, 4.5],
        },
        geometry=[
            LineString([(300000, 300000), (300100, 300000)]),
            LineString([(300000, 300100), (300200, 300100)]),
        ],
        crs=BNG_CRS,
    )


def test_scenario_length_consistency(
    export_network: gpd.GeoDataFrame,
) -> None:
    """Preserve length across scenarios without changing risk output."""
    baseline = layering._prepare_model_output(
        export_network.copy(),
        drop_cols=[],
        rename_map={},
        risk_cols_order=["risk"],
    )

    network = layering._add_network_length(export_network)

    result = layering._prepare_model_output(
        network,
        drop_cols=[],
        rename_map={},
        risk_cols_order=["risk"],
    )

    assert len(result) == len(export_network) * len(Scenarios)
    assert pd.api.types.is_integer_dtype(result["length_m"])

    for asset_id, expected in [(1, 100), (2, 200)]:
        rows = result.loc[result["id"] == asset_id]
        assert len(rows) == len(Scenarios)
        assert rows["length_m"].tolist() == [expected, expected]

    scenario_col = Scenarios.scenario_or_column()
    order = ["id", scenario_col]

    assert_geodataframe_equal(
        result.drop(columns="length_m").sort_values(order).reset_index(drop=True),
        baseline.sort_values(order).reset_index(drop=True),
    )


def test_network_export_roundtrip(
    export_network: gpd.GeoDataFrame,
    tmp_path: pathlib.Path,
) -> None:
    """Retain network length in GeoPackage and CSV exports."""
    network = layering._add_network_length(export_network)

    gpkg_path = tmp_path / "network.gpkg"

    cleaning_funcs.write_to_file(network, gpkg_path)

    restored = gpd.read_file(gpkg_path).sort_values("id")

    assert restored["length_m"].tolist() == [100, 200]
    assert pd.api.types.is_integer_dtype(restored["length_m"])
    assert restored.crs == network.crs

    assert restored.columns.is_unique
    assert network.columns.is_unique
    assert set(restored.columns) == set(network.columns)

    assert_geodataframe_equal(
        restored[network.columns].reset_index(drop=True),
        network.sort_values("id").reset_index(drop=True),
        check_dtype=False,
    )

    prepared = layering._prepare_model_output(
        network,
        drop_cols=[],
        rename_map={},
        risk_cols_order=["risk"],
    )

    out_path = tmp_path / "network"

    layering._split_csv_shapefile(
        prepared,
        "id",
        out_path,
    )

    csv = pd.read_csv(out_path.with_suffix(".csv"))
    spatial = gpd.read_file(out_path.with_suffix(".shp"))

    assert len(csv) == len(export_network) * len(Scenarios)
    assert pd.api.types.is_integer_dtype(csv["length_m"])

    for asset_id, expected in [(1, 100), (2, 200)]:
        rows = csv.loc[csv["id"] == asset_id]
        assert len(rows) == len(Scenarios)
        assert rows["length_m"].tolist() == [expected, expected]

    scenario_col = Scenarios.scenario_or_column()
    order = ["id", scenario_col]

    pd.testing.assert_frame_equal(
        csv.sort_values(order).reset_index(drop=True),
        prepared.drop(columns="geometry").sort_values(order).reset_index(drop=True),
        check_dtype=False,
    )

    assert set(spatial.columns) == {"id", "geometry"}
    assert len(spatial) == len(export_network)
    assert spatial.crs == network.crs

    assert_geodataframe_equal(
        spatial.sort_values("id").reset_index(drop=True),
        network[["id", "geometry"]].sort_values("id").reset_index(drop=True),
        check_dtype=False,
    )


@pytest.mark.parametrize("length", [float(2**63), 1e20])
def test_length_integer_overflow(length: float) -> None:
    """Reject lengths outside the signed 64-bit integer range."""
    network = gpd.GeoDataFrame(
        {"id": [1]},
        geometry=[LineString([(0, 0), (length, 0)])],
        crs=BNG_CRS,
    )

    with pytest.raises(ValueError, match="64-bit"):
        layering._add_network_length(network)


def test_recalculate_existing_length() -> None:
    """Replace stale lengths without mutating the input."""
    network = gpd.GeoDataFrame(
        {"id": [1], "length_m": [999]},
        geometry=[LineString([(0, 0), (100, 0)])],
        crs=BNG_CRS,
    )

    result = layering._add_network_length(network)

    assert result["length_m"].tolist() == [100]
    assert network["length_m"].tolist() == [999]
