"""Wiring tests for the validation runners, with GDAL I/O replaced by in-memory fakes."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from biomass_gateway.processing.validation import raster_io, runner
from biomass_gateway.processing.validation.metrics import ValidationError
from biomass_gateway.processing.validation.raster_io import Grid

GRID = Grid((0.0, 1.0, 0.0, 2.0, 0.0, -1.0), width=3, height=2, wkt="EPSG:4326")


@pytest.fixture
def fake_io(monkeypatch):
    rasters = {
        "product": (np.array([[22.0, 30.0, -9999.0], [15.0, 40.0, 5.0]]), -9999.0, GRID),
        "quality": (np.array([[5.0, 25.0, 5.0], [5.0, 5.0, 5.0]]), None, GRID),
    }
    reference = np.array([[20.0, 30.0, 30.0], [12.0, 35.0, 4.0]])
    calls: dict[str, object] = {}

    def read_band(source, band=1):
        return rasters[source]

    def warp_to_grid(source, grid, resampling="average", band=1):
        calls["warp"] = (source, resampling)
        return reference

    def write_raster(path, array, grid, nodata=-9999.0, description=""):
        calls["diff"] = array

    monkeypatch.setattr(raster_io, "read_band", read_band)
    monkeypatch.setattr(raster_io, "warp_to_grid", warp_to_grid)
    monkeypatch.setattr(raster_io, "write_raster", write_raster)
    monkeypatch.setattr(raster_io, "rasterize_wkt", lambda wkt, grid: np.array([[True, True, True], [False, True, True]]))
    return calls


def test_filters_and_metrics(fake_io, tmp_path: Path) -> None:
    # Valid: (0,0) 22 vs 20, (1,0) 15 vs 12, (1,1) 40 vs 35.
    # Dropped: (0,1) quality 25, (0,2) product nodata, (1,2) reference 4 < 10.
    res = runner.run_validation(
        "product", "ref", quality_source="quality", config=runner.ValidationConfig(resampling="max"),
        diff_path=tmp_path / "d.tif", csv_path=tmp_path / "p.csv", summary_path=tmp_path / "s.txt",
    )
    assert fake_io["warp"] == ("ref", "max")
    assert res.metrics.n == 3
    assert res.metrics.bias == pytest.approx((2 + 3 + 5) / 3)
    diff = fake_io["diff"]
    assert diff[0, 0] == pytest.approx(2.0)
    assert np.isnan(diff[0, 1]) and np.isnan(diff[0, 2]) and np.isnan(diff[1, 2])
    with (tmp_path / "p.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [(r["x"], r["y"], r["quality"]) for r in rows] == [("0.5", "1.5", "5.0"), ("0.5", "0.5", "5.0"), ("1.5", "0.5", "5.0")]
    assert "Valid pairs (n)        : 3" in (tmp_path / "s.txt").read_text()
    assert res.plot_written is False  # no plot path requested


def test_quality_sweep_in_result(fake_io) -> None:
    cfg = runner.ValidationConfig(quality_sweep=(10.0, 30.0))
    res = runner.run_validation("product", "ref", quality_source="quality", config=cfg)
    # Before the quality cut: (0,0), (0,1) [quality 25], (1,0), (1,1).
    (t10, m10), (t30, m30) = res.quality_sweep
    assert (t10, m10.n) == (10.0, 3)
    assert (t30, m30.n) == (30.0, 4)
    assert "Quality threshold sensitivity (4 pairs" in res.summary


def test_no_sweep_without_quality(fake_io) -> None:
    assert runner.run_validation("product", "ref").quality_sweep == []


def test_aoi_restricts_cells(fake_io) -> None:
    res = runner.run_validation("product", "ref", aoi_wkt="POLYGON((...))")
    # Without quality: (0,0), (0,1), (1,1) valid; (1,0) outside AOI.
    assert res.metrics.n == 3
    assert res.metrics.bias == pytest.approx((2 + 0 + 5) / 3)


def test_no_overlap_raises(fake_io) -> None:
    with pytest.raises(ValidationError, match="valid cell pair"):
        runner.run_validation("product", "ref", config=runner.ValidationConfig(min_reference=100.0))


def test_unknown_resampling_raises(fake_io) -> None:
    with pytest.raises(ValidationError, match="resampling"):
        runner.run_validation("product", "ref", config=runner.ValidationConfig(resampling="p95"))


def test_gamma_stability_per_band(monkeypatch, tmp_path: Path) -> None:
    bands = {1: np.full((4, 6), -10.0), 2: np.hstack([np.full((4, 3), -15.0), np.full((4, 3), -16.0)])}
    monkeypatch.setattr(raster_io, "band_descriptions", lambda s: ["HH", "HV"])
    monkeypatch.setattr(raster_io, "read_band", lambda s, b=1: (bands[b], None, GRID))
    monkeypatch.setattr(raster_io, "aoi_mask_for_raster", lambda s, wkt: np.ones((4, 6), bool))
    out = tmp_path / "bins.csv"
    res = runner.run_gamma_stability("g0.tif", "POLYGON((...))", n_bins=2, csv_path=out, min_bin_fraction=0.5)
    assert list(res) == ["HH", "HV"]
    assert res["HH"].flatness_db == pytest.approx(0.0)
    assert res["HV"].flatness_db == pytest.approx(1.0)
    assert len(out.read_text().splitlines()) == 5
    summary = runner.format_gamma_summary(res)
    assert "HV" in summary
    assert "2/2" in summary  # bins used / bins


def test_algorithm_metadata() -> None:
    from biomass_gateway.processing.algorithms.validate_algorithm import (
        Gamma0StabilityAlgorithm,
        ValidateProductAlgorithm,
    )

    for cls, name in ((ValidateProductAlgorithm, "validate_product"), (Gamma0StabilityAlgorithm, "gamma0_stability")):
        alg = cls()
        assert alg.name() == name
        assert alg.groupId() == "validation"
        assert isinstance(alg.createInstance(), cls)
        alg.initAlgorithm()
        assert alg.parameterDefinitions()


def test_parse_thresholds() -> None:
    from biomass_gateway.processing.algorithms.validate_algorithm import _parse_thresholds

    assert _parse_thresholds("10, 20;50,") == (10.0, 20.0, 50.0)
    assert _parse_thresholds("") == ()
    assert _parse_thresholds(None) == ()


BLOCK_GRID = Grid((0.0, 1.0, 0.0, 2.0, 0.0, -1.0), width=4, height=2, wkt="EPSG:4326")


@pytest.fixture
def block_io(monkeypatch):
    rasters = {
        "product": (np.array([[20.0, 22.0, 30.0, 30.0], [24.0, 26.0, -9999.0, 30.0]]), -9999.0, BLOCK_GRID),
        "quality": (np.array([[5.0, 5.0, 5.0, 5.0], [5.0, 40.0, 5.0, 5.0]]), None, BLOCK_GRID),
    }
    reference = np.array([[20.0, 20.0, 30.0, 30.0], [20.0, 20.0, 30.0, 9.0]])
    calls: dict[str, object] = {}

    def write_raster(path, array, grid, nodata=-9999.0, description=""):
        calls["diff"] = (array, grid)

    monkeypatch.setattr(raster_io, "read_band", lambda source, band=1: rasters[source])
    monkeypatch.setattr(raster_io, "warp_to_grid", lambda source, grid, resampling="average", band=1: reference)
    monkeypatch.setattr(raster_io, "write_raster", write_raster)
    return calls


def test_block_averaging(block_io, tmp_path: Path) -> None:
    # Block 0: (1,1) dropped by quality 40 -> product mean 22, reference 20, 3 cells.
    # Block 1: (1,2) product nodata, (1,3) reference 9 < 10 -> product 30, reference 30, 2 cells (kept at 50%).
    cfg = runner.ValidationConfig(block_size=2, quality_sweep=())
    res = runner.run_validation(
        "product", "ref", quality_source="quality", config=cfg,
        diff_path=tmp_path / "d.tif", csv_path=tmp_path / "p.csv",
    )
    assert res.metrics.n == 2
    assert res.metrics.bias == pytest.approx(1.0)
    diff, grid = block_io["diff"]
    np.testing.assert_allclose(diff, [[2.0, 0.0]])
    assert grid == BLOCK_GRID.coarsen(2)
    with (tmp_path / "p.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [(r["x"], r["y"], r["quality"]) for r in rows] == [("1.0", "1.0", "5.0"), ("3.0", "1.0", "5.0")]
    assert "2×2 product cells" in res.summary


def test_block_min_valid_fraction(block_io) -> None:
    cfg = runner.ValidationConfig(block_size=2, min_valid_fraction=0.75, quality_sweep=())
    with pytest.raises(ValidationError, match="valid cell pair"):
        runner.run_validation("product", "ref", quality_source="quality", config=cfg)


def test_quality_sweep_cuts_cells_before_block_averaging(block_io) -> None:
    cfg = runner.ValidationConfig(block_size=2, quality_sweep=(10.0, 50.0))
    res = runner.run_validation("product", "ref", quality_source="quality", config=cfg)
    (t10, m10), (t50, m50) = res.quality_sweep
    assert (t10, m10.n, m10.bias) == (10.0, 2, pytest.approx(1.0))
    # At 50 the quality-40 cell (26 vs 20) joins block 0: product mean 23 -> bias (3 + 0) / 2.
    assert (t50, m50.n, m50.bias) == (50.0, 2, pytest.approx(1.5))
    assert "Quality threshold sensitivity (2 pairs" in res.summary


def test_invalid_block_size_raises(block_io) -> None:
    with pytest.raises(ValidationError, match="Block size"):
        runner.run_validation("product", "ref", config=runner.ValidationConfig(block_size=0))


def test_identical_product_and_quality_raises(monkeypatch) -> None:
    data = np.array([[20.0, 30.0], [-9999.0, 40.0]])
    monkeypatch.setattr(raster_io, "read_band", lambda source, band=1: (data.copy(), -9999.0, GRID))
    monkeypatch.setattr(raster_io, "warp_to_grid", lambda *a, **k: np.full((2, 2), 30.0))
    with pytest.raises(ValidationError, match="identical data"):
        runner.run_validation("fh.vrt", "ref", quality_source="also_fh.vrt")


def test_identical_after_warping_quality_raises(monkeypatch) -> None:
    # Quality on another grid is warped; its nodata comes back as NaN while the product keeps -9999.
    product = np.array([[20.0, 30.0], [-9999.0, 40.0]])
    other_grid = Grid((0.0, 0.5, 0.0, 2.0, 0.0, -0.5), width=4, height=4, wkt="EPSG:4326")
    rasters = {"fh": (product, -9999.0, GRID), "q": (np.zeros((4, 4)), -9999.0, other_grid)}
    monkeypatch.setattr(raster_io, "read_band", lambda source, band=1: rasters[source])

    def warp_to_grid(source, grid, resampling="average", band=1):
        return np.array([[20.0, 30.0], [np.nan, 40.0]]) if source == "q" else np.full((2, 2), 30.0)

    monkeypatch.setattr(raster_io, "warp_to_grid", warp_to_grid)
    with pytest.raises(ValidationError, match="identical data"):
        runner.run_validation("fh", "ref", quality_source="q")
