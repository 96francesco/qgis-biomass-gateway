"""Unit tests for the product-vs-reference validation core (pure numpy)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from biomass_gateway.processing.validation.metrics import (
    ValidationError,
    binned_stats,
    compute_metrics,
    valid_pair_mask,
    write_pairs_csv,
)


class TestValidPairMask:
    def test_drops_nodata_in_either_input(self) -> None:
        product = np.array([[20.0, -9999.0], [30.0, 25.0]])
        reference = np.array([[22.0, 20.0], [np.nan, 26.0]])
        mask = valid_pair_mask(product, reference, product_nodata=-9999.0, min_reference=None)
        assert mask.tolist() == [[True, False], [False, True]]

    def test_drops_reference_below_minimum(self) -> None:
        product = np.array([[20.0, 20.0, 20.0]])
        reference = np.array([[9.9, 10.0, 30.0]])
        mask = valid_pair_mask(product, reference, min_reference=10.0)
        assert mask.tolist() == [[False, True, True]]

    def test_drops_quality_at_or_above_maximum(self) -> None:
        product = np.full((1, 4), 20.0)
        reference = np.full((1, 4), 20.0)
        quality = np.array([[5.0, 19.9, 20.0, -9999.0]])
        mask = valid_pair_mask(
            product, reference, quality=quality, quality_nodata=-9999.0, max_quality=20.0, min_reference=None
        )
        assert mask.tolist() == [[True, True, False, False]]

    def test_applies_aoi_mask(self) -> None:
        product = np.full((2, 2), 20.0)
        reference = np.full((2, 2), 20.0)
        aoi = np.array([[True, False], [False, True]])
        mask = valid_pair_mask(product, reference, aoi_mask=aoi, min_reference=None)
        assert mask.tolist() == aoi.tolist()

    def test_shape_mismatch_raises(self) -> None:
        with pytest.raises(ValidationError):
            valid_pair_mask(np.zeros((2, 2)), np.zeros((2, 3)))


class TestComputeMetrics:
    def test_constant_bias(self) -> None:
        reference = np.array([10.0, 20.0, 30.0, 40.0])
        product = reference + 3.0
        m = compute_metrics(product, reference)
        assert m.n == 4
        assert m.bias == pytest.approx(3.0)
        assert m.rmse == pytest.approx(3.0)
        assert m.mae == pytest.approx(3.0)
        assert m.rrmse == pytest.approx(3.0 / 25.0)
        assert m.r2 == pytest.approx(1.0)
        assert m.mean_reference == pytest.approx(25.0)
        assert m.mean_product == pytest.approx(28.0)

    def test_fraction_within_tolerance(self) -> None:
        reference = np.array([10.0, 10.0, 10.0, 10.0])
        product = np.array([10.0, 13.0, 13.1, 6.0])  # 0%, 30%, 31%, -40%
        m = compute_metrics(product, reference, tolerance=0.30)
        assert m.frac_within_tolerance == pytest.approx(0.5)

    def test_r2_is_squared_pearson(self) -> None:
        rng = np.random.default_rng(0)
        reference = rng.uniform(10, 40, 200)
        product = 0.5 * reference + rng.normal(0, 2, 200)
        m = compute_metrics(product, reference)
        expected = np.corrcoef(product, reference)[0, 1] ** 2
        assert m.r2 == pytest.approx(expected)

    def test_regression_slope_and_intercept(self) -> None:
        reference = np.array([10.0, 20.0, 30.0, 40.0])
        product = 0.5 * reference + 12.0
        m = compute_metrics(product, reference)
        assert m.slope == pytest.approx(0.5)
        assert m.intercept == pytest.approx(12.0)

    def test_baseline_rmse_is_rmse_of_constant_mean_reference(self) -> None:
        reference = np.array([10.0, 20.0, 30.0, 40.0])
        product = np.full(4, 25.0)  # the constant baseline itself
        m = compute_metrics(product, reference)
        assert m.baseline_rmse == pytest.approx(np.std(reference))
        assert m.rmse == pytest.approx(m.baseline_rmse)
        assert m.slope == pytest.approx(0.0)

    def test_constant_reference_gives_nan_slope(self) -> None:
        m = compute_metrics(np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 2.0]))
        assert np.isnan(m.slope) and np.isnan(m.intercept)
        assert m.baseline_rmse == pytest.approx(0.0)

    def test_too_few_pairs_raises(self) -> None:
        with pytest.raises(ValidationError):
            compute_metrics(np.array([1.0]), np.array([1.0]))

    def test_constant_reference_gives_nan_r2(self) -> None:
        m = compute_metrics(np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 2.0]))
        assert np.isnan(m.r2)


class TestBinnedStats:
    def test_bins_by_reference_value(self) -> None:
        reference = np.array([10.0, 15.0, 19.9, 20.0, 25.0, 41.0])
        product = reference + np.array([1.0, 3.0, 2.0, -2.0, -4.0, 5.0])
        bins = binned_stats(product, reference, bin_width=10.0)
        assert [(b.lower, b.upper, b.n) for b in bins] == [(10.0, 20.0, 3), (20.0, 30.0, 2), (40.0, 50.0, 1)]
        assert bins[0].bias == pytest.approx(2.0)
        assert bins[1].bias == pytest.approx(-3.0)
        assert bins[1].rmse == pytest.approx(np.sqrt((4 + 16) / 2))
        assert bins[2].bias == pytest.approx(5.0)

    def test_empty_bins_are_omitted(self) -> None:
        bins = binned_stats(np.array([5.0, 35.0]), np.array([5.0, 35.0]), bin_width=10.0)
        assert [b.lower for b in bins] == [0.0, 30.0]

    def test_invalid_bin_width_raises(self) -> None:
        with pytest.raises(ValidationError):
            binned_stats(np.array([1.0]), np.array([1.0]), bin_width=0)


class TestWritePairsCsv:
    def test_writes_rows_with_optional_quality(self, tmp_path: Path) -> None:
        out = tmp_path / "pairs.csv"
        write_pairs_csv(
            out,
            x=np.array([1.5, 2.5]),
            y=np.array([10.0, 11.0]),
            product=np.array([20.0, 30.0]),
            reference=np.array([22.0, 27.0]),
            quality=np.array([5.0, 7.0]),
        )
        with out.open(newline="") as f:
            rows = list(csv.DictReader(f))
        assert rows[0] == {
            "x": "1.5", "y": "10.0", "product": "20.0", "reference": "22.0", "difference": "-2.0", "quality": "5.0"
        }
        assert len(rows) == 2

    def test_omits_quality_column_when_absent(self, tmp_path: Path) -> None:
        out = tmp_path / "pairs.csv"
        write_pairs_csv(out, x=np.array([0.0]), y=np.array([0.0]), product=np.array([1.0]), reference=np.array([1.0]))
        header = out.read_text().splitlines()[0]
        assert header == "x,y,product,reference,difference"


def test_format_summary_lists_overall_and_bins() -> None:
    from biomass_gateway.processing.validation.metrics import format_summary

    reference = np.array([12.0, 18.0, 25.0])
    product = reference + 2.0
    text = format_summary(compute_metrics(product, reference), binned_stats(product, reference))
    assert "Valid pairs (n)        : 3" in text
    assert "Bias (product - ref)   : 2.000 m" in text
    assert "Slope (product ~ ref)  : 1.000" in text
    assert "Baseline RMSE" in text
    assert "10-20" in text and "20-30" in text


class TestQualitySweep:
    def test_metrics_per_threshold(self) -> None:
        from biomass_gateway.processing.validation.metrics import quality_sweep

        reference = np.array([20.0, 20.0, 20.0, 20.0])
        product = np.array([21.0, 23.0, 30.0, 40.0])
        quality = np.array([5.0, 15.0, 40.0, 90.0])
        rows = quality_sweep(product, reference, quality, thresholds=[10.0, 20.0, 50.0, 100.0])
        assert [t for t, _ in rows] == [10.0, 20.0, 50.0, 100.0]
        assert rows[0][1] is None  # only 1 pair below 10: too few for metrics
        assert rows[1][1].n == 2 and rows[1][1].bias == pytest.approx(2.0)
        assert rows[2][1].n == 3
        assert rows[3][1].n == 4 and rows[3][1].bias == pytest.approx(8.5)

    def test_format_quality_sweep(self) -> None:
        from biomass_gateway.processing.validation.metrics import format_quality_sweep, quality_sweep

        rows = quality_sweep(np.array([21.0, 23.0]), np.array([20.0, 20.0]), np.array([5.0, 15.0]), [10.0, 20.0])
        text = format_quality_sweep(rows, total=2)
        assert "quality <" in text
        assert "too few pairs" in text
