"""Unit tests for the gamma0 range-stability check (pure numpy)."""

from __future__ import annotations

import numpy as np
import pytest

from biomass_gateway.processing.validation.gamma_stability import range_bin_stats, write_range_bins_csv
from biomass_gateway.processing.validation.metrics import ValidationError


class TestRangeBinStats:
    def test_flat_image_has_zero_flatness(self) -> None:
        img = np.full((10, 40), -12.0)
        res = range_bin_stats(img, n_bins=4)
        assert len(res.bins) == 4
        assert all(b.mean_db == pytest.approx(-12.0) for b in res.bins)
        assert res.flatness_db == pytest.approx(0.0)
        assert res.mean_db == pytest.approx(-12.0)

    def test_ramp_along_range(self) -> None:
        # Columns 0-9 at -10 dB, columns 10-19 at -12 dB: two bins, 2 dB apart.
        img = np.hstack([np.full((5, 10), -10.0), np.full((5, 10), -12.0)])
        res = range_bin_stats(img, n_bins=2)
        assert [(b.col_start, b.col_end) for b in res.bins] == [(0, 10), (10, 20)]
        assert res.bins[0].mean_db == pytest.approx(-10.0)
        assert res.bins[1].mean_db == pytest.approx(-12.0)
        assert res.flatness_db == pytest.approx(2.0)

    def test_mean_is_taken_in_linear_power(self) -> None:
        # 0 dB and -10 dB average to 10*log10((1 + 0.1)/2) in power, not -5 dB.
        img = np.array([[0.0], [-10.0]])
        res = range_bin_stats(img, n_bins=1)
        assert res.bins[0].mean_db == pytest.approx(10 * np.log10(0.55))
        assert res.bins[0].std_db == pytest.approx(5.0)

    def test_mask_and_nodata_are_excluded(self) -> None:
        img = np.array([[-10.0, -9999.0, np.nan, 50.0]])
        mask = np.array([[True, True, True, False]])
        res = range_bin_stats(img, n_bins=1, mask=mask, nodata=-9999.0)
        assert res.bins[0].n == 1
        assert res.bins[0].mean_db == pytest.approx(-10.0)

    def test_bins_without_pixels_are_reported_empty_and_ignored_in_flatness(self) -> None:
        img = np.hstack([np.full((3, 5), -10.0), np.full((3, 5), np.nan), np.full((3, 5), -11.0)])
        res = range_bin_stats(img, n_bins=3)
        assert res.bins[1].n == 0
        assert np.isnan(res.bins[1].mean_db)
        assert res.flatness_db == pytest.approx(1.0)

    def test_sparse_bins_are_excluded_from_flatness(self) -> None:
        # Three bins of 10 columns: full bins at -10 and -10.2 dB, the last has only 1 valid pixel at -13 dB
        # (e.g. where the AOI edge clips the swath). With the default 50% rule it is reported but not used.
        img = np.hstack([np.full((4, 10), -10.0), np.full((4, 10), -10.2), np.full((4, 10), np.nan)])
        img[0, 25] = -13.0
        res = range_bin_stats(img, n_bins=3)
        assert [b.n for b in res.bins] == [40, 40, 1]
        assert [b.used for b in res.bins] == [True, True, False]
        assert res.n_bins_used == 2
        assert res.flatness_db == pytest.approx(0.2)
        assert res.bins[2].mean_db == pytest.approx(-13.0)  # still reported

    def test_min_bin_fraction_zero_uses_all_non_empty_bins(self) -> None:
        img = np.hstack([np.full((4, 10), -10.0), np.full((4, 10), np.nan)])
        img[0, 15] = -13.0
        res = range_bin_stats(img, n_bins=2, min_bin_fraction=0.0)
        assert res.n_bins_used == 2
        assert res.flatness_db == pytest.approx(3.0)

    def test_min_bin_fraction_out_of_range_raises(self) -> None:
        with pytest.raises(ValidationError):
            range_bin_stats(np.zeros((2, 4)), n_bins=2, min_bin_fraction=1.5)

    def test_too_many_bins_raises(self) -> None:
        with pytest.raises(ValidationError):
            range_bin_stats(np.zeros((2, 3)), n_bins=4)

    def test_no_valid_pixels_raises(self) -> None:
        with pytest.raises(ValidationError):
            range_bin_stats(np.full((2, 4), np.nan), n_bins=2)


def test_write_range_bins_csv(tmp_path) -> None:
    img = np.hstack([np.full((2, 2), -10.0), np.full((2, 2), -12.0)])
    out = tmp_path / "bins.csv"
    write_range_bins_csv(out, {"HH": range_bin_stats(img, n_bins=2)})
    lines = out.read_text().splitlines()
    assert lines[0] == "band,col_start,col_end,n,used,mean_db,std_db"
    assert lines[1].startswith("HH,0,2,4,1,-10.0")
    assert len(lines) == 3
