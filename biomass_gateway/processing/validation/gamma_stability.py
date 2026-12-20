"""
Gamma0 stability across range over a uniform distributed target (pure numpy).

Over dense tropical forest, well-calibrated gamma0 should be flat with incidence angle.
In radar geometry (before warping) range runs along the columns, so column bins stand in
for incidence-angle bins. Bin means are averaged in linear power and reported in dB;
the spread (std) is computed on the dB values.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ...core.exceptions import ValidationError

__all__ = ["RangeBin", "RangeStability", "range_bin_stats", "write_range_bins_csv"]


@dataclass(frozen=True)
class RangeBin:
    col_start: int
    col_end: int
    """Exclusive."""
    n: int
    mean_db: float
    std_db: float
    used: bool = True
    """Whether the bin counts towards flatness (False if empty or below the minimum pixel share)."""


@dataclass(frozen=True)
class RangeStability:
    bins: list[RangeBin]
    mean_db: float
    """Mean gamma0 over all valid pixels (linear-power average, in dB)."""
    flatness_db: float
    """Max minus min of the means of the used bins."""
    bin_mean_std_db: float
    """Standard deviation of the means of the used bins."""
    n_bins_used: int = 0


def _power_mean_db(values_db: np.ndarray) -> float:
    return float(10.0 * np.log10(np.mean(10.0 ** (values_db / 10.0))))


def range_bin_stats(
    gamma0_db: np.ndarray,
    n_bins: int = 20,
    *,
    mask: np.ndarray | None = None,
    nodata: float | None = None,
    min_bin_fraction: float = 0.5,
) -> RangeStability:
    """Compute gamma0 statistics in ``n_bins`` equal-width column (range) bins.

    Flatness uses only bins holding at least ``min_bin_fraction`` of the median pixel count of the
    non-empty bins, so sparsely filled bins (e.g. where the AOI edge clips the swath) don't dominate it.
    All bins are still reported.
    """
    if not 0.0 <= min_bin_fraction <= 1.0:
        raise ValidationError(f"Minimum bin fraction must be between 0 and 1, got {min_bin_fraction}")
    img = np.asarray(gamma0_db, dtype=np.float64)
    if img.ndim != 2:
        raise ValidationError(f"Expected a 2-D image, got shape {img.shape}")
    n_cols = img.shape[1]
    if n_bins < 1 or n_bins > n_cols:
        raise ValidationError(f"Number of bins must be between 1 and {n_cols}, got {n_bins}")

    valid = np.isfinite(img)
    if nodata is not None:
        valid &= img != nodata
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != img.shape:
            raise ValidationError(f"Mask shape {mask.shape} does not match image {img.shape}")
        valid &= mask
    if not valid.any():
        raise ValidationError("No valid pixels inside the area of interest")

    edges = np.linspace(0, n_cols, n_bins + 1).round().astype(int)
    bins = []
    for c0, c1 in zip(edges[:-1], edges[1:], strict=True):
        vals = img[:, c0:c1][valid[:, c0:c1]]
        if vals.size:
            bins.append(RangeBin(int(c0), int(c1), int(vals.size), _power_mean_db(vals), float(np.std(vals))))
        else:
            bins.append(RangeBin(int(c0), int(c1), 0, float("nan"), float("nan"), used=False))

    min_n = max(1.0, min_bin_fraction * float(np.median([b.n for b in bins if b.n > 0])))
    bins = [replace(b, used=b.n >= min_n) for b in bins]
    means = np.array([b.mean_db for b in bins if b.used])
    return RangeStability(
        bins=bins,
        mean_db=_power_mean_db(img[valid]),
        flatness_db=float(means.max() - means.min()),
        bin_mean_std_db=float(np.std(means)),
        n_bins_used=int(means.size),
    )


def write_range_bins_csv(path: Path | str, results: dict[str, RangeStability]) -> None:
    """Write one row per (band, range bin)."""
    with Path(path).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["band", "col_start", "col_end", "n", "used", "mean_db", "std_db"])
        for band, res in results.items():
            for b in res.bins:
                writer.writerow([band, b.col_start, b.col_end, b.n, int(b.used), repr(b.mean_db), repr(b.std_db)])
