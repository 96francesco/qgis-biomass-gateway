"""
Product-vs-reference validation statistics (pure numpy, no GDAL or QGIS).

Follows the CEOS LPV biomass protocol (Duncanson et al. 2021): pair product and
reference cells on the product grid, filter them, then report bias, RMSE, relative RMSE,
MAE, R² and bias per reference-value bin. All differences are product minus reference.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ...core.exceptions import ValidationError

__all__ = [
    "BinStats",
    "ValidationError",
    "ValidationMetrics",
    "binned_stats",
    "block_average",
    "compute_metrics",
    "format_quality_sweep",
    "format_summary",
    "valid_pair_mask",
    "write_pairs_csv",
]


@dataclass(frozen=True)
class ValidationMetrics:
    """Overall agreement statistics between product and reference."""

    n: int
    mean_product: float
    mean_reference: float
    bias: float
    rmse: float
    rrmse: float
    """RMSE divided by the mean reference value."""
    mae: float
    r2: float
    """Squared Pearson correlation; NaN when either input is constant."""
    slope: float
    """OLS slope of product regressed on reference (1 = tracks the reference; 0 = flat); NaN if reference is constant."""
    intercept: float
    baseline_rmse: float
    """RMSE of a constant map equal to the mean reference (= std of reference). Product RMSE close to this
    means little skill beyond the scene mean."""
    tolerance: float
    frac_within_tolerance: float
    """Share of pairs with |product - reference| <= tolerance * reference."""


@dataclass(frozen=True)
class BinStats:
    """Statistics for pairs whose reference value lies in [lower, upper)."""

    lower: float
    upper: float
    n: int
    bias: float
    rmse: float


def _invalid(arr: np.ndarray, nodata: float | None) -> np.ndarray:
    bad = ~np.isfinite(arr)
    if nodata is not None:
        bad |= arr == nodata
    return bad


def valid_pair_mask(
    product: np.ndarray,
    reference: np.ndarray,
    *,
    product_nodata: float | None = None,
    reference_nodata: float | None = None,
    quality: np.ndarray | None = None,
    quality_nodata: float | None = None,
    max_quality: float | None = None,
    min_reference: float | None = 10.0,
    aoi_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Return a boolean mask of cells usable for validation.

    A cell is dropped if either input is nodata or non-finite, if its reference value is
    below ``min_reference``, if it lies outside ``aoi_mask``, or, when a quality raster is
    given, if its quality value is nodata or at least ``max_quality`` (lower is better).
    Pass ``None`` to disable a threshold.
    """
    product = np.asarray(product, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    arrays = {"reference": reference}
    if quality is not None:
        arrays["quality"] = np.asarray(quality, dtype=np.float64)
    if aoi_mask is not None:
        arrays["aoi_mask"] = np.asarray(aoi_mask, dtype=bool)
    for name, arr in arrays.items():
        if arr.shape != product.shape:
            raise ValidationError(f"Shape of {name} {arr.shape} does not match product {product.shape}")

    mask = ~_invalid(product, product_nodata) & ~_invalid(reference, reference_nodata)
    if min_reference is not None:
        mask &= np.where(np.isfinite(reference), reference, -np.inf) >= min_reference
    if quality is not None:
        q = arrays["quality"]
        mask &= ~_invalid(q, quality_nodata)
        if max_quality is not None:
            mask &= np.where(np.isfinite(q), q, np.inf) < max_quality
    if aoi_mask is not None:
        mask &= arrays["aoi_mask"]
    return mask


def compute_metrics(product: np.ndarray, reference: np.ndarray, tolerance: float = 0.30) -> ValidationMetrics:
    """Compute overall agreement statistics for already-paired, already-filtered values."""
    p = np.asarray(product, dtype=np.float64).ravel()
    r = np.asarray(reference, dtype=np.float64).ravel()
    if p.shape != r.shape:
        raise ValidationError(f"Product ({p.size}) and reference ({r.size}) have different lengths")
    if p.size < 2:
        raise ValidationError(f"At least 2 valid pairs are needed, got {p.size}")

    diff = p - r
    rmse = float(np.sqrt(np.mean(diff**2)))
    mean_ref = float(np.mean(r))
    if np.std(p) == 0 or np.std(r) == 0:
        r2 = float("nan")
    else:
        r2 = float(np.corrcoef(p, r)[0, 1] ** 2)
    ref_var = float(np.var(r))
    if ref_var == 0:
        slope = intercept = float("nan")
    else:
        slope = float(np.mean((r - mean_ref) * (p - np.mean(p))) / ref_var)
        intercept = float(np.mean(p) - slope * mean_ref)
    # Small epsilon so that a difference of exactly tolerance * reference counts as within.
    within = np.abs(diff) <= tolerance * np.abs(r) + 1e-9

    return ValidationMetrics(
        n=int(p.size),
        mean_product=float(np.mean(p)),
        mean_reference=mean_ref,
        bias=float(np.mean(diff)),
        rmse=rmse,
        rrmse=rmse / mean_ref if mean_ref != 0 else float("nan"),
        mae=float(np.mean(np.abs(diff))),
        r2=r2,
        slope=slope,
        intercept=intercept,
        baseline_rmse=float(np.sqrt(ref_var)),
        tolerance=float(tolerance),
        frac_within_tolerance=float(np.mean(within)),
    )


def binned_stats(product: np.ndarray, reference: np.ndarray, bin_width: float = 10.0) -> list[BinStats]:
    """Bias and RMSE per reference-value bin of width ``bin_width``; empty bins are omitted."""
    if not bin_width or bin_width <= 0:
        raise ValidationError(f"Bin width must be positive, got {bin_width}")
    p = np.asarray(product, dtype=np.float64).ravel()
    r = np.asarray(reference, dtype=np.float64).ravel()
    if p.shape != r.shape:
        raise ValidationError(f"Product ({p.size}) and reference ({r.size}) have different lengths")

    idx = np.floor(r / bin_width).astype(np.int64)
    result = []
    for k in np.unique(idx):
        sel = idx == k
        diff = p[sel] - r[sel]
        result.append(
            BinStats(
                lower=float(k * bin_width),
                upper=float((k + 1) * bin_width),
                n=int(sel.sum()),
                bias=float(np.mean(diff)),
                rmse=float(np.sqrt(np.mean(diff**2))),
            )
        )
    return result


def write_pairs_csv(
    path: Path | str,
    *,
    x: np.ndarray,
    y: np.ndarray,
    product: np.ndarray,
    reference: np.ndarray,
    quality: np.ndarray | None = None,
) -> None:
    """Write paired cell values (cell-centre coordinates in the product CRS) to CSV."""
    header = ["x", "y", "product", "reference", "difference"]
    columns = [x, y, product, reference, np.asarray(product) - np.asarray(reference)]
    if quality is not None:
        header.append("quality")
        columns.append(quality)
    with Path(path).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for row in zip(*(np.asarray(c, dtype=np.float64).ravel() for c in columns), strict=True):
            writer.writerow([repr(float(v)) for v in row])


def format_summary(metrics: ValidationMetrics, bins: list[BinStats], unit: str = "m") -> str:
    """Human-readable summary of overall and per-bin statistics."""
    m = metrics
    lines = [
        f"Valid pairs (n)        : {m.n}",
        f"Mean product           : {m.mean_product:.3f} {unit}",
        f"Mean reference         : {m.mean_reference:.3f} {unit}",
        f"Bias (product - ref)   : {m.bias:.3f} {unit}",
        f"RMSE                   : {m.rmse:.3f} {unit}",
        f"Relative RMSE          : {m.rrmse:.1%}",
        f"MAE                    : {m.mae:.3f} {unit}",
        f"R² (squared Pearson)   : {m.r2:.3f}",
        f"Slope (product ~ ref)  : {m.slope:.3f}",
        f"Intercept              : {m.intercept:.3f} {unit}",
        f"Baseline RMSE          : {m.baseline_rmse:.3f} {unit}  (constant map = mean reference)",
        f"Within ±{m.tolerance:.0%} of reference : {m.frac_within_tolerance:.1%}",
        "",
        f"Per reference bin [{unit}]:",
        f"{'bin':>15} {'n':>8} {'bias':>9} {'rmse':>9}",
    ]
    for b in bins:
        lines.append(f"{f'{b.lower:g}-{b.upper:g}':>15} {b.n:>8d} {b.bias:>9.3f} {b.rmse:>9.3f}")
    return "\n".join(lines)


def block_average(
    arrays,
    mask: np.ndarray,
    block: int,
    min_valid_fraction: float = 0.5,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Average each array over non-overlapping ``block`` x ``block`` windows, using only cells where ``mask`` is True.

    Partial windows at the right and bottom edges are padded with invalid cells. A window is kept when at
    least ``min_valid_fraction`` of its ``block**2`` cells (and at least one) are valid; dropped windows are NaN.
    Returns (averaged arrays, keep mask, valid-cell count per window), all of shape ceil(H/block) x ceil(W/block).
    """
    if not isinstance(block, (int, np.integer)) or block < 1:
        raise ValidationError(f"Block size must be a positive integer, got {block}")
    if not 0.0 <= min_valid_fraction <= 1.0:
        raise ValidationError(f"Minimum valid fraction must be between 0 and 1, got {min_valid_fraction}")
    mask = np.asarray(mask, dtype=bool)
    arrays = [np.asarray(a, dtype=np.float64) for a in arrays]
    for a in arrays:
        if a.shape != mask.shape:
            raise ValidationError(f"Shape of array {a.shape} does not match mask {mask.shape}")

    h, w = mask.shape
    bh, bw = -(-h // block), -(-w // block)
    pad = ((0, bh * block - h), (0, bw * block - w))

    def window_sum(x: np.ndarray) -> np.ndarray:
        return np.pad(x, pad).reshape(bh, block, bw, block).sum(axis=(1, 3))

    count = window_sum(mask.astype(np.int64))
    keep = count >= max(1.0, min_valid_fraction * block * block - 1e-9)
    averaged = []
    for a in arrays:
        total = window_sum(np.where(mask, a, 0.0))
        with np.errstate(invalid="ignore", divide="ignore"):
            averaged.append(np.where(keep, total / count, np.nan))
    return averaged, keep, count


def format_quality_sweep(rows: list[tuple[float, ValidationMetrics | None]], total: int, unit: str = "m") -> str:
    """Table of metrics per quality threshold; ``total`` is the number of pairs before any quality cut."""
    lines = [
        f"Quality threshold sensitivity ({total} pairs before the quality cut):",
        f"{'quality <':>10} {'n':>8} {'kept':>6} {'bias':>9} {'rmse':>9} {'rrmse':>7} {'r2':>6} {'slope':>6} {'within':>7}",
    ]
    for t, m in rows:
        if m is None:
            lines.append(f"{t:>10g}   too few pairs")
            continue
        lines.append(
            f"{t:>10g} {m.n:>8d} {m.n / total:>6.0%} {m.bias:>9.3f} {m.rmse:>9.3f} "
            f"{m.rrmse:>7.1%} {m.r2:>6.3f} {m.slope:>6.2f} {m.frac_within_tolerance:>7.1%}"
        )
    lines.append(f"(bias and rmse in {unit}; 'within' = share within ±tolerance of reference)")
    return "\n".join(lines)
