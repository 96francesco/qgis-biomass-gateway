"""
End-to-end validation runs: read inputs, bring them onto one grid, filter, compute
statistics and write outputs. QGIS-free; the Processing algorithms only wrap these.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ...core.exceptions import ValidationError
from . import plot, raster_io
from .gamma_stability import RangeStability, range_bin_stats, write_range_bins_csv
from .metrics import (
    BinStats,
    ValidationMetrics,
    binned_stats,
    block_average,
    compute_metrics,
    format_quality_sweep,
    format_summary,
    valid_pair_mask,
    write_pairs_csv,
)

Progress = Callable[[float, str], None]


def _noop(_fraction: float, _message: str) -> None:
    pass


def _same_data(a: np.ndarray, a_nodata: float | None, b: np.ndarray, b_nodata: float | None) -> bool:
    """True if both rasters hold the same values, with nodata (either convention) treated as NaN."""
    if a.shape != b.shape:
        return False
    a = np.where(a == a_nodata, np.nan, a) if a_nodata is not None else a
    b = np.where(b == b_nodata, np.nan, b) if b_nodata is not None else b
    return bool(np.array_equal(a, b, equal_nan=True))


@dataclass(frozen=True)
class ValidationConfig:
    """Forest-height defaults; change them for other variables (e.g. AGB in t/ha)."""

    resampling: str = "mean"
    """Key of raster_io.RESAMPLING_METHODS used to aggregate the reference onto the product grid."""
    min_reference: float | None = 10.0
    max_quality: float | None = 20.0
    tolerance: float = 0.30
    bin_width: float = 10.0
    product_band: int = 1
    reference_band: int = 1
    quality_band: int = 1
    unit: str = "m"
    quality_sweep: tuple[float, ...] = (10.0, 20.0, 50.0, 100.0)
    """Maximum-quality thresholds for the sensitivity table (only used with a quality raster)."""
    block_size: int = 1
    """Average product and reference over block_size x block_size product cells before comparing (1 = off).
    For the ~93 m L2A FH grid, 2 gives ~185 m (~3.4 ha) cells, close to the 4 ha product definition."""
    min_valid_fraction: float = 0.5
    """With block_size > 1: keep a block only if at least this share of its cells passed the filters."""


@dataclass(frozen=True)
class ValidationResult:
    metrics: ValidationMetrics
    bins: list[BinStats]
    summary: str
    plot_written: bool
    quality_sweep: list[tuple[float, ValidationMetrics | None]] = field(default_factory=list)


def run_validation(
    product_source: str,
    reference_source: str,
    *,
    quality_source: str | None = None,
    aoi_wkt: str | None = None,
    config: ValidationConfig | None = None,
    diff_path: Path | str | None = None,
    csv_path: Path | str | None = None,
    summary_path: Path | str | None = None,
    plot_path: Path | str | None = None,
    progress: Progress = _noop,
) -> ValidationResult:
    """Validate a product raster against a reference raster on the product grid.

    ``aoi_wkt`` must be in the product CRS.
    """
    config = config or ValidationConfig()
    if not isinstance(config.block_size, int) or config.block_size < 1:
        raise ValidationError(f"Block size must be a positive integer, got {config.block_size}")
    if config.resampling not in raster_io.RESAMPLING_METHODS:
        raise ValidationError(
            f"Unknown resampling '{config.resampling}', expected one of {list(raster_io.RESAMPLING_METHODS)}"
        )

    progress(0.05, "Reading product raster...")
    product, product_nodata, grid = raster_io.read_band(product_source, config.product_band)

    progress(0.15, f"Aggregating reference onto the product grid ({config.resampling})...")
    reference = raster_io.warp_to_grid(
        reference_source, grid, raster_io.RESAMPLING_METHODS[config.resampling], config.reference_band
    )

    quality = None
    quality_nodata = None
    if quality_source:
        progress(0.55, "Reading quality raster...")
        q, quality_nodata, qgrid = raster_io.read_band(quality_source, config.quality_band)
        quality = q if qgrid == grid else raster_io.warp_to_grid(quality_source, grid, "near", config.quality_band)
        if qgrid != grid:
            quality_nodata = None  # warp output marks nodata as NaN
        if _same_data(product, product_nodata, quality, quality_nodata):
            raise ValidationError(
                "The product and quality rasters contain identical data. Check that you selected the right layers "
                "(e.g. a forest height mosaic or clip built from the quality files by mistake)."
            )

    aoi = None
    if aoi_wkt:
        progress(0.6, "Rasterizing area of interest...")
        aoi = raster_io.rasterize_wkt(aoi_wkt, grid)

    progress(0.65, "Filtering cells and computing statistics...")
    filters = dict(
        product_nodata=product_nodata,
        quality=quality,
        quality_nodata=quality_nodata,
        min_reference=config.min_reference,
        aoi_mask=aoi,
    )
    out_grid = grid.coarsen(config.block_size)

    def paired(cell_mask: np.ndarray):
        """Product, reference, quality (or None) and kept mask on out_grid, for cells passing cell_mask."""
        arrays = [product, reference] if quality is None else [product, reference, quality]
        if config.block_size == 1:
            values, keep = arrays, cell_mask
        else:
            values, keep, _ = block_average(arrays, cell_mask, config.block_size, config.min_valid_fraction)
        selected = [a[keep] for a in values]
        return selected[0], selected[1], selected[2] if quality is not None else None, keep

    mask = valid_pair_mask(
        product, reference, max_quality=config.max_quality if quality is not None else None, **filters
    )
    p, r, q, keep = paired(mask)
    n_valid = int(p.size)
    if n_valid < 2:
        raise ValidationError(
            f"Only {n_valid} valid cell pair(s) after filtering. Check that the rasters overlap and relax "
            "the minimum reference value, quality threshold or minimum valid fraction."
        )
    metrics = compute_metrics(p, r, tolerance=config.tolerance)
    bins = binned_stats(p, r, bin_width=config.bin_width)
    summary = format_summary(metrics, bins, unit=config.unit)
    if config.block_size > 1:
        b = config.block_size
        summary = (
            f"Block averaging        : {b}×{b} product cells (blocks with at least "
            f"{config.min_valid_fraction:.0%} valid cells)\n" + summary
        )

    sweep: list[tuple[float, ValidationMetrics | None]] = []
    if quality is not None and config.quality_sweep:
        progress(0.7, "Computing quality threshold sensitivity...")
        # Same filters as above except the quality cut (quality nodata is still dropped). The cut is applied
        # per cell, before any block averaging.
        base = valid_pair_mask(product, reference, max_quality=None, **filters)
        total = int(paired(base)[0].size)
        for t in config.quality_sweep:
            sp, sr, _sq, _ = paired(base & (np.where(np.isfinite(quality), quality, np.inf) < t))
            sweep.append((float(t), compute_metrics(sp, sr, config.tolerance) if sp.size >= 2 else None))
        summary += "\n\n" + format_quality_sweep(sweep, total=total, unit=config.unit)

    if diff_path:
        progress(0.75, "Writing difference raster...")
        diff = np.full(keep.shape, np.nan)
        diff[keep] = p - r
        raster_io.write_raster(diff_path, diff, out_grid, description=f"product - reference [{config.unit}]")
    if csv_path:
        progress(0.85, "Writing paired values CSV...")
        rows, cols = np.nonzero(keep)
        x, y = raster_io.cell_centres(out_grid.geotransform, rows, cols)
        write_pairs_csv(csv_path, x=x, y=y, product=p, reference=r, quality=q)
    if summary_path:
        Path(summary_path).write_text(summary + "\n")
    plot_written = False
    if plot_path:
        progress(0.92, "Drawing scatter plot...")
        plot_written = plot.scatter_plot(plot_path, p, r, metrics, unit=config.unit)

    progress(1.0, "Validation complete.")
    return ValidationResult(
        metrics=metrics, bins=bins, summary=summary, plot_written=plot_written, quality_sweep=sweep
    )


def run_gamma_stability(
    gamma0_source: str,
    aoi_wkt: str | None = None,
    *,
    n_bins: int = 20,
    csv_path: Path | str | None = None,
    min_bin_fraction: float = 0.5,
    progress: Progress = _noop,
) -> dict[str, RangeStability]:
    """Per-band gamma0 (dB) statistics in range bins. ``aoi_wkt`` must be in ``raster_crs_wkt`` of the source."""
    mask = None
    if aoi_wkt:
        progress(0.05, "Mapping area of interest onto the raster...")
        mask = raster_io.aoi_mask_for_raster(gamma0_source, aoi_wkt)

    names = raster_io.band_descriptions(gamma0_source)
    results: dict[str, RangeStability] = {}
    for i, name in enumerate(names, start=1):
        progress(0.1 + 0.8 * (i - 1) / len(names), f"Range statistics for {name}...")
        data, nodata, _grid = raster_io.read_band(gamma0_source, i)
        results[name] = range_bin_stats(data, n_bins, mask=mask, nodata=nodata, min_bin_fraction=min_bin_fraction)
    if csv_path:
        write_range_bins_csv(csv_path, results)
    progress(1.0, "Gamma0 stability report complete.")
    return results


def format_gamma_summary(results: dict[str, RangeStability]) -> str:
    lines = [f"{'band':>8} {'mean [dB]':>10} {'flatness [dB]':>14} {'std of bin means [dB]':>22} {'bins used':>10}"]
    for name, res in results.items():
        used = f"{res.n_bins_used}/{len(res.bins)}"
        lines.append(
            f"{name:>8} {res.mean_db:>10.2f} {res.flatness_db:>14.2f} {res.bin_mean_std_db:>22.2f} {used:>10}"
        )
    lines.append("(flatness and std use only bins with enough pixels; the CSV lists all bins)")
    return "\n".join(lines)
