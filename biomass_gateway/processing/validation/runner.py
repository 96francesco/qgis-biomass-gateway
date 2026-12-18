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
    compute_metrics,
    format_quality_sweep,
    format_summary,
    quality_sweep,
    valid_pair_mask,
    write_pairs_csv,
)

Progress = Callable[[float, str], None]


def _noop(_fraction: float, _message: str) -> None:
    pass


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

    aoi = None
    if aoi_wkt:
        progress(0.6, "Rasterizing area of interest...")
        aoi = raster_io.rasterize_wkt(aoi_wkt, grid)

    progress(0.65, "Filtering cells and computing statistics...")
    mask = valid_pair_mask(
        product,
        reference,
        product_nodata=product_nodata,
        quality=quality,
        quality_nodata=quality_nodata,
        max_quality=config.max_quality if quality is not None else None,
        min_reference=config.min_reference,
        aoi_mask=aoi,
    )
    n_valid = int(mask.sum())
    if n_valid < 2:
        raise ValidationError(
            f"Only {n_valid} valid cell pair(s) after filtering. Check that the rasters overlap and relax "
            "the minimum reference value or quality threshold."
        )
    p, r = product[mask], reference[mask]
    metrics = compute_metrics(p, r, tolerance=config.tolerance)
    bins = binned_stats(p, r, bin_width=config.bin_width)
    summary = format_summary(metrics, bins, unit=config.unit)

    sweep: list[tuple[float, ValidationMetrics | None]] = []
    if quality is not None and config.quality_sweep:
        progress(0.7, "Computing quality threshold sensitivity...")
        # Same filters as above except the quality cut (quality nodata is still dropped).
        base = valid_pair_mask(
            product,
            reference,
            product_nodata=product_nodata,
            quality=quality,
            quality_nodata=quality_nodata,
            max_quality=None,
            min_reference=config.min_reference,
            aoi_mask=aoi,
        )
        sweep = quality_sweep(product[base], reference[base], quality[base], config.quality_sweep, config.tolerance)
        summary += "\n\n" + format_quality_sweep(sweep, total=int(base.sum()), unit=config.unit)

    if diff_path:
        progress(0.75, "Writing difference raster...")
        diff = np.where(mask, product - reference, np.nan)
        raster_io.write_raster(diff_path, diff, grid, description=f"product - reference [{config.unit}]")
    if csv_path:
        progress(0.85, "Writing paired values CSV...")
        rows, cols = np.nonzero(mask)
        x, y = raster_io.cell_centres(grid.geotransform, rows, cols)
        write_pairs_csv(csv_path, x=x, y=y, product=p, reference=r, quality=quality[mask] if quality is not None else None)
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
        results[name] = range_bin_stats(data, n_bins, mask=mask, nodata=nodata)
    if csv_path:
        write_range_bins_csv(csv_path, results)
    progress(1.0, "Gamma0 stability report complete.")
    return results


def format_gamma_summary(results: dict[str, RangeStability]) -> str:
    lines = [f"{'band':>8} {'mean [dB]':>10} {'flatness [dB]':>14} {'std of bin means [dB]':>22}"]
    for name, res in results.items():
        lines.append(f"{name:>8} {res.mean_db:>10.2f} {res.flatness_db:>14.2f} {res.bin_mean_std_db:>22.2f}")
    return "\n".join(lines)
