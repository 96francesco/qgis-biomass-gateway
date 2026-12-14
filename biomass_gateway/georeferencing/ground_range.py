"""
Ground-range support for geolocation-array warping (L1B DGM products).

The LUT latitude/longitude grids are sampled on a slant-range time axis. In slant-range
products (L1A SCS) image columns are linear in slant-range time, so a constant
PIXEL_OFFSET/PIXEL_STEP places the grid. In ground-range products (projection
"Ground Range") columns are evenly spaced on the ground, and slant time relates to ground
range non-linearly. These helpers map each LUT column to its true image column with the
annotation's ground-to-slant polynomial, and resample the grids onto evenly spaced image
columns, which GDAL's geolocation arrays require.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from ..core.logger import get_logger

logger = get_logger("georeferencing.ground_range")

GROUND_RANGE_PROJECTION = "ground range"


@dataclass(frozen=True)
class GroundRangeConversion:
    """Ground range [m] -> slant range time [s] polynomial, and the image column spacing.

    slant_time(g) = sum(coefficients[k] * (g - gr0)**k), column = (g - gr0) / pixel_spacing
    (gr0 is the ground range of the first image column)
    """
    coefficients: tuple[float, ...]
    gr0: float
    pixel_spacing: float

    def slant_time(self, ground_range: np.ndarray) -> np.ndarray:
        g = np.asarray(ground_range, dtype=np.float64) - self.gr0
        return np.polynomial.polynomial.polyval(g, self.coefficients)

    def columns_for_slant_times(self, slant_times: np.ndarray, iterations: int = 20) -> np.ndarray:
        """Image column of each slant time (Newton inversion of the monotonic polynomial)."""
        t = np.asarray(slant_times, dtype=np.float64)
        deriv = np.polynomial.polynomial.polyder(self.coefficients)
        g = (t - self.coefficients[0]) / self.coefficients[1] + self.gr0  # linear first guess
        for _ in range(iterations):
            step = (self.slant_time(g) - t) / np.polynomial.polynomial.polyval(g - self.gr0, deriv)
            g = g - step
            if np.all(np.abs(step) < 1e-6):
                break
        return (g - self.gr0) / self.pixel_spacing


def parse_ground_range_conversion(annotation_root: ET.Element) -> GroundRangeConversion | None:
    """Ground-to-slant conversion of a ground-range product, or None for slant-range products.

    If several conversions are given (along azimuth), the one nearest the scene centre is used.
    """
    sar_image = annotation_root.find("sarImage")
    if sar_image is None:
        return None
    projection = (sar_image.findtext("projection") or "").strip().lower()
    if projection != GROUND_RANGE_PROJECTION:
        return None

    spacing_text = sar_image.findtext("rangePixelSpacing")
    conversions = list(annotation_root.iter("coordinateConversion"))
    if not spacing_text or not conversions:
        raise ValueError("Ground-range product without rangePixelSpacing or coordinateConversion")

    chosen = conversions[0]
    if len(conversions) > 1:
        centre = _scene_centre_time(sar_image)
        if centre is not None:
            chosen = min(conversions, key=lambda c: abs((_parse_time(c.findtext("azimuthTime")) or centre) - centre))
        logger.info("%d coordinate conversions in annotation; using the one nearest the scene centre",
                    len(conversions))

    coeff_text = chosen.findtext("groundToSlantCoefficients")
    if not coeff_text:
        raise ValueError("coordinateConversion without groundToSlantCoefficients")
    coefficients = tuple(float(v) for v in coeff_text.split())
    if len(coefficients) < 2 or coefficients[1] <= 0:
        raise ValueError(f"Invalid groundToSlantCoefficients: {coeff_text}")

    return GroundRangeConversion(
        coefficients=coefficients,
        gr0=float(chosen.findtext("gr0") or 0.0),
        pixel_spacing=float(spacing_text),
    )


def resample_grid_to_columns(
        grid: np.ndarray,
        lut_columns: np.ndarray,
        n_out: int | None = None,
) -> tuple[np.ndarray, float, float]:
    """Resample a (rows, lut_cols) grid onto evenly spaced image columns.

    Returns (resampled grid, pixel offset of its first column, pixel step).
    """
    lut_columns = np.asarray(lut_columns, dtype=np.float64)
    if np.any(np.diff(lut_columns) <= 0):
        raise ValueError("LUT columns must increase monotonically")
    n_out = n_out or lut_columns.size
    first, last = float(lut_columns[0]), float(lut_columns[-1])
    step = (last - first) / (n_out - 1)
    targets = first + step * np.arange(n_out)

    out = np.empty((grid.shape[0], n_out), dtype=np.float64)
    for row in range(grid.shape[0]):
        out[row] = np.interp(targets, lut_columns, grid[row])
    return out, first, step


def _scene_centre_time(sar_image: ET.Element) -> datetime | None:
    start = _parse_time(sar_image.findtext("firstLineAzimuthTime"))
    end = _parse_time(sar_image.findtext("lastLineAzimuthTime"))
    if start is None or end is None:
        return None
    return start + (end - start) / 2


def _parse_time(text: str | None) -> datetime | None:
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.strip().rstrip("Z"))
    except ValueError:
        return None
