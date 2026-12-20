"""Tests for the pure grid helpers of the validation raster I/O."""

from __future__ import annotations

import numpy as np
import pytest

from biomass_gateway.processing.validation.raster_io import Grid, cell_centres


def test_bounds_of_north_up_grid() -> None:
    grid = Grid((10.0, 0.5, 0.0, 2.0, 0.0, -0.25), width=4, height=8, wkt="")
    assert grid.bounds == (10.0, 0.0, 12.0, 2.0)


def test_cell_centres() -> None:
    gt = (10.0, 0.5, 0.0, 2.0, 0.0, -0.25)
    x, y = cell_centres(gt, rows=np.array([0, 7]), cols=np.array([0, 3]))
    assert x.tolist() == pytest.approx([10.25, 11.75])
    assert y.tolist() == pytest.approx([1.875, 0.125])


def test_coarsen_grid() -> None:
    grid = Grid((10.0, 0.5, 0.0, 2.0, 0.0, -0.25), width=5, height=8, wkt="X")
    c = grid.coarsen(2)
    assert c.geotransform == (10.0, 1.0, 0.0, 2.0, 0.0, -0.5)
    assert (c.width, c.height, c.wkt) == (3, 4, "X")  # partial edge column kept
    assert grid.coarsen(1) == grid
