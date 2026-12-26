"""
Unit tests for mapping layer sources to local files (streamed MAAP layers vs files on disk).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from biomass_gateway.core.sources import is_remote_source, local_layer_path


@pytest.mark.parametrize("source", [
    "/vsicurl/https://catalog.maap.eo.esa.int/data/x/measurement/a_i_abs.tiff",
    "/vsizip//tmp/product.zip/a.tiff",
    "https://example.com/a.tif",
    "  /VSICURL/https://example.com/a.tif",
])
def test_remote_sources(source: str) -> None:
    assert is_remote_source(source)
    assert local_layer_path(source) is None


def test_local_file(tmp_path: Path) -> None:
    tif = tmp_path / "a_i_abs.tiff"
    assert not is_remote_source(str(tif))
    assert local_layer_path(str(tif)) == tif.resolve()


def test_local_file_strips_qgis_suffix(tmp_path: Path) -> None:
    tif = tmp_path / "mosaic.vrt"
    assert local_layer_path(f"{tif}|layername=mosaic") == tif.resolve()
