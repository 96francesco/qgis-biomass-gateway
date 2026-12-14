"""
Unit tests for MAAP streaming (QGIS layer classes are mocked).
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from biomass_gateway.core.exceptions import MaapError
from biomass_gateway.maap import streaming
from biomass_gateway.maap.client import STACItem
from biomass_gateway.maap.streaming import stream_stac_asset, uses_color_ramp, vsicurl_uri

DATA_DIR = Path(__file__).parent / "data"


def _load_item(name: str) -> STACItem:
    return STACItem.from_geojson_feature(json.loads((DATA_DIR / name).read_text(encoding="utf-8")))


@pytest.fixture
def fh_item() -> STACItem:
    return _load_item("l2a_fh_item.json")


@pytest.fixture
def layer_cls():
    """Mock QgsRasterLayer class returning a valid layer by default."""
    cls = MagicMock()
    cls.return_value.isValid.return_value = True
    with patch.object(streaming, "QgsRasterLayer", cls), patch.object(streaming, "apply_continuous_ramp") as ramp:
        cls.ramp = ramp
        yield cls


def test_vsicurl_uri() -> None:
    assert vsicurl_uri("https://host/a.tiff") == "/vsicurl/https://host/a.tiff"


@pytest.mark.parametrize(
    ("asset_key", "expected"),
    [
        ("enclosure_i_fh_tiff", True),
        ("enclosure_i_agb_tiff", True),
        ("enclosure_i_quality_tiff", False),
        ("enclosure_tiff", False),
    ],
)
def test_uses_color_ramp(asset_key: str, expected: bool) -> None:
    assert uses_color_ramp(asset_key) is expected


def test_stream_fh_adds_layer_with_ramp(fh_item: STACItem, layer_cls: MagicMock) -> None:
    project = MagicMock()
    layer = stream_stac_asset(fh_item, "enclosure_i_fh_tiff", project=project)

    uri, name, provider = layer_cls.call_args.args
    assert uri == "/vsicurl/" + fh_item.assets["enclosure_i_fh_tiff"].href
    assert name == f"{fh_item.id} [enclosure_i_fh_tiff]"
    assert provider == "gdal"
    layer_cls.ramp.assert_called_once_with(layer)
    project.addMapLayer.assert_called_once_with(layer)


def test_stream_quality_uses_grey_stretch(fh_item: STACItem, layer_cls: MagicMock) -> None:
    layer = stream_stac_asset(fh_item, "enclosure_i_quality_tiff", project=MagicMock())

    layer_cls.ramp.assert_not_called()
    layer.setDefaultContrastEnhancement.assert_called_once()


def test_invalid_layer_raises_and_is_not_added(fh_item: STACItem, layer_cls: MagicMock) -> None:
    layer_cls.return_value.isValid.return_value = False
    layer_cls.return_value.error.return_value.summary.return_value = "HTTP response code: 401"
    project = MagicMock()

    with pytest.raises(MaapError, match="401"):
        stream_stac_asset(fh_item, "enclosure_i_fh_tiff", project=project)
    project.addMapLayer.assert_not_called()


def test_missing_asset_raises(fh_item: STACItem, layer_cls: MagicMock) -> None:
    with pytest.raises(MaapError, match="not found"):
        stream_stac_asset(fh_item, "enclosure_i_agb_tiff", project=MagicMock())
    layer_cls.assert_not_called()


def test_non_raster_asset_raises(fh_item: STACItem, layer_cls: MagicMock) -> None:
    with pytest.raises(MaapError, match="not a GeoTIFF"):
        stream_stac_asset(fh_item, "enclosure_nc", project=MagicMock())
    layer_cls.assert_not_called()


def test_l1_item_is_rejected(sample_stac_feature: dict, layer_cls: MagicMock) -> None:
    l1b = STACItem.from_geojson_feature(sample_stac_feature)
    with pytest.raises(MaapError, match="not geocoded"):
        stream_stac_asset(l1b, "enclosure_tiff", project=MagicMock())
    layer_cls.assert_not_called()
