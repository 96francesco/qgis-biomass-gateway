"""
Unit tests for MAAP streaming (QGIS layer classes are mocked).
"""
from __future__ import annotations

import json
import math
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
    with patch.object(streaming, "apply_gray") as gray:
        layer = stream_stac_asset(fh_item, "enclosure_i_quality_tiff", project=MagicMock())

    layer_cls.ramp.assert_not_called()
    gray.assert_called_once_with(layer)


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


@pytest.fixture
def styling():
    """Patch the SAR styling helpers used for L1 layers."""
    with patch.object(streaming, "apply_sar_false_color_styling") as false_color, \
            patch.object(streaming, "layer_resampling_guard") as guard:
        yield false_color, guard


def test_l1_amplitude_streams_as_false_color(sample_stac_feature: dict, layer_cls: MagicMock, styling) -> None:
    false_color, guard = styling
    layer_cls.return_value.bandCount.return_value = 4
    l1b = STACItem.from_geojson_feature(sample_stac_feature)

    layer = stream_stac_asset(l1b, "enclosure_tiff", project=MagicMock())

    guard.assert_called_once_with(layer)
    false_color.assert_called_once_with(layer, red_band=1, green_band=2, blue_band=4)
    layer_cls.ramp.assert_not_called()


def test_l1_phase_uses_grey_stretch(sample_stac_feature: dict, layer_cls: MagicMock, styling) -> None:
    false_color, _ = styling
    feature = {**sample_stac_feature, "collection": "BiomassLevel1a"}
    feature["assets"] = {"enclosure_i_phase_tiff": {**sample_stac_feature["assets"]["enclosure_tiff"]}}
    l1a = STACItem.from_geojson_feature(feature)

    with patch.object(streaming, "apply_gray") as gray:
        layer = stream_stac_asset(l1a, "enclosure_i_phase_tiff", project=MagicMock())

    false_color.assert_not_called()
    gray.assert_called_once_with(layer, value_range=(-math.pi, math.pi))


def test_apply_gray_sets_single_band_renderer() -> None:
    layer = MagicMock()
    with patch.object(streaming, "QgsSingleBandGrayRenderer") as renderer_cls:
        streaming.apply_gray(layer)

    renderer_cls.assert_called_once_with(layer.dataProvider(), 1)
    layer.setRenderer.assert_called_once_with(renderer_cls.return_value)
