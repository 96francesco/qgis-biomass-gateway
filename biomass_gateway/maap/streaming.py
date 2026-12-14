"""
Stream MAAP rasters (BIOMASS COGs) to QGIS via GDAL /vsicurl/.

L2A/L2B rasters are geocoded. L1A/L1B/L1C rasters are in radar geometry with GCPs:
QGIS warps them on the fly, which places them approximately (the Warp tool is accurate).

Independent of the dock widget: the validation tool reuses it.
Authentication is handled by MAAPAuthManager, which passes the access token to GDAL.
"""
from __future__ import annotations

import math

from qgis.core import (
    QgsColorRampShader,
    QgsContrastEnhancement,
    QgsProject,
    QgsRasterLayer,
    QgsSingleBandGrayRenderer,
    QgsSingleBandPseudoColorRenderer,
    QgsStyle,
)

from ..core.exceptions import MaapError
from ..core.logger import get_logger, log_qgis_info
from ..core.memory import layer_resampling_guard
from ..reader.loader import apply_sar_false_color_styling
from .client import STACItem

logger = get_logger("maap.streaming")

# continuous biophysical rasters get a colour ramp; everything else (backscatter,
# quality layers) keeps a grey stretch
RAMP_ASSET_MARKERS = ("_fh_", "_agb_")
DEFAULT_RAMP_NAME = "Viridis"


def vsicurl_uri(href: str) -> str:
    """GDAL URI for an HTTP(S) asset href."""
    return f"/vsicurl/{href}"


def uses_color_ramp(asset_key: str) -> bool:
    """True for continuous biophysical assets (forest height, AGB)."""
    key = f"_{asset_key.lower()}_"
    return any(marker in key for marker in RAMP_ASSET_MARKERS)


def stream_stac_asset(
        item: STACItem,
        asset_key: str,
        project: QgsProject | None = None,
) -> QgsRasterLayer:
    """Open a raster asset of a STAC item over /vsicurl/ and add it to the project.

    Raises:
        MaapError: if the asset is missing or not a raster, or GDAL cannot
            open it (e.g. no token or no access).
    """
    asset = item.assets.get(asset_key)
    if asset is None or not asset.href:
        raise MaapError(f"Asset '{asset_key}' not found in product {item.id}.")
    if not asset.is_geotiff_data:
        raise MaapError(f"Asset '{asset_key}' of product {item.id} is not a GeoTIFF raster.")

    layer = QgsRasterLayer(vsicurl_uri(asset.href), f"{item.id} [{asset_key}]", "gdal")
    if not layer.isValid():
        detail = layer.error().summary() if layer.error() else ""
        raise MaapError(
            f"Could not open '{asset_key}' of {item.id} from MAAP. "
            "Check that a valid MAAP token is set in Settings and that your account "
            f"can access {item.collection}." + (f"\nGDAL: {detail}" if detail else "")
        )

    apply_streamed_styling(layer, item, asset_key)

    (project or QgsProject.instance()).addMapLayer(layer)
    log_qgis_info(f"Streamed {asset_key} of {item.id} from MAAP.")
    logger.info("Streamed %s of %s", asset_key, item.id)
    return layer


def apply_streamed_styling(layer: QgsRasterLayer, item: STACItem, asset_key: str) -> None:
    """Pick a rendering per asset, consistent with local product loading
    """
    is_phase = "phase" in asset_key.lower()

    if uses_color_ramp(asset_key):
        apply_continuous_ramp(layer)
    elif not item.is_geocoded and not is_phase:
        # L1 amplitude: nearest-neighbour SAR pixels, HH/HV/VV false colour if polarimetric
        layer_resampling_guard(layer)
        if layer.bandCount() >= 3:
            apply_sar_false_color_styling(layer, red_band=1, green_band=2,
                                          blue_band=4 if layer.bandCount() >= 4 else 3)
        else:
            apply_gray(layer)
    elif is_phase:
        # phase in radians: fixed -pi..pi grey scale on band 1 (HH)
        layer_resampling_guard(layer)
        apply_gray(layer, value_range=(-math.pi, math.pi))
    else:
        # quality, GN backscatter: grey stretch on band 1
        apply_gray(layer)


def apply_gray(
        layer: QgsRasterLayer,
        band: int = 1,
        value_range: tuple[float, float] | None = None,
) -> None:
    """Single-band grey rendering. QGIS opens multi-band rasters as RGB by default,
    so the renderer is set explicitly. Without value_range, QGIS's default stretch is used
    (no clamp at 0, unlike apply_sar_gray_styling).
    """
    provider = layer.dataProvider()
    if provider is None:
        return
    renderer = QgsSingleBandGrayRenderer(provider, band)
    layer.setRenderer(renderer)

    if value_range is None:
        layer.setDefaultContrastEnhancement()
    else:
        ce = QgsContrastEnhancement(provider.dataType(band))
        ce.setContrastEnhancementAlgorithm(
            QgsContrastEnhancement.ContrastEnhancementAlgorithm.StretchToMinimumMaximum, True
        )
        ce.setMinimumValue(value_range[0])
        ce.setMaximumValue(value_range[1])
        renderer.setContrastEnhancement(ce)
    layer.triggerRepaint()


def apply_continuous_ramp(
        layer: QgsRasterLayer,
        band: int = 1,
        ramp_name: str = DEFAULT_RAMP_NAME,
) -> None:
    """Pseudocolour rendering with a 2%-98% cumulative cut, for continuous rasters (FH, AGB)."""
    provider = layer.dataProvider()
    ramp = QgsStyle.defaultStyle().colorRamp(ramp_name)
    if provider is None or ramp is None:
        layer.setDefaultContrastEnhancement()
        return

    try:
        # sampled cut: on a COG, GDAL serves it from overviews (a few HTTP range reads)
        min_val, max_val = provider.cumulativeCut(band, 0.02, 0.98, layer.extent(), 250000)
    except Exception as err:
        logger.debug("Cumulative cut failed for %s: %s", layer.name(), err)
        min_val = max_val = None

    if min_val is None or max_val is None or not float(min_val) < float(max_val):
        layer.setDefaultContrastEnhancement()
        return

    renderer = QgsSingleBandPseudoColorRenderer(provider, band)
    renderer.setClassificationMin(float(min_val))
    renderer.setClassificationMax(float(max_val))
    renderer.createShader(
        ramp,
        QgsColorRampShader.Type.Interpolated,
        QgsColorRampShader.ClassificationMode.Continuous,
        5,
    )
    layer.setRenderer(renderer)
    layer.triggerRepaint()
