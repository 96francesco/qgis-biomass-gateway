"""
Stream geocoded MAAP rasters (BIOMASS L2A/L2B) to QGIS via GDAL /vsicurl/.

Independent of the dock widget: the validation tool reuses it.
Authentication is handled by MAAPAuthManager, which passes the access token to GDAL.
"""
from __future__ import annotations

from qgis.core import (
    QgsColorRampShader,
    QgsProject,
    QgsRasterLayer,
    QgsSingleBandPseudoColorRenderer,
    QgsStyle,
)

from ..core.exceptions import MaapError
from ..core.logger import get_logger, log_qgis_info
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
        MaapError: if the item is not geocoded, the asset is missing or not a
            raster, or GDAL cannot open it (e.g. no token or no access).
    """
    if not item.is_streamable:
        raise MaapError(
            f"{item.collection} products are not geocoded and cannot be streamed; "
            "they need to be downloaded and warped."
        )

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

    if uses_color_ramp(asset_key):
        apply_continuous_ramp(layer)
    else:
        layer.setDefaultContrastEnhancement()

    (project or QgsProject.instance()).addMapLayer(layer)
    log_qgis_info(f"Streamed {asset_key} of {item.id} from MAAP.")
    logger.info("Streamed %s of %s", asset_key, item.id)
    return layer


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
