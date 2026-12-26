"""
Raster layer inputs of the processing algorithms.
"""
from __future__ import annotations

from pathlib import Path

from qgis.core import QgsProcessingException, QgsRasterLayer

from ...core.sources import NEEDS_DOWNLOAD_MESSAGE, local_layer_path


def layer_file(layer: QgsRasterLayer) -> Path:
    """Local file of a raster layer.

    Raises:
        QgsProcessingException: for a layer streamed from MAAP, which tools that read
            the whole raster from disk can't use.
    """
    path = local_layer_path(layer.source())
    if path is None:
        raise QgsProcessingException(NEEDS_DOWNLOAD_MESSAGE.format(name=layer.name()))
    return path
