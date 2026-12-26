"""
Map QGIS layer sources to local files.

Layers streamed from MAAP have a GDAL virtual-file source (e.g. /vsicurl/https://...).
Tools that read the whole raster from disk can't use them: they need the product downloaded.
"""
from __future__ import annotations

from pathlib import Path

REMOTE_PREFIXES = ("/vsi", "http://", "https://", "ftp://")

NEEDS_DOWNLOAD_MESSAGE = (
    "'{name}' is streamed from MAAP; this tool needs the product on disk. "
    "Download it from the MAAP tab (Download), then use the downloaded product folder or its files."
)


def is_remote_source(source: str) -> bool:
    """True for streamed or other non-local layer sources (GDAL /vsi... paths, URLs)
    """
    return source.strip().lower().startswith(REMOTE_PREFIXES)


def local_layer_path(source: str) -> Path | None:
    """Local file of a raster layer source, without QGIS's '|option' suffix; None if remote
    """
    if is_remote_source(source):
        return None
    return Path(source.split("|")[0]).resolve()
