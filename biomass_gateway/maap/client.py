"""
ESA MAAP STAC API client for BIOMASS mission catalog discovery.
Handles queries to the STAC catalog.
"""
from __future__ import annotations

import json
import urllib.request
import urllib.parse

from typing import Any
from dataclasses import dataclass, field

from ..core.logger import get_logger

logger = get_logger("stac_client")

# base endpoints of the ESA MAAP STAC catalogue
MAAP_CATALOGUE_URL = "https://catalog.maap.eo.esa.int/catalogue"
MAAP_STAC_SEARCH_URL = f"{MAAP_CATALOGUE_URL}/search"

# STAC properties used as search filters (their allowed values come from /queryables)
PRODUCT_TYPE_PROPERTY = "product:type"
CYCLE_PROPERTY = "eofeos:major_cycle_id"

REQUEST_HEADERS = {
    "Accept": "application/geo+json, application/json",
    "User-Agent": "QGIS-Biomass-Gateway",
}

# define BIOMASS data collections
BIOMASS_COLLECTIONS = (
    "BiomassLevel1a",
    "BiomassLevel1b",
    "BiomassLevel1c",
    "BiomassLevel2a",
    "BiomassLevel2b",
)


# geocoded collections (map grid with geotransform). L1A/L1B/L1C rasters are in slant or
# ground range and carry GCPs instead: they stream too, but are placed approximately
# (QGIS warps them on the fly from the GCPs); the Warp tool gives accurate placement
GEOCODED_COLLECTIONS = frozenset({"BiomassLevel2a", "BiomassLevel2b"})


# Specification-driven measurement raster keys mapped by BIOMASS collection
COLLECTION_PRIMARY_MEASUREMENT_KEYS: dict[str, tuple[str, ...]] = {
    "BiomassLevel1a": ("enclosure_i_abs_tiff", "enclosure_i_phase_tiff"),
    "BiomassLevel1b": ("enclosure_tiff",),
    "BiomassLevel1c": ("enclosure_i_abs_tiff", "enclosure_i_phase_tiff"),
    "BiomassLevel2a": ("enclosure_tiff", "enclosure_i_fh_tiff", "enclosure_i_fd_tiff"),
    "BiomassLevel2b": ("enclosure_tiff", "enclosure_i_agb_tiff"),
}


@dataclass(frozen=True)
class STACAsset:
    name: str
    href: str
    media_type: str = ""
    roles: tuple[str, ...] = field(default_factory=tuple)
    title: str = ""
    file_size: int | None = None


    @classmethod
    def from_dict(cls, name: str, data: dict[str, Any]) -> STACAsset:
        """Parse STAC asset JSON into a typed STACAsset dataclass
        """
        return cls(
            name=name,
            href=data.get("href", ""),
            media_type=data.get("type", ""),
            roles=tuple(data.get("roles", [])),
            title=data.get("title", ""),
            file_size=data.get("file:size"),
        )

    @property
    def is_geotiff_data(self) -> bool:
        """True for TIFF rasters with a data role (excludes quicklooks and previews)
        """
        is_tiff = "tiff" in self.media_type.lower() or self.href.lower().endswith((".tif", ".tiff"))
        has_data_role = "data" in self.roles or not self.roles
        return is_tiff and has_data_role and "overview" not in self.roles


@dataclass(frozen=True)
class DownloadFile:
    """One product file to download, and its path relative to the local product folder
    """
    asset: STACAsset
    relative_path: str


@dataclass(frozen=True)
class STACItem:
    id: str
    collection: str
    bbox: tuple[float, float, float, float]
    geometry: dict[str, Any]
    properties: dict[str, Any]
    assets: dict[str, STACAsset]


    @classmethod
    def from_geojson_feature(cls, feat: dict[str, Any]) -> STACItem:
        """Construct a STACItem instance from a GeoJSON dict
        """
        # Parse assets dictionary
        raw_assets = feat.get("assets", {})
        parsed_assets = {
            key: STACAsset.from_dict(key, val)
            for key, val in raw_assets.items()
            if isinstance(val, dict)
        }

        raw_bbox = feat.get("bbox", [-180.0, -90.0, 180.0, 90.0])
        bbox_tuple = (
            float(raw_bbox[0]),
            float(raw_bbox[1]),
            float(raw_bbox[2]),
            float(raw_bbox[3]),
        )

        return cls(
            id=feat.get("id", ""),
            collection=feat.get("collection", ""),
            bbox=bbox_tuple,
            geometry=feat.get("geometry", {}),
            properties=feat.get("properties", {}),
            assets=parsed_assets,
        )


    @property
    def sensing_start(self) -> str:
        """Acquisition start datetime
        """
        return (
                self.properties.get("start_datetime")
                or self.properties.get("datetime")
                or "Unknown"
        )


    @property
    def product_type(self) -> str:
        """Product type code (e.g. 'BIO_S2_DGM__1S')
        """
        return self.properties.get("product:type") or self.collection


    @property
    def polarizations(self) -> list[str]:
        """Biomass polarization channels
        """
        pols = self.properties.get("sar:polarizations", [])
        if isinstance(pols, list):
            return pols
        return [str(pols)] if pols else []


    @property
    def orbit(self) -> int | None:
        """Satellite orbit number
        """
        orbit = self.properties.get("sat:absolute_orbit")
        return int(orbit) if orbit is not None else None


    @property
    def cycle(self) -> str:
        """Major cycle identifier (e.g. '4'), or '' if unknown
        """
        return str(self.properties.get(CYCLE_PROPERTY) or "")


    @property
    def frame(self) -> str:
        """Orbit grid code (e.g. 'WRS-11-155'), or '' if unknown
        """
        return str(self.properties.get("grid:code") or "")


    @property
    def quicklook_url(self) -> str | None:
        """Public browse JPEG overview URL, or None if unavailable."""
        asset = self.assets.get("quicklook_jpg") or self.assets.get("thumbnail")
        return asset.href if asset else None


    @property
    def is_geocoded(self) -> bool:
        """True if rasters are on a map grid; False if placed from GCPs (L1, approximate)
        """
        return self.collection in GEOCODED_COLLECTIONS


    def raster_assets(self) -> list[STACAsset]:
        """GeoTIFF data assets (e.g. forest height, quality layer), primary measurement first.

        Selected by media type and role rather than by key, since a collection
        mixes product types with different keys (e.g. L2A FH and GN).
        """
        rasters = [asset for asset in self.assets.values() if asset.href and asset.is_geotiff_data]
        primary = COLLECTION_PRIMARY_MEASUREMENT_KEYS.get(self.collection, ())

        def sort_key(asset: STACAsset) -> tuple[int, str]:
            rank = primary.index(asset.name) if asset.name in primary else len(primary)
            return rank, asset.name

        return sorted(rasters, key=sort_key)


    def download_plan(self) -> list[DownloadFile]:
        """Product files to download, each with its path inside the product folder.

        MAAP serves product files under .../<id>/<id>/<sub/path>; keeping <sub/path>
        locally reproduces the layout read_biomass_product expects (annotation/,
        measurement/, ...). Assets outside it (zipped product, catalogue metadata,
        public quicklooks) are not part of the product folder and are skipped.
        """
        marker = f"/{self.id}/{self.id}/"
        plan = []
        for asset in self.assets.values():
            path = urllib.parse.unquote(urllib.parse.urlparse(asset.href).path)
            if marker not in path:
                continue
            relative = path.split(marker, 1)[1]
            if _is_safe_relative_path(relative):
                plan.append(DownloadFile(asset=asset, relative_path=relative))
            else:
                logger.warning("Skipping asset %s with unsafe path %r", asset.name, relative)
        return sorted(plan, key=lambda f: f.relative_path)


    @property
    def measurement_tiff_url(self) -> str | None:
        """Resolve primary measurement GeoTIFF URL for GDAL /vsicurl/ streaming.
        Uses deterministic mapping based on BIOMASS mission product specification.
        """
        # 1. Deterministic lookup via collection-specific keys
        keys = COLLECTION_PRIMARY_MEASUREMENT_KEYS.get(self.collection, ())
        for key in keys:
            asset = self.assets.get(key)
            if asset and asset.href:
                return asset.href

        # 2. General fallback for any other BIOMASS measurement TIFF
        for asset in self.assets.values():
            is_measurement = "/measurement/" in asset.href.lower() or "data" in asset.roles
            is_tiff = "tiff" in asset.media_type.lower() or asset.href.lower().endswith((".tif", ".tiff"))
            if is_measurement and is_tiff:
                return asset.href

        return None

def _is_safe_relative_path(relative: str) -> bool:
    """Reject paths that could escape the product folder (catalogue data is external input)
    """
    parts = relative.split("/")
    return bool(relative) and not relative.startswith("/") and all(
        part not in ("", ".", "..") and ":" not in part and "\\" not in part for part in parts
    )


def download_size(plan: list[DownloadFile]) -> tuple[int, bool]:
    """Total bytes of a download plan, and whether every file size is known
    """
    sizes = [f.asset.file_size for f in plan]
    return sum(size or 0 for size in sizes), all(size is not None for size in sizes)


def build_search_params(
        collections: tuple[str, ...] | list[str],
        bbox: tuple[float, float, float, float] | list[float] | None = None,
        datetime_range: str | None = None,
        limit: int = 20,
        start_record: int = 1,
        product_type: str | None = None,
        cycle: str | None = None,
        frame: int | None = None,
) -> dict[str, str | int]:
    """Query parameters of a catalogue search; filters left as None (or frame 0) are omitted.

    The MAAP catalogue takes the product type and frame as plain parameters (the frame as
    a bare number: 155, not F155), but the cycle only as a CQL2 filter.
    """
    params: dict[str, str | int] = {
        "collections": ",".join(collections),
        "limit": limit,
        "startRecord": start_record,
    }

    if bbox is not None and len(bbox) == 4:
        params["bbox"] = f"{bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]}"

    if datetime_range:
        params["datetime"] = datetime_range.strip()

    if product_type:
        params["productType"] = product_type

    if frame:
        params["frame"] = int(frame)

    if cycle:
        escaped = str(cycle).replace("'", "''")
        params["filter"] = f"\"{CYCLE_PROPERTY}\"='{escaped}'"
        params["filter-lang"] = "cql2-text"

    return params


def _sort_values(values: list[str]) -> list[str]:
    """Numbers in numeric order (cycles '2' before '10'), then any text values
    """
    return sorted(values, key=lambda v: (0, int(v), "") if v.isdigit() else (1, 0, v))


def parse_queryables(data: Any) -> dict[str, list[str]]:
    """Allowed values of the filter properties from a /queryables response.

    Returns {property: sorted values} for the product type and cycle; a property
    without an enum (or a malformed response) gives an empty list.
    """
    properties = data.get("properties") if isinstance(data, dict) else None
    if not isinstance(properties, dict):
        properties = {}

    result: dict[str, list[str]] = {}
    for name in (PRODUCT_TYPE_PROPERTY, CYCLE_PROPERTY):
        spec = properties.get(name)
        enum = spec.get("enum") if isinstance(spec, dict) else None
        values = [str(v) for v in enum if v is not None and str(v)] if isinstance(enum, list) else []
        result[name] = _sort_values(list(dict.fromkeys(values)))
    return result


@dataclass(frozen=True)
class STACSearchResult:
    """Encapsulate a paginated STAC search response
    """

    items: tuple[STACItem, ...]
    number_matched: int
    number_returned: int
    next_start_record: int | None = None


class MAAPSTACClient:
    """STAC client for querying ESA MAAP catalog
    """

    def __init__(
            self,
            base_url: str = MAAP_STAC_SEARCH_URL,
            timeout: int = 20,
            catalogue_url: str = MAAP_CATALOGUE_URL,
    ) -> None:
        self.base_url = base_url
        self.timeout = timeout
        self.catalogue_url = catalogue_url.rstrip("/")


    def _get_json(self, url: str) -> Any:
        """GET a URL and parse its JSON body
        """
        req = urllib.request.Request(url, headers=REQUEST_HEADERS, method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))


    def queryables(self, collection: str) -> dict[str, list[str]]:
        """Allowed product types and cycles of a collection, from its /queryables endpoint.

        Raises on network or JSON errors; the caller decides how to degrade.
        """
        quoted = urllib.parse.quote(collection, safe="")
        data = self._get_json(f"{self.catalogue_url}/collections/{quoted}/queryables")
        return parse_queryables(data)


    def search(
            self,
            collections: tuple[str, ...] | list[str] = BIOMASS_COLLECTIONS,
            bbox: tuple[float, float, float, float] | list[float] | None = None,
            datetime_range: str | None = None,
            limit: int = 20,
            start_record: int = 1,
            product_type: str | None = None,
            cycle: str | None = None,
            frame: int | None = None,
    ) -> STACSearchResult:
        """Query the ESA MAAP STAC search endpoint.

        product_type, cycle and frame are filtered by the catalogue, so the match
        count and pagination reflect them.
        """
        params = build_search_params(
            collections,
            bbox=bbox,
            datetime_range=datetime_range,
            limit=limit,
            start_record=start_record,
            product_type=product_type,
            cycle=cycle,
            frame=frame,
        )
        full_url = f"{self.base_url}?{urllib.parse.urlencode(params)}"
        logger.debug(f"Executing STAC query: {full_url}")

        data = self._get_json(full_url)

        # convert GeoJSON features into STACItem instances
        raw_features = data.get("features", [])
        items = tuple(
            STACItem.from_geojson_feature(feat)
            for feat in raw_features
            if isinstance(feat, dict)
        )

        # Extract next_start_record from pagination links (if available)
        next_start_record: int | None = None
        for link in data.get("links", []):
            if link.get("rel") == "next" and "href" in link:
                parsed_href = urllib.parse.urlparse(link["href"])
                query_dict = urllib.parse.parse_qs(parsed_href.query)
                if "startRecord" in query_dict:
                    try:
                        next_start_record = int(query_dict["startRecord"][0])
                    except (ValueError, IndexError):
                        pass
                break

        return STACSearchResult(
            items=items,
            number_matched=int(data.get("numberMatched", len(items))),
            number_returned=int(data.get("numberReturned", len(items))),
            next_start_record=next_start_record,
        )