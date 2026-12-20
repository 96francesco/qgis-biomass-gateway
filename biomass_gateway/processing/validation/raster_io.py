"""
GDAL I/O for validation: read the product grid, warp other rasters onto it,
rasterize an area of interest and write result rasters.

Sources may be any GDAL-readable path or URI, including /vsicurl/ layers streamed from MAAP.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from osgeo import gdal, ogr, osr

from ...core.exceptions import ValidationError

# Resampling choices exposed to users, mapped to GDAL warp algorithm names.
RESAMPLING_METHODS: dict[str, str] = {
    "mean": "average",
    "median": "med",
    "max": "max",
    "q3": "q3",
}


@dataclass(frozen=True)
class Grid:
    """Raster grid definition: geotransform, size and CRS (WKT)."""

    geotransform: tuple[float, float, float, float, float, float]
    width: int
    height: int
    wkt: str

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """(xmin, ymin, xmax, ymax), assuming a north-up grid."""
        x0, dx, _, y0, _, dy = self.geotransform
        x1 = x0 + dx * self.width
        y1 = y0 + dy * self.height
        return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))

    def coarsen(self, block: int) -> Grid:
        """Grid of ``block`` x ``block`` windows of this grid; partial edge windows count as cells."""
        if block == 1:
            return self
        x0, dx, rx, y0, ry, dy = self.geotransform
        return Grid(
            (x0, dx * block, rx * block, y0, ry * block, dy * block),
            width=-(-self.width // block),
            height=-(-self.height // block),
            wkt=self.wkt,
        )


def cell_centres(geotransform, rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map-coordinate centres of the given (row, col) cells."""
    x0, dx, rx, y0, ry, dy = geotransform
    c = np.asarray(cols, dtype=np.float64) + 0.5
    r = np.asarray(rows, dtype=np.float64) + 0.5
    return x0 + c * dx + r * rx, y0 + c * ry + r * dy


def _open(source: str) -> gdal.Dataset:
    ds = gdal.Open(str(source), gdal.GA_ReadOnly)
    if ds is None:
        raise ValidationError(f"Cannot open raster: {source}")
    return ds


def read_band(source: str, band: int = 1) -> tuple[np.ndarray, float | None, Grid]:
    """Read one band as float64 together with its nodata value and grid."""
    ds = _open(source)
    if band < 1 or band > ds.RasterCount:
        raise ValidationError(f"Band {band} not found in {source} ({ds.RasterCount} bands)")
    rb = ds.GetRasterBand(band)
    gt = ds.GetGeoTransform()
    if gt[2] != 0 or gt[4] != 0:
        raise ValidationError(f"Rotated grids are not supported: {source}")
    grid = Grid(tuple(gt), ds.RasterXSize, ds.RasterYSize, ds.GetProjection())
    return rb.ReadAsArray().astype(np.float64), rb.GetNoDataValue(), grid


def band_descriptions(source: str) -> list[str]:
    ds = _open(source)
    return [ds.GetRasterBand(i).GetDescription() or f"Band {i}" for i in range(1, ds.RasterCount + 1)]


def warp_to_grid(source: str, grid: Grid, resampling: str = "average", band: int = 1) -> np.ndarray:
    """Warp one band of ``source`` onto ``grid``; cells without data are NaN."""
    src = _open(source)
    if band < 1 or band > src.RasterCount:
        raise ValidationError(f"Band {band} not found in {source} ({src.RasterCount} bands)")
    src_nodata = src.GetRasterBand(band).GetNoDataValue()
    if not src.GetProjection():
        raise ValidationError(f"Raster has no CRS: {source}")
    opts = gdal.WarpOptions(
        format="MEM",
        outputBounds=grid.bounds,
        width=grid.width,
        height=grid.height,
        dstSRS=grid.wkt,
        resampleAlg=resampling,
        srcBands=[band],
        srcNodata=src_nodata,
        dstNodata=float("nan"),
        outputType=gdal.GDT_Float64,
        multithread=True,
    )
    out = gdal.Warp("", src, options=opts)
    if out is None:
        raise ValidationError(f"Warping {source} onto the product grid failed: {gdal.GetLastErrorMsg()}")
    return out.GetRasterBand(1).ReadAsArray().astype(np.float64)


def rasterize_wkt(geometry_wkt: str, grid: Grid) -> np.ndarray:
    """Rasterize a (multi)polygon given in the grid's CRS into a boolean mask (all touched cells)."""
    geom = ogr.CreateGeometryFromWkt(geometry_wkt)
    if geom is None:
        raise ValidationError("Area of interest geometry is invalid")
    return _rasterize_geometry(geom, grid)


def write_raster(path: Path | str, array: np.ndarray, grid: Grid, nodata: float = -9999.0, description: str = "") -> None:
    """Write a single-band Float32 GeoTIFF on ``grid``; NaN cells become ``nodata``."""
    data = np.where(np.isfinite(array), array, nodata).astype(np.float32)
    drv = gdal.GetDriverByName("GTiff")
    ds = drv.Create(str(path), grid.width, grid.height, 1, gdal.GDT_Float32, options=["COMPRESS=DEFLATE", "TILED=YES"])
    if ds is None:
        raise ValidationError(f"Cannot create output raster: {path}")
    ds.SetGeoTransform(grid.geotransform)
    ds.SetProjection(grid.wkt)
    rb = ds.GetRasterBand(1)
    rb.SetNoDataValue(nodata)
    if description:
        rb.SetDescription(description)
    rb.WriteArray(data)
    ds.FlushCache()
    ds = None


def raster_crs_wkt(source: str) -> str:
    """CRS of a raster: its projection, or its GCP projection for radar-geometry rasters."""
    ds = _open(source)
    return ds.GetProjection() or ds.GetGCPProjection() or ""


def aoi_mask_for_raster(source: str, geometry_wkt: str) -> np.ndarray:
    """Boolean mask of the cells of ``source`` inside a polygon given in ``raster_crs_wkt(source)``.

    Georeferenced rasters are rasterized directly. Radar-geometry rasters that only carry GCPs
    (e.g. un-warped gamma0) get the polygon vertices mapped to pixel/line through a GCP
    thin-plate-spline transformer, then rasterized in pixel space.
    """
    ds = _open(source)
    width, height = ds.RasterXSize, ds.RasterYSize
    if ds.GetProjection() and ds.GetGeoTransform(can_return_null=True):
        gt = ds.GetGeoTransform()
        return rasterize_wkt(geometry_wkt, Grid(tuple(gt), width, height, ds.GetProjection()))
    if not ds.GetGCPCount():
        raise ValidationError(f"Raster has neither a geotransform nor GCPs: {source}")

    transformer = gdal.Transformer(ds, None, ["METHOD=GCP_TPS"])
    geom = ogr.CreateGeometryFromWkt(geometry_wkt)
    if geom is None:
        raise ValidationError("Area of interest geometry is invalid")
    geom.Segmentize(_segment_length(geom))  # densify so straight map edges stay accurate in pixel space

    def _to_pixel(g: ogr.Geometry) -> None:
        if g.GetGeometryCount():
            for i in range(g.GetGeometryCount()):
                _to_pixel(g.GetGeometryRef(i))
            return
        pts = [(g.GetX(i), g.GetY(i)) for i in range(g.GetPointCount())]
        out, ok = transformer.TransformPoints(1, pts)  # 1 = map -> pixel/line
        if not all(ok):
            raise ValidationError("Area of interest could not be mapped into radar geometry")
        for i, (px, py, *_rest) in enumerate(out):
            g.SetPoint_2D(i, px, py)

    _to_pixel(geom)
    pixel_grid = Grid((0.0, 1.0, 0.0, 0.0, 0.0, 1.0), width, height, "")
    return _rasterize_geometry(geom, pixel_grid)


def _segment_length(geom: ogr.Geometry) -> float:
    xmin, xmax, ymin, ymax = geom.GetEnvelope()
    return max(xmax - xmin, ymax - ymin) / 100.0 or 1.0


def _rasterize_geometry(geom: ogr.Geometry, grid: Grid) -> np.ndarray:
    vds = ogr.GetDriverByName("Memory").CreateDataSource("aoi")
    srs = None
    if grid.wkt:
        srs = osr.SpatialReference()
        srs.ImportFromWkt(grid.wkt)
    layer = vds.CreateLayer("aoi", srs, ogr.wkbUnknown)
    feat = ogr.Feature(layer.GetLayerDefn())
    feat.SetGeometry(geom)
    layer.CreateFeature(feat)

    mem = gdal.GetDriverByName("MEM").Create("", grid.width, grid.height, 1, gdal.GDT_Byte)
    mem.SetGeoTransform(grid.geotransform)
    if grid.wkt:
        mem.SetProjection(grid.wkt)
    gdal.RasterizeLayer(mem, [1], layer, burn_values=[1], options=["ALL_TOUCHED=TRUE"])
    return mem.GetRasterBand(1).ReadAsArray().astype(bool)
