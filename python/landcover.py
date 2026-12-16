# fetches esa worldcover land cover at 10m onto a fire pairs 20m grid as landcover.tif. layers.py turns
# the classes into the models fuel channels. run for training pairs by
# create_dataset --add-landcover and for every gui prediction by wkt_processing.
from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor

# WorldCover 2021, public 3x3 degree only the needed blocks are read.
TILE_URL = ("/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
            "ESA_WorldCover_10m_2021_v200_{name}_Map.tif")
FILE_NAME = "landcover.tif"

# WorldCover classes grouped into the models channels. 0 = no data.
FUEL_GROUPS = {
    "lc_tree": [10],
    "lc_shrub": [20],
    "lc_grass": [30, 40],            # grassland, cropland
    "lc_wet_tundra": [90, 95, 100],  # wetland, mangrove, moss and lichen
    "lc_nonburn": [50, 60, 70, 80],  # built, bare, snow and ice, water
}

_missing: set[str] = set()  # tiles that don't exist like ocean 


def fetch_onto_grid(grid_tiff: str, out_path: str) -> bool:
    """write WorldCover classes on grid_tiff's grid (uint8, 0 = no data); False if no tile covers it."""
    from osgeo import gdal, osr
    # read the remote files directly without listing their folders and retry flaky connections
    gdal.SetConfigOption("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
    gdal.SetConfigOption("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif")
    gdal.SetConfigOption("GDAL_HTTP_MAX_RETRY", "4")
    gdal.SetConfigOption("GDAL_HTTP_RETRY_DELAY", "2")
    grid = gdal.Open(grid_tiff)
    gt, w, h = grid.GetGeoTransform(), grid.RasterXSize, grid.RasterYSize
    bounds = (gt[0], gt[3] + gt[5] * h, gt[0] + gt[1] * w, gt[3])  # west, south, east, north
    # grid corners to lon/lat, to find the tiles.
    src = osr.SpatialReference(wkt=grid.GetProjection())
    dst = osr.SpatialReference()
    dst.ImportFromEPSG(4326)
    for s in (src, dst):
        s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    tr = osr.CoordinateTransformation(src, dst)
    ll = [tr.TransformPoint(x, y)[:2] for x in bounds[::2] for y in bounds[1::2]]
    west, east = min(p[0] for p in ll) - 0.01, max(p[0] for p in ll) + 0.01
    south, north = min(p[1] for p in ll) - 0.01, max(p[1] for p in ll) + 0.01
    sources = []
    for lat in range(math.floor(south / 3) * 3, math.floor(north / 3) * 3 + 1, 3):
        for lon in range(math.floor(west / 3) * 3, math.floor(east / 3) * 3 + 1, 3):
            # tiles are named by their south west corner here
            name = (f"N{lat:02d}" if lat >= 0 else f"S{-lat:02d}") + (f"E{lon:03d}" if lon >= 0 else f"W{-lon:03d}")
            if name in _missing:
                continue
            try:
                with gdal.ExceptionMgr(useExceptions=True):
                    gdal.Open(TILE_URL.format(name=name))  # fails if there is no tile (ocean)
                sources.append(TILE_URL.format(name=name))
            except RuntimeError:
                _missing.add(name)
    if not sources:
        return False
    with gdal.ExceptionMgr(useExceptions=True):
        gdal.Warp(out_path + ".part", sources, format="GTiff", dstSRS=grid.GetProjection(),
                  outputBounds=bounds, width=w, height=h, resampleAlg="mode",  # most common class
                  outputType=gdal.GDT_Byte, srcNodata=0, dstNodata=0,
                  creationOptions=["COMPRESS=LZW", "TILED=YES"])
    os.replace(out_path + ".part", out_path)
    return True


def add_landcover(data_dir: str = "finalized_dataset", workers: int = 4) -> int:
    """fetch landcover.tif for every built pair lacking one; returns how many pairs have it."""
    folders = sorted(os.path.join(data_dir, d) for d in os.listdir(data_dir)
                     if d.startswith("data_point_") and os.path.isfile(os.path.join(data_dir, d, "before.tiff")))
    todo = [f for f in folders if not os.path.isfile(os.path.join(f, FILE_NAME))]
    have = len(folders) - len(todo)
    print(f"Land cover: {have} pairs already have it, fetching {len(todo)}")
    made = failed = 0
    with ThreadPoolExecutor(workers) as pool:
        futs = [pool.submit(fetch_onto_grid, os.path.join(f, "before.tiff"), os.path.join(f, FILE_NAME))
                for f in todo]
        for folder, fut in zip(todo, futs):
            try:
                ok = fut.result()
            except Exception as e:  # network errors are common, a rerun retries
                ok = False
                print(f"  {os.path.basename(folder)}: {str(e).splitlines()[0][:120]}")
            made += ok
            failed += not ok
    print(f"Land cover: {made} fetched, {have} already there, {failed} failed (re-run to retry)")
    return made + have
