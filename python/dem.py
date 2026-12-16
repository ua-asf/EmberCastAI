# downloads elevation for a lon lat box from the free copernicus 30 m tiles on amazon s3 and cuts
# them to the box as dem.tiff. tiles are 1 degree and cached in tmp/dem. nearby fires share them.
# used for every training pair in (create_dataset) and every gui prediction in (wkt_processing).
import math
import os
import threading
import urllib.error
import urllib.request

from osgeo import gdal

from downloads import check_download, record_download

COP30_URL = ("https://copernicus-dem-30m.s3.amazonaws.com/"
             "Copernicus_DSM_COG_10_{tile}_DEM/Copernicus_DSM_COG_10_{tile}_DEM.tif")
TILE_DIR = os.path.join("tmp", "dem")
_locks = {}  # one lock per tile so fires run in threads and share tiles


def fetch_tile(name: str) -> str | None:
    """cached 1 degree tile path; None if there is no tile (sea)."""
    os.makedirs(TILE_DIR, exist_ok=True)
    path = os.path.join(TILE_DIR, f"cop30_{name}.tif")
    with _locks.setdefault(name, threading.Lock()):
        if os.path.exists(path):
            return path
        check_download(64 * 1024 ** 2, f"DEM tile {name}")  # tiles are usually about 20 to 60 MB
        try:
            with urllib.request.urlopen(COP30_URL.format(tile=name), timeout=120) as r:
                data = r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):  # S3s answer for a missing key
                return None
            raise
        with open(path + ".part", "wb") as f:
            f.write(data)
        record_download(len(data))
        os.replace(path + ".part", path)
        return path


def download_dem_from_bounds(lat_min, lat_max, lon_min, lon_max, output_dir):
    """write output_dir/dem.tiff (Copernicus 30 m, Int16 m, sea = 0)."""
    print(f"DEM for lat({lat_min:.4f}, {lat_max:.4f}), lon({lon_min:.4f}, {lon_max:.4f})")
    tiles = []
    for lat in range(math.floor(lat_min), math.floor(lat_max) + 1):
        for lon in range(math.floor(lon_min), math.floor(lon_max) + 1):
            # tile names look something like N64_00_W148_00 which is its south west corner
            name = f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}_00_{'E' if lon >= 0 else 'W'}{abs(lon):03d}_00"
            path = fetch_tile(name)
            if path:
                tiles.append(path)
            else:
                print(f"  no DEM tile {name} (sea), filled with 0 m")
    if not tiles:
        raise RuntimeError("no Copernicus DEM tiles cover this area")
    os.makedirs(output_dir, exist_ok=True)
    out = os.path.join(output_dir, "dem.tiff")
    vrt = gdal.BuildVRT("", tiles, VRTNodata=0) # ensures our tiles are not copied
    gdal.Translate(out, vrt, projWin=[lon_min, lat_max, lon_max, lat_min],
                   outputType=gdal.GDT_Int16, creationOptions=["COMPRESS=DEFLATE"])
    return out
