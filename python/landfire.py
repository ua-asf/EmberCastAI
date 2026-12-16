"""landfire cover for a pairs 20 m grid as fuels.tif. landfire fuel models and canopy are used in alaska and the lower
48 and ESA WorldCover is mapped onto the same fuel groups where landfire has no data 
(like in canada). This is done because yukon data is important to making the alaska predictions good. 
layers.py turns it into the 'fuels' channels. (this all looks looks messy and will change with future iterations)

landfire comes from its product service (LFPS) which clips an area on request.
it is fetched in 1 degree cells per release and kept in tmp/landfire/ so nearby fires share
downloads. each pair uses the newest release from before its fires year because a later release
already shows the fires own burn scar which messes with the training. the gui uses the newest release.

fuels.tif bands (uint8):
    1 fuel group, 1 to 7 (FUEL_FAMILIES order). 0 = no data like always
    2 canopy cover, %
    3 canopy base height in decimeters (LANDFIREs defacto unit) capped at 255
    4 source: 1 for LANDFIRE, 2 for WorldCover, 0 for no idea whats there

LFPS needs an email address with every request. make sure to set LANDFIRE_EMAIL in .env.

    python3 landfire.py --check try every release in alaska and the lower 48 once first
"""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

FILE_NAME = "fuels.tif"
API = "https://lfps.usgs.gov/api/job/"
CACHE = "tmp/landfire"
AVAILABLE = os.path.join(CACHE, "available.json")  # written by --check
CELL_DEG = 1.0  # about 50 x 110 km in alaska 

# FBFM40 (Scott and Burgan 40 fuel models) are grouped into their 7 families.
FUEL_FAMILIES = {
    "fb_grass": range(101, 110),              # GR1-GR9
    "fb_grass_shrub": range(121, 125),        # GS1-GS4
    "fb_shrub": range(141, 150),              # SH1-SH9
    "fb_timber_understory": range(161, 166),  # TU1-TU5
    "fb_timber_litter": range(181, 190),      # TL1-TL9
    "fb_slash": range(201, 205),              # SB1-SB4
    "fb_nonburn": range(91, 100),             # NB1-NB9
}
FAMILY_OF = np.zeros(256 * 4, np.uint8)  # FBFM40 code to family number (1 to 7)
for _i, _codes in enumerate(FUEL_FAMILIES.values(), 1):
    FAMILY_OF[list(_codes)] = _i
# WorldCover class to the nearest family and for canada we use an approximation because WorldCover has no fuel models
WORLDCOVER_FAMILY = np.zeros(256, np.uint8)
for _codes, _fam in (([10], "fb_timber_litter"), ([20], "fb_shrub"), ([30, 40], "fb_grass"),
                     ([90, 95, 100], "fb_grass_shrub"), ([50, 60, 70, 80], "fb_nonburn")):
    WORLDCOVER_FAMILY[_codes] = list(FUEL_FAMILIES).index(_fam) + 1

# releases tried with oldest listed first each names its year and its three products.
RELEASES = [{"year": y, "products": [f"LF{y}_FBFM40", f"LF{y}_CC", f"LF{y}_CBH"]}
            for y in (2016, 2023, 2024)]  
# small test areas for --check
CHECK_AREAS = {"alaska": (-147.80, 64.80, -147.75, 64.83), "conus": (-120.60, 39.30, -120.55, 39.33)}
WORLDCOVER_YEAR = 2021  # WorldCover is only used for fires after its map so no burn scar leaks in


class LandfireError(Exception):
    pass


def _email() -> str:
    email = os.environ.get("LANDFIRE_EMAIL", "").strip()
    if not email:
        raise LandfireError("set LANDFIRE_EMAIL in .env (LANDFIRE's download service requires an email address)")
    return email


def _get(path: str, params: dict, timeout=60) -> dict:
    import requests
    for i in range(4):
        try:
            r = requests.get(API + path, params=params, timeout=timeout,
                             headers={"User-Agent": "EmberCast (wildfire spread research)"})
            if r.status_code == 200:
                return r.json()
            why = f"HTTP {r.status_code}: {r.text[:200]}"
            if r.status_code < 500:
                break  # bad requests tend to not get any better  
        except (requests.RequestException, ValueError) as e:
            why = str(e)[:200]
        time.sleep(5 * 2 ** i)
    raise LandfireError(f"LFPS {path}: {why}")


def run_job(products: list[str], bbox, out_dir: str, max_wait_s: float = 3600) -> list[str]:
    """clip 'products' to bbox (west, south, east, north, degrees) and unzip the result into out_dir.

    returns the GeoTIFFs it holds.
    """
    import requests
    job = _get("submit", {"Email": _email(), "Layer_List": ";".join(products),
                          "Area_of_Interest": " ".join(f"{v:.5f}" for v in bbox)})
    job_id = job.get("jobId")
    if not job_id:
        raise LandfireError(f"LFPS refused the job: {json.dumps(job)[:300]}")
    t0, status = time.time(), {}
    while time.time() - t0 < max_wait_s:
        time.sleep(10)
        status = _get("status", {"JobId": job_id})
        state = str(status.get("status", ""))
        if "Succeeded" in state:
            break
        if "Failed" in state or "Cancel" in state:
            msgs = "; ".join(str(m.get("description", m)) if isinstance(m, dict) else str(m)
                             for m in status.get("messages", []))[-400:]
            raise LandfireError(f"LFPS job {job_id} {state}: {msgs}")
    else:
        raise LandfireError(f"LFPS job {job_id} not done after {max_wait_s:.0f} s")
    url = status.get("outputFile")
    if not url:
        raise LandfireError(f"LFPS job {job_id} finished without a file: {json.dumps(status)[:300]}")
    os.makedirs(out_dir, exist_ok=True)
    zpath = os.path.join(out_dir, "job.zip")
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(zpath, "wb") as f:
            shutil.copyfileobj(r.raw, f)
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():  # only the rasters; never write outside out_dir
            if name.lower().endswith((".tif", ".tiff")) and ".." not in name and not name.startswith("/"):
                with z.open(name) as src, open(os.path.join(out_dir, os.path.basename(name)), "wb") as dst:
                    shutil.copyfileobj(src, dst)
    os.remove(zpath)
    return sorted(os.path.join(out_dir, n) for n in os.listdir(out_dir) if n.lower().endswith((".tif", ".tiff")))


def _three_bands(tiffs: list[str], products: list[str], out_path: str):
    """the job's GeoTIFF(s) as one 3 band int16 file: FBFM40, CC, CBH."""
    from osgeo import gdal
    gdal.UseExceptions()
    sources = []  # (file, band) per product
    for prod in products:
        key = prod.split("_", 1)[1].upper()  # FBFM40, CC, CBH
        hit = None
        for t in tiffs:
            ds = gdal.Open(t)
            for b in range(1, ds.RasterCount + 1):
                desc = (ds.GetRasterBand(b).GetDescription() or "").upper()
                if desc.endswith(key) or desc.endswith("_" + key) or desc == prod.upper():
                    hit = (t, b)
            if hit is None and ds.RasterCount == 1 and os.path.basename(t).upper().find(key) >= 0:
                hit = (t, 1)
        sources.append(hit)
    if any(s is None for s in sources):
        # no names to go by. one file with a band per product in the order asked for
        ds = gdal.Open(tiffs[0])
        if len(tiffs) != 1 or ds.RasterCount != len(products):
            raise LandfireError(f"can't tell which band is which in {[os.path.basename(t) for t in tiffs]}")
        sources = [(tiffs[0], b) for b in range(1, len(products) + 1)]
    vrts = [gdal.BuildVRT("", [f], bandList=[b]) for f, b in sources]
    stacked = gdal.BuildVRT("", vrts, separate=True)
    gdal.Translate(out_path + ".part", stacked, format="GTiff", outputType=gdal.GDT_Int16,
                   creationOptions=["COMPRESS=LZW", "TILED=YES"])
    os.replace(out_path + ".part", out_path)


def _cell_name(lat0: float, lon0: float) -> str:
    return f"{'N' if lat0 >= 0 else 'S'}{abs(lat0):05.2f}_{'E' if lon0 >= 0 else 'W'}{abs(lon0):06.2f}"


# canada area south of 49 N roughly along the Great Lakes and St. Lawrence 
_CANADA_SOUTH_OF_49 = [
    (-95.15, 49.0), (-94.8, 48.7), (-93.0, 48.6), (-90.0, 48.1), (-88.4, 48.3), (-84.8, 46.9),
    (-84.1, 46.5), (-82.4, 45.3), (-82.5, 43.0), (-83.1, 42.3), (-82.4, 41.7), (-79.8, 42.5),
    (-79.0, 43.1), (-79.2, 43.5), (-76.4, 44.2), (-74.7, 45.0), (-71.5, 45.0), (-70.3, 45.9),
    (-69.2, 47.4), (-67.8, 47.1), (-67.8, 45.7), (-66.9, 44.8), (-66.0, 43.0), (-52.0, 43.0),
    (-52.0, 49.0),
]


def _in_canada(lon: float, lat: float) -> bool:
    """rough US/Canada test for points in North America outside Alaska."""
    from shapely.geometry import Point, Polygon
    return lat >= 49.0 or Polygon(_CANADA_SOUTH_OF_49).contains(Point(lon, lat))


def _us_region(lat: float, lon: float) -> str | None:
    """'alaska' or 'conus' for a point LANDFIRE maps, else None (canada, ocean beyond the boxes)."""
    if lat > 51 and (lon < -141 or (lon < -129.9 and 54.4 < lat < 60.0)):  # mainland and the panhandle
        return "alaska"
    if 24 < lat < 49.5 and -125 < lon < -66:
        return None if _in_canada(lon, lat) else "conus"
    return None


_cell_locks: dict = {}
_locks_guard = threading.Lock()


def cell_file(release: dict, lat0: float, lon0: float) -> str | None:
    """the cached 3 band file of one cell downloading it if needed"""
    with _locks_guard:  # two pairs needing the same cell at once download it once
        lock = _cell_locks.setdefault((release["year"], lat0, lon0), threading.Lock())
    with lock:
        return _cell_file(release, lat0, lon0)


def _cell_file(release: dict, lat0: float, lon0: float) -> str | None:
    folder = os.path.join(CACHE, str(release["year"]))
    path = os.path.join(folder, _cell_name(lat0, lon0) + ".tif")
    if os.path.isfile(path):
        return path
    if os.path.isfile(path + ".none"):
        return None
    probes = [(lat0 + dy * CELL_DEG, lon0 + dx * CELL_DEG) for dy in (0, 0.5, 1) for dx in (0, 0.5, 1)]
    if not any(_us_region(a, o) for a, o in probes):
        return None  # wholly in canada or the sea don't ask
    os.makedirs(folder, exist_ok=True)
    work = tempfile.mkdtemp(dir=folder)
    try:
        tiffs = run_job(release["products"], (lon0, lat0, lon0 + CELL_DEG, lat0 + CELL_DEG), work)
        if not tiffs:
            raise LandfireError("empty result")
        _three_bands(tiffs, release["products"], path)
    except LandfireError as e:
        # a cell that is mostly outside landfires area may come back as a failed job
        outside = _us_region(lat0 + CELL_DEG / 2, lon0 + CELL_DEG / 2) is None
        # "did not fall within AK, HI, CONUS or PRVI": the cell is in canada (e.g. british columbia east of
        # the panhandle, which the rough box in _us_region counts as alaska)
        if outside or any(w in str(e).lower() for w in ("outside", "does not intersect", "no data", "empty result",
                                                         "did not fall within")):
            open(path + ".none", "w").close()
            return None
        raise
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return path


def available() -> list[dict]:
    """releases that --check found working"""
    try:
        with open(AVAILABLE) as f:
            ok = json.load(f)
        return [r for r in RELEASES if str(r["year"]) in ok and any(ok[str(r["year"])].values())]
    except (OSError, ValueError):
        return RELEASES


def release_for(fire_year: int | None) -> dict | None:
    """the newest release mapping conditions before fire_year. None = the newest of all"""
    usable = [r for r in available() if fire_year is None or r["year"] < fire_year]
    return usable[-1] if usable else None


def _grid_bounds_ll(grid):
    from osgeo import osr
    gt, w, h = grid.GetGeoTransform(), grid.RasterXSize, grid.RasterYSize
    bounds = (gt[0], gt[3] + gt[5] * h, gt[0] + gt[1] * w, gt[3])
    src = osr.SpatialReference(wkt=grid.GetProjection())
    dst = osr.SpatialReference()
    dst.ImportFromEPSG(4326)
    for s in (src, dst):
        s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    tr = osr.CoordinateTransformation(src, dst)
    ll = [tr.TransformPoint(x, y)[:2] for x in bounds[::2] for y in bounds[1::2]]
    return bounds, (min(p[0] for p in ll), min(p[1] for p in ll), max(p[0] for p in ll), max(p[1] for p in ll))


def _landfire_on_grid(grid_tiff: str, release: dict) -> np.ndarray | None:
    """(3, H, W) int16 FBFM40, CC, CBH on the grid, -1 where there is none; None if no cell has data."""
    from osgeo import gdal
    gdal.UseExceptions()
    grid = gdal.Open(grid_tiff)
    bounds, (west, south, east, north) = _grid_bounds_ll(grid)
    cells = [(lat, lon)
             for lat in np.arange(math.floor(south / CELL_DEG) * CELL_DEG, north, CELL_DEG)
             for lon in np.arange(math.floor(west / CELL_DEG) * CELL_DEG, east, CELL_DEG)]
    files = [f for f in (cell_file(release, round(float(a), 2), round(float(o), 2)) for a, o in cells) if f]
    if not files:
        return None
    ds = gdal.Warp("", files, format="MEM", dstSRS=grid.GetProjection(), outputBounds=bounds,
                   width=grid.RasterXSize, height=grid.RasterYSize, resampleAlg="near",
                   outputType=gdal.GDT_Int16, srcNodata=-9999, dstNodata=-1)
    out = ds.ReadAsArray().astype(np.int16)
    out[out >= 32767] = -1  # some releases mark no data with 32767
    return out


def fuels_array(landfire: np.ndarray | None, worldcover: np.ndarray | None, fire_year: int | None) -> np.ndarray:
    """
    WorldCover only fills pixels landfire lacks
    """
    shape = (landfire.shape[1:] if landfire is not None else worldcover.shape)
    out = np.zeros((4, *shape), np.uint8)
    if landfire is not None:
        fam = FAMILY_OF[np.clip(landfire[0], 0, len(FAMILY_OF) - 1)]
        have = (landfire[0] > 0) & (fam > 0)
        out[0][have] = fam[have]
        out[1][have] = np.clip(landfire[1], 0, 100)[have]
        out[2][have] = np.clip(landfire[2], 0, 255)[have]
        out[3][have] = 1
    if worldcover is not None and (fire_year is None or fire_year > WORLDCOVER_YEAR):
        fill = (out[3] == 0) & (WORLDCOVER_FAMILY[worldcover] > 0)
        out[0][fill] = WORLDCOVER_FAMILY[worldcover][fill]
        out[3][fill] = 2  # canopy left at 0: WorldCover has none
    return out


def fetch_onto_grid(grid_tiff: str, out_path: str, fire_year: int | None, landcover_path: str) -> str:
    """write fuels.tif on grid_tiff's grid and returns what it used. something like 'LANDFIRE 2020 + WorldCover'."""
    import rasterio
    from landcover import fetch_onto_grid as worldcover_onto_grid
    release = release_for(fire_year)
    lf = _landfire_on_grid(grid_tiff, release) if release else None
    wc = None
    if lf is None or (lf[0] <= 0).any():  # some pixels need WorldCover
        if os.path.isfile(landcover_path) or worldcover_onto_grid(grid_tiff, landcover_path):
            with rasterio.open(landcover_path) as src:
                wc = src.read(1)
    if lf is None and wc is None:
        raise LandfireError("neither LANDFIRE nor WorldCover covers this area")
    bands = fuels_array(lf, wc, fire_year)
    with rasterio.open(grid_tiff) as g:
        prof = dict(driver="GTiff", height=g.height, width=g.width, count=4, dtype="uint8",
                    crs=g.crs, transform=g.transform, compress="lzw", tiled=True)
    with rasterio.open(out_path + ".part", "w", **prof) as dst:
        dst.write(bands)
    os.replace(out_path + ".part", out_path)
    used = ([f"LANDFIRE {release['year']}"] if (bands[3] == 1).any() else []) + ["WorldCover"] * bool((bands[3] == 2).any())
    return " + ".join(used) or "nothing"


def add_fuels(data_dir: str = "finalized_dataset", workers: int = 3) -> int:
    """write fuels.tif for every built pair lacking one; returns how many pairs have it."""
    from wkt_io import date_format_str
    from datetime import datetime
    with open(os.path.join(data_dir, "manifest.json")) as f:
        manifest = json.load(f)
    todo, have = [], 0
    for point, entry in manifest.items():
        folder = os.path.join(data_dir, point)
        if not os.path.isfile(os.path.join(folder, "before.tiff")):
            continue
        if os.path.isfile(os.path.join(folder, FILE_NAME)):
            have += 1
        else:
            todo.append((datetime.strptime(entry["date"], date_format_str).year, point))
    print(f"Fuels: {have} pairs already have them, building {len(todo)} "
          f"(LANDFIRE releases: {[r['year'] for r in available()]})")
    _email()  # fail now, not after a thousand pairs or something terrible!
    made, failed, used = 0, [], {}

    def one(item):
        year, point = item
        folder = os.path.join(data_dir, point)
        return fetch_onto_grid(os.path.join(folder, "before.tiff"), os.path.join(folder, FILE_NAME), year,
                               os.path.join(folder, "landcover.tif"))
    # pairs of one fire and season share cells, so a sorted order reuses the cache
    todo.sort()
    with ThreadPoolExecutor(workers) as pool:
        for i, (item, fut) in enumerate(zip(todo, [pool.submit(one, t) for t in todo]), 1):
            try:
                src = fut.result()
                used[src] = used.get(src, 0) + 1
                made += 1
            except Exception as e:  # network or service trouble happens a lot. a rerun retries
                failed.append((item[1], " ".join(str(e).split())[-220:]))  # the end says why
            if i % 25 == 0:
                print(f"  {i}/{len(todo)} done", flush=True)
    print(f"Fuels: {made} built, {have} already there, {len(failed)} failed (re-run to retry)")
    for src, n in sorted(used.items(), key=lambda kv: -kv[1]):
        print(f"  {n:6d} pairs from {src}")
    import re
    reasons: dict = {}
    for point, why in failed:  # group by reason, without job ids cell corners or timestamps
        key = re.sub(r"[0-9a-f]{8}-[0-9a-f-]{27}|-?\d+\.\d+|Failed at .*", "#", why)[-160:]
        reasons.setdefault(key, []).append(point)
    for key, points in sorted(reasons.items(), key=lambda kv: -len(kv[1])):
        print(f"  {len(points):6d} pairs, e.g. {points[0]}: {key}")
    return made + have


def check() -> int:
    """try every release in a small alaska and lower-48 area. writes tmp/landfire/available.json."""
    _email()
    os.makedirs(CACHE, exist_ok=True)
    ok, problems = {}, 0
    for rel in RELEASES:
        ok[str(rel["year"])] = {}
        for region, bbox in CHECK_AREAS.items():
            work = tempfile.mkdtemp(dir=CACHE)
            try:
                tiffs = run_job(rel["products"], bbox, work, max_wait_s=900)
                _three_bands(tiffs, rel["products"], os.path.join(work, "check.tif"))
                from osgeo import gdal
                arr = gdal.Open(os.path.join(work, "check.tif")).ReadAsArray()
                fams = sorted({int(FAMILY_OF[c]) for c in np.unique(arr[0]) if 0 < c < len(FAMILY_OF)})
                print(f"  OK    LANDFIRE {rel['year']} {region:6}  {arr.shape[2]}x{arr.shape[1]} px, "
                      f"fuel codes {np.unique(arr[0])[:8].tolist()}, CC up to {arr[1].max()}, CBH up to {arr[2].max()}"
                      f", families {fams}")
                ok[str(rel["year"])][region] = True
            except Exception as e:
                problems += 1
                print(f"  FAIL  LANDFIRE {rel['year']} {region:6}  {str(e)[:300]}")
                ok[str(rel["year"])][region] = False
            finally:
                shutil.rmtree(work, ignore_errors=True)
    with open(AVAILABLE, "w") as f:
        json.dump(ok, f, indent=1)
    print(f"\nsaved {AVAILABLE}; training uses the releases marked OK. Paste this output into the chat.")
    return problems


if __name__ == "__main__":
    import argparse
    from dotenv import find_dotenv, load_dotenv
    load_dotenv(find_dotenv(usecwd=True))  # .env in the working folder
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true", help="test every release once, then exit")
    p.add_argument("lat", type=float, nargs="?")
    p.add_argument("lon", type=float, nargs="?")
    p.add_argument("year", type=int, nargs="?", help="fire year (default: newest release)")
    a = p.parse_args()
    if a.check or a.lat is None:
        raise SystemExit(1 if check() else 0)
    rel = release_for(a.year)
    if not rel:
        raise SystemExit(f"no LANDFIRE release from before {a.year}")
    lat0, lon0 = math.floor(a.lat / CELL_DEG) * CELL_DEG, math.floor(a.lon / CELL_DEG) * CELL_DEG
    path = cell_file(rel, lat0, lon0)
    if not path:
        raise SystemExit("LANDFIRE has no data here")
    from osgeo import gdal
    arr = gdal.Open(path).ReadAsArray()
    fam = FAMILY_OF[np.clip(arr[0], 0, len(FAMILY_OF) - 1)]
    names = ["no data"] + list(FUEL_FAMILIES)
    print(f"LANDFIRE {rel['year']}, cell {_cell_name(lat0, lon0)}:")
    for i, n in enumerate(names):
        print(f"  {n:22} {(fam == i).mean():6.1%}")
