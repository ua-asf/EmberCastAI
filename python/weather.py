"""weather numbers for a fires prediction window at the fires center. past windows use
era5 (the reanalysis, read from ncar's free copy on amazon), and recent and future ones use the ecmwf
open forecast. create_dataset --add-wind saves them per training pair as wind.json for both the 24 h
and 48 h windows. the gui gets the live forecast. the model reads them through FiLM in model.py.

fields: mean wind east/south, mean and max wind speed, min RH (%), max temp (C),
mean top layer (top 7 cm) soil moisture, total rain in the window (mm), then the window in
8 equal steps (3 h for 24 h, 6 h for 48 h, like the forecast's 3 hourly steps)

    python3 weather.py 64.8 -147.7 2022-07-01T12:00:00 24 [--source era5|ecmwf]
    python3 weather.py 64.8 -147.7 now 24
"""

from __future__ import annotations

import calendar
import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

N_STEPS = 8  # the window in 8 parts. 3 h each for 24 h. 6 h each for 48 h
STEP_NAMES = {k: [f"{k}_t{i}" for i in range(1, N_STEPS + 1)] for k in ("wind_e", "wind_s", "rh", "temp")}
FIELDS = (["wind_e", "wind_s", "wind_speed", "wind_max", "rh_min", "temp_max", "soil_moist", "rain"]
          + [n for i in range(N_STEPS) for n in (STEP_NAMES["wind_e"][i], STEP_NAMES["wind_s"][i],
                                                  STEP_NAMES["rh"][i], STEP_NAMES["temp"][i])])
# no mean shift so the wind vectors can rotate
SCALE = [20.0, 20.0, 20.0, 30.0, 100.0, 40.0, 0.5, 20.0] + [20.0, 20.0, 100.0, 40.0] * N_STEPS
# wind pairs turn with the tile when training rotates it
VECTOR_NAMES = [("wind_e", "wind_s")] + list(zip(STEP_NAMES["wind_e"], STEP_NAMES["wind_s"]))


def vector_pairs(names) -> list[tuple[int, int]]:
    """positions of each wind (east, south) pair in a model's own list of scalars."""
    return [(names.index(e), names.index(s)) for e, s in VECTOR_NAMES if e in names and s in names]
HORIZONS = (24, 48)
FILE_NAME = "wind.json"

ERA5_URL = "https://nsf-ncar-era5.s3.amazonaws.com/e5.oper.an.sfc/{ym}/e5.oper.an.sfc.{code}.ll025sc.{a}_{b}.nc"
ERA5_VARS = {"u": ("128_165_10u", "VAR_10U"), "v": ("128_166_10v", "VAR_10V"),
             "t": ("128_167_2t", "VAR_2T"), "d": ("128_168_2d", "VAR_2D"), "s": ("128_039_swvl1", "SWVL1")}
# rain: hourly totals in meters from era5's short forecasts in half month files.
# large scale plus convective precipitation is the total.
ERA5_RAIN_URL = ("https://nsf-ncar-era5.s3.amazonaws.com/e5.oper.fc.sfc.accumu/{ym}/"
                 "e5.oper.fc.sfc.accumu.{code}.ll025sc.{a}_{b}.nc")
ERA5_RAIN_VARS = {"lsp": ("128_142_lsp", "LSP"), "cp": ("128_143_cp", "CP")}
# similar files on several hosts. Amazon often answers 503 "SlowDown" so we start with Google first here.
ECMWF_MIRRORS = [
    "https://storage.googleapis.com/ecmwf-open-data",
    "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com",
    "https://ai4edataeuwest.blob.core.windows.net/ecmwf",
    "https://data.ecmwf.int/forecasts",
]
ECMWF_PATH = "/{d}/{h:02d}z/ifs/0p25/oper/{d}{h:02d}0000-{step}h-oper-fc"
ECMWF_PARAMS = {"u": "10u", "v": "10v", "t": "2t", "d": "2d", "s": "vsw", "p": "tp"}  # tp: rain since the run began, m
ECMWF_SOIL_LEVEL = "1"  # vsw is per soil layer. layer 1 = 0 to 7 cm like ERA5 swvl1
ECMWF_START = datetime(2024, 2, 1, tzinfo=timezone.utc)  # 0.25 deg open data from here
ECMWF_DELAY_H = 8  # a run is published about this long after its start


class NoWeather(Exception):
    pass


def summarize(rows: list[dict], rain_mm: float) -> list[float]:
    """rows of {u, v, t, d, s} (m/s, kelvin, m3/m3) in time order, and the window's rain, to the FIELDS."""
    if len(rows) < 3:
        raise NoWeather("too few weather values in the window")
    n = len(rows)
    speed = [math.hypot(r["u"], r["v"]) for r in rows]
    return [sum(r["u"] for r in rows) / n, -sum(r["v"] for r in rows) / n,  # north to image south
            sum(speed) / n, max(speed), min(_rh(r) for r in rows),
            max(r["t"] for r in rows) - 273.15, sum(r["s"] for r in rows) / n,
            max(rain_mm, 0.0), *_steps(rows)]


def _rh(r: dict) -> float:
    """relative humidity, %, from temperature and dew point (magnus formula)."""
    t, d = r["t"] - 273.15, r["d"] - 273.15
    return min(100 * math.exp(17.625 * d / (243.04 + d) - 17.625 * t / (243.04 + t)), 100.0)


def _steps(rows: list[dict]) -> list[float]:
    """mean wind (east, south), RH and temperature (C) in each of N_STEPS equal parts of the rows.

    era5 gives 25 hourly rows for 24 h (about 3 per step) and ecmwf 9 three hourly ones (1 per step,
    the last step also gets the end of the window).
    """
    n, out = len(rows), []
    if n < N_STEPS:
        raise NoWeather(f"only {n} weather values in the window, need {N_STEPS}")
    for i in range(N_STEPS):
        part = rows[i * n // N_STEPS:(i + 1) * n // N_STEPS]
        k = len(part)
        out += [sum(r["u"] for r in part) / k, -sum(r["v"] for r in part) / k,
                sum(_rh(r) for r in part) / k, sum(r["t"] for r in part) / k - 273.15]
    return out


def scaled(values: list[float], names=None) -> list[float]:
    """scaled values, optionally only `names` (a model trained before soil moisture uses six)."""
    out = [v / s for v, s in zip(values, SCALE)]
    return out if names is None else [out[FIELDS.index(k)] for k in names]


def _utc(t: datetime) -> datetime:
    return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)


def _gdal():
    from osgeo import gdal
    gdal.UseExceptions()
    for k, v in {"GDAL_HTTP_MAX_RETRY": "5", "GDAL_HTTP_RETRY_DELAY": "3",
                 "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
                 "CPL_VSIL_CURL_CACHE_SIZE": str(256 * 2**20),
                 "GRIB_NORMALIZE_UNITS": "NO"}.items():  # NO: keep kelvin, like ERA5
        gdal.SetConfigOption(k, v)
    return gdal


# ERA5. NCAR's monthly netCDF files on AWS is read block by block
_era5_arrays: dict = {}
_era5_blocks: dict = {}  


def _era5_value(var: str, t: datetime, row: int, col: int) -> float:
    key = (var, t.year, t.month)
    if key not in _era5_arrays:
        gdal, (code, name) = _gdal(), ERA5_VARS[var]
        ym = f"{t.year}{t.month:02d}"
        url = ERA5_URL.format(ym=ym, code=code, a=f"{ym}0100",
                              b=f"{ym}{calendar.monthrange(t.year, t.month)[1]}23")
        try:
            ds = gdal.OpenEx("/vsicurl/" + url, gdal.OF_MULTIDIM_RASTER)
            _era5_arrays[key] = (ds, ds.GetRootGroup().OpenMDArray(name))
        except RuntimeError:
            _era5_arrays[key] = None  # month not out yet, don't ask me again!
    if _era5_arrays[key] is None:
        raise NoWeather(f"no ERA5 for {t:%Y-%m} yet")
    arr = _era5_arrays[key][1]
    bt, br, bc = arr.GetBlockSize()
    sizes = [d.GetSize() for d in arr.GetDimensions()]
    hour = (t.day - 1) * 24 + t.hour
    if hour >= sizes[0]:
        raise NoWeather(f"ERA5 for {t:%Y-%m} stops before {t:%d %H}h")
    # the files are stored in blocks, read the whole block once and keep it for nearby pairs
    bkey = key + (hour // bt, row // br, col // bc)
    if bkey not in _era5_blocks:
        start = [hour // bt * bt, row // br * br, col // bc * bc]
        count = [min(b, s - a) for b, s, a in zip((bt, br, bc), sizes, start)]
        if len(_era5_blocks) >= 48:
            del _era5_blocks[next(iter(_era5_blocks))]
        _era5_blocks[bkey] = arr.ReadAsArray(array_start_idx=start, count=count)
    return float(_era5_blocks[bkey][hour % bt, row % br, col % bc])


_era5_rain_arrays: dict = {}
_era5_rain_blocks: dict = {}  # one block is one 12 hourforecast about 50 MB


def _era5_rain(t: datetime, row: int, col: int) -> float:
    """rain in mm in the hour ending at t."""
    # the forecast that covers t started at 06 or 18 utc, 1 to 12 hours before t
    k = (t.hour - 6) % 12 or 12
    init = t - timedelta(hours=k)
    a = init.replace(day=1 if init.day < 16 else 16, hour=6)
    if init < a:  # 1st of the month before 06 utc: the previous month's second file
        a = (a - timedelta(days=1)).replace(day=16, hour=6)
    b = (a + timedelta(days=20)).replace(day=1) if a.day == 16 else a.replace(day=16)
    idx = int((init - a).total_seconds() // (12 * 3600))
    total = 0.0
    for var, (code, name) in ERA5_RAIN_VARS.items():
        key = (var, a)
        if key not in _era5_rain_arrays:
            gdal, ym = _gdal(), f"{a:%Y%m}"
            url = ERA5_RAIN_URL.format(ym=ym, code=code, a=f"{a:%Y%m%d%H}", b=f"{b:%Y%m%d%H}")
            try:
                ds = gdal.OpenEx("/vsicurl/" + url, gdal.OF_MULTIDIM_RASTER)
                _era5_rain_arrays[key] = (ds, ds.GetRootGroup().OpenMDArray(name))
            except RuntimeError:
                _era5_rain_arrays[key] = None
        if _era5_rain_arrays[key] is None:
            raise NoWeather(f"no ERA5 rain for {t:%Y-%m-%d} yet")
        arr = _era5_rain_arrays[key][1]
        if idx >= arr.GetDimensions()[0].GetSize():
            raise NoWeather(f"ERA5 rain stops before {t:%Y-%m-%d %H}h")
        bkey = key + (idx,)
        if bkey not in _era5_rain_blocks:
            if len(_era5_rain_blocks) >= 12:
                del _era5_rain_blocks[next(iter(_era5_rain_blocks))]
            _era5_rain_blocks[bkey] = arr.ReadAsArray(array_start_idx=[idx, 0, 0, 0],
                                                      count=[1, 12, 721, 1440])[0]
        total += float(_era5_rain_blocks[bkey][k - 1, row, col])
    return total * 1000.0


def era5(lat: float, lon: float, start: datetime, hours: int) -> list[float]:
    start = _utc(start).replace(minute=0, second=0, microsecond=0)
    # era5 is a 0.25 degree grid from 90 n going south, and from 0 e going east around to 360
    row, col = int(round((90.0 - lat) / 0.25)), int(round((lon % 360.0) / 0.25)) % 1440
    rows = [{v: _era5_value(v, start + timedelta(hours=h), row, col) for v in ERA5_VARS}
            for h in range(hours + 1)]
    rain = sum(_era5_rain(start + timedelta(hours=h), row, col) for h in range(1, hours + 1))
    return summarize(rows, rain)


# ECMWF open data forecasts
_grib: dict = {}  # (run, step) to {param: GRIB bytes}


def _get(url: str, headers=None):
    """bytes, None on 404, or raises after 3 tries."""
    import requests
    for i in range(3):
        try:
            r = requests.get(url, headers=headers, timeout=60)
            if r.status_code == 404:
                return None
            if r.status_code in (200, 206):
                return r.content
            why = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            why = str(e)[:100]
        time.sleep(2 * 2**i)
    raise IOError(f"{url.split('/')[2]}: {why}")


def _fields_from(base: str) -> dict | None:
    index = _get(base + ".index")  # where each field sits in the big file, so only those bytes are fetched
    if index is None:
        return None
    entries = {e["param"]: e for e in map(json.loads, index.decode().splitlines())
               if e.get("param") in ECMWF_PARAMS.values()
               and (e.get("levtype") == "sfc" or (e.get("levtype") == "sol" and e.get("levelist") == ECMWF_SOIL_LEVEL))}
    if len(entries) < len(ECMWF_PARAMS):
        return None
    fields = {}
    for p, e in entries.items():
        rng = f"bytes={e['_offset']}-{e['_offset'] + e['_length'] - 1}"  # an http range request
        fields[p] = _get(base + ".grib2", {"Range": rng})
        if not fields[p] or not fields[p].startswith(b"GRIB"):
            raise IOError(f"{base.split('/')[2]}: bad download")
    return fields


def _ecmwf_fields(run: datetime, step: int) -> dict | None:
    """the GRIB fields of one forecast step, from the first mirror that has them."""
    if (run, step) in _grib:
        return _grib[(run, step)]
    path = ECMWF_PATH.format(d=f"{run:%Y%m%d}", h=run.hour, step=step)
    errors = []
    for mirror in ECMWF_MIRRORS:
        try:
            fields = _fields_from(mirror + path)
        except IOError as e:
            errors.append(str(e))
            continue
        if fields:
            if len(_grib) >= 50:
                del _grib[next(iter(_grib))]
            _grib[(run, step)] = fields
            return fields
    if errors:
        raise NoWeather(f"could not download ECMWF {run:%Y-%m-%d %H}z +{step} h; " + "; ".join(errors))
    return None


def _ecmwf_point(run: datetime, step: int, lat: float, lon: float) -> dict | None:
    gdal = _gdal()
    fields = _ecmwf_fields(run, step)
    if fields is None:
        return None
    out = {}
    for key, param in ECMWF_PARAMS.items():
        path = f"/vsimem/ecmwf_{threading.get_ident()}_{param}.grib2"
        gdal.FileFromMemBuffer(path, fields[param])  # an in memory file, so gdal can read the bytes
        ds = gdal.Open(path)
        gt = ds.GetGeoTransform()
        c = int(((lon - gt[0]) % 360.0) / gt[1]) % ds.RasterXSize
        r = min(max(int((lat - gt[3]) / gt[5]), 0), ds.RasterYSize - 1)
        out[key] = float(ds.GetRasterBand(1).ReadAsArray(c, r, 1, 1)[0, 0])
        ds = None
        gdal.Unlink(path)
    return out


def ecmwf(lat: float, lon: float, start: datetime, hours: int, now: datetime | None = None) -> list[float]:
    """forecast from the newest 00/12 UTC run published by `start` (or `now`, for live use)."""
    start = _utc(start)
    run = _utc(now or start) - timedelta(hours=ECMWF_DELAY_H)
    run = run.replace(hour=run.hour // 12 * 12, minute=0, second=0, microsecond=0)  # runs start at 00 and 12 utc
    for _ in range(4):  # a run may be late: step back
        if run < ECMWF_START:
            break
        lead = (start - run).total_seconds() / 3600
        # forecast hours are every 3 h; cover the whole window
        steps = range(int(lead // 3 * 3), int(math.ceil((lead + hours) / 3) * 3) + 1, 3)
        if steps[-1] <= 144:  # 3 hourly steps stop at 144 h
            with ThreadPoolExecutor(4) as pool:
                rows = list(pool.map(lambda s: _ecmwf_point(run, s, lat, lon), steps))
            if all(rows):
                # tp counts up from the start of the run, so the window's rain is last minus first
                return summarize(rows, (rows[-1]["p"] - rows[0]["p"]) * 1000.0)
        run -= timedelta(hours=12)
    raise NoWeather(f"no ECMWF forecast run found for {start:%Y-%m-%d %H}h")


def window(lat: float, lon: float, start: datetime, hours: int) -> tuple[list[float], str]:
    """ERA5 if it covers the window, else ECMWF."""
    try:
        return era5(lat, lon, start, hours), "era5"
    except NoWeather:
        return ecmwf(lat, lon, start, hours), "ecmwf"


def live(lat: float, lon: float, hours: int, names=None) -> list[float]:
    """for the GUI: newest forecast over the next `hours`, scaled (only `names`, if given)."""
    now = datetime.now(timezone.utc)
    return scaled(ecmwf(lat, lon, now, hours, now=now), names)


def load(folder: str, hours: int, names=None) -> list[float] | None:
    """scaled values for a pair folder (only `names`, if given), or None if any is missing."""
    try:
        with open(os.path.join(folder, FILE_NAME)) as f:
            saved = json.load(f)
        values = saved["windows"].get(str(hours))
    except (OSError, ValueError, KeyError):
        return None
    if not values:
        return None
    by_name = dict(zip(saved.get("fields", FIELDS[:6]), values))  # files from before soil moisture have six
    if any(k not in by_name for k in names or FIELDS):
        return None
    return scaled([by_name.get(k, 0.0) for k in FIELDS], names)


def _center(tiff: str) -> tuple[float, float]:
    import rasterio
    from rasterio.warp import transform
    with rasterio.open(tiff) as src:
        b = src.bounds
        xs, ys = transform(src.crs, "EPSG:4326", [(b.left + b.right) / 2], [(b.bottom + b.top) / 2])
    return float(ys[0]), float(xs[0])


def add_wind(data_dir: str = "finalized_dataset", horizons=HORIZONS) -> int:
    """write wind.json for every built pair that lacks it or any field. returns pairs with wind."""
    from wkt_io import date_format_str
    with open(os.path.join(data_dir, "manifest.json")) as f:
        manifest = json.load(f)
    todo, have = [], 0
    for point, entry in manifest.items():
        folder = os.path.join(data_dir, point)
        if not os.path.isfile(os.path.join(folder, "before.tiff")):
            continue
        if all(load(folder, h) for h in horizons):
            have += 1
        else:
            todo.append((datetime.strptime(entry["date"], date_format_str), point))
    todo.sort()  # time order, so nearby pairs reuse ERA5 blocks
    print(f"Wind: {have} pairs already have it, fetching {len(todo)}")
    made, failed = 0, []
    for i, (start, point) in enumerate(todo, 1):
        folder = os.path.join(data_dir, point)
        try:
            lat, lon = _center(os.path.join(folder, "before.tiff"))
            windows, used, why = {}, set(), None
            for h in horizons:
                try:
                    windows[str(h)], src = window(lat, lon, start, h)
                    used.add(src)
                except NoWeather as e:  # e.g. a 48 h window past the newest data
                    why = e
            if not windows:
                raise why
            if why:
                failed.append((point, f"{len(windows)} of {len(horizons)} windows; {why}"))
            with open(os.path.join(folder, FILE_NAME), "w") as f:
                json.dump({"fields": FIELDS, "source": "+".join(sorted(used)), "lat": lat, "lon": lon,
                           "start": f"{start:%Y-%m-%dT%H:%M:%S}", "windows": windows}, f)
            made += 1
        except Exception as e:  # network errors: a rerun retries
            failed.append((point, str(e)[:120]))
        if i % 25 == 0:
            print(f"  {i}/{len(todo)} done", flush=True)
    print(f"Wind: {made} written, {have} already there, {len(failed)} missing some or all windows")
    for point, why in failed[:10]:
        print(f"  {point}: {why}")
    return made + have


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("lat", type=float)
    p.add_argument("lon", type=float)
    p.add_argument("start", help="UTC, e.g. 2022-07-01T12:00:00, or 'now'")
    p.add_argument("hours", type=int, nargs="?", default=24)
    p.add_argument("--source", choices=["auto", "era5", "ecmwf"], default="auto")
    a = p.parse_args()
    if a.start == "now":
        values, src = [v * s for v, s in zip(live(a.lat, a.lon, a.hours), SCALE)], "ecmwf (live)"
    elif a.source == "auto":
        values, src = window(a.lat, a.lon, datetime.fromisoformat(a.start), a.hours)
    else:
        src = a.source
        values = (era5 if src == "era5" else ecmwf)(a.lat, a.lon, datetime.fromisoformat(a.start), a.hours)
    print(f"source: {src}")
    for k, v in zip(FIELDS, values):
        print(f"  {k:<10} {v:8.2f}")
