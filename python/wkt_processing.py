# turns fire outlines into the models input image and runs the gui prediction. for an area it finds
# the newest opera radar pass, adds elevation, packs all of it onto
# one 20 m grid, and burns the outline in as the fire mask. create_dataset uses the same
# steps for training pairs so the gui sees inputs built exactly like the training data.

import asyncio
import hashlib
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import asf_search as asf
import numpy as np
from osgeo import gdal
from shapely.geometry import Polygon
from shapely.ops import unary_union

import downloads
from dem import download_dem_from_bounds
from geo import crop_and_scale_to_20x20, draw_wkt_to_geotiff, haversine_distance, merge_geotiffs
from wkt_io import date_format_str

gdal.UseExceptions()

PIXEL_SIZE = 20  # meters
SQUARE_SIZE = 100  
RTC_WINDOW_BYTES = 5 * 1024 ** 2  # counted against the download cap per burst window read
RADAR_LAG_DAYS = 3  # OPERA RTC shows up about 3 days after a pass so training uses the same lag
RADAR_SEARCH_DAYS = 60  # how far back to look for a covering pass
_SIGNED = {}  #timesteps often reuse a pass


def get_wkt_extremes(wkt_list, margin_m: float = 0.0):
    """(lat_min, lat_max, lon_min, lon_max) around (lon, lat) points, padded to whole tiles plus margin_m."""
    lons, lats = zip(*wkt_list)
    lat_c, lon_c = (min(lats) + max(lats)) / 2, (min(lons) + max(lons)) / 2
    grid = SQUARE_SIZE * PIXEL_SIZE
    # box height and width in m rounded up to whole tiles with one spare tile
    lat_m = (math.ceil((haversine_distance(min(lats), lon_c, max(lats), lon_c) + 2 * margin_m) / grid) + 1) * grid
    lon_m = (math.ceil((haversine_distance(lat_c, min(lons), lat_c, max(lons)) + 2 * margin_m) / grid) + 1) * grid
    lat_d = math.degrees(lat_m / 2 / 6378137)  # m back to degrees
    lon_d = math.degrees(lon_m / 2 / (6378137 * math.cos(math.radians(lat_c))))
    return lat_c - lat_d, lat_c + lat_d, lon_c - lon_d, lon_c + lon_d


def _rtc_urls(result):
    urls = [result.properties.get("url", ""), *result.properties.get("additionalUrls", [])]
    vv = [u for u in urls if u.endswith("_VV.tif")]
    vh = [u for u in urls if u.endswith("_VH.tif")]
    return (vv[0], vh[0]) if vv and vh else None


def _pass_coverage(results, fire_polygon):
    """[(bursts, fraction of the fire covered)] per pass (date, track, direction), newest first."""
    passes = {}
    for r in results:
        p = r.properties
        # one pass is a satellite overflight, its bursts are the pieces it is cut into
        passes.setdefault((p["startTime"][:10], p.get("pathNumber"), p.get("flightDirection")), []).append(r)
    out = []
    for key in sorted(passes, key=lambda k: k[0], reverse=True):
        cover = unary_union([Polygon(r.geometry["coordinates"][0]) for r in passes[key]])
        out.append((passes[key], cover.intersection(fire_polygon).area / fire_polygon.area))
    return out


def _signed_url(url, session):
    """follow the Earthdata login to a pre signed URL that GDAL can range read (cached 20 min)."""
    from asf_search.download.download import _try_get_response
    if url in _SIGNED and time.time() - _SIGNED[url][0] < 20 * 60:
        return _SIGNED[url][1]
    r = _try_get_response(session=session, url=url)  # follows the redirects the final url needs no login
    r.close()
    _SIGNED[url] = (time.time(), r.url)
    return r.url


def _read_rtc_window(urls, session, bounds, epsg, out_path, burst_dir):
    """warp just `bounds` (lon/lat) of the burst files into a uint16 GeoTIFF: (dB + 50) * 1000, 0 = no data."""
    downloads.check_download(RTC_WINDOW_BYTES * len(urls), "OPERA window")
    gdal.SetConfigOption("CPL_VSIL_CURL_USE_HEAD", "NO")  # signed urls reject HEAD requests
    gdal.SetConfigOption("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
    # aligned pixels and an exact transform. any window size gives the same pixels.
    opts = dict(format="GTiff", dstSRS=f"EPSG:{epsg}", xRes=30, yRes=30, targetAlignedPixels=True,
                errorThreshold=0, outputBounds=bounds, outputBoundsSRS="EPSG:4326",
                srcNodata="nan", dstNodata="nan", outputType=gdal.GDT_Float32)
    tmp = out_path + ".f32.tif"
    try:
        gdal.Warp(tmp, ["/vsicurl/" + _signed_url(u, session) for u in urls], **opts)
        downloads.record_download(RTC_WINDOW_BYTES * len(urls))
    except Exception as e:
        # range reads failed so download the whole burst instead.
        print(f"  window read failed ({str(e)[:100]}); downloading whole bursts")
        os.makedirs(burst_dir, exist_ok=True)
        local = [os.path.join(burst_dir, u.rsplit("/", 1)[-1]) for u in urls]
        for u, dst in zip(urls, local):
            if not os.path.isfile(dst):
                asf.download_url(url=u, path=burst_dir, session=session)
                downloads.record_download(os.path.getsize(dst))
        gdal.Warp(tmp, local, **opts)
        for f in local:
            os.remove(f)
    ds = gdal.Open(tmp)
    with np.errstate(divide="ignore", invalid="ignore"):
        db = 10.0 * np.log10(ds.GetRasterBand(1).ReadAsArray())  # radar power to decibels

    arr = np.where(np.isfinite(db), np.clip((db + 50.0) * 1000.0, 1, 65535), 0).astype(np.uint16)
    out = gdal.GetDriverByName("GTiff").Create(out_path, ds.RasterXSize, ds.RasterYSize, 1,
                                               gdal.GDT_UInt16, options=["COMPRESS=LZW", "TILED=YES"])
    out.SetGeoTransform(ds.GetGeoTransform())
    out.SetProjection(ds.GetProjection())
    out.GetRasterBand(1).WriteArray(arr)
    out.GetRasterBand(1).SetNoDataValue(0)
    out = ds = None
    os.remove(tmp)
    return out_path


class NoRadar(ValueError):
    """no OPERA pass covers this pair's area and dates. the pair is skipped."""


class FireRadar:
    """OPERA RTC for one fire: searched per pair, each pass read once for the whole fire."""

    def __init__(self, polygon, dates, username, password, work_dir, queue=None):
        self.polygon = Polygon(polygon)
        self.username, self.password = username, password
        self.work_dir, self.queue = work_dir, queue
        self._reads = {}  # pass (VV urls) to (vv path, vh path)
        self._session = None

    async def get(self, date_str, polygon=None):
        """(vv, vh) paths from the newest pass >= RADAR_LAG_DAYS before date that covers polygon."""
        date = datetime.strptime(os.path.basename(date_str), date_format_str)
        newest = date - timedelta(days=RADAR_LAG_DAYS)
        area = Polygon(polygon) if polygon is not None else self.polygon
        await put_msg("text:Searching for OPERA radar data...", self.queue)
        chosen = None
        for days in (15, 30, RADAR_SEARCH_DAYS):  # look further back only if needed
            # own session. asf_search's shared one keeps its paging token in its headers.
            results = asf.geo_search(
                dataset="OPERA-S1", processingLevel="RTC", intersectsWith=area.wkt,
                start=(newest - timedelta(days=days)).strftime(date_format_str),
                end=newest.strftime(date_format_str), maxResults=1000,
                opts=asf.ASFSearchOptions(session=asf.ASFSession()))
            cov = _pass_coverage([r for r in results if _rtc_urls(r)], area)
            chosen = next((bursts for bursts, frac in cov if frac > 0.99), None)  # newest full cover
            if chosen:
                break
        if not chosen:
            best = max((f for _, f in cov), default=0.0)
            raise NoRadar(f"No OPERA RTC pass fully covers the fire in the {RADAR_SEARCH_DAYS} days "
                          f"before {newest} (best of {len(cov)} passes covers {best:.0%}).")

        start = datetime.strptime(chosen[0].properties["startTime"][:19], "%Y-%m-%dT%H:%M:%S")
        print(f"SAR is {(date - start).total_seconds() / 86400:.1f} days before {date.date()} "
              f"({len(chosen)} burst(s))")
        key = tuple(sorted(_rtc_urls(r)[0] for r in chosen))
        if key in self._reads:  # another timestep of this fire already read this pass
            return self._reads[key]

        from earthdata import make_session
        from geo import utm_from_lon_lat
        if self._session is None:
            self._session = make_session(username=self.username, password=self.password)
        lon_min, lat_min, lon_max, lat_max = self.polygon.bounds
        bounds = (lon_min - 0.02, lat_min - 0.02, lon_max + 0.02, lat_max + 0.02)  # about 2 km spare
        epsg = utm_from_lon_lat(self.polygon.centroid.x, self.polygon.centroid.y)
        out_dir = f"{self.work_dir}/pass_{len(self._reads)}"
        os.makedirs(out_dir, exist_ok=True)
        await put_msg("text:Reading OPERA VV and VH for the fire area...", self.queue)
        with ThreadPoolExecutor(2) as pool:  # VV and VH at once
            vv, vh = pool.map(lambda i, pol: _read_rtc_window(
                [_rtc_urls(r)[i] for r in chosen], self._session, bounds, epsg,
                f"{out_dir}/rtc_{pol}.tiff", f"{out_dir}/bursts_{pol}"), (0, 1), ("vv", "vh"))
        self._reads[key] = (vv, vh)
        return vv, vh


def extract_bands_from_tiff(tiff_path: str) -> np.ndarray:
    """all bands as a (bands, H, W) uint16 array."""
    ds = gdal.Open(tiff_path)
    return ds.ReadAsArray().reshape(ds.RasterCount, ds.RasterYSize, ds.RasterXSize).astype(np.uint16)


def radar_area(extremes):
    """box ring around (lat_min, lat_max, lon_min, lon_max), padded so the radar covers it all."""
    s, n, w, e = extremes[0] - 0.035, extremes[1] + 0.035, extremes[2] - 0.035, extremes[3] + 0.035
    return [(w, n), (w, s), (e, s), (e, n), (w, n)]


def get_hash(extremes):
    return hashlib.sha256(str(extremes).encode()).hexdigest()  # same outline, same cache folder


def draw_polygons(wkt_list, input_file, output_file):
    """burn perimeter rings into input_file's grid as band 1 of output_file."""
    wkts = ["POLYGON((" + ", ".join(f"{x:.8} {y:.8}" for x, y in ring) + "))" for ring in wkt_list]
    draw_wkt_to_geotiff(wkts, input_file, output_file=output_file)


async def get_drawn_wkt(username, password, date_str, wkt_list, extremes, file_path,
                        queue=None, radar=None) -> np.ndarray:
    """build the radar+DEM raster for the area with the outlines drawn in; `radar` reuses a fire's radar."""
    data = f"{file_path}/data"
    os.makedirs(data, exist_ok=True)
    polygon = radar_area(extremes)
    radar = radar or FireRadar(polygon, [date_str], username, password, data, queue)
    vv, vh = await radar.get(date_str, polygon)
    await put_msg("text:Downloading DEM data...", queue)
    dem = download_dem_from_bounds(extremes[0] - 0.05, extremes[1] + 0.05, extremes[2] - 0.05,
                                   extremes[3] + 0.05, data)
    await put_msg("text:Cropping and scaling to 20 m pixels...", queue)
    tiffs = []
    for src, name in ((vv, "vv"), (vh, "vh"), (dem, "dem")):
        tiffs.append(f"{data}/{name}_20m.tiff")
        crop_and_scale_to_20x20(src, tiffs[-1], nw_latlon=(extremes[1], extremes[2]),
                                ne_latlon=(extremes[1], extremes[3]), se_latlon=(extremes[0], extremes[3]),
                                sw_latlon=(extremes[0], extremes[2]),
                                pixel_size=PIXEL_SIZE, square_size=SQUARE_SIZE)
    merge_geotiffs(tiffs, output_file=f"{data}/merged.tiff")
    await put_msg("text:Drawing WKT onto data...", queue)
    draw_polygons(wkt_list, f"{data}/merged.tiff", f"{data}/merged_wkt.tiff")
    return extract_bands_from_tiff(f"{data}/merged_wkt.tiff")


async def process(username, password, wkt_list, date_str, queue=None):
    """GUI prediction: ((width, height), fire mask, probabilities, DEM), each a flat 0 to 255 list."""
    from inference import HORIZON, checkpoint_layers, cutoff, run_full_inference, spread_cap, to_uint8
    from layers import near_fire, scalar_names, uses_fuels, uses_landcover, uses_previous
    layers = checkpoint_layers()  # fails before downloading anything if no model
    file_path = f"tmp/{get_hash(wkt_list)}/opera_{HORIZON}h"
    pts = [pt for ring in wkt_list for pt in ring]
    data = await get_drawn_wkt(username, password, date_str, wkt_list,
                               get_wkt_extremes(pts, 125 * HORIZON),  # 3 km per day of spread
                               file_path, queue)
    if uses_landcover(layers):
        from landcover import fetch_onto_grid
        await put_msg("text:Downloading land cover...", queue)
        lc_path = f"{file_path}/data/landcover.tif"
        if not await asyncio.to_thread(fetch_onto_grid, f"{file_path}/data/merged_wkt.tiff", lc_path):
            raise ValueError("No ESA WorldCover land cover covers this area.")
        data = np.concatenate([data, extract_bands_from_tiff(lc_path)])
    if uses_fuels(layers):  # after land cover, before the earlier outline: the band order training used
        from landfire import fetch_onto_grid as fuels_onto_grid
        await put_msg("text:Downloading LANDFIRE fuels (WorldCover in Canada)...", queue)
        fuel_path = f"{file_path}/data/fuels.tif"
        # newest LANDFIRE release, since the fire is burning now
        used = await asyncio.to_thread(fuels_onto_grid, f"{file_path}/data/merged_wkt.tiff", fuel_path, None,
                                       f"{file_path}/data/landcover.tif")
        await put_msg(f"text:Fuels from {used}", queue)
        data = np.concatenate([data, extract_bands_from_tiff(fuel_path)])
    if uses_previous(layers):  # after land cover and fuels: the band order training used
        from gui_inputs import previous_live
        await put_msg("text:Looking up the fire's outline from a day earlier in FEDS...", queue)
        try:
            prev, note = await asyncio.to_thread(previous_live, wkt_list)
        except Exception as e:  # FEDS down: carry on without it, like a fire FEDS hasn't mapped
            prev, note = [], f"FEDS lookup failed ({str(e)[:80]})"
        await put_msg(f"text:Earlier outline: {note}" + ("" if prev else "; growth layer left empty"), queue)
        prev_path = f"{file_path}/data/previous.tiff"
        try:
            draw_polygons(prev, f"{file_path}/data/merged_wkt.tiff", prev_path)
        except ValueError:  # the earlier outline misses this area
            draw_polygons([], f"{file_path}/data/merged_wkt.tiff", prev_path)
        data = np.concatenate([data, extract_bands_from_tiff(prev_path)[:1]])

    scalars = None
    if names := scalar_names(layers):
        from weather import live
        await put_msg("text:Downloading the ECMWF weather forecast...", queue)
        # no fallback: this model was trained to rely on the weather.
        scalars = await asyncio.to_thread(live, sum(p[1] for p in pts) / len(pts),
                                          sum(p[0] for p in pts) / len(pts), HORIZON, names)

    _, height, width = data.shape
    probs = await run_full_inference(data, queue, scalars=scalars)
    # show only what the model calls burned; fainter guesses scored worse than copying the outline.
    probs = np.where(probs >= cutoff(), probs, 0.0)
    # nothing spreads further than the 3km cap from todays outline in one window. this drops
    # the far off false alarms. training scores with the same rule.
    probs = np.where(near_fire(data[0] > 65535 / 2, spread_cap()), probs, 0.0)
    # ground already burning today stays burned tomorrow: the outline can only grow.
    probs = np.where(data[0] > 65535 / 2, 1.0, probs)
    await put_msg("text:Preparing results...", queue)
    result = [int(x) for x in to_uint8(probs).flatten()]
    # the gui draws 0 to 255 images: the outline, the prediction and the elevation as a backdrop
    mask = [int(pt / 65535 * 255.0) for pt in data[0].flatten()]
    dem = data[3].flatten()
    dem_max = dem.max()
    dem_u8 = [int(float(pt / dem_max) * 255.0) for pt in dem]
    await put_msg("text:Processing complete. Sending results to client.", queue)
    return (width, height), mask, result, dem_u8


async def put_msg(msg: str, queue: asyncio.Queue | None):
    if queue is not None:
        await queue.put(msg)
        await asyncio.sleep(0)  # let the server send it now
