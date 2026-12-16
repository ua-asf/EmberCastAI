# builds the training pairs in finalized_dataset/. for each pair of fire outlines from feds.py it
# downloads radar and elevation around the fire and saves before.tiff outline,
# radar, elevation and after.tiff the next outline. manifest.json records which fire and date
# each data_point_N is. the --add-* options add extra layers.

import argparse
import asyncio
import errno
import hashlib
import json
import os
import shutil
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

from osgeo import gdal

from downloads import DownloadLimitReached, limit_exhausted
from wkt_io import date_format_str, get_fires, get_wkt
from wkt_processing import (RTC_WINDOW_BYTES, FireRadar, NoRadar, draw_polygons, get_drawn_wkt,
                            get_hash, get_wkt_extremes, radar_area)

# per pair fire provenance. means training splits by fire with it.
MANIFEST_PATH = "finalized_dataset/manifest.json"
FEDS_MANIFEST_PATH = "organized_dataset/feds_manifest.json"
DEFAULT_WORKERS = 4  # fires processed at once
_manifest: dict[str, dict] = {}
_manifest_lock = threading.Lock()


def record_data_point(index: int, fire_name: str, day_one: str, day_two: str):
    with _manifest_lock:
        _manifest[f"data_point_{index}"] = {"fire_id": fire_name, "date": os.path.basename(day_one),
                                            "date_after": os.path.basename(day_two)}


def write_manifest(path: str = MANIFEST_PATH):
    with _manifest_lock, open(path, "w") as f:
        json.dump(_manifest, f, indent=1)
    print(f"Wrote manifest with {len(_manifest)} entries to {path}")


def worker_count(value=None) -> int:
    """--workers, else EMBERCAST_WORKERS, else 4."""
    return int(value or os.getenv("EMBERCAST_WORKERS") or DEFAULT_WORKERS)


def plan_pairs(fires: dict, feds_manifest_path: str = FEDS_MANIFEST_PATH) -> dict[str, list[tuple[str, str]]]:
    """(before, after) pairs per fire, as feds.py listed them in feds_manifest.json."""
    with open(feds_manifest_path) as f:
        manifest = json.load(f)
    folder = {(name, os.path.basename(day)): day for name, days in fires.items() for day in days}
    planned: dict[str, list[tuple[str, str]]] = {}
    for entry in manifest.values():
        before = folder.get((entry["fire_id"], entry["date"]))
        after = folder.get((entry["fire_id"], entry["date_after"]))
        if before and after:
            planned.setdefault(entry["fire_id"], []).append((before, after))
    for pairs in planned.values():
        pairs.sort(key=lambda pair: os.path.basename(pair[0]))
    print(f"Using the {sum(len(v) for v in planned.values())} pairs listed in {feds_manifest_path}")
    return dict(sorted(planned.items()))


def realign_data_points(plan: dict, data_dir: str = "finalized_dataset") -> int:
    """renumber built pairs to match the current plan, so adding fires never mislabels a built pair."""
    path = os.path.join(data_dir, "manifest.json")
    if not os.path.isfile(path):
        return 0
    with open(path) as f:
        old = json.load(f)
    want, i = {}, 0  # format is fire, before date, after date
    for name, pairs in plan.items():
        for day_one, day_two in pairs:
            want[(name, os.path.basename(day_one), os.path.basename(day_two))] = f"data_point_{i}"
            i += 1
    moves = {}
    for point, e in old.items():
        if os.path.isdir(os.path.join(data_dir, point)):
            moves[point] = want.get((e["fire_id"], e["date"], e["date_after"])) or f"_unplanned/{point}"
    if all(src == dst for src, dst in moves.items()):
        return 0
    # folders missing from the manifest cant be identified 
    for name in os.listdir(data_dir):
        if name.startswith("data_point_") and name not in moves:
            moves[name] = f"_unplanned/{name}"
    os.makedirs(os.path.join(data_dir, "_unplanned"), exist_ok=True)
    moved = {src: dst for src, dst in moves.items() if src != dst}
    for src in moved:  # two steps to ensure a new number doesnt collide with an old one
        os.rename(os.path.join(data_dir, src), os.path.join(data_dir, f"_moving_{src}"))
    for src, dst in moved.items():
        target = os.path.join(data_dir, dst)
        while os.path.exists(target):
            target += "_old"  # dont overwrite folders please!
        os.rename(os.path.join(data_dir, f"_moving_{src}"), target)
    new_manifest = {moves[p]: e for p, e in old.items() if p in moves and not moves[p].startswith("_unplanned")}
    with open(path + ".part", "w") as f:
        json.dump(new_manifest, f, indent=1)
    os.replace(path + ".part", path)
    _manifest.clear()
    _manifest.update(new_manifest)
    print(f"Renumbered {len(moved)} built pairs to match the new fire list "
          f"(unlisted ones kept in {data_dir}/_unplanned/)")
    return len(moved)


def create_dataset(username, password, workers=None, feds_manifest_path=FEDS_MANIFEST_PATH, margin_km=0.0):
    plan = plan_pairs(get_fires(), feds_manifest_path)
    realign_data_points(plan)
    os.makedirs("finalized_dataset", exist_ok=True)

    jobs, counter = [], 0 
    for name, pairs in plan.items():
        jobs.append((name, pairs, counter))
        counter += len(pairs)
    # newest fires first with no regional preference for run 6. a download cap keeps the most recent fires.
    jobs.sort(key=lambda j: max(os.path.basename(b) for b, _ in j[1]), reverse=True)

    workers = worker_count(workers)
    print(f"Processing {len(jobs)} fires, {workers} at a time")
    failed, limited, disk_full = [], [], False
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(process_fire, name, pairs, first, username, password, margin_km * 1000): name
                   for name, pairs, first in jobs}
        for future in as_completed(futures):
            exc = future.exception()
            if isinstance(exc, DownloadLimitReached):
                limited.append(futures[future])
            elif exc is not None:
                print(f"Fire {futures[future]} failed:")
                traceback.print_exception(exc)
                failed.append(futures[future])
                disk_full |= getattr(exc, "errno", None) == errno.ENOSPC  # disk space errors because it happens sometimes 
            try:  # done after each fire so a build that gets interrupted keeps it. 
                write_manifest()
            except OSError as e:
                print(f"  could not save manifest yet: {e}")

    if limited:
        print(f"\nDownload limit reached; {len(limited)} of {len(jobs)} fires stopped or skipped "
              "(finished pairs kept). Re-run with a higher --max-download-gb to continue.")
    if failed:
        print(f"\n{len(failed)} of {len(jobs)} fires failed: {', '.join(sorted(failed))}. Re-run to retry.")
        if disk_full:
            print("Some ran out of disk space. Free up space first.")
    return failed


def data_point_complete(folder: str) -> bool:
    """true if before.tiff and after.tiff both exist and read back in full."""
    try:
        for name in ("before.tiff", "after.tiff"):
            with gdal.ExceptionMgr(useExceptions=True):
                ds = gdal.Open(os.path.join(folder, name))
                for b in range(1, ds.RasterCount + 1):
                    ds.GetRasterBand(b).Checksum()  # fails on a truncated file
    except RuntimeError:
        return False
    return True


def keep_mask_band(path: str):
    """keep only band 1 (the outline); training never reads the copied radar/DEM of a target."""
    gdal.Translate(f"{path}.mask", path, format="GTiff", bandList=[1],
                   creationOptions=["COMPRESS=LZW", "TILED=YES"])
    os.replace(f"{path}.mask", path)


DRAWN_FROM = "drawn_from.json"  # this is a fingerprint of the outline each drawn file came from


def _outline_key(day_dir: str | None) -> str:
    """fingerprint of an outline folder's perimeter.wkt, so a changed outline gets redrawn."""
    if not day_dir:
        return "none"
    try:
        with open(os.path.join(day_dir, "perimeter.wkt"), "rb") as f:
            return hashlib.sha1(f.read()).hexdigest()[:16]
    except OSError:
        return "missing"


def _drawn(folder: str) -> dict:
    try:
        with open(os.path.join(folder, DRAWN_FROM)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}  # pairs drawn before this existed are redrawn once


def _mark_drawn(folder: str, name: str, key: str):
    drawn = {**_drawn(folder), name: key}
    with open(os.path.join(folder, DRAWN_FROM + ".part"), "w") as f:
        json.dump(drawn, f)
    os.replace(os.path.join(folder, DRAWN_FROM + ".part"), os.path.join(folder, DRAWN_FROM))


def add_horizon(hours: int, tolerance: float = 6.0, data_dir: str = "finalized_dataset") -> int:
    """draw each built pair's outline from ~`hours` later onto its grid as after_<h>h.tiff; no downloads."""
    with open(os.path.join(data_dir, "manifest.json")) as f:
        manifest = json.load(f)
    fires = get_fires()
    made = have = no_outline = 0
    for point, entry in manifest.items():
        folder = os.path.join(data_dir, point)
        out = os.path.join(folder, f"after_{hours}h.tiff")
        if not os.path.isfile(os.path.join(folder, "before.tiff")):
            continue
        start = datetime.strptime(entry["date"], date_format_str)
        # the outline closest to the time 'hours' after start (exact times fail in testing so this ensures we have data)
        gaps = [(abs((datetime.strptime(os.path.basename(d), date_format_str) - start).total_seconds() / 3600
                     - hours), d) for d in fires.get(entry["fire_id"], [])]
        best = min((g for g in gaps if g[0] <= tolerance), default=None)
        if best is None:
            if os.path.isfile(out):  # its outline is gone, don't train on the old one
                os.remove(out)
            no_outline += 1
            continue
        key = _outline_key(best[1])
        if os.path.isfile(out) and _drawn(folder).get(os.path.basename(out)) == key:
            have += 1
            continue
        # one band view of before.tiff gives the grid without copying the radar.
        grid = f"/vsimem/{point}_grid.vrt"
        gdal.Translate(grid, os.path.join(folder, "before.tiff"), format="VRT", bandList=[1])
        draw_polygons(get_wkt(best[1]), grid, f"{out}.part")
        gdal.Unlink(grid)
        keep_mask_band(f"{out}.part")
        os.replace(f"{out}.part", out)
        _mark_drawn(folder, os.path.basename(out), key)
        made += 1
    print(f"{hours} h targets: {made} drawn, {have} already there, {no_outline} pairs have no "
          f"outline {hours - tolerance:g}-{hours + tolerance:g} h later")
    return made + have


PREVIOUS_FILE = "previous.tif"
PREVIOUS_HOURS = 24  # the growth layer compares todays outline with the one about this long before


def previous_outline(dates: list[str], start: datetime, hours: float = PREVIOUS_HOURS,
                     tolerance: float = 12.0) -> str | None:
    """the outline folder closest to 'hours' before start, between hours - tolerance and hours + tolerance."""
    gaps = [(abs((start - datetime.strptime(os.path.basename(d), date_format_str)).total_seconds() / 3600
                 - hours), d) for d in dates]
    best = min((g for g in gaps if g[0] <= tolerance), default=None)
    return best[1] if best else None


def add_previous(data_dir: str = "finalized_dataset") -> int:
    """draw each built pair's outline from about a day before its start onto its grid as previous.tif.

    no downloads. a pair with no outline 12 to 36 h earlier gets an empty
    one the same as the gui gives a fire it can't find in FEDS.
    """
    with open(os.path.join(data_dir, "manifest.json")) as f:
        manifest = json.load(f)
    fires = get_fires()
    made = have = empty = 0
    for point, entry in manifest.items():
        folder = os.path.join(data_dir, point)
        out = os.path.join(folder, PREVIOUS_FILE)
        if not os.path.isfile(os.path.join(folder, "before.tiff")):
            continue
        prev = previous_outline(fires.get(entry["fire_id"], []),
                                datetime.strptime(entry["date"], date_format_str))
        key = _outline_key(prev)
        if os.path.isfile(out) and _drawn(folder).get(PREVIOUS_FILE) == key:
            have += 1
            continue
        grid = f"/vsimem/{point}_prev_grid.vrt"
        gdal.Translate(grid, os.path.join(folder, "before.tiff"), format="VRT", bandList=[1])
        try:
            draw_polygons(get_wkt(prev) if prev else [], grid, f"{out}.part")
        except ValueError:  # the earlier outline misses this pairs grid
            draw_polygons([], grid, f"{out}.part")
            prev = None
        gdal.Unlink(grid)
        keep_mask_band(f"{out}.part")
        os.replace(f"{out}.part", out)
        _mark_drawn(folder, PREVIOUS_FILE, key)
        made += 1
        empty += prev is None
    print(f"Earlier outlines: {made} drawn ({empty} of them empty: no outline 12-36 h before the start), "
          f"{have} already there")
    return made + have


def process_fire(name, pairs, data_point_counter, username, password, margin_m=0.0):
    """build one fires pairs, one radar search per pass shared by its pairs."""
    print(f"Processing fire {name}: {len(pairs)} pairs")
    points = [pt for a, b in pairs for ring in get_wkt(a) + get_wkt(b) for pt in ring]
    radar_dir = f"tmp/{name}_radar"
    # one radar search area for the whole fire so that its pairs can share radar reads
    radar = FireRadar(radar_area(get_wkt_extremes(points, margin_m)), [a for a, _ in pairs],
                      username, password, radar_dir)
    try:
        for i, (day_one, day_two) in enumerate(pairs, data_point_counter):
            process_pair(name, i, day_one, day_two, username, password, radar, margin_m)
    finally:
        shutil.rmtree(radar_dir, ignore_errors=True)


def pair_extremes(day_one_wkts, day_two_wkts, margin_m: float = 0.0):
    """image box: current outline plus margin_m on every side, grown if needed to fit the next outline."""
    both = get_wkt_extremes([pt for wkt in day_one_wkts + day_two_wkts for pt in wkt])
    if not margin_m:
        return both
    # centred on the current fire so the box shape doesnt hint at the direction it grew
    now = get_wkt_extremes([pt for wkt in day_one_wkts for pt in wkt], margin_m)
    return min(now[0], both[0]), max(now[1], both[1]), min(now[2], both[2]), max(now[3], both[3])


def outlines_match(folder: str, day_one_wkts, day_two_wkts) -> bool:
    """true if a built pair's outlines are the ones the plan has now. redraws both outlines on the pair's
    own grid and compares them with the stored masks so a pair made from outlines that have since
    changed"""
    for wkts, name in ((day_one_wkts, "before.tiff"), (day_two_wkts, "after.tiff")):
        path = os.path.join(folder, name)
        tmp = f"/vsimem/check_{threading.get_ident()}_{os.path.basename(folder)}.tif"
        try:
            draw_polygons(wkts, path, tmp)
            with gdal.ExceptionMgr(useExceptions=True):
                fresh_ds, stored_ds = gdal.Open(tmp), gdal.Open(path)  # keep them open while reading
                fresh = fresh_ds.GetRasterBand(1).ReadAsArray()
                stored = stored_ds.GetRasterBand(1).ReadAsArray()
                fresh_ds = stored_ds = None
            same = fresh.shape == stored.shape and bool((fresh == stored).all())
        except (ValueError, RuntimeError):  # the outline misses the stored grid
            same = False
        finally:
            gdal.Unlink(tmp)
        if not same:
            return False
    return True


def process_pair(name, index, day_one, day_two, username, password, radar, margin_m):
    out_dir = f"finalized_dataset/data_point_{index}"
    if data_point_complete(out_dir):
        if outlines_match(out_dir, get_wkt(day_one), get_wkt(day_two)):
            print(f"  Skipping data point {index} (already exists)")
            record_data_point(index, name, day_one, day_two)
            return
        # its outlines changed so set the old pair aside and build it once more
        stale = f"finalized_dataset/_stale/data_point_{index}_{time.strftime('%Y%m%d-%H%M%S')}"
        os.makedirs(os.path.dirname(stale), exist_ok=True)
        os.replace(out_dir, stale)
        print(f"  Data point {index}: outlines changed since it was built; rebuilding (old copy in {stale})")
    if limit_exhausted(4 * RTC_WINDOW_BYTES):  # about what one pair downloads
        raise DownloadLimitReached(f"download limit reached before data point {index}")
    print(f"  Processing days {day_one} and {day_two}")
    day_one_wkts, day_two_wkts = get_wkt(day_one), get_wkt(day_two)
    work = f"tmp/{name}_{get_hash(day_one_wkts + day_two_wkts)}"
    try:
        asyncio.run(get_drawn_wkt(username, password, os.path.basename(day_one), day_one_wkts,
                                  pair_extremes(day_one_wkts, day_two_wkts, margin_m), work, radar=radar))
        # training reads only the after mask, draw it on the same grid withiut a second download 
        draw_polygons(day_two_wkts, f"{work}/data/merged.tiff", f"{work}/data/after_wkt.tiff")
        keep_mask_band(f"{work}/data/after_wkt.tiff")
        os.makedirs(out_dir, exist_ok=True)
        for src, dst in (("merged_wkt.tiff", "before.tiff"), ("after_wkt.tiff", "after.tiff")):
            shutil.copyfile(f"{work}/data/{src}", f"{out_dir}/{dst}.part")  # .part: never looks finished
            os.replace(f"{out_dir}/{dst}.part", f"{out_dir}/{dst}")
    except NoRadar as exc:  # frequent use case  outside the West and Alaska
        print(f"  Skipping data point {index}: {exc}")
        return
    finally:
        shutil.rmtree(work, ignore_errors=True)
    record_data_point(index, name, day_one, day_two)


def main():
    from dotenv import find_dotenv, load_dotenv
    load_dotenv(find_dotenv(usecwd=True))  # .env in the working folder not next to the code 
    p = argparse.ArgumentParser(description="Download radar + DEM per fire timestep and build "
                                            "finalized_dataset/ training pairs.")
    p.add_argument("--username", default=os.getenv("EARTHDATA_USERNAME"))
    p.add_argument("--password", default=os.getenv("EARTHDATA_PASSWORD"))
    p.add_argument("--workers", type=int, help="fires at once (default EMBERCAST_WORKERS or 4)")
    p.add_argument("--max-download-gb", type=float, default=float(os.getenv("EMBERCAST_MAX_DOWNLOAD_GB") or 0),
                   help="stop after about this many GB this run (0 = no limit); a re-run continues")
    p.add_argument("--margin-km", type=float, default=3.0,
                   help="extra area around each fire in new pairs so 24/48 h outlines fit (default 3)")
    p.add_argument("--add-horizon", type=int, metavar="HOURS",
                   help="only draw the outline from HOURS later onto built pairs as after_<HOURS>h.tiff")
    p.add_argument("--add-landcover", action="store_true",
                   help="only fetch ESA WorldCover onto built pairs as landcover.tif")
    p.add_argument("--add-fuels", action="store_true",
                   help="only build fuels.tif (LANDFIRE, WorldCover in canada) for built pairs; needs LANDFIRE_EMAIL")
    p.add_argument("--add-wind", action="store_true", help="only fetch weather for built pairs as wind.json")
    p.add_argument("--add-previous", action="store_true",
                   help="only draw the outline from about a day before each built pair as previous.tif")
    args = p.parse_args()

    if args.add_horizon:
        if not add_horizon(args.add_horizon):
            raise SystemExit(f"No pairs could get a {args.add_horizon} h target.")
        return
    if args.add_previous:
        if not add_previous():
            raise SystemExit("No pairs could get an earlier outline.")
        return
    if args.add_fuels:
        from landfire import add_fuels
        if not add_fuels():
            raise SystemExit("No pairs could get fuels.")
        return
    if args.add_landcover:
        from landcover import add_landcover
        if not add_landcover(workers=max(worker_count(args.workers), 4)):
            raise SystemExit("No pairs could get land cover.")
        return
    if args.add_wind:
        from weather import add_wind
        if not add_wind():
            raise SystemExit("No pairs could get wind.")
        return
        return

    if not os.path.isdir("organized_dataset"):
        raise SystemExit("organized_dataset/ does not exist. Run first: python3 pipeline.py --steps perimeters")
    fires = get_fires()
    if not fires:
        raise SystemExit("organized_dataset/ has no fires with 2+ timesteps; check the FEDS region and dates.")
    total_pairs = sum(len(v) for v in plan_pairs(fires).values())  # about 40 MB downloaded and 30 MB kept each
    print(f"Found {len(fires)} fires, up to {total_pairs} training pairs "
          f"(~{total_pairs * 40 / 1024:.1f} GB download, ~{total_pairs * 30 / 1024:.1f} GB kept)")

    from downloads import free_bytes, human, set_download_limit
    set_download_limit(args.max_download_gb)

    os.makedirs("tmp", exist_ok=True)
    os.makedirs("finalized_dataset", exist_ok=True)
    free = min(free_bytes("tmp"), free_bytes("finalized_dataset"))
    print(f"Free disk for tmp/ and output: {human(free)}")
    if free < total_pairs * 30 * 1024 ** 2:
        print("WARNING: the full dataset may not fit; free up space or use a lower --max-download-gb.")

    # log in once and share the token so the workers dont log in individually.
    from earthdata import EarthdataAuthError, make_session, session_token
    try:
        token = session_token(make_session(username=args.username, password=args.password))
    except EarthdataAuthError as exc:
        raise SystemExit(str(exc)) from None
    if token:
        os.environ["EARTHDATA_TOKEN"] = token

    if create_dataset(args.username, args.password, args.workers, margin_km=args.margin_km):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
