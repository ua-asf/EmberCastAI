"""NASA feds fire fetcher which maps each large fire about every 12 hours.

this downloads the outlines for a box and dates, keeps pairs of consecutive outlines where the fire
grew, and writes them to organized_dataset/<fire>/<date>/perimeter.wkt. these perimeters are the first pipeline
step, then create_dataset adds radar and elevation to each pair.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import requests
from shapely.geometry import shape

FEDS_API = "https://openveda.cloud/api/features"
COLLECTIONS = {
    "nrt": "public.eis_fire_lf_perimeter_nrt",
    "fireline": "public.eis_fire_lf_fireline_nrt",
    "newpix": "public.eis_fire_lf_newfirepix_nrt",
    "snapshot": "public.eis_fire_snapshot_perimeter_nrt",
}
# lon_min, lat_min, lon_max, lat_max. pipeline uses north_america; the others are for gui_inputs
REGIONS = {
    "california": (-124.48, 32.53, -114.13, 42.01),
    "western_us": (-125.0, 31.0, -102.0, 49.0),
    "pacific_nw": (-125.0, 41.9, -116.4, 49.1),
    "great_basin": (-120.0, 35.0, -109.0, 46.0),
    "southwest": (-115.0, 31.3, -103.0, 37.1),
    "alaska": (-170.0, 54.0, -130.0, 71.5),
    "boreal_na": (-170.0, 41.0, -52.0, 72.0),
    "north_america": (-170.0, 24.0, -52.0, 72.0),  # US + Canada + Alaska for OPERA coverage
}
# keep only these NRT region values so boreal_na excludes US border fires.
REGION_FILTER = {"boreal_na": ("BorealNA",)}
LIMIT = 1000  # features per page is the apis maximum


def query_feds(bbox, start: str, end: str, collection: str = "nrt", chunk_days: int = 14,
               pause: float = 1.0, cache_dir: str | None = "tmp/feds_cache", on_window=None):
    """fetch features in chunk_days windows (one big span gives HTTP 500); pass each window to on_window."""
    coll = COLLECTIONS.get(collection, collection)
    url = f"{FEDS_API}/collections/{coll}/items"
    cur = datetime.strptime(start, "%Y-%m-%d")
    t1 = datetime.strptime(end, "%Y-%m-%d")
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
    failed = []
    while cur < t1:
        ws, we = cur, min(cur + timedelta(days=chunk_days), t1)
        cur = we
        # cache the file name from the box
        box = "_".join(f"{v:.2f}" for v in bbox).replace("-", "m").replace(".", "p")
        key = cache_dir and os.path.join(cache_dir, f"{coll}_{ws:%Y-%m-%d}_{we:%Y-%m-%d}_{box}.json")
        if key and os.path.exists(key):
            with open(key) as f:
                got = json.load(f)
            note = " (cached)"
        else:
            n_failed = len(failed)
            got = fetch_window(url, bbox, ws, we, pause, failed)
            note = ""
            if len(failed) > n_failed:
                note = " [partial, retried on re-run]"
            elif key and got:  # dont cache a partial window 
                with open(key + ".part", "w") as f:
                    json.dump(got, f)
                os.replace(key + ".part", key)
        print(f"  {ws:%Y-%m-%d}..{we:%Y-%m-%d}: {len(got)} features{note}")
        on_window(got)
    if failed:
        print(f"\n  {len(failed)} window(s) failed, e.g. {failed[:3]}")
        print("  Re-run the same command to retry them (raise --pause if it keeps failing).")
    return []


def fetch_window(url, bbox, ws, we, pause, failed, depth=0) -> list[dict]:
    """fetch one window page by page; on repeated errors split it once."""
    out, offset = [], 0
    while True:
        params = {"bbox": ",".join(str(v) for v in bbox), "limit": LIMIT, "offset": offset,
                  "datetime": f"{ws:%Y-%m-%d}T00:00:00Z/{we:%Y-%m-%d}T23:59:59Z"}
        payload, err = None, None
        for attempt in range(5):
            time.sleep(pause)
            try:
                r = requests.get(url, params=params, timeout=120)
                r.raise_for_status()
                payload = r.json()
                break
            except Exception as e:  # noqa: BLE001
                err = str(e)
                time.sleep(min(60, 5 * 2 ** attempt))  # wait 5, 10, 20, 40, 60 s
        if payload is None:
            # deeper splitting raises request rate and worsens load related errors.
            if depth < 2 and (we - ws).days > 2:
                mid = ws + (we - ws) / 2
                print(f"      {ws:%Y-%m-%d}..{we:%Y-%m-%d} failed ({err}); splitting")
                return (out + fetch_window(url, bbox, ws, mid, pause, failed, depth + 1)
                        + fetch_window(url, bbox, mid, we, pause, failed, depth + 1))
            failed.append((f"{ws:%Y-%m-%d}", f"{we:%Y-%m-%d}", err))
            return out
        batch = payload.get("features", [])
        out += batch
        if len(batch) < LIMIT:  # a short page is the last one
            return out
        offset += LIMIT


@dataclass
class Timestep:
    fire_id: str
    t: datetime
    geometry: object  
    area_km2: float | None = None

    @property
    def date_str(self) -> str:
        return self.t.strftime("%Y-%m-%dT%H:%M:%S")


@dataclass
class Pair:
    fire_id: str
    before: Timestep
    after: Timestep
    interval_hours: float
    growth_km2: float


@dataclass
class IngestReport:
    features_fetched: int = 0
    timesteps_parsed: int = 0
    fires_seen: int = 0
    pairs_built: int = 0
    fires_kept: int = 0
    rejected: Counter = field(default_factory=Counter)

    def summary(self) -> str:
        s = (f"\nFEDS ingest: {self.features_fetched} features, {self.timesteps_parsed} timesteps, "
             f"{self.fires_seen} fires, {self.fires_kept} kept, {self.pairs_built} pairs\n"
             f"  rejected: {dict(self.rejected)}")
        if self.pairs_built == 0:
            s += "\nNo pairs built: check the rejected counts, region and dates."
        return s


def parse_features(features: list[dict], report: IngestReport, regions=None) -> list[Timestep]:
    """GeoJSON features to Timesteps, optionally only those whose `region` is in regions."""
    out = []
    for feat in features:
        props = feat.get("properties") or {}
        if regions and props.get("region") not in regions:
            report.rejected["other_region"] += 1
            continue
        try:
            t = datetime.fromisoformat(str(props["t"]))
            t = t if t.tzinfo else t.replace(tzinfo=timezone.utc)
            geom = shape(feat["geometry"])
            area = float(props["farea"])
            if not geom.is_valid:
                geom = geom.buffer(0)  # the usual fix for a self crossing outline
        except Exception:  
            report.rejected["bad_feature"] += 1
            continue
        if geom.is_empty:
            report.rejected["empty_geometry"] += 1
            continue
        # NRT ids are only unique per region and year.
        fid = str(props["fireid"]).removesuffix(".0")  # ids sometimes come in as floats
        if props.get("region"):
            fid = f"{props['region']}_{t.year}_{fid}"
        out.append(Timestep(fid, t, geom, area))
    report.timesteps_parsed += len(out)
    return out


def build_pairs(timesteps, report, min_interval_hours=6.0, max_interval_hours=36.0,
                min_growth_km2=0.5, min_area_km2=1.0) -> list[Pair]:
    """consecutive timesteps of each fire that grew; tiny fires and long gaps are dropped."""
    by_fire = defaultdict(list)
    for ts in timesteps:
        by_fire[ts.fire_id].append(ts)
    pairs = []
    for fire_id, steps in by_fire.items():
        steps.sort(key=lambda s: s.t)
        for before, after in zip(steps, steps[1:]):
            hours = (after.t - before.t).total_seconds() / 3600
            if not min_interval_hours <= hours <= max_interval_hours:
                report.rejected["interval"] += 1
            elif after.area_km2 < min_area_km2:
                report.rejected["fire_too_small"] += 1
            elif after.area_km2 - before.area_km2 < min_growth_km2:
                report.rejected["too_little_growth"] += 1
            else:
                pairs.append(Pair(fire_id, before, after, hours, after.area_km2 - before.area_km2))
    report.pairs_built = len(pairs)
    report.fires_kept = len({p.fire_id for p in pairs})
    return pairs


def write_organized_dataset(pairs: list[Pair], out_dir: str = "organized_dataset"):
    """write <out_dir>/<fire>/<date>/perimeter.wkt and feds_manifest.json."""
    from wkt_io import wkt_lines
    manifest = {}
    by_fire = defaultdict(list)
    for p in pairs:
        by_fire[p.fire_id].append(p)
    for fire_id, fire_pairs in by_fire.items():
        fire_pairs.sort(key=lambda p: p.before.t)
        # each outline is the after of one pair and the before of the next
        for ts in {s.date_str: s for p in fire_pairs for s in (p.before, p.after)}.values():
            day_dir = os.path.join(out_dir, fire_id, ts.date_str)
            os.makedirs(day_dir, exist_ok=True)
            with open(os.path.join(day_dir, "perimeter.wkt"), "w") as f:
                f.write("\n".join(wkt_lines(ts.geometry)) + "\n")
        for i, p in enumerate(fire_pairs):
            manifest[f"{fire_id}__{i}"] = {
                "fire_id": fire_id, "date": p.before.date_str, "date_after": p.after.date_str,
                "interval_hours": round(p.interval_hours, 2), "growth_km2": round(p.growth_km2, 3)}
    with open(os.path.join(out_dir, "feds_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"Wrote {len(by_fire)} fires, {len(manifest)} pairs to {out_dir}")


def ingest(bbox, start, end, out_dir="organized_dataset", collection="nrt", chunk_days=14,
           pause=1.0, cache_dir="tmp/feds_cache", regions=None, **filters):
    report = IngestReport()
    timesteps = []

    def consume(batch):  # streamed per window holding raw GeoJSON OOMs a 2GB container
        report.features_fetched += len(batch)
        timesteps.extend(parse_features(batch, report, regions))

    print(f"Querying FEDS '{collection}' bbox={bbox} {start}..{end}")
    query_feds(bbox, start, end, collection, chunk_days, pause, cache_dir, on_window=consume)
    report.fires_seen = len({ts.fire_id for ts in timesteps})
    pairs = build_pairs(timesteps, report, **filters)
    if pairs:
        write_organized_dataset(pairs, out_dir)
    print(report.summary())
    return pairs, report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bbox", nargs=4, type=float, metavar=("W", "S", "E", "N"))
    p.add_argument("--region", choices=sorted(REGIONS), help="preset bbox (default: alaska)")
    p.add_argument("--start", default="2026-01-01")
    p.add_argument("--end", default="2026-10-01")
    p.add_argument("--collection", default="nrt", help=f"one of {list(COLLECTIONS)} or a raw id")
    p.add_argument("--out", default="organized_dataset")
    p.add_argument("--min-growth-km2", type=float, default=0.5)
    p.add_argument("--min-area-km2", type=float, default=1.0)
    p.add_argument("--max-interval-hours", type=float, default=36.0)
    p.add_argument("--chunk-days", type=int, default=14, help="lower it on HTTP 500s")
    p.add_argument("--pause", type=float, default=1.0, help="seconds between requests")
    p.add_argument("--cache-dir", default="tmp/feds_cache")
    p.add_argument("--no-cache", action="store_true")
    args = p.parse_args()
    if args.bbox and not args.region:
        bbox = tuple(args.bbox)
    else:
        args.region = args.region or "alaska"
        bbox = REGIONS[args.region]
    ingest(bbox, args.start, args.end, args.out, args.collection, args.chunk_days, args.pause,
           None if args.no_cache else args.cache_dir, REGION_FILTER.get(args.region),
           min_growth_km2=args.min_growth_km2, min_area_km2=args.min_area_km2,
           max_interval_hours=args.max_interval_hours)


if __name__ == "__main__":
    main()
