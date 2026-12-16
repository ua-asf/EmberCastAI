"""find and pick fire outlines to paste into the guis wkt box for testing the gui on a real fire.

it lists fires that nasa feds mapped in the last few days, or that are already in
organized_dataset/, and prints one as a single simple ring the gui accepts. the gui always
predicts from right now so we use live (nrt) fires and not historical ones.
"""
from __future__ import annotations

import argparse
import math
import os
from datetime import datetime, timedelta, timezone

MAX_VERTICES = 150


def gui_polygon(geom, max_vertices: int = MAX_VERTICES):
    """largest polygon's outer ring"""
    from shapely.geometry import Polygon
    parts = [p for p in getattr(geom, "geoms", [geom]) if p.geom_type == "Polygon" and not p.is_empty]
    if not parts:
        return None
    ring = simple = Polygon(max(parts, key=lambda p: p.area).exterior)
    tol = 0.0002  # one 20 m pixel, coarsen only as needed
    while len(simple.exterior.coords) > max_vertices and tol < 0.05:
        simple = ring.simplify(tol, preserve_topology=True)
        tol *= 1.6  # simplify a bit more each try
    return simple


def to_gui_wkt(poly) -> str:
    """hand written: the GUI's Rust parser needs exact ", " and " " separators."""
    return "POLYGON((" + ", ".join(f"{x:.5f} {y:.5f}" for x, y in poly.exterior.coords) + "))"


def live_fires(bbox, days: int = 5):
    """latest perimeter per fire from FEDS near real time."""
    from feds import IngestReport, parse_features, query_feds
    end = datetime.now(timezone.utc)
    latest = {}
    rep = IngestReport()

    def keep(batch):
        for ts in parse_features(batch, rep):
            if ts.fire_id not in latest or ts.t > latest[ts.fire_id].t:
                latest[ts.fire_id] = ts

    query_feds(bbox, f"{end - timedelta(days=days):%Y-%m-%d}", f"{end:%Y-%m-%d}",
               chunk_days=2, pause=0.5, cache_dir=None, on_window=keep)
    return list(latest.values())


def previous_live(rings, hours: float = 24.0, tolerance: float = 12.0, days: int = 4):
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    from feds import IngestReport, parse_features, query_feds
    from wkt_io import rings_of
    drawn = unary_union([Polygon(r).buffer(0) for r in rings if len(r) >= 4])
    if drawn.is_empty:
        return [], "no outline drawn"
    x0, y0, x1, y1 = drawn.bounds
    steps, rep = {}, IngestReport()

    def keep(batch):
        for ts in parse_features(batch, rep):
            steps.setdefault(ts.fire_id, []).append(ts)

    end = datetime.now(timezone.utc) + timedelta(days=1)  # the end day is not included
    query_feds((x0 - 0.1, y0 - 0.1, x1 + 0.1, y1 + 0.1), f"{end - timedelta(days=days + 1):%Y-%m-%d}",
               f"{end:%Y-%m-%d}", chunk_days=2, pause=0.5, cache_dir=None, on_window=keep)
    best, overlap = None, 0.0
    for fid, ts_list in steps.items():
        latest = max(ts_list, key=lambda ts: ts.t)
        a = latest.geometry.intersection(drawn).area
        if a > overlap:
            best, overlap = fid, a
    if best is None:
        return [], "no FEDS fire overlaps the outline"
    ts_list = steps[best]
    ref = max(ts.t for ts in ts_list)
    near = [(abs((ref - ts.t).total_seconds() / 3600 - hours), ts) for ts in ts_list]
    near = [n for n in near if n[0] <= tolerance]
    if not near:
        return [], f"FEDS fire {best} has no outline {hours - tolerance:g}-{hours + tolerance:g} h before its latest"
    prev = min(near, key=lambda n: n[0])[1]
    return rings_of(prev.geometry), f"FEDS fire {best}, outline from {prev.t:%Y-%m-%d %H:%M} UTC"


def local_fires(root: str = "organized_dataset"):
    """latest perimeter per fire from organized_dataset/."""
    from shapely import wkt
    from shapely.ops import unary_union
    from feds import Timestep
    out = []
    for fire in sorted(os.listdir(root)):
        if not os.path.isdir(os.path.join(root, fire)):
            continue
        last = sorted(os.listdir(os.path.join(root, fire)))[-1]
        with open(os.path.join(root, fire, last, "perimeter.wkt")) as f:
            geom = unary_union([wkt.loads(ln) for ln in f if ln.strip()])
        t = datetime.strptime(last, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
        out.append(Timestep(fire_id=fire, t=t, geometry=geom))
    return out


def main():
    from feds import REGIONS
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["nrt", "local"], default="nrt")
    p.add_argument("--region", choices=sorted(REGIONS), default="western_us")
    p.add_argument("--days", type=int, default=5, help="look back this many days (nrt)")
    p.add_argument("--top", type=int, default=8)
    p.add_argument("--fire", help="print only this fire's WKT")
    p.add_argument("--max-km", type=float, default=40.0, help="skip bigger fires (slow requests)")
    p.add_argument("--min-km", type=float, default=1.0)
    p.add_argument("--max-vertices", type=int, default=MAX_VERTICES)
    args = p.parse_args()

    if args.source == "nrt":
        print(f"Looking for fires active in the last {args.days} days ({args.region})...")
        fires = live_fires(REGIONS[args.region], args.days)
    else:
        print("NOTE: the GUI predicts for NOW; a past perimeter gets today's radar.\n")
        fires = local_fires()

    rows = []
    for ts in fires:
        poly = gui_polygon(ts.geometry, args.max_vertices)
        if poly is None or (args.fire and ts.fire_id != args.fire):
            continue
        x0, y0, x1, y1 = poly.bounds
        # degrees to km. 111 km per degree of latitude, less for longitude away from the equator
        size = max((x1 - x0) * 111.32 * math.cos(math.radians((y0 + y1) / 2)), (y1 - y0) * 110.57)
        if args.fire or args.min_km <= size <= args.max_km:
            rows.append((size, ts, poly))
    if not rows:
        print("\nNo fires matched. Try --days 10, another --region, or a bigger --max-km.")
        return
    rows.sort(key=lambda r: -r[0])
    if args.fire:
        print(to_gui_wkt(rows[0][2]))
        return

    now = datetime.now(timezone.utc)
    print(f"\n{len(rows)} fire(s) between {args.min_km:g} and {args.max_km:g} km across.\n")
    for size, ts, poly in rows[: args.top]:
        c = poly.centroid
        print(f"  {ts.fire_id:<14} {size:5.1f} km   centre {c.y:.3f}, {c.x:.3f}   perimeter "
              f"{(now - ts.t).total_seconds() / 3600:5.1f} h old   {len(poly.exterior.coords)} vertices")
    print(f"\nGet one for the GUI's WKT box:\n    python gui_inputs.py --fire {rows[0][1].fire_id}"
          + (" --source local" if args.source == "local" else ""))
    print("\nRe-run in ~12 h to see FEDS' next perimeter for the same fire id.")


if __name__ == "__main__":
    main()
