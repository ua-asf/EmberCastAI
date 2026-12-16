# these are small helpers for fire outlines stored as wkt text perimeter.wkt, one polygon per line.
# feds.py writes them into organized_dataset/<fire>/<date>/ and create_dataset reads them back
# to build training pairs. date_format_str is the date format used in folder names everywhere.

from __future__ import annotations

import os
import shutil
from datetime import datetime

date_format_str = "%Y-%m-%dT%H:%M:%S"


def polygons(geom) -> list:
    # a multipolygon has .geoms and a single polygon is treated as a list of one
    return [p for p in getattr(geom, "geoms", [geom]) if p.geom_type == "Polygon" and not p.is_empty]


def get_wkt(path: str) -> list[list[tuple[float, float]]]:
    """rings (holes as separate rings) from <path>/perimeter.wkt."""
    from shapely import wkt
    with open(os.path.join(path, "perimeter.wkt")) as f:
        rings = [r for line in f if line.strip() for r in rings_of(wkt.loads(line))]
    return [r for r in rings if len(r) >= 4]  # a closed triangle is the smallest real ring


def rings_of(geom) -> list[list[tuple[float, float]]]:
    out = []
    for p in polygons(geom):
        out.append([(float(x), float(y)) for x, y in p.exterior.coords])
        out += [[(float(x), float(y)) for x, y in r.coords] for r in p.interiors]
    return out


def wkt_lines(geom) -> list[str]:
    """one POLYGON WKT per line."""
    return [p.wkt for p in polygons(geom)]


def get_fires() -> dict:
    """{fire: [date folders, sorted]}; deletes fire folders with fewer than 2 dates."""
    fires = {}
    for name in os.listdir("organized_dataset"):
        folder = os.path.join("organized_dataset", name)
        if not os.path.isdir(folder):
            continue
        dates = sorted(os.listdir(folder), key=lambda d: datetime.strptime(d, date_format_str))
        if len(dates) < 2:  # one outline cannot make a before and after pair
            shutil.rmtree(folder)
            print(f"Removed {name} ({len(dates)} dates)")
            continue
        fires[name] = [os.path.join(folder, d) for d in dates]
    return fires
