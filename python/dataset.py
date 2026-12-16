# serve training tiles to pytorch. it reads every pair in finalized_dataset/ and lists the 200 px
# tile positions and reads each tile from disk only when training asks for it. it also splits fires into training 
# and validation. validation consists of eitehr held out alaska fires or a random 20% of all fires.
# we blend overlapping tiles back together for predictions and do the random rotations and flips used in training.
# order of operations... bands: 0 fire mask, 1 VV, 2 VH, 3 DEM; then land cover, fuels and the earlier outline layers.extra_files
# when those layers are used.

from __future__ import annotations

import hashlib
import json
import os
import re
import resource
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

from layers import build_stack, extra_files, image_layers, resolve, scalar_names

UINT16_MAX = 65535.0
TILE_CACHE_VERSION = 3  # bump when tile selection changes 
# share of tiles with no fire before or after that training keeps so the model learns that ground
# kilometers from the fire stays unburned. picked by a hash of the tile so the same ones every run.
EMPTY_KEEP = float(os.environ.get("EMBERCAST_EMPTY_KEEP") or 0.15)


def _raise_open_file_limit():
    """each pair keeps its GeoTIFFs open; allow as many handles as the system does."""
    hard = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
    except ValueError:  
        pass


class _PairReader:
    """reads one tile straight from a pair's GeoTIFFs, so tiles need no extra disk or RAM."""

    _open: OrderedDict = OrderedDict()  # (pid, path) to open dataset
    MAX_OPEN = int(os.environ.get("EMBERCAST_MAX_OPEN") or 64)  # all open ran smaller 8GB Docker container out of memory

    def __init__(self, before, after, layers, tile_size):
        self.before, self.after, self.layers, self.ts = str(before), str(after), layers, tile_size

    @classmethod
    def _ds(cls, path):
        key = (os.getpid(), path)
        if key in cls._open:  # each dataloader worker process opens its own files
            cls._open.move_to_end(key)
        else:
            cls._open[key] = rasterio.open(path)
            if len(cls._open) > cls.MAX_OPEN:
                cls._open.popitem(last=False)[1].close()  # close the least recently used
        return cls._open[key]

    def read(self, y, x, target=True):
        """(image (C, ts, ts), target (1, ts, ts) or None) for the tile at row y, column x."""
        from rasterio.windows import Window
        ts, src = self.ts, self._ds(self.before)
        # 1 pixel margin so slope and aspect match a whole raster computation.
        y0, x0 = max(y - 1, 0), max(x - 1, 0)
        win = Window(x0, y0, min(x + ts + 1, src.width) - x0, min(y + ts + 1, src.height) - y0)
        raw = src.read(window=win)
        for name in extra_files(self.layers):  # in band order... land cover, fuels, previous outline
            extra = self._ds(str(Path(self.before).with_name(name)))
            raw = np.concatenate([raw, extra.read(window=win).astype(raw.dtype)])
        img = build_stack(raw, self.layers)[:, y - y0:y - y0 + ts, x - x0:x - x0 + ts]
        if not target:
            return img, None
        tgt = self._ds(self.after).read(1, window=Window(x, y, ts, ts)) / UINT16_MAX  # outline band only
        return img, (tgt > 0.5).astype(np.float32)[None]

    def near(self, y, x, radius_px):
        """(1, ts, ts) bool: pixels within radius_px of today's outline, which may lie outside the tile."""
        from rasterio.windows import Window
        from layers import near_fire
        ts, src = self.ts, self._ds(self.before)
        y0, x0 = max(y - radius_px, 0), max(x - radius_px, 0)
        y1, x1 = min(y + ts + radius_px, src.height), min(x + ts + radius_px, src.width)
        mask = src.read(1, window=Window(x0, y0, x1 - x0, y1 - y0)) > UINT16_MAX / 2
        return near_fire(mask, radius_px)[y - y0:y - y0 + ts, x - x0:x - x0 + ts][None]


@dataclass
class TileRecord:
    reader: _PairReader
    fire_id: str
    year: int | None
    data_point: str
    row: int
    col: int
    scalars: np.ndarray | None
    lonlat: tuple[float, float]
    empty: bool = False  # no fire before or after, data trained on but not scored

    def read(self):
        return self.reader.read(self.row, self.col)

    @property
    def image(self):
        return self.reader.read(self.row, self.col, target=False)[0]

    @property
    def target(self):
        return self.read()[1]


class FireDataset(Dataset):
    """tiles from data_point_*/{before,after}.tiff; manifest.json maps data_point to fire_id/date."""

    def __init__(self, data_dir="finalized_dataset", tile_size=200, stride=None, augment=None, layers=None,
                 horizon_hours=24):
        self.data_dir = Path(data_dir)
        self.tile_size, self.stride = tile_size, stride or tile_size
        self.augment = augment
        self.layers = resolve(layers)
        self.horizon_hours = horizon_hours
        self.after_name = f"after_{horizon_hours}h.tiff"  # from create_dataset --add-horizon
        self.tiles: list[TileRecord] = []
        self.filter_stats = defaultdict(int)
        manifest = self.data_dir / "manifest.json"
        self.meta = json.loads(manifest.read_text()) if manifest.exists() else {}
        # kept tile positions are cached per pair. wind doesn't change which tiles are kept.
        key = [TILE_CACHE_VERSION, image_layers(self.layers), True, tile_size, self.stride, 0.0, horizon_hours,
               EMPTY_KEEP]
        # any setting that changes which tiles are kept gets its own cache folder
        self.cache_dir = self.data_dir / ".tile_cache" / hashlib.sha1(json.dumps(key).encode()).hexdigest()[:12]
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        _raise_open_file_limit()

        points = sorted(self.data_dir.glob("data_point_*"))
        for i, p in enumerate(points):
            if i and i % 5000 == 0:
                print(f"[FireDataset] read {i}/{len(points)} pairs", flush=True)
            if (p / "before.tiff").exists() and (p / self.after_name).exists():
                self._extract(p)
            else:
                self.filter_stats["missing_files"] += 1
        if not self.tiles:
            raise ValueError(f"no usable tiles in {data_dir}: {dict(self.filter_stats)}")
        print(f"[FireDataset] {len(self.tiles)} tiles from {len({t.fire_id for t in self.tiles})} fires, "
              f"layers={self.layers}, filters: {dict(self.filter_stats)}")

    def _extract(self, p: Path):
        before, after = p / "before.tiff", p / self.after_name
        scalars = None
        if scalar_names(self.layers):
            from weather import load
            wind = load(str(p), self.horizon_hours, scalar_names(self.layers))
            if wind is None:
                self.filter_stats["pairs_without_wind"] += 1
                return
            scalars = np.asarray(wind, np.float32)
        for name in extra_files(self.layers):
            if not (p / name).is_file():
                self.filter_stats[f"pairs_without_{name.split('.')[0]}"] += 1
                return

        stamp = [[f.stat().st_size, f.stat().st_mtime_ns] for f in (before, after)]  # rebuild if a file changes
        cache = self.cache_dir / f"{p.name}.json"
        entry = json.loads(cache.read_text()) if cache.exists() else None
        if entry is None or entry["stamp"] != stamp:
            entry = {**self._build(before, after, p.name), "stamp": stamp}
            cache.with_suffix(".part").write_text(json.dumps(entry))
            os.replace(cache.with_suffix(".part"), cache)
        for k, v in entry["stats"].items():
            self.filter_stats[k] += v

        m = self.meta.get(p.name, {})
        date = m.get("date")
        year = int(re.search(r"\d{4}", date).group()) if date else None
        reader = _PairReader(before, after, self.layers, self.tile_size)
        for y, x in entry["kept"]:
            self.tiles.append(TileRecord(reader, m.get("fire_id", p.name), year, p.name, y, x,
                                         scalars, tuple(entry["lonlat"])))
        for y, x in entry["empty"]:
            self.tiles.append(TileRecord(reader, m.get("fire_id", p.name), year, p.name, y, x,
                                         scalars, tuple(entry["lonlat"]), empty=True))

    def _build(self, before_path, after_path, name="") -> dict:
        """read one pair and list the tile positions worth training on."""
        from rasterio.warp import transform
        with rasterio.open(before_path) as src:
            before = src.read()
            b = src.bounds
            xs, ys = transform(src.crs, "EPSG:4326", [(b.left + b.right) / 2], [(b.bottom + b.top) / 2])
        with rasterio.open(after_path) as src:
            after = src.read(1)
        stats = defaultdict(int)
        ts, (h, w) = self.tile_size, before.shape[1:]
        kept, empty = [], []
        for y in range(0, h - ts + 1, self.stride):
            for x in range(0, w - ts + 1, self.stride):
                bt, at = before[:, y:y + ts, x:x + ts], after[y:y + ts, x:x + ts]
                if bt[1].max() == 0:  # outside the radar footprint
                    stats["no_sar"] += 1
                elif bt[0].max() == 0 and at.max() == 0:  # no fire before or after
                    # keep a fixed share picked by a hash of the tile
                    if int(hashlib.md5(f"{name}:{y}:{x}".encode()).hexdigest()[:8], 16) < EMPTY_KEEP * 2**32:
                        stats["kept_empty"] += 1
                        empty.append((y, x))
                    else:
                        stats["empty_mask"] += 1
                elif bt[0].min() == UINT16_MAX and at.min() == UINT16_MAX:  # all burned means nothing to learn
                    stats["saturated"] += 1
                else:
                    stats["kept"] += 1
                    kept.append((y, x))
        return {"kept": kept, "empty": empty, "stats": dict(stats), "lonlat": [float(xs[0]), float(ys[0])]}

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, idx):
        t = self.tiles[idx]
        image, target = t.read()
        sample = {"image": image, "target": target, "scalars": t.scalars}
        if self.augment is not None:
            sample = self.augment(sample)
        out = [torch.from_numpy(np.array(sample["image"], np.float32)),
               torch.from_numpy(np.array(sample["target"], np.float32))]
        if sample["scalars"] is not None:
            out.append(torch.from_numpy(np.array(sample["scalars"], np.float32)))
        return tuple(out)


def _in_alaska(lon, lat):
    return lon < -141.0 and lat > 51.0  # mainland Alaska for west of the Yukon border


def split_by_region(dataset, region="alaska", years=None):
    """validate on Alaska fires (only from `years` if given), train on the rest; None if a side is empty."""
    years = set(years or [])
    if years and not any(t.year in years and _in_alaska(*t.lonlat) for t in dataset.tiles):
        return None
    train_idx, val_idx = [], []
    for i, t in enumerate(dataset.tiles):
        held = _in_alaska(*t.lonlat) and (not years or t.year in years)
        (val_idx if held else train_idx).append(i)
    return (train_idx, val_idx) if train_idx and val_idx else None


def region_of(lon, lat):
    """rough region of a point whether its alaska, canada or the lower 48."""
    if _in_alaska(lon, lat):
        return "alaska"
    return "canada" if lat > 49.0 else "us"


def split_mixed(dataset, val_frac=0.15):
    """hold out val_frac of the fires in every region and season (alaska, canada, us x year), train on the rest.

    fires are picked by a hash of their id and not in a random draw. this is so the same fire stays in the same half
    when fires are added or the job is rerun. regions or seasons with fewer than 4 fires are all trained on.
    """
    first = {}
    for t in dataset.tiles:
        first.setdefault(t.fire_id, t)
    groups = defaultdict(list)
    for fid, t in first.items():
        groups[(region_of(*t.lonlat), t.year)].append(fid)
    rank = lambda fid: hashlib.md5(str(fid).encode()).hexdigest()  # noqa: E731
    val_fires = set()
    for fids in groups.values():
        if len(fids) >= 4:
            val_fires.update(sorted(fids, key=rank)[:max(1, round(len(fids) * val_frac))])
    val_idx = [i for i, t in enumerate(dataset.tiles) if t.fire_id in val_fires]
    train_idx = [i for i, t in enumerate(dataset.tiles) if t.fire_id not in val_fires]
    return (train_idx, val_idx) if train_idx and val_idx else None


def split_by_fire(dataset, val_frac=0.2, seed=42):
    """random split by fire, so no fire is in both halves."""
    fires = sorted({t.fire_id for t in dataset.tiles})
    np.random.default_rng(seed).shuffle(fires)
    val_fires = set(fires[:max(1, round(len(fires) * val_frac))])
    val_idx = [i for i, t in enumerate(dataset.tiles) if t.fire_id in val_fires]
    train_idx = [i for i, t in enumerate(dataset.tiles) if t.fire_id not in val_fires]
    return train_idx, val_idx


def scored_only(dataset, idx):
    """idx without the no-fire tiles: they are trained on but not scored, so scores stay comparable
    with runs from before they were kept (and the spread cap zeroes most of them anyway)."""
    return [i for i in idx if not dataset.tiles[i].empty]


def verify_split(dataset, train_idx, val_idx) -> dict:
    """raise if a fire is in both splits; return split sizes."""
    train_fires = {dataset.tiles[i].fire_id for i in train_idx}
    val_fires = {dataset.tiles[i].fire_id for i in val_idx}
    assert not train_fires & val_fires, f"fires in both train and val: {sorted(train_fires & val_fires)[:5]}"
    return {"n_train_tiles": len(train_idx), "n_val_tiles": len(val_idx),
            "n_train_fires": len(train_fires), "n_val_fires": len(val_fires)}


class TileStitcher:
    """blends overlapping tile predictions with a window to avoid seams."""

    def __init__(self, height, width, tile_size, stride):
        self.acc = np.zeros((height, width))
        self.wsum = np.zeros((height, width))
        # weights fall from 1 in the middle of a tile to near 0 at its edges
        w = np.clip(np.hanning(tile_size + 2)[1:-1], 1e-3, None)
        self.window = np.outer(w, w)

    def add(self, tile, row, col):
        h, w = tile.shape
        self.acc[row:row + h, col:col + w] += tile * self.window
        self.wsum[row:row + h, col:col + w] += self.window

    def result(self):
        return (self.acc / np.maximum(self.wsum, 1e-9)).astype(np.float32)


def tile_positions(height, width, tile_size, stride):
    """tile origins; the last row/col is flush with the edge."""
    ys = list(range(0, height - tile_size + 1, stride))
    xs = list(range(0, width - tile_size + 1, stride))
    if ys[-1] != height - tile_size:
        ys.append(height - tile_size)
    if xs[-1] != width - tile_size:
        xs.append(width - tile_size)
    return [(y, x) for y in ys for x in xs]


class D4Augment:
    """random rotation and flip of a sample. east and south vector channels and scalars turn with it."""

    def __init__(self, scalar_vector_pairs=None, image_vector_pairs=None, seed=None):
        self.scalar_pairs = scalar_vector_pairs or []
        self.image_pairs = image_vector_pairs or []
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _vec(u, v, k, flip):
        # +v points down the image. a quarter turn maps (u, v) to (v, -u)
        if flip:
            u = -u
        for _ in range(k):
            u, v = v, -u
        return u, v

    def __call__(self, sample):
        k, flip = int(self.rng.integers(0, 4)), bool(self.rng.integers(0, 2))  # 0 to 3 quarter turns and maybe a mirror
        if k == 0 and not flip:
            return sample
        out = dict(sample)
        for key in ("image", "target"):
            x = np.flip(sample[key], -1) if flip else sample[key]
            out[key] = np.ascontiguousarray(np.rot90(x, k, axes=(-2, -1)))
        for ui, vi in self.image_pairs:
            out["image"][[ui, vi]] = np.stack(self._vec(out["image"][ui], out["image"][vi], k, flip))
        if self.scalar_pairs and sample["scalars"] is not None:
            out["scalars"] = sc = sample["scalars"].copy()
            for ui, vi in self.scalar_pairs:
                sc[ui], sc[vi] = self._vec(sc[ui], sc[vi], k, flip)
        return out
