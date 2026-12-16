# this turns a pairs raw bands into the channels that the model reads and names the input choices.
# each layer is built from the raw bands here and STAGES are the presets for --layers. wind
# soil and rain are not images, they're a few scalar numbers per pair. training, evaluation and
# the gui all build inputs here.
# the raw bands are as follows: 0 mask, 1 vv, 2 vh, 3 dem (uint16), after those layers are used, land cover,
# fuels and the outline from about a day earlier.


from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from landcover import FUEL_GROUPS
from landfire import FUEL_FAMILIES
from weather import N_STEPS, STEP_NAMES

UINT16_MAX = 65535.0
PIXEL_SIZE = 20.0  # thats in meters


@dataclass
class Layer:
    channels: list[str]
    build: Callable
    group: str
    description: str
    vector_pairs: list[tuple[str, str]] = field(default_factory=list)  # rotated by augmenting


def _raw(band):
    return lambda raw, ctx: (raw[band].astype(np.float32) / UINT16_MAX)[None]


def _mask(raw, ctx):
    return (raw[0] > UINT16_MAX / 2).astype(np.float32)[None]


def _terrain(raw, ctx):
    """slope and aspect in degrees cached in ctx because both layers need them.

    aspect is 0 for north and turns clockwise and -1 where it is flat.
    """
    if "terrain" not in ctx:
        p = np.pad(raw[3].astype(np.float64), 1, mode="edge")  # copy the edge so every pixel has neighbors
        # height change per meter east (dx) and south (dy) from each pixels 8 neighbors 
        dx = (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:] - p[:-2, :-2] - 2 * p[1:-1, :-2] - p[2:, :-2]) / (8 * PIXEL_SIZE)
        dy = (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:] - p[:-2, :-2] - 2 * p[:-2, 1:-1] - p[:-2, 2:]) / (8 * PIXEL_SIZE)
        slope = np.degrees(np.arctan(np.hypot(dx, dy)))
        aspect = np.where(slope < 1e-6, -1.0, (90.0 - np.degrees(np.arctan2(dy, -dx))) % 360.0)
        ctx["terrain"] = slope.astype(np.float32), aspect.astype(np.float32)
    return ctx["terrain"]


def _slope(raw, ctx):
    return (_terrain(raw, ctx)[0] / 90.0)[None]  # 0 flat to 1 vertical


def _aspect(raw, ctx):
    """(east, south) unit vector; flat cells (0, 0). a vector, unlike an angle, has no jump at 360."""
    aspect = _terrain(raw, ctx)[1]
    flat, rad = aspect < 0, np.radians(aspect)
    return np.stack([np.where(flat, 0.0, np.sin(rad)), np.where(flat, 0.0, -np.cos(rad))]).astype(np.float32)


_FUEL_TABLE = np.zeros((256, len(FUEL_GROUPS)), np.float32)  # WorldCover class to one hot group
for _i, _codes in enumerate(FUEL_GROUPS.values()):
    _FUEL_TABLE[_codes, _i] = 1.0


def _fuel_type(raw, ctx):
    # look up every pixels class in the table at one time and then put the groups first
    return np.moveaxis(_FUEL_TABLE[raw[ctx["band"]["landcover.tif"]].astype(np.int64).clip(0, 255)], -1, 0)


def _fuels(raw, ctx):
    """LANDFIRE fuel group (one hot), canopy cover and base height (0 to 1), and a from-LANDFIRE flag.

    WorldCover fills canada with the fuel group only (canopy 0, flag 0); with no fuels known it's all 0.
    """
    b = ctx["band"]["fuels.tif"]
    fam = raw[b].astype(np.int64)
    onehot = (fam[None] == np.arange(1, len(FUEL_FAMILIES) + 1)[:, None, None]).astype(np.float32)
    cover = raw[b + 1].astype(np.float32) / 100.0
    base = raw[b + 2].astype(np.float32) / 100.0  # decimeters so 100 = 10 m
    lf = (raw[b + 3] == 1).astype(np.float32)
    return np.concatenate([onehot, cover[None], base[None], lf[None]])


def _growth(raw, ctx):
    """ground that burned in about the last day is inside todays outline 

    all 0 when there is no earlier outline like a new fire or a hand drawn one in the gui.
    """
    prev = raw[ctx["band"]["previous.tif"]] > UINT16_MAX / 2
    return ((raw[0] > UINT16_MAX / 2) & ~prev).astype(np.float32)[None]


LAYERS: dict[str, Layer] = {
    "mask": Layer(["mask"], _mask, "fire", "fire perimeter at the current timestep"),
    "vv": Layer(["vv"], _raw(1), "sar", "OPERA RTC VV backscatter, dB (uint16 = (dB+50)*1000)"),
    "vh": Layer(["vh"], _raw(2), "sar", "OPERA RTC VH backscatter, dB (uint16 = (dB+50)*1000)"),
    "dem": Layer(["dem"], _raw(3), "terrain", "elevation, metres"),
    "slope": Layer(["slope"], _slope, "terrain", "terrain slope, derived from the DEM"),
    "aspect": Layer(["aspect_e", "aspect_s"], _aspect, "terrain",
                    "direction the slope faces, as an (east, south) vector",
                    [("aspect_e", "aspect_s")]),
    "fuel_type": Layer(list(FUEL_GROUPS), _fuel_type, "fuel",
                       "ESA WorldCover land cover (tree, shrub, grass, wet/tundra, won't burn)"),
    "fuels": Layer([*FUEL_FAMILIES, "canopy_cover", "canopy_base", "from_landfire"], _fuels, "fuels",
                   "LANDFIRE fuel groups and canopy from the release before the fire (WorldCover in canada)"),
    "growth": Layer(["growth"], _growth, "previous",
                    "ground burned in about the last day (today's outline minus the one ~24 h earlier)"),
}

# per pair numbers fed to the model through FiLM 
SCALAR_LAYERS = {"wind": ["wind_e", "wind_s", "wind_speed", "wind_max", "rh_min", "temp_max"],
                 "soil": ["soil_moist"],
                 # wind, humidity and temperature in each 3h step of the window so a
                 # wind shift or the afternoon dry spell shows
                 "weather_steps": [n for i in range(N_STEPS) for n in (STEP_NAMES["wind_e"][i],
                                   STEP_NAMES["wind_s"][i], STEP_NAMES["rh"][i], STEP_NAMES["temp"][i])],
                 "rain": ["rain"]}

STAGES: dict[str, list[str]] = {
    "base": ["mask", "vv", "vh", "dem"],
    "terrain": ["mask", "vv", "vh", "dem", "slope", "aspect"],
    "no_sar": ["mask", "dem", "slope", "aspect"],  # for testing how much the radar helps
    "fuel": ["mask", "vv", "vh", "dem", "slope", "aspect", "fuel_type"],
    "weather": ["mask", "vv", "vh", "dem", "slope", "aspect", "wind", "soil"],
    # every input. the released models set
    "all": ["mask", "vv", "vh", "dem", "slope", "aspect", "fuels", "growth", "wind", "soil",
            "weather_steps", "rain"],
}


def resolve(layers) -> list[str]:
    """stage name, list, or comma string to layer names."""
    if layers is None:
        layers = "base"
    if isinstance(layers, str):
        layers = [s.strip() for s in layers.split(",") if s.strip()]
    out = []
    for name in layers:
        for sub in STAGES.get(name, [name]):  # a stage expands to its layers
            if sub not in LAYERS and sub not in SCALAR_LAYERS:
                raise ValueError(f"unknown layer '{sub}'. Stages: {sorted(STAGES)}")
            if sub not in out:
                out.append(sub)
    if "mask" not in out:
        raise ValueError("'mask' must be included")
    return out


def image_layers(layers) -> list[str]:
    return [n for n in resolve(layers) if n in LAYERS]


def uses_landcover(layers) -> bool:
    """true if any chosen layer reads landcover.tif (raw band 4)."""
    return any(LAYERS[n].group == "fuel" for n in image_layers(layers))


def uses_fuels(layers) -> bool:
    """true if the chosen layers read fuels.tif (LANDFIRE, or WorldCover in canada)."""
    return any(LAYERS[n].group == "fuels" for n in image_layers(layers))


def uses_previous(layers) -> bool:
    """true if the chosen layers read previous.tif (the outline from about a day earlier)."""
    return any(LAYERS[n].group == "previous" for n in image_layers(layers))


def extra_files(layers) -> list[str]:
    """files read after before.tiff, in raw band order."""
    return (["landcover.tif"] * uses_landcover(layers) + ["fuels.tif"] * uses_fuels(layers)
            + ["previous.tif"] * uses_previous(layers))


EXTRA_BANDS = {"landcover.tif": 1, "fuels.tif": 4, "previous.tif": 1}


def band_starts(layers) -> dict[str, int]:
    """first raw band of each extra file, after the 4 bands of before.tiff."""
    out, i = {}, 4
    for name in extra_files(layers):
        out[name], i = i, i + EXTRA_BANDS[name]
    return out


def scalar_names(layers) -> list[str]:
    return [s for n in resolve(layers) for s in SCALAR_LAYERS.get(n, [])]


def channel_names(layers) -> list[str]:
    return [c for n in image_layers(layers) for c in LAYERS[n].channels]


def vector_pairs(layers) -> list[tuple[int, int]]:
    names = channel_names(layers)
    return [(names.index(a), names.index(b)) for n in image_layers(layers) for a, b in LAYERS[n].vector_pairs]


def build_stack(raw: np.ndarray, layers) -> np.ndarray:
    """raw (bands, H, W) to (C, H, W) float32 model input."""
    # shared by the layers so the slope and aspect are worked out once
    ctx = {"band": band_starts(layers)}
    return np.concatenate([LAYERS[n].build(raw, ctx) for n in image_layers(layers)]).astype(np.float32)


def describe(layers=None) -> str:
    chosen = set(resolve(layers)) if layers else set()
    lines = [f"  {'*' if n in chosen else ' '} {n:<9} {len(l.channels)}ch  {l.description}" for n, l in LAYERS.items()]
    what = {"wind": "wind, humidity, temperature", "soil": "soil moisture",
            "weather_steps": "wind, RH and temperature per 3 h step", "rain": "rain in the window, mm"}
    lines += [f"  {'*' if n in chosen else ' '} {n:<9} {len(f)} numbers per pair ({what[n]})"
              for n, f in SCALAR_LAYERS.items()]
    return "\n".join(lines)


# predicted spread is kept only this close to todays outline. the 3 km per day box margin that
# training pairs and the gui area use. the app and the scoring both apply it.
SPREAD_CAP_M_PER_DAY = 3000.0


def spread_cap_px(cfg: dict | None = None, horizon_hours: float = 24) -> int:
    """the cap in pixels is the checkpoint's own spread_cap_km"""
    km = (cfg or {}).get("spread_cap_km")
    metres = km * 1000.0 if km else SPREAD_CAP_M_PER_DAY * horizon_hours / 24.0
    return int(round(metres / PIXEL_SIZE))


def near_fire(burned: np.ndarray, radius_px: int, block: int = 4) -> np.ndarray:
    """True for pixels within about radius_px of a burned pixel, all False if none burned.

    worked out on blocks of block x block pixels so it is quick enough to run on every scored
    tile. a block counts as burned if any pixel in it is which makes the edge accurate to about 2 blocks.
    """
    burned = np.asarray(burned, bool)
    if block <= 1:
        return _near_exact(burned, radius_px)
    h, w = burned.shape
    hb, wb = -(-h // block), -(-w // block)
    padded = np.zeros((hb * block, wb * block), bool)
    padded[:h, :w] = burned
    coarse = padded.reshape(hb, block, wb, block).any(axis=(1, 3))
    near = _near_exact(coarse, int(round(radius_px / block)))
    return np.repeat(np.repeat(near, block, 0), block, 1)[:h, :w]


def _near_exact(burned: np.ndarray, radius_px: int) -> np.ndarray:
    """the distance along each row to the nearest burned pixel for each column is the nearest row within the radius."""
    h, w = burned.shape
    if not burned.any():
        return np.zeros((h, w), bool)
    far = float(radius_px + 1)
    idx = np.broadcast_to(np.arange(w, dtype=np.float64), (h, w))
    left = np.maximum.accumulate(np.where(burned, idx, -np.inf), axis=1)  # nearest burned column to the left
    right = np.minimum.accumulate(np.where(burned, idx, np.inf)[:, ::-1], axis=1)[:, ::-1]
    row_d = np.minimum(np.minimum(idx - left, right - idx), far)  # inf where a row has none
    best = row_d ** 2
    r2 = row_d ** 2
    for dy in range(1, min(radius_px, h - 1) + 1):
        best[dy:] = np.minimum(best[dy:], r2[:-dy] + dy * dy)
        best[:-dy] = np.minimum(best[:-dy], r2[dy:] + dy * dy)
    return best <= radius_px ** 2
