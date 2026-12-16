# loads a trained model and predicts where a fire spreads. the image is cut into overlapping
# tiles and each tile is scored by the u net. the tiles are then put back into one probability map.
# wkt_processing calls run_full_inference for the gui and the checkpoint also stores the cutoff and
# input layers so the gui builds the same inputs the model was trained on.

from __future__ import annotations

import asyncio
import os

import numpy as np
import torch

from dataset import TileStitcher, tile_positions
from layers import build_stack, resolve
from model import build_model, describe_device, resolve_device

HORIZON = int(os.environ.get("EMBERCAST_HORIZON") or 24)  # prediction window that the API serves can be 24h or 48h
CHECKPOINT = os.environ.get("EMBERCAST_CHECKPOINT") or f"checkpoints/best_model_{HORIZON}h.pth"


def require_model() -> str:
    if not os.path.isfile(CHECKPOINT):
        raise ValueError(f"No model at {CHECKPOINT} yet. Train one with: "
                         f"docker compose run --rm pipeline --steps train --horizon {HORIZON}")
    return CHECKPOINT


def checkpoint_layers() -> list[str]:
    ckpt = torch.load(require_model(), map_location="cpu", weights_only=False)
    return resolve(ckpt["config"]["layers"])


def cutoff(checkpoint_path: str | None = None) -> float:
    """probability above which the gui shows a pixel as burning.

    the cutoff that scored best on new spread of our held out fires (since run 4) is 
    0.5 where newF1 is scored not the whole outline cutoff (0.84 for run 3): that one
    is tuned on ground already burning and hid most predicted spread. EMBERCAST_CUTOFF overrides it.
    """
    if os.environ.get("EMBERCAST_CUTOFF"):
        return float(os.environ["EMBERCAST_CUTOFF"])
    ckpt = torch.load(checkpoint_path or require_model(), map_location="cpu", weights_only=False)
    return float(ckpt.get("metrics", {}).get("new_best_threshold", 0.5))


def spread_cap(checkpoint_path: str | None = None, horizon_hours: float = HORIZON) -> int:
    """pixels from today's outline past which predicted spread is dropped (layers.spread_cap_px)."""
    from layers import spread_cap_px
    ckpt = torch.load(checkpoint_path or require_model(), map_location="cpu", weights_only=False)
    return spread_cap_px(ckpt["config"], horizon_hours)


def load_model(checkpoint_path: str = CHECKPOINT, device="cpu"):
    """returns (model, config, normalize)."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()  # eval: no dropout or batch statistics updates
    # each channel is scaled by the mean and spread measured on the training data
    mean = torch.tensor(ckpt["normalizer"]["mean"], dtype=torch.float32).view(1, -1, 1, 1).to(device)
    std = torch.tensor(ckpt["normalizer"]["std"], dtype=torch.float32).view(1, -1, 1, 1).to(device)
    return model, cfg, lambda x: (x - mean) / std


@torch.no_grad()
def predict_array(image: np.ndarray, model, normalize=None, scalars=None, tile_size: int = 100,
                  stride: int | None = None, batch_size: int = 16, device="cpu",
                  progress=None, cfg: dict | None = None) -> np.ndarray:
    """tiled inference on a raw (C, H, W) raster to (H, W) probs."""
    stride = stride or tile_size // 2
    _, H0, W0 = image.shape
    pad_h, pad_w = max(0, tile_size - H0), max(0, tile_size - W0)  # images smaller than one tile
    image = np.pad(image, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
    H, W = image.shape[1:]
    img = build_stack(image, resolve(cfg.get("layers") or "base"))  # whole image, like training

    positions = tile_positions(H, W, tile_size, stride)
    stitcher = TileStitcher(H, W, tile_size, stride)
    if scalars is not None:
        scalars = torch.tensor(np.asarray(scalars, np.float32)).view(1, -1).to(device)
    for start in range(0, len(positions), batch_size):
        chunk = positions[start:start + batch_size]
        t = torch.from_numpy(np.stack([img[:, y:y + tile_size, x:x + tile_size] for y, x in chunk]))
        t = t.to(device)
        if normalize is not None:
            t = normalize(t)
        s = scalars.expand(len(chunk), -1) if scalars is not None else None
        probs = torch.sigmoid(model(t, s)).squeeze(1).cpu().numpy()  # logits to 0..1
        for (y, x), p in zip(chunk, probs):
            stitcher.add(p, y, x)
        if progress:
            progress(min(start + batch_size, len(positions)), len(positions))
    return stitcher.result()[:H0, :W0]  # drop the padding


def to_uint8(prob: np.ndarray) -> np.ndarray:
    return np.clip(prob * 255.0, 0, 255).astype(np.uint8)


async def run_full_inference(data, queue=None, scalars=None):
    """whole raster inference in a thread; EMBERCAST_STRIDE trades quality for speed."""
    device = resolve_device()
    print(f"[inference] device: {describe_device(device)}")
    model, cfg, normalize = load_model(require_model(), device)
    tile = int(cfg.get("tile_size") or 100)
    stride = int(os.environ.get("EMBERCAST_STRIDE", tile // 2))
    loop = asyncio.get_running_loop()
    last = [-1]

    def progress(done, total):
        pct = 100 * done // total // 10 * 10  # report in steps of 10%
        if queue is not None and pct != last[0]:
            last[0] = pct
            # this runs in the worker thread; the queue belongs to the server's event loop
            loop.call_soon_threadsafe(queue.put_nowait, f"text:Running inference... {pct}%")

    if queue is not None:
        await queue.put(f"text:Running {cfg.get('arch', 'model')} over the full raster "
                        f"({tile}px tiles, {stride}px stride)...")
    return await asyncio.to_thread(predict_array, data, model, normalize, scalars=scalars,
                                   tile_size=tile, stride=stride, device=str(device),
                                   progress=progress, cfg=cfg)
