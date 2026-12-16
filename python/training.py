# trains the u net on the tiles from dataset.py. each epoch it trains on the training fires, scores
# using the held out fires, and saves the epoch with the best newF1 (new burn only) as best_model.pth.
# the pipeline's train step runs it and copies the result to checkpoints/best_model_24h.pth (or 48h).
# it also saves last.pth after every epoch so a stopped run carries on from there when started again with the same settings.

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

from dataset import D4Augment, FireDataset, scored_only, split_by_fire, split_by_region, split_mixed, verify_split
from layers import PIXEL_SIZE, STAGES, channel_names, describe, resolve, scalar_names, spread_cap_px, vector_pairs
from metrics import SegmentationMetrics, build_loss, format_metrics
from model import amp_enabled, build_model, describe_device, resolve_device

DEFAULT_CONFIG = {
    "arch": "unet",
    "base_ch": 32,
    "depth": 4,
    "tile_size": 200,  # 4 km room for 24 h of spread
    "stride": 200,  # 100 = 4x the tiles per epoch mostly overlapping
    "batch_size": 16,
    "lr": 3e-4,
    "weight_decay": 1e-4,
    "epochs": 60,
    "warmup_epochs": 3,
    "patience": 12,
    "amp": True,
    "num_workers": None,  # none = 4 on a GPU and 0 on CPU. each worker copies the datasets RAM
    "seed": 42,
    "new_weight": 3.0,  # loss weight of newly burned pixels. 1 = off
}


def compute_train_stats(dataset, train_idx, max_tiles=4000):
    """per channel mean/std over the training tiles (a fixed random sample if there are many)."""
    if len(train_idx) > max_tiles:
        train_idx = np.random.default_rng(0).choice(train_idx, max_tiles, replace=False)
    print(f"channel stats: reading {len(train_idx)} tiles...", flush=True)
    s = s2 = n = 0
    for k, i in enumerate(train_idx, 1):
        if k % 500 == 0:
            print(f"channel stats: {k}/{len(train_idx)} tiles", flush=True)
        x = dataset.tiles[i].image
        x = x.reshape(x.shape[0], -1).astype(np.float64)
        s, s2, n = s + x.sum(1), s2 + (x ** 2).sum(1), n + x.shape[1]  # running sums for mean and spread
    mean = s / n
    return mean.astype(np.float32), np.sqrt(np.maximum(s2 / n - mean ** 2, 0)).astype(np.float32)


def train_epoch(model, loader, criterion, optimizer, scheduler, scaler, device, normalize, mask_idx=0):
    model.train()
    total, n, wait, t_end = 0.0, 0, 0.0, time.time()
    pbar = tqdm(loader, desc="train", leave=False)
    for batch in pbar:
        wait += time.time() - t_end  # time spent waiting for tiles
        # image, target and weather, set to None when the model uses no weather
        x, y, s = (*[b.to(device, non_blocking=True) for b in batch], None)[:3]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):  # 16 bit math on the gpu
            loss = criterion(model(normalize(x), s), y, x[:, mask_idx:mask_idx + 1] > 0.5)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # cap each step so one odd batch cant wreck the model
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total += loss.item() * len(x)
        n += len(x)
        pbar.set_postfix(loss=f"{loss.item():.4f}", data_wait=f"{wait / (n // len(x)):.2f}s")
        t_end = time.time()
    return total / max(n, 1)


@torch.no_grad()
def validate(model, loader, criterion, device, normalize, mask_idx=0, capped=False):
    """loss, whole outline metrics, new burn only metrics (new_*), and copy_f1: the score from
    just copying the start outline, the baseline the model has to beat.

    capped: the loader is a _ValView, and predicted spread beyond the spread cap is zeroed before
    scoring, as the app does. new_within_cap is the share of real new burn inside the cap.
    """
    model.eval()
    metrics, new_metrics = SegmentationMetrics(), SegmentationMetrics()
    total, n, copy, inside = 0.0, 0, np.zeros(3), np.zeros(2)
    for batch in tqdm(loader, desc="val", leave=False):
        batch = [b.to(device, non_blocking=True) for b in batch]
        near = batch.pop(2) if capped else None  # _ValView puts the cap mask third
        x, y, s = (*batch, None)[:3]
        was = x[:, mask_idx:mask_idx + 1] > 0.5  # burned at the start
        out = model(normalize(x), s)
        total += criterion(out, y, was).item() * len(x)
        n += len(x)
        if near is not None:
            new = (y > 0.5) & ~was
            inside += [int((new & near).sum()), int(new.sum())]
            out = out.float().masked_fill(~near, -30.0)  # sigmoid(-30) is 0: no spread past the cap
        metrics.update(out, y)
        if (~was).any():
            new_metrics.update(out[~was], y[~was])
        tgt = y > 0.5
        copy += [int((was & tgt).sum()), int((was & ~tgt).sum()), int((~was & tgt).sum())]  # hits, false alarms, misses
    res, nb = metrics.compute(), new_metrics.compute()
    for k in ("f1", "iou", "precision", "recall", "ap"):
        res["new_" + k] = nb.get(k, float("nan"))
    res["new_positive_rate"] = nb["positive_rate"]
    res["new_best_threshold"] = nb.get("best_threshold", 0.5)  # the gui's cutoff (inference.cutoff)
    res["copy_f1"] = 2 * copy[0] / max(2 * copy[0] + copy[1] + copy[2], 1)
    if capped:
        res["new_within_cap"] = inside[0] / max(inside[1], 1)
    return total / max(n, 1), res


class _ValView(Dataset):
    """unaugmented tiles with the spread cap mask third: (image, target, near, [scalars])."""

    def __init__(self, base, cap_px):
        self.base, self.cap_px = base, cap_px

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        self.base.augment = None
        image, target, *rest = self.base[idx]
        t = self.base.tiles[idx]
        return (image, target, torch.from_numpy(t.reader.near(t.row, t.col, self.cap_px)), *rest)


class _AugmentView(Dataset):
    """the shared FireDataset with this split's augmentation."""

    def __init__(self, base, augment):
        self.base, self.augment = base, augment

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        self.base.augment = self.augment  # one dataset in memory, two ways of reading it
        return self.base[idx]


def train(cfg, data_dir, checkpoint_dir="checkpoints", val_region=None, val_years=None, fresh=False,
          horizon_hours=24):
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    device = resolve_device(cfg.get("device"))
    if cfg["num_workers"] is None:
        cfg = {**cfg, "num_workers": 4 if device.type == "cuda" else 0}
    if device.type == "cuda":
        # fixed tile size. let cuDNN pick the fastest kernels, TF32 for the fp32 parts.
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    print(f"device: {describe_device(device)}")

    layers = resolve(cfg["layers"])
    print(f"layers: {layers}, prediction window: {horizon_hours} h")
    if scalar_names(layers):
        # wind etc. enter through FiLM, its (east, south) vector turns with the tile.
        from weather import vector_pairs as scalar_vector_pairs
        cfg = {**cfg, "n_scalars": len(scalar_names(layers)), "scalar_names": scalar_names(layers),
               "scalar_vector_pairs": scalar_vector_pairs(scalar_names(layers))}

    base = FireDataset(data_dir, tile_size=cfg["tile_size"], stride=cfg["stride"], layers=layers,
                       horizon_hours=horizon_hours)
    cfg["horizon_hours"] = horizon_hours

    split, split_desc = None, f"validate on {val_region} fires"
    if val_region == "mixed":
        split = split_mixed(base)
        split_desc = "15% of fires from every region and season"
    elif val_region and val_years:
        split = split_by_region(base, val_region, val_years)
        if split:
            split_desc += f" from {', '.join(map(str, val_years))}"
        else:
            print(f"WARNING: no {val_region} fires from {', '.join(map(str, val_years))}; "
                  f"validating on all {val_region} fires instead.")
    if val_region and val_region != "mixed" and not split:
        split = split_by_region(base, val_region)
    if split:
        train_idx, val_idx = split
    else:
        train_idx, val_idx = split_by_fire(base, seed=cfg["seed"])
        split_desc = "random 20% of fires"
    val_idx = scored_only(base, val_idx)  # tiles without fire are trained on not scored
    report = verify_split(base, train_idx, val_idx)
    print(f"split: {split_desc}: {report}")
    n_empty = sum(base.tiles[i].empty for i in train_idx)
    print(f"no-fire tiles in training: {n_empty} of {len(train_idx)}")
    cap_px = spread_cap_px(None, horizon_hours)
    cfg["spread_cap_km"] = cap_px * PIXEL_SIZE / 1000.0  # the app and evaluate.py read it from the checkpoint
    print(f"scoring with predicted spread capped at {cfg['spread_cap_km']:g} km from the start outline")

    img_pairs = vector_pairs(layers)  # aspect etc. must rotate with the imagery
    train_aug = D4Augment(cfg.get("scalar_vector_pairs"), img_pairs, seed=cfg["seed"])
    train_ds = Subset(_AugmentView(base, train_aug), train_idx)
    val_ds = Subset(_ValView(base, cap_px), val_idx)

    mean, std = compute_train_stats(base, train_idx)
    names = channel_names(layers)
    for i, name in enumerate(names):
        if name.startswith(("lc_", "fb_")) or name == "from_landfire":  # already 0/1; a missing class has std 0
            mean[i], std[i] = 0.0, 1.0
    std = np.maximum(std, 1e-6)  # never divide by 0
    print(f"channel means: {np.round(mean, 4)}\nchannel stds:  {np.round(std, 4)}")
    mean_t, std_t = (torch.tensor(a, device=device).view(1, -1, 1, 1) for a in (mean, std))
    normalize = lambda x: (x - mean_t) / std_t  # noqa: E731

    cfg = {**cfg, "in_channels": len(names), "layers": layers, "channel_names": names, "sar": "opera"}
    val_points = sorted({base.tiles[i].data_point for i in val_idx})  # saved so resuming checks the split

    # --tiles-per-epoch is a fresh random subset each epoch for shorter epochs on slow machines.
    n_epoch = cfg.get("tiles_per_epoch") or 0
    sampler = torch.utils.data.RandomSampler(train_ds, num_samples=n_epoch) if 0 < n_epoch < len(train_ds) else None
    workers, pin = cfg["num_workers"], device.type == "cuda"
    train_loader = DataLoader(train_ds, cfg["batch_size"], shuffle=sampler is None, sampler=sampler,
                              num_workers=workers, pin_memory=pin, drop_last=True,
                              persistent_workers=workers > 0)
    val_loader = DataLoader(val_ds, cfg["batch_size"], num_workers=workers, pin_memory=pin)

    model = build_model(cfg).to(device)
    print(f"model: {cfg['arch']} with {sum(p.numel() for p in model.parameters()):,} parameters")
    criterion = build_loss(cfg)
    # adamw with a small weight decay, the usual choice for a u net
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    steps = max(len(train_loader), 1)
    warmup, total = cfg["warmup_epochs"] * steps, cfg["epochs"] * steps
    # per batch schedule: linear warmup, then cosine decay.
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: (step + 1) / max(warmup, 1) if step < warmup
                                                  else 0.5 * (1 + np.cos(np.pi * min((step - warmup) / max(total - warmup, 1), 1.0))))
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled(device, cfg["amp"]))

    os.makedirs(checkpoint_dir, exist_ok=True)
    best_score, best, history, since_improved, start = -1.0, {"f1": -1.0, "epoch": -1}, [], 0, 1

    # resume from last.pth if it is from this same run.
    last_path = os.path.join(checkpoint_dir, "last.pth")
    run_key = json.dumps({"cfg": {k: v for k, v in cfg.items() if k not in ("num_workers", "device", "epochs")},
                          "val": val_points}, sort_keys=True, default=str)
    if os.path.isfile(last_path) and not fresh:
        last = torch.load(last_path, map_location=device, weights_only=False)
        if last["run_key"] == run_key:
            model.load_state_dict(last["model_state_dict"])
            optimizer.load_state_dict(last["optimizer_state_dict"])
            scheduler.load_state_dict(last["scheduler_state_dict"])
            if last["scaler_state_dict"]:
                scaler.load_state_dict(last["scaler_state_dict"])
            history, best, best_score = last["history"], last["best"], last["best_score"]
            since_improved, start = last["since_improved"], last["epoch"] + 1
            print(f"resuming after epoch {last['epoch']} (best so far: epoch {best['epoch']})")
        else:
            print("found last.pth from a run with other settings or data; starting over")

    for epoch in range(start, cfg["epochs"] + 1):
        t0 = time.time()
        tr_loss = train_epoch(model, train_loader, criterion, optimizer, scheduler, scaler, device, normalize,
                              names.index("mask"))
        va_loss, m = validate(model, val_loader, criterion, device, normalize, names.index("mask"), capped=True)
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss,
                        **{k: v for k, v in m.items() if isinstance(v, float)}})
        print(f"epoch {epoch:3d}/{cfg['epochs']}  train={tr_loss:.4f} val={va_loss:.4f}  " + format_metrics(m)
              + f"  lr={scheduler.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s")

        # new_f1 is the new burn only and can't be gamed by copying the input. f1 if there was no new burn.
        score = m["new_f1"] if m["new_f1"] == m["new_f1"] else m["f1"]  # x == x is false only for nan
        if score > best_score:
            best_score, best, since_improved = score, {"epoch": epoch, **m}, 0
            torch.save({"model_state_dict": model.state_dict(), "config": cfg, "epoch": epoch,
                        "normalizer": {"mean": mean.tolist(), "std": std.tolist()},
                        "metrics": {k: v for k, v in m.items() if isinstance(v, (int, float))},
                        "split": report, "val_data_points": val_points},
                       os.path.join(checkpoint_dir, "best_model.pth"))
            print(f"  -> new best (new_f1={score:.4f}), checkpoint saved")
        else:
            since_improved += 1
        if since_improved >= cfg["patience"]:  # 12 epochs with no new best: more would not help
            print(f"early stopping: no improvement for {cfg['patience']} epochs")
            break
        torch.save({"run_key": run_key, "epoch": epoch, "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(), "scaler_state_dict": scaler.state_dict(),
                    "history": history, "best": best, "best_score": best_score,
                    "since_improved": since_improved}, last_path + ".part")
        os.replace(last_path + ".part", last_path)

    if os.path.isfile(last_path):  # finished: the next run starts fresh
        os.remove(last_path)
    with open(os.path.join(checkpoint_dir, "history.json"), "w") as f:
        json.dump({"config": cfg, "history": history, "best": best}, f, indent=2)
    print(f"\nbest epoch {best['epoch']}: " + format_metrics(best))
    return model, best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--arch", default="unet", choices=["unet"])
    p.add_argument("--layers", default="base", help="stage name (see --list-layers) or comma list")
    p.add_argument("--list-layers", action="store_true", help="print the layers and stages, then exit")
    p.add_argument("--epochs", type=int, default=DEFAULT_CONFIG["epochs"])
    p.add_argument("--batch-size", type=int, default=DEFAULT_CONFIG["batch_size"])
    p.add_argument("--tile-size", type=int, default=DEFAULT_CONFIG["tile_size"])
    p.add_argument("--stride", type=int, default=DEFAULT_CONFIG["stride"])
    p.add_argument("--tiles-per-epoch", type=int, default=0, help="random tiles per epoch (0 = all)")
    p.add_argument("--horizon", type=int, default=24, choices=[24, 48], help="prediction window, hours")
    p.add_argument("--val-region", default=None, choices=["alaska", "mixed"],
                   help="alaska: validate on alaska fires; mixed: 15%% of fires from every region and season")
    p.add_argument("--val-years", default="", help="with --val-region: only that region's fires from these years")
    p.add_argument("--fresh", action="store_true", help="ignore last.pth and start from scratch")
    p.add_argument("--device", default=None, help="cpu | cuda | cuda:N")
    p.add_argument("--num-workers", type=int, default=None, help="data loader processes")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--new-weight", type=float, default=DEFAULT_CONFIG["new_weight"],
                   help="loss weight of newly burned pixels vs. already-burning ones (1 = equal)")
    args = p.parse_args()

    if args.list_layers:
        print(describe(args.layers) + "\n\nstages:\n" + "\n".join(f"  {k:<8} {v}" for k, v in STAGES.items()))
        return
    cfg = {**DEFAULT_CONFIG, "arch": args.arch, "epochs": args.epochs, "batch_size": args.batch_size,
           "tile_size": args.tile_size, "stride": args.stride, "num_workers": args.num_workers,
           "layers": args.layers,
           "amp": not args.no_amp, "device": args.device, "tiles_per_epoch": args.tiles_per_epoch,
           "new_weight": args.new_weight}
    train(cfg, "finalized_dataset", args.checkpoint_dir, val_region=args.val_region, fresh=args.fresh,
          horizon_hours=args.horizon, val_years=[int(y) for y in args.val_years.split(",") if y.strip()])


if __name__ == "__main__":
    main()
