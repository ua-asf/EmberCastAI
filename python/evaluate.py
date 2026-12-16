# scores saved models on the held out alaska fires of the current dataset
# so models trained on different data are compared on exactly the same fires to show accurate growth.
# this prints the same numbers training does. newF1 is the one that really matters here.
# predicted spread more than the spread cap of 3 km per day from the start outline is zeroed first 
# as the app does. doing --no-cap scores without it which is the way run 3 and earlier were scored. 
# no-fire tiles are never scored. python3 evaluate.py checkpoints/best_model_24h_run2.pth checkpoints/best_model_24h.pth

from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader, Subset

from dataset import FireDataset, region_of, scored_only, split_by_region, split_mixed
from inference import load_model
from layers import PIXEL_SIZE, spread_cap_px
from metrics import build_loss, format_metrics
from model import resolve_device
from training import _AugmentView, _ValView, validate


def evaluate(path, device, data_dir="finalized_dataset", batch_size=32, num_workers=5, val_years=(2022, 2026),
             split_name="alaska", cap=True):
    model, cfg, normalize = load_model(path, device)
    base = FireDataset(data_dir, tile_size=cfg["tile_size"], stride=cfg["stride"], layers=cfg["layers"],
                       horizon_hours=cfg.get("horizon_hours", 24))
    # same seasons training held out (pipeline --val-years) other Alaska years were trained on.
    split = split_mixed(base) if split_name == "mixed" else split_by_region(base, "alaska", val_years)
    if not split:
        raise SystemExit(f"no {split_name} test fires in {data_dir}/")
    trained = torch.load(path, map_location="cpu", weights_only=False).get("split")
    print(f"{path} was validated in training on: {trained}")
    val_idx = scored_only(base, split[1])
    horizon = cfg.get("horizon_hours", 24)
    cap_px = spread_cap_px(cfg, horizon)
    print(f"{path}: " + (f"predicted spread capped at {cap_px * PIXEL_SIZE / 1000:g} km from the start outline"
                         if cap else "no spread cap"))
    print(f"{path}: {len(val_idx)} test tiles from {len({base.tiles[i].fire_id for i in val_idx})} fires, "
          f"{cfg['in_channels']} input channels")
    groups = {"all": val_idx}
    if split_name == "mixed":
        for i in val_idx:
            groups.setdefault(region_of(*base.tiles[i].lonlat), []).append(i)
    out = {}
    for name, idx in groups.items():
        view = _ValView(base, cap_px) if cap else _AugmentView(base, None)
        loader = DataLoader(Subset(view, idx), batch_size, num_workers=num_workers,
                            pin_memory=device.type == "cuda")
        loss, m = validate(model, loader, build_loss(cfg), device, normalize, cfg["channel_names"].index("mask"),
                           capped=cap)
        out[name] = (loss, m, len({base.tiles[i].fire_id for i in idx}))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--device", default=None, help="cpu | cuda | cuda:N")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=5)
    p.add_argument("--val-years", default="2022,2026", help="Alaska seasons to score on ('' = all)")
    p.add_argument("--split", default="alaska", choices=["alaska", "mixed"],
                   help="alaska: held-out alaska seasons; mixed: 15%% of fires from every region and season")
    p.add_argument("--no-cap", action="store_true",
                   help="don't zero predicted spread past the spread cap (how run 3 and earlier were scored)")
    args = p.parse_args()
    device = resolve_device(args.device)
    results = [(path, evaluate(path, device, batch_size=args.batch_size, num_workers=args.num_workers,
                               val_years=[int(y) for y in args.val_years.split(",") if y.strip()],
                               split_name=args.split, cap=not args.no_cap))
               for path in args.checkpoints]
    which = ("15% of fires from every region and season" if args.split == "mixed"
             else f"held-out Alaska fires ({args.val_years or 'all years'})")
    print("\n" + "=" * 70 + f"\nSame {which} for every model (newF1 = new spread, the one that matters):")
    for path, out in results:
        print(path)
        for name, (loss, m, n) in out.items():
            within = f"  real new burn inside the cap: {m['new_within_cap']:.1%}" if "new_within_cap" in m else ""
            print(f"  {name:7} {n:4d} fires  val={loss:.4f} " + format_metrics(m) + within)


if __name__ == "__main__":
    main()
