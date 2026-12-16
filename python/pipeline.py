"""the one command that takes embercast from nothing to a trained model. it runs all the other scripts
in order. fire outlines from (feds.py), satellite data for each
pair from (create_dataset.py), the extra layers and targets, then training (training.py), and copies the
best model to where the api and gui load. each step skips work that is already done.

    python pipeline.py --data-gb 15                 small demos (laptop)
    python pipeline.py --data-gb 300 --device cuda  GPU (chinook)

--data-gb: GB of satellite data we can pull ( 0 = no limit).
rerunning resumes so built pairs are never re downloaded to save time and data (hopefully).

steps picks a subset:
    perimeters  NASA FEDS perimeters to organized_dataset/
    data        SAR + DEM per pair to finalized_dataset/
    train       U Net to checkpoints/unet_24h/, installed as checkpoints/best_model_24h.pth (or 48h)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # so the other scripts import from this folder wherever it is run from
STEPS = ["perimeters", "data", "train"]
# FEDS near real time perimeters. note that the live feed starts in late 2025
FEDS = {"region": "north_america", "collection": "nrt", "start": "2023-01-01", "end": "2026-10-01"}
MIN_FIRES = 4  # fewer makes the fire level val split noise


def run(script: str, *args) -> int:  # each step is its own process so a crash wont take the others down
    cmd = [sys.executable, os.path.join(HERE, script), *map(str, args)]
    print(f"\n$ {' '.join(cmd[1:])}", flush=True)
    return subprocess.call(cmd)


def banner(text: str):
    print("\n" + "=" * 70 + f"\n  {text}\n" + "=" * 70, flush=True)


def read_json(path: str):
    try:
        with open(path) as f:
            return json.load(f)
    except OSError:
        return None


def count_fires() -> int:
    from wkt_io import get_fires
    return len(get_fires()) if os.path.isdir("organized_dataset") else 0


def built_pairs() -> tuple[int, int]:
    """(pairs, fires) in finalized_dataset/manifest.json."""
    m = (read_json("finalized_dataset/manifest.json") or {}).values()
    return len(m), len({v.get("fire_id") for v in m})


def parse(argv=None):
    p = argparse.ArgumentParser(description="Download, train and install the EmberCast U-Net in one go.",
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("--data-gb", type=float, help="GB this run may download (required for the data step; 0 = no limit)")
    p.add_argument("--steps", default=",".join(STEPS), help=f"comma list from {','.join(STEPS)}")
    g = p.add_argument_group("data")
    g.add_argument("--margin-km", type=float, default=3.0, help="extra area around each fire in new pairs")
    g.add_argument("--workers", type=int, help="fires downloaded at once (default 4)")
    g = p.add_argument_group("train")
    g.add_argument("--epochs", type=int, default=60)
    g.add_argument("--horizon", type=int, default=24, choices=[24, 48], help="prediction window, hours")
    g.add_argument("--tile-size", type=int, default=200, help="px (200 = 4 km)")
    g.add_argument("--batch-size", type=int, default=8)
    g.add_argument("--stride", type=int, help="px between tiles (default = tile size)")
    g.add_argument("--tiles-per-epoch", type=int, default=0, help="random tiles per epoch (0 = all)")
    g.add_argument("--val-region", default="none", choices=["alaska", "mixed", "none"],
                   help="alaska: score on held-out alaska seasons; mixed: 15%% of fires from every region and season")
    g.add_argument("--val-years", default="2022,2026", help="val-region seasons held out for scoring ('' = all)")
    g.add_argument("--fresh", action="store_true", help="start training over")
    g.add_argument("--new-weight", type=float, default=3.0,
                   help="loss weight of newly burned pixels vs. already-burning ones (1 = equal)")
    g.add_argument("--layers", default="terrain", help="terrain | fuel | weather | all")
    g.add_argument("--device", help="cpu | cuda (default: autodetect)")
    g.add_argument("--num-workers", type=int, help="data-loader processes")
    args = p.parse_args(argv)

    args.steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    if set(args.steps) - set(STEPS):
        p.error(f"unknown step in --steps; choose from {STEPS}")
    if "data" in args.steps and args.data_gb is None:
        p.error("--data-gb is required, --data-gb 15 (laptop), 300 (GPU server), 0 (no limit)")
    return args


def main(argv=None):
    args = parse(argv)
    t0 = time.time()

    if "perimeters" in args.steps:
        banner("1/3  Fire perimeters (NASA FEDS)")
        n = count_fires()
        if n:
            print(f"organized_dataset/ already has {n} fires; not downloading again.")
        else:
            rc = run("feds.py", "--region", FEDS["region"], "--collection", FEDS["collection"],
                     "--start", FEDS["start"], "--end", FEDS["end"], "--out", "organized_dataset")
            if rc != 0 or not count_fires():
                sys.exit("Fetching perimeters failed (see above); openveda.cloud may be down, try later.")

    if "data" in args.steps:
        banner(f"2/3  Satellite data (limit {args.data_gb:g} GB)" if args.data_gb else "2/3  Satellite data (no limit)")
        extra = ["--workers", args.workers] if args.workers else []
        rc = run("create_dataset.py", "--max-download-gb", args.data_gb, "--margin-km", args.margin_km, *extra)
        pairs, fires = built_pairs()
        print(f"\nDataset now: {pairs} training pairs from {fires} fires.")
        if rc != 0:
            print("Some fires failed (see above); re-run to retry them.")

    if "train" in args.steps:
        banner("3/3  Training the U-Net")
        pairs, fires = built_pairs()
        if not pairs:
            sys.exit("finalized_dataset/ has no training pairs. Run the data step first (--steps data --data-gb N).")
        if fires < MIN_FIRES:
            sys.exit(f"Only {fires} fires in finalized_dataset/; need {MIN_FIRES}+. Run again with a larger --data-gb.")
        if run("create_dataset.py", "--add-horizon", args.horizon) != 0:
            sys.exit(f"Could not make {args.horizon} h targets (see above); they need organized_dataset/.")
        from layers import resolve, scalar_names, uses_fuels, uses_landcover, uses_previous
        layers = resolve(args.layers)
        # fuels use WorldCover where LANDFIRE has nothing (canada), so land cover comes first
        if (uses_landcover(layers) or uses_fuels(layers)) and run("create_dataset.py", "--add-landcover") != 0:
            sys.exit("Could not fetch land cover (see above). Re-run to retry.")
        if uses_fuels(layers) and run("create_dataset.py", "--add-fuels") != 0:
            sys.exit("Could not build LANDFIRE fuels (see above; needs LANDFIRE_EMAIL). Re-run to retry.")
        if uses_previous(layers) and run("create_dataset.py", "--add-previous") != 0:
            sys.exit("Could not draw the earlier outlines (see above); they need organized_dataset/.")
        if scalar_names(layers) and run("create_dataset.py", "--add-wind") != 0:
            sys.exit("Could not fetch wind (see above). Re-run to retry.")
        h = args.horizon
        trained, served = f"checkpoints/unet_{h}h/best_model.pth", f"checkpoints/best_model_{h}h.pth"
        extra = ["--val-region", args.val_region, "--val-years", args.val_years] if args.val_region != "none" else []
        extra += ["--fresh"] if args.fresh else []
        extra += ["--device", args.device] if args.device else []
        extra += ["--num-workers", args.num_workers] if args.num_workers is not None else []
        rc = run("training.py", "--arch", "unet", "--layers", args.layers, "--epochs", args.epochs,
                 "--checkpoint-dir", os.path.dirname(trained), "--horizon", h,
                 "--tiles-per-epoch", args.tiles_per_epoch,
                 "--tile-size", args.tile_size, "--batch-size", args.batch_size,
                 "--stride", args.stride or args.tile_size, "--new-weight", args.new_weight, *extra)
        if rc in (-9, 137):
            sys.exit(f"Training was killed, almost certainly out of memory. Add --num-workers 0 and/or a "
                     f"smaller --batch-size (now {args.batch_size}), or give Docker more memory "
                     "(Docker Desktop > Settings > Resources).")
        if rc != 0 or not os.path.isfile(trained):
            sys.exit("Training failed; see above.")
        shutil.copy2(trained, served)
        print(f"\nInstalled the model as {served} (the API and GUI use it with EMBERCAST_HORIZON={args.horizon}).")

    banner(f"Done in {(time.time() - t0) / 3600:.1f} h")
    if "train" in args.steps:
        print("Serve it:  docker compose up api")


if __name__ == "__main__":
    main()
