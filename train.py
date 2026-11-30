#!/usr/bin/env python
"""Train and evaluate the floating-trash detector (YOLO26, COCO-pretrained) on the cleaned, completed RFT dataset.

Build the datasets first with 01_dataset_preparation.ipynb. The defaults are the final recipe
(src/imageprocessing/training.py): YOLO26x, Canny-enhanced images, completed labels, AdamW + weight decay 0.05,
strong augmentation incl. all 8 orientations, best.pt by the 5-epoch mean val mAP50, early stopping.

Usage (from the project folder):
    .venv/bin/python train.py --smoke --clean             # 1-epoch check that everything runs (a few minutes)
    .venv/bin/python train.py                             # final model -> runs/yolo26x_canny_completed
    .venv/bin/python train.py --model yolo26l.pt          # smaller / faster model -> runs/yolo26l_canny_completed
    .venv/bin/python train.py --labels original           # ablation: without the label completion
    .venv/bin/python train.py --variant plain             # ablation: without the Canny enhancement
    .venv/bin/python train.py --eval-only                 # evaluate runs/<name>/weights/best.pt again

Every TrainConfig field is an option (--epochs, --batch, --lr0, --weight-decay, --scale, --mixup, --transpose, ...;
see --help). Give the run a new --name when you change single settings. An interrupted run continues from its last
finished epoch when the same command is started again. Look at the results with 02_results.ipynb.
"""
import argparse
import os
import shutil
from dataclasses import fields
from pathlib import Path

from imageprocessing import RUNS_DIR, SPLITS, dataset_dir
from imageprocessing.gpu import fix_wsl_cuda

fix_wsl_cuda()  # must run before torch is imported

import yaml  # noqa: E402

from imageprocessing.training import PRESETS, TrainConfig, auto_batch, train, use_fork_workers  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=list(PRESETS), default="final", help="base configuration (default: final)")
    for f in fields(TrainConfig):
        opt = "--" + f.name.replace("_", "-")
        if f.type in ("bool", bool):
            ap.add_argument(opt, dest=f.name, action=argparse.BooleanOptionalAction, default=None,
                            help=f.metadata["help"])
        else:
            typ = {"int": int, "float": float, "str": str}.get(f.type, f.type)
            ap.add_argument(opt, dest=f.name, type=typ, default=None,
                            help=f"{f.metadata['help']} (default {f.default})")
    ap.add_argument("--name", default=None, help="run folder name (default: <model>_<variant>_<labels>)")
    ap.add_argument("--project", default=str(RUNS_DIR), help="parent folder of the run (default: runs/)")
    ap.add_argument("--target", type=float, default=0.80, help="test mAP50 the final report compares against")
    ap.add_argument("--eval-only", action="store_true", help="skip training, evaluate best.pt")
    ap.add_argument("--skip-eval", action="store_true", help="train only (helper models of annotate.py)")
    ap.add_argument("--fold-eval", action="store_true",
                    help="cross-validation fold (crossval.py): evaluate best.pt on the val split only, in the three "
                         "inference modes -> fold_eval.json")
    ap.add_argument("--smoke", action="store_true", help="quick check: 1 epoch on 10%% of train, run <name>_smoke")
    ap.add_argument("--clean", action="store_true", help="with --smoke: delete the smoke run afterwards")
    args = ap.parse_args()

    values = {f.name: f.default for f in fields(TrainConfig)} | PRESETS[args.preset]
    values |= {f.name: getattr(args, f.name) for f in fields(TrainConfig) if getattr(args, f.name) is not None}
    if args.smoke:
        values |= {"epochs": 1, "patience": 1, "fraction": 0.1, "close_mosaic": 0}
    return args, TrainConfig(**values)


def check_dataset(yaml_path):
    """Fail early if the dataset is missing or an image has no label file (or the reverse); print its size."""
    yaml_path = Path(yaml_path).resolve()
    if not yaml_path.exists():
        raise SystemExit(f"{yaml_path} not found - build the datasets with 01_dataset_preparation.ipynb")
    cfg = yaml.safe_load(yaml_path.read_text())
    root = Path(cfg.get("path") or yaml_path.parent)
    for s in SPLITS:
        imgs = {p.stem for p in (root / "images" / s).glob("*.jpg")}
        labels = {p.stem for p in (root / "labels" / s).glob("*.txt")}
        if not imgs or imgs != labels:
            raise SystemExit(f"{s}: {len(imgs)} images, {len(imgs - labels)} without label, {len(labels - imgs)} "
                             "labels without image - rebuild the dataset with the notebook")
        n_boxes = sum(len(p.read_text().splitlines()) for p in (root / "labels" / s).glob("*.txt"))
        print(f"  {s:5s}: {len(imgs):4d} images, {n_boxes:5d} boxes")
    names = cfg["names"]
    print(f"  classes ({len(names)}): {list(names.values()) if isinstance(names, dict) else names}")
    return yaml_path


def main():
    args, cfg = parse_args()
    use_fork_workers()  # data-loader workers share memory with this process (see training.use_fork_workers)
    import torch

    if cfg.device == "cpu":
        cfg.batch = cfg.batch or 4
        print(f"CPU only (testing) | torch {torch.__version__}")
    else:
        if not torch.cuda.is_available():
            raise SystemExit("No CUDA GPU available (use --device cpu only for a quick test)")
        gpu = torch.cuda.get_device_properties(int(cfg.device))
        cfg.batch = cfg.batch or auto_batch(cfg.model, gpu.total_memory / 1e9)
        print(f"GPU: {gpu.name} ({gpu.total_memory / 1e9:.1f} GB) | torch {torch.__version__} | batch {cfg.batch}")
    cfg.workers = min(cfg.workers, os.cpu_count() or 2)

    data_yaml = check_dataset(cfg.data or dataset_dir(cfg.variant, cfg.labels) / "data.yaml")
    name = args.name or (f"{Path(cfg.model).stem}_{Path(cfg.data).parent.name}" if cfg.data
                         else f"{Path(cfg.model).stem}_{cfg.variant}_{cfg.labels}")
    run_dir = Path(args.project).resolve() / (f"{name}_smoke" if args.smoke else name)
    if not args.eval_only:
        train(cfg, data_yaml, run_dir)
    if args.skip_eval:
        return
    if args.fold_eval:
        from imageprocessing.evaluation import fold_eval

        fold_eval(run_dir, data_yaml, imgsz=cfg.imgsz, batch=cfg.batch, device=cfg.device)
        return

    from imageprocessing.canny import canny_enhance
    from imageprocessing.evaluation import evaluate

    original = None if cfg.data else dataset_dir(cfg.variant, "original") / "data.yaml"
    evaluate(run_dir, data_yaml, original_yaml=original, imgsz=cfg.imgsz, batch=cfg.batch, device=cfg.device,
             enhance=canny_enhance if cfg.variant == "canny" else None, target=args.target)
    if args.smoke:
        print("\nSMOKE TEST PASSED - training, checkpointing and evaluation all run. Real run: drop --smoke.")
        if args.clean:
            shutil.rmtree(run_dir)
            print(f"deleted {run_dir}")


if __name__ == "__main__":
    main()
