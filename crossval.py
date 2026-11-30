#!/usr/bin/env python
"""5-fold cross-validation of the training recipe, then the final model and the one-time test evaluation.

Cross-validation (CV): the 859 train + val frames are split into 5 folds of whole scenes (folds.csv, written by
02_dataset_preparation.ipynb). Fold k's model is trained on the other 4 folds and validated on fold k, so every frame is
validated on exactly once. The mean of the 5 fold scores is a far less noisy estimate than one 147-image val split,
which is what makes a fair comparison of two pretrained checkpoints possible. The test split is not used here.

Usage (from the project folder; every fold runs in its own process, a finished fold is skipped when restarted):
    .venv/bin/python crossval.py --model yolo26x.pt --name cv_yolo26x_coco            # COCO-pretrained
    .venv/bin/python crossval.py --model yolo26x-objv1-150.pt --name cv_yolo26x_o365  # Objects365-pretrained
    .venv/bin/python crossval.py --compare cv_yolo26x_coco cv_yolo26x_o365           # paired per-fold comparison
    .venv/bin/python crossval.py --final cv_yolo26x_o365     # final model on all train+val frames + TEST (once)
    .venv/bin/python crossval.py --model yolo26l.pt --name cvtest --smoke              # 2 folds x 1 epoch check
    .venv/bin/python crossval.py --final cvtest_smoke --smoke

Output in runs/<name>/: fold<k>/ (one training run each, with fold_eval.json), cv_folds.csv (every fold x inference
mode), cv_summary.json (mean +- std, the inference mode chosen by CV, the median best epoch); after --final:
final/ (the model trained on all train+val frames) and final/test/ (test_results.csv, per_class_test.csv, ...).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from imageprocessing import DATASETS_DIR, PROJECT_ROOT, RUNS_DIR, TRASH_CLASSES, dataset_dir
from imageprocessing.folds import link_dataset, load_folds, members_of_dev, members_of_fold

METRICS = ["precision", "recall", "F1", "mAP50", "mAP50-95"]
MODE_KWARGS = {"nms": {}, "nms_free": {"nms": False}, "tta": {"augment": True}}  # = evaluation.EVAL_MODES
OLD_RUNS = {"old: yolo26l, RFT labels": "baseline_yolo26l_human_labels",  # earlier models, for comparison
            "old: yolo26l regularized": "yolo26l_trash_canny"}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="yolo26x.pt", help="pretrained checkpoint to cross-validate")
    ap.add_argument("--name", default=None, help="CV run folder in runs/ (default cv_<model>)")
    ap.add_argument("--variant", default="canny", choices=["canny", "plain"], help="Canny-enhanced or original images")
    ap.add_argument("--labels", default="completed", choices=["completed", "original"],
                    help="reviewed (corrected) labels or the merged RFT labels")
    ap.add_argument("--folds", type=int, nargs="*", default=None, help="only these folds (default: all)")
    ap.add_argument("--batch", type=int, default=0, help="0 = auto")
    ap.add_argument("--compare", nargs=2, metavar=("CV_A", "CV_B"), help="paired comparison of two CV runs")
    ap.add_argument("--final", metavar="CV", help="train the final model of a finished CV run and test it")
    ap.add_argument("--smoke", action="store_true", help="quick check: 2 folds (or the final model) x 1 epoch "
                                                         "on 10 %% of the images; run name gets _smoke")
    return ap.parse_args()


def run(cmd):
    print("$ " + " ".join(str(c) for c in cmd[1:]), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=PROJECT_ROOT)


SMOKE_ARGS = ["--epochs", "1", "--patience", "1", "--fraction", "0.1", "--close-mosaic", "0"]


# ----------------------------------------------------------------------------------------------- cross-validation
def cross_validate(args):
    src = dataset_dir(args.variant, args.labels)
    folds = load_folds(src)
    name = (args.name or f"cv_{Path(args.model).stem}") + ("_smoke" if args.smoke else "")
    cv_dir = RUNS_DIR / name
    cv_dir.mkdir(parents=True, exist_ok=True)
    todo = args.folds if args.folds is not None else ([0, 1] if args.smoke else sorted(folds.fold.unique()))
    config = {"model": args.model, "variant": args.variant, "labels": args.labels, "dataset": str(src),
              "folds": int(folds.fold.nunique()), "preset": "cv", "smoke": args.smoke}
    (cv_dir / "cv_config.json").write_text(json.dumps(config, indent=2))
    print(f"cross-validation {name}: {args.model} on {src.name}, folds {todo} of {folds.fold.nunique()}", flush=True)
    for f in todo:
        run_dir = cv_dir / f"fold{f}"
        if (run_dir / "fold_eval.json").exists():
            print(f"fold {f}: done already ({run_dir})")
            continue
        data = link_dataset(src, DATASETS_DIR / "_cv" / src.name / f"fold{f}", members_of_fold(folds, f))
        print(f"\n===== fold {f + 1}/{folds.fold.nunique()}: train on {(folds.fold != f).sum()} frames, validate on "
              f"{(folds.fold == f).sum()} =====", flush=True)
        cmd = [sys.executable, PROJECT_ROOT / "train.py", "--preset", "cv", "--model", args.model, "--data", data,
               "--project", cv_dir, "--name", run_dir.name, "--fold-eval", "--batch", args.batch]
        run(cmd + (SMOKE_ARGS if args.smoke else []))
    summarize(cv_dir)


def summarize(cv_dir):
    """cv_folds.csv + cv_summary.json from the fold_eval.json files; prints the CV table."""
    cv_dir = Path(cv_dir)
    rows, per_class = [], []
    for p in sorted(cv_dir.glob("fold*/fold_eval.json")):
        e = json.loads(p.read_text())
        f = int(p.parent.name[4:])
        for mode, m in e["modes"].items():
            rows.append({"fold": f, "mode": mode, **{k: m[k] for k in METRICS}, "best_epoch": e["best_epoch"]["epoch"],
                         "epochs_trained": e["best_epoch"]["epochs_trained"], "s_per_epoch": e["s_per_epoch"],
                         "val_images": e["val_images"]})
            per_class.append({"fold": f, "mode": mode, **m["per_class_mAP50"]})
    if not rows:
        raise SystemExit(f"no finished fold in {cv_dir}")
    t = pd.DataFrame(rows)
    t.to_csv(cv_dir / "cv_folds.csv", index=False)
    pd.DataFrame(per_class).to_csv(cv_dir / "cv_per_class.csv", index=False)
    stats = t.groupby("mode")[METRICS].agg(["mean", "std"])
    mode = stats[("mAP50", "mean")].idxmax()  # the inference mode is chosen on the CV folds, never on test
    nms = t[t["mode"] == "nms"]
    config = json.loads((cv_dir / "cv_config.json").read_text())
    summary = {**config, "folds_done": sorted(t.fold.unique().tolist()), "mode": mode,
               "inference_kwargs": MODE_KWARGS[mode],
               "mean": {k: float(stats.loc[mode, (k, "mean")]) for k in METRICS},
               "std": {k: float(stats.loc[mode, (k, "std")]) if len(nms) > 1 else 0.0 for k in METRICS},
               "mean_per_mode": {m: float(stats.loc[m, ("mAP50", "mean")]) for m in stats.index},
               "median_best_epoch": float(nms.best_epoch.median()), "best_epochs": nms.best_epoch.tolist(),
               "s_per_epoch": float(nms.s_per_epoch.median())}
    (cv_dir / "cv_summary.json").write_text(json.dumps(summary, indent=2))
    pd.set_option("display.width", 160)
    print(f"\n=== cross-validation {cv_dir.name} ({len(nms)} folds, val = the fold's frames) ===")
    print(t.pivot_table(index="fold", columns="mode", values="mAP50").round(4).to_string())
    print("mean val mAP50 per inference mode: " + ", ".join(f"{m} {v:.4f}" for m, v in summary["mean_per_mode"]
                                                               .items()))
    print(f"chosen mode: {mode} | CV mAP50 {summary['mean']['mAP50']:.4f} +- {summary['std']['mAP50']:.4f} | "
          f"mAP50-95 {summary['mean']['mAP50-95']:.4f} | P {summary['mean']['precision']:.3f} "
          f"R {summary['mean']['recall']:.3f} | best epochs {summary['best_epochs']} (median "
          f"{summary['median_best_epoch']:.0f}) | {summary['s_per_epoch']:.0f} s/epoch")
    return summary


def compare(a, b):
    """Paired comparison of two CV runs on the same folds (each in the inference mode its CV chose)."""
    sa, sb = (json.loads((RUNS_DIR / n / "cv_summary.json").read_text()) for n in (a, b))
    ta, tb = (pd.read_csv(RUNS_DIR / n / "cv_folds.csv") for n in (a, b))
    va = ta[ta["mode"] == sa["mode"]].set_index("fold")["mAP50"]
    vb = tb[tb["mode"] == sb["mode"]].set_index("fold")["mAP50"]
    d = (vb - va).dropna()
    print(pd.DataFrame({a: va, b: vb, f"{b} - {a}": vb - va}).round(4).to_string())
    print(f"mean difference {d.mean():+.4f} +- {d.std():.4f} (std over the folds); {b} better in "
          f"{(d > 0).sum()}/{len(d)} folds")
    if len(d) < 2 or abs(d.mean()) < d.std():
        print(f"-> no consistent difference (|mean| < std of the per-fold differences): a tie; keep {a}")
    else:
        print(f"-> {b if d.mean() > 0 else a} is better")


# ----------------------------------------------------------------------------------------------- final model + test
def final(args):
    from imageprocessing.gpu import fix_wsl_cuda

    cv_dir = RUNS_DIR / args.final
    summary = json.loads((cv_dir / "cv_summary.json").read_text())
    src = Path(summary["dataset"])
    folds = load_folds(src)
    fold_runs = sorted(cv_dir.glob("fold*/weights/best.pt"))
    if not args.smoke and len(fold_runs) < summary["folds"]:
        raise SystemExit(f"{cv_dir}: only {len(fold_runs)} of {summary['folds']} folds finished")
    epochs = 1 if args.smoke else max(10, int(round(summary["median_best_epoch"])))
    final_dir = cv_dir / "final"
    data = link_dataset(src, DATASETS_DIR / "_cv" / src.name / "dev", members_of_dev(folds))
    print(f"===== final model: {summary['model']} on all {len(folds)} train+val frames for {epochs} epochs "
          f"(the median best epoch of the CV folds), no early stopping =====", flush=True)
    cmd = [sys.executable, PROJECT_ROOT / "train.py", "--preset", "dev", "--model", summary["model"], "--data", data,
           "--project", cv_dir, "--name", final_dir.name, "--epochs", epochs, "--patience", epochs, "--skip-eval",
           "--batch", args.batch]
    run(cmd + (["--fraction", "0.1", "--close-mosaic", "0"] if args.smoke else []))

    fix_wsl_cuda()
    import torch

    from imageprocessing.canny import canny_enhance
    from imageprocessing.evaluation import final_test
    from imageprocessing.training import auto_batch

    batch = args.batch or auto_batch(summary["model"], torch.cuda.get_device_properties(0).total_memory / 1e9)
    models = {"ensemble (5 folds)": fold_runs, "final model": [final_dir / "weights" / "last.pt"]}
    for label, run_name in OLD_RUNS.items():
        if (RUNS_DIR / run_name / "weights" / "best.pt").exists():
            models[label] = [RUNS_DIR / run_name / "weights" / "best.pt"]
    print("\n===== test evaluation (once; inference mode chosen by the CV: "
          f"{summary['mode']}) =====", flush=True)
    final_test(models, {"corrected": src, "original": dataset_dir(summary["variant"], "original")},
               final_dir / "test", TRASH_CLASSES, summary["inference_kwargs"], batch=batch,
               enhance=canny_enhance if summary["variant"] == "canny" else None, dev_yaml=data,
               cv_map50=summary["mean"]["mAP50"], check_model=final_dir / "weights" / "last.pt")


def main():
    args = parse_args()
    if args.compare:
        compare(*args.compare)
    elif args.final:
        final(args)
    else:
        cross_validate(args)
    if args.smoke:
        print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
