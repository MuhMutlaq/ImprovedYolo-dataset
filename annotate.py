#!/usr/bin/env python
"""Improve the annotations of the RFT trash datasets: find missing boxes and audit the existing ones
(see src/imageprocessing/annotation.py for the procedure and the annotation guideline).

One review round N:
  1. `propose --round N` (GPU, ~1.5 h on an RTX 3070): trains one helper model (YOLO26l, 60 epochs) per
     cross-validation fold on the current labels, each in its own process. Every train / val image is predicted by the
     helper that never trained on it (out-of-fold), every test image by all helpers (fused with WBF). Writes
     annotations/roundN_candidates.csv with two kinds of review items, and numbered review sheets:
       missing : confident predictions that overlap no existing box -> accept | reject | ignore | relabel:<class>
       audit   : existing boxes the out-of-fold model disagrees with -> keep | reject | ignore | relabel:<class>
  2. Review the sheets and write one "<id> <decision>" line per item into annotations/roundN_review.txt.
  3. Run 02_dataset_preparation.ipynb again: it applies the decisions of all rounds to the datasets.

Usage (from the project folder):
    .venv/bin/python annotate.py status                   # decisions per round / split / kind
    .venv/bin/python annotate.py propose --round 2        # helpers + predictions + review items + sheets
    .venv/bin/python annotate.py sheets --round 2         # (re)draw the review sheets only
    .venv/bin/python annotate.py propose --round 2 --smoke   # 1-epoch helpers on 10 %: checks that everything runs
"""
import argparse
import shutil
import subprocess
import sys

import pandas as pd

from imageprocessing import (ANNOTATIONS_DIR, DATASETS_DIR, PROJECT_ROOT, SPLITS, TRASH_CLASSES, annotation,
                             dataset_dir)
from imageprocessing.folds import link_dataset, load_folds, members_of_fold

HELPERS = DATASETS_DIR / "_label_helpers"  # helper datasets, runs, predictions and review sheets (generated)
PREFIX = {"train": "T", "val": "V", "test": "E"}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="decisions per round, split and kind")
    p = sub.add_parser("propose", help="train the helpers of a round, write its review items + sheets")
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--epochs", type=int, default=60, help="training epochs of each helper")
    p.add_argument("--model", default="yolo26l.pt", help="helper model")
    p.add_argument("--conf", type=float, default=0.05, help="lowest confidence of a prediction that is kept")
    p.add_argument("--review-conf", type=float, default=0.15,
                   help="missing-object candidates above this confidence are put on the review sheets (round 1: "
                        "below 0.15 only about 1 in 4 was a real object)")
    p.add_argument("--max-overlap", type=float, default=0.3,
                   help="a prediction is a missing-object candidate only if its overlap (IoU, or the share of either "
                        "box inside the other) with every existing box stays below this")
    p.add_argument("--smoke", action="store_true", help="1-epoch helpers on 10 %% of the images, output in "
                                                        "datasets/_label_helpers/roundN_smoke (annotations/ untouched)")
    s = sub.add_parser("sheets", help="(re)draw the review sheets of a round")
    s.add_argument("--round", type=int, required=True)
    return ap.parse_args()


# ----------------------------------------------------------------------------------------------- state of the labels
def current_labels(src, upto):
    """The current boxes of the dataset `src` (ids, classes, pixels), rebuilt from objects.csv and the reviewed rounds
    <= upto, and checked against the dataset's label files (the notebook must have applied those rounds)."""
    objects = pd.read_csv(src / "objects.csv", dtype={"copy_group": str})
    reviewed = annotation.load_reviewed(TRASH_CLASSES, upto=upto)
    obj, comp = annotation.apply_reviews(objects, reviewed)
    manifest = pd.read_csv(src / "manifest.csv")
    split_of = dict(zip(manifest.image.str[:-4], manifest.split))
    existing = annotation.existing_boxes(obj, comp, split_of, TRASH_CLASSES)
    n_files = sum(len(p.read_text().splitlines()) for s in SPLITS for p in (src / "labels" / s).glob("*.txt"))
    if n_files != len(existing):
        raise SystemExit(f"{src.name}: {n_files} boxes in the label files but {len(existing)} after applying the "
                         f"reviews of rounds <= {upto} - run 02_dataset_preparation.ipynb first")
    painted = pd.concat([t[t.decision.str.startswith("ambiguous")] for t in (obj, comp)])
    return existing, reviewed, painted, split_of


def known_boxes(existing, reviewed, painted):
    """image -> every box that is already decided: current labels, every earlier review item, painted-out regions."""
    known = {}
    for df, img_col in ((existing, "image"), (reviewed, "image"), (painted, "copy_group")):
        for image, g in df.groupby(df[img_col].astype(str).str.zfill(6)):
            known.setdefault(image, []).extend(g[annotation.BOX_COLS].to_numpy(float).tolist())
    return known


# ----------------------------------------------------------------------------------------------- commands
def status():
    reviewed = annotation.load_reviewed(TRASH_CLASSES)
    if not len(reviewed):
        print("no review round yet")
        return
    print(pd.crosstab([reviewed["round"], reviewed.kind, reviewed.split], reviewed.decision, margins=True).to_string())
    acc = reviewed[(reviewed.kind == "missing") & (reviewed.decision == "accept")]
    print(f"\naccepted missing boxes per class:\n{pd.crosstab(acc.final_cls, acc.split, margins=True).to_string()}")


def train_helpers(src, folds, out, args):
    """One helper per fold, each in its own process (frees all GPU memory in between). Returns the best.pt paths."""
    weights = []
    for f in sorted(folds.fold.unique()):
        data = link_dataset(src, out / f"fold{f}", members_of_fold(folds, f))
        run = out / "runs" / f"fold{f}"
        cmd = [sys.executable, str(PROJECT_ROOT / "train.py"), "--preset", "helper", "--model", args.model,
               "--data", str(data), "--project", str(run.parent), "--name", run.name, "--epochs", str(args.epochs),
               "--patience", str(args.epochs), "--skip-eval"]
        if args.smoke:
            cmd += ["--fraction", "0.1", "--close-mosaic", "0", "--epochs", "1", "--patience", "1"]
        print(f"\n===== helper {f + 1}/{folds.fold.nunique()}: trained without fold {f} "
              f"({(folds.fold != f).sum()} images), predicts its {(folds.fold == f).sum()} images =====", flush=True)
        print("$ " + " ".join(cmd[1:]), flush=True)
        subprocess.run(cmd, check=True, cwd=PROJECT_ROOT)
        weights.append(run / "weights" / "best.pt")
    return weights


def propose(args):
    from imageprocessing.gpu import fix_wsl_cuda

    fix_wsl_cuda()
    from imageprocessing import ensemble
    from imageprocessing.training import use_fork_workers

    use_fork_workers()
    src = dataset_dir("canny", "completed")
    out = HELPERS / (f"round{args.round}_smoke" if args.smoke else f"round{args.round}")
    items_csv = out / "candidates.csv" if args.smoke else ANNOTATIONS_DIR / f"round{args.round}_candidates.csv"
    if items_csv.exists() and not args.smoke:
        raise SystemExit(f"{items_csv} exists already")
    existing, reviewed, painted, split_of = current_labels(src, args.round - 1)
    folds = load_folds(src)
    print(f"round {args.round}: {len(existing)} current boxes, {len(reviewed)} items of earlier rounds, "
          f"{folds.fold.nunique()} folds over {len(folds)} train+val images", flush=True)
    weights = train_helpers(src, folds, out, args)

    print("\n===== out-of-fold predictions (test-time augmentation) =====", flush=True)
    preds, test_parts = [], []
    test_paths = sorted((src / "images" / "test").glob("*.jpg"))
    for f, w in enumerate(weights):
        own = folds[folds.fold == f]
        p = ensemble.predict(w, [src / "images" / r.split / f"{r.stem}.jpg" for r in own.itertuples()],
                             conf=args.conf, agnostic=True, augment=True)
        preds.append(p.assign(model=f"round-{args.round} helper of fold {f} ({args.model}, out-of-fold)"))
        test_parts.append(ensemble.predict(w, test_paths, conf=args.conf, agnostic=True, augment=True))
        print(f"helper {f}: {len(p)} boxes on its {len(own)} images", flush=True)
    test = ensemble.fuse_predictions(test_parts)
    test = test[test.conf >= args.conf]
    preds.append(test.assign(model=f"round-{args.round} helpers of all {len(weights)} folds, fused (WBF)"))
    preds = pd.concat(preds, ignore_index=True)
    preds["split"] = preds.image.map(split_of)
    out.mkdir(parents=True, exist_ok=True)
    preds.to_csv(out / "predictions.csv", index=False)

    # missing objects
    named = preds.assign(cls=preds.cls.map(dict(enumerate(TRASH_CLASSES))))
    known = known_boxes(existing, reviewed, painted)
    items = []
    for split in SPLITS:
        c = annotation.suppress_duplicates(annotation.find_candidates(named[named.split == split], known,
                                                                      max_overlap=args.max_overlap))
        c = c.assign(kind="missing", flags="", model_cls="", target="", split=split)
        c.insert(0, "cid", [f"{args.round}{PREFIX[split]}{i:03d}" for i in range(1, len(c) + 1)])
        items.append(c)
    # audit of the existing boxes
    audit = annotation.audit_boxes(existing, preds, TRASH_CLASSES)
    model_of = preds.drop_duplicates("image").set_index("image").model
    for split in SPLITS:
        a = audit[audit.split == split].sort_values(["flags", "image"]).reset_index(drop=True)
        a = a.assign(kind="audit", model=a.image.map(model_of).fillna("no prediction"))
        a.insert(0, "cid", [f"{args.round}A{PREFIX[split]}{i:03d}" for i in range(1, len(a) + 1)])
        items.append(a)
    items = pd.concat(items, ignore_index=True).assign(round=args.round)
    items[annotation.ITEM_COLS].to_csv(items_csv, index=False)
    miss = items[items.kind == "missing"]
    print(f"\n{len(items)} review items -> {items_csv}")
    print("missing-object candidates (all / above the review confidence):")
    print(pd.DataFrame({"all": miss.groupby("split").size(),
                        f"conf > {args.review_conf}": miss[miss.conf > args.review_conf].groupby("split").size()}
                       ).reindex(list(SPLITS)).fillna(0).astype(int).to_string())
    print("audit flags of existing boxes:")
    print(pd.crosstab(audit["flags"], audit["split"]).to_string() if len(audit) else "none")
    draw_sheets(args.round, items_csv=items_csv, out=out / "review", review_conf=args.review_conf)


def draw_sheets(rnd, items_csv=None, out=None, review_conf=0.15):
    items_csv = items_csv or ANNOTATIONS_DIR / f"round{rnd}_candidates.csv"
    out = out or HELPERS / f"round{rnd}" / "review"
    items = pd.read_csv(items_csv, dtype={"image": str, "target": str}).fillna({"flags": "", "model_cls": "",
                                                                                 "target": ""})
    if "kind" not in items:
        items["kind"] = "missing"
    src_plain = dataset_dir("plain", "completed")  # the review is easier on the original pixels
    existing, reviewed, painted, _ = current_labels(src_plain, rnd - 1)
    known = known_boxes(existing, reviewed.iloc[:0], painted.iloc[:0])  # green = the current labels only
    shutil.rmtree(out, ignore_errors=True)
    for split in SPLITS:
        for kind in ("missing", "audit"):
            c = items[(items.split == split) & (items.kind == kind)]
            if kind == "missing" and rnd > 1:
                c = c[c.conf > review_conf]  # lower-confidence candidates are not reviewed (rarely real objects)
            paths = annotation.review_sheets(c, src_plain / "images" / split, out, known=known,
                                             prefix=f"{kind}_{split}")
            print(f"{split:5s} {kind:7s}: {len(c):4d} items on {len(paths)} sheets")
    print(f"review sheets: {out}; write the decisions to annotations/round{rnd}_review.txt")


def main():
    args = parse_args()
    if args.command == "status":
        status()
    elif args.command == "propose":
        propose(args)
    else:
        draw_sheets(args.round)


if __name__ == "__main__":
    main()
