"""K-fold cross-validation over the development set (the train + val frames; the test frames are in no fold).

Why cross-validation: the val split has only 147 images, so one val score moves by about 0.02 from one training run or
epoch to the next. With k folds every dev image is a validation image exactly once, the k fold scores are averaged
(less noise), and every image gets an out-of-fold prediction from a model that never saw it (used by the label audit
in annotate.py). The k fold models are also combined into an ensemble (ensemble.py).

How the folds are made (`make_folds`):
* whole scene groups stay in one fold (a scene = all copies of a frame + neighbouring video frames, the `scene` column
  of manifest.csv), so no fold is validated on a scene it was trained on;
* the assignment is greedy: large scenes first, then scenes with rare classes, each scene to the fold that still needs
  most of what it contains (boxes of every class and images), so the folds are balanced per class;
* it uses the merged RFT labels (objects.csv), which do not change when reviewed corrections are added, so the folds
  stay the same in every review round and every cross-validation run.

`link_dataset` builds the YOLO folder of one fold (or of the whole dev set) from hard links: no extra disk space.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import SPLITS, TRASH_CLASSES

FOLDS_FILE = "folds.csv"  # in every exported dataset folder (written by 02_dataset_preparation.ipynb)


def _greedy_folds(counts, n_frames, k, rng, big_scene):
    """One greedy assignment of scenes (rows of `counts`: boxes per class) to k folds. Returns (fold per scene,
    imbalance): imbalance = sum over the classes and the image count of (max - min over the folds) / mean."""
    target_cls = counts.sum(0) / k
    target_img = n_frames.sum() / k
    have_cls, have_img = np.zeros((k, counts.shape[1])), np.zeros(k)
    rarity = ((counts > 0) / np.maximum(counts.sum(0), 1)).max(1)
    noise = rng.random(len(counts))
    # large scenes first (hardest to place), then scenes with rare classes, then larger ones; random within ties
    weight = np.round(rarity * (0.8 + 0.4 * noise), 4)  # rarity, randomly perturbed by +-20 % in every try
    order = sorted(range(len(counts)), key=lambda i: (n_frames[i] <= big_scene, -weight[i], -n_frames[i], noise[i]))
    fold = np.zeros(len(counts), int)
    for i in order:
        c, n = counts[i], n_frames[i]
        need = ((target_cls - have_cls) / np.maximum(target_cls, 1) * (c > 0)).sum(1)
        need += (target_img - have_img) / target_img
        f = int(np.argmax(need + 1e-6 * rng.random(k)))
        fold[i] = f
        have_cls[f] += c
        have_img[f] += n
    def spread(x):
        return (x.max(0) - x.min(0)) / np.maximum(x.mean(0), 1e-9)

    return fold, float(spread(have_cls).sum() + spread(have_img[:, None]).sum())


def make_folds(manifest, objects, k=5, seed=42, classes=TRASH_CLASSES, big_scene=10, tries=300):
    """Assign every dev frame (split train or val in `manifest`) to one of k folds.

    manifest : the dataset's manifest.csv (columns split, image, scene)
    objects  : the merged RFT objects (columns copy_group, cls, decision); only `keep` boxes of `classes` count
    tries    : number of randomised greedy assignments; the most balanced one is kept (deterministic for a seed)
    Returns a DataFrame image, stem, split, scene, fold (0..k-1), one row per dev frame.
    """
    rng = np.random.default_rng(seed)
    dev = manifest[manifest.split != "test"][["image", "split", "scene"]].copy()
    dev["stem"] = dev.image.str[:-4]
    dev["scene"] = dev.scene.astype(str)
    kept = objects[(objects.decision == "keep") & objects.cls.isin(classes)]
    per_frame = (kept.groupby(["copy_group", "cls"]).size().unstack(fill_value=0)
                 .reindex(columns=classes, fill_value=0))
    per_frame.index = per_frame.index.astype(str).str.zfill(6)
    per_scene = per_frame.reindex(dev.stem, fill_value=0).groupby(dev.scene.values).sum()
    n_frames = dev.groupby("scene").size().reindex(per_scene.index).to_numpy(float)
    counts = per_scene.to_numpy(float)
    best = min((_greedy_folds(counts, n_frames, k, rng, big_scene) for _ in range(tries)), key=lambda t: t[1])
    dev["fold"] = dev.scene.map(dict(zip(per_scene.index, best[0]))).astype(int)
    return dev[["image", "stem", "split", "scene", "fold"]].sort_values("stem").reset_index(drop=True)


def load_folds(dataset_dir):
    """The folds.csv of an exported dataset (image, stem, split, scene, fold)."""
    p = Path(dataset_dir) / FOLDS_FILE
    if not p.exists():
        raise FileNotFoundError(f"{p} not found - run 02_dataset_preparation.ipynb (it writes the folds)")
    return pd.read_csv(p, dtype={"stem": str, "scene": str})


def fold_balance(folds, dataset_dir, classes=TRASH_CLASSES):
    """Images and boxes per class of every fold, counted in the dataset's current label files."""
    rows = []
    for r in folds.itertuples():
        lf = Path(dataset_dir) / "labels" / r.split / f"{r.stem}.txt"
        cls = [int(line.split()[0]) for line in lf.read_text().splitlines() if line.strip()]
        rows.append({"fold": r.fold, "images": 1, **{c: cls.count(i) for i, c in enumerate(classes)}})
    t = pd.DataFrame(rows).groupby("fold").sum()
    t["boxes"] = t[list(classes)].sum(axis=1)
    return t


def members_of_fold(folds, fold):
    """(stem, source split, destination split) of the fold dataset `fold`: train = the other folds, val = this fold."""
    return [(r.stem, r.split, "val" if r.fold == fold else "train") for r in folds.itertuples()]


def members_of_dev(folds):
    """All dev frames in the training split (the final model). Val = the original val frames, i.e. images the model
    trains on: only there because Ultralytics needs a val split; its numbers are not a held-out score."""
    return [(r.stem, r.split, "train") for r in folds.itertuples()] + \
        [(r.stem, r.split, "val") for r in folds.itertuples() if r.split == "val"]


def _link(src, dst):
    """Hard link (no extra disk space), copy if that is not possible."""
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def link_dataset(src, dst, members, with_test=True):
    """Build the YOLO dataset `dst` from hard links into the exported dataset `src`.

    members   : (stem, source split, destination split) tuples
    with_test : also link src's test split (never used for any choice)
    Rebuilt from scratch every time: a re-export of `src` replaces its files, which old links would not see.
    """
    src, dst = Path(src), Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    for sub in ("images", "labels"):
        for s in SPLITS:
            (dst / sub / s).mkdir(parents=True)
    members = list(members)
    if with_test:
        members += [(p.stem, "test", "test") for p in sorted((src / "images" / "test").glob("*.jpg"))]
    for stem, s_in, s_out in members:
        _link(src / "images" / s_in / f"{stem}.jpg", dst / "images" / s_out / f"{stem}.jpg")
        _link(src / "labels" / s_in / f"{stem}.txt", dst / "labels" / s_out / f"{stem}.txt")
    cfg = yaml.safe_load((src / "data.yaml").read_text())
    cfg["path"] = str(dst.resolve())
    (dst / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    return dst / "data.yaml"
