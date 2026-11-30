"""Evaluation of a trained run (called by train.py after training, or with --eval-only).

best.pt is evaluated on
* val and test with the completed labels, in three inference modes: `nms` (one-to-many head + NMS, the default),
  `nms_free` (YOLO26's one-to-one head) and `tta` (NMS + test-time augmentation). The mode with the best VALIDATION
  mAP50 is chosen; test only reports the final numbers;
* test with the original RFT labels (same images, without the completed boxes): comparable with earlier runs;
* train (NMS): only to measure the generalisation gap, never used for a choice;
* val turned by 90 degrees (every image mirrored at its diagonal): robustness to object orientation;
* the external images in examples/ (in no split): saved with their detections.

Files in runs/<run>/evaluation/: summary.json, metrics_all_modes.csv, per_class_test.csv, test_final/ (confusion
matrix, PR curves), external/ (annotated external images + detections.csv).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from . import EXAMPLES_DIR
from .training import best_epoch_info, use_fork_workers

EVAL_MODES = {  # YOLO26 has two heads: one-to-many (+NMS, the default) and the NMS-free one-to-one head
    "nms": ("NMS (default)", {}),
    "nms_free": ("NMS-free head", {"nms": False}),
    "tta": ("NMS + test-time augmentation", {"augment": True}),
}
METRICS = ("precision", "recall", "F1", "mAP50", "mAP50-95")


def transposed_copy(data_yaml, split, out_root):
    """A copy of one split with every image (and box) mirrored at the main diagonal, i.e. turned by 90 degrees: the
    objects then lie across the direction the RFT cameras filmed them in. Images are stored as PNG (no re-compression).
    """
    cfg = yaml.safe_load(Path(data_yaml).read_text())
    root = Path(cfg.get("path") or Path(data_yaml).parent)
    img_out, lab_out = Path(out_root) / "images" / split, Path(out_root) / "labels" / split
    img_out.mkdir(parents=True, exist_ok=True)
    lab_out.mkdir(parents=True, exist_ok=True)
    for p in sorted((root / "images" / split).glob("*.jpg")):
        cv2.imwrite(str(img_out / f"{p.stem}.png"), np.ascontiguousarray(np.swapaxes(cv2.imread(str(p)), 0, 1)))
        rows = [r.split() for r in (root / "labels" / split / f"{p.stem}.txt").read_text().splitlines() if r.strip()]
        (lab_out / f"{p.stem}.txt").write_text("".join(f"{c} {y} {x} {h} {w}\n" for c, x, y, w, h in rows))
    out = Path(out_root) / "data.yaml"
    out.write_text(yaml.safe_dump({"path": str(out_root), "train": f"images/{split}", "val": f"images/{split}",
                                   "names": cfg["names"]}))
    return out


def external_images(model, out_dir, enhance=None, imgsz=640, conf=0.25, **mode_kwargs):
    """Detections on every image in examples/ (processed exactly like the training images). Returns a DataFrame."""
    files = sorted(p for p in EXAMPLES_DIR.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in files:
        img = cv2.imread(str(p))
        if img is None:
            continue
        x = enhance(img) if enhance else img
        r = model.predict(x, imgsz=imgsz, conf=conf, verbose=False, **mode_kwargs)[0]
        cv2.imwrite(str(out_dir / f"{p.stem}_pred.jpg"), r.plot())
        for c, s, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
            rows.append({"image": p.name, "class": model.names[int(c)], "conf": round(s, 3),
                         **{k: round(v, 1) for k, v in zip(("x1", "y1", "x2", "y2"), b)}})
        if not len(r.boxes):
            rows.append({"image": p.name, "class": None, "conf": None})
    det = pd.DataFrame(rows)
    det.to_csv(out_dir / "detections.csv", index=False)
    return det


def evaluate(run_dir, data_yaml, original_yaml=None, imgsz=640, batch=8, device="0", enhance=None, target=0.80):
    """Evaluate runs/<run>/weights/best.pt (see the module docstring). Returns the summary dict."""
    from ultralytics import YOLO

    use_fork_workers()
    run_dir = Path(run_dir)
    best = run_dir / "weights" / "best.pt"
    if not best.exists():
        raise SystemExit(f"{best} not found - train first")
    out_dir = run_dir / "evaluation"
    model = YOLO(str(best))
    rows = []

    def score(split, mode, data=data_yaml, label=None, plots=False, name=None):
        m = model.val(data=str(data), split=split, imgsz=imgsz, batch=batch, plots=plots, verbose=False,
                      project=str(out_dir), name=name or f"{label or split}_{mode}", exist_ok=True, device=device,
                      workers=4, **EVAL_MODES[mode][1])
        p, r = float(m.box.mp), float(m.box.mr)
        rows.append({"split": label or split, "mode": mode, "precision": p, "recall": r,
                     "F1": 2 * p * r / (p + r + 1e-9), "mAP50": float(m.box.map50), "mAP50-95": float(m.box.map)})
        return m

    for split, modes in (("train", ["nms"]), ("val", list(EVAL_MODES)), ("test", list(EVAL_MODES))):
        for mode in modes:
            score(split, mode)
    table = pd.DataFrame(rows)
    val_rows = table[table.split == "val"].set_index("mode")
    chosen = val_rows["mAP50"].idxmax()  # chosen on validation only; test stays a held-out check

    if original_yaml and Path(original_yaml).exists():
        score("test", chosen, data=original_yaml, label="test_original_labels")
    tmp = out_dir / "_val_transposed_data"
    score("val", "nms", data=transposed_copy(data_yaml, "val", tmp), label="val_turned_90")
    shutil.rmtree(tmp)
    m = score("test", chosen, plots=True, name="test_final", label="test_final")
    per_class = pd.DataFrame(m.summary())
    table = pd.DataFrame(rows)
    by = table.drop_duplicates(["split", "mode"], keep="last").set_index(["split", "mode"])

    def get(split, mode):
        return {k: float(by.loc[(split, mode), k]) for k in METRICS}
    test = get("test", chosen)
    summary = {
        "weights": str(best), "data": str(data_yaml),
        "best_epoch": best_epoch_info(run_dir),
        "inference_mode": EVAL_MODES[chosen][0], "inference_kwargs": EVAL_MODES[chosen][1],
        "train (nms)": get("train", "nms"), "val": get("val", chosen), "test": test,
        "gap train-val mAP50 (nms)": by.loc[("train", "nms"), "mAP50"] - by.loc[("val", "nms"), "mAP50"],
        "val turned by 90 degrees (nms)": get("val_turned_90", "nms"),
        "target_mAP50": target, "target_reached": bool(test["mAP50"] >= target),
    }
    if ("test_original_labels", chosen) in by.index:
        summary["test with the original labels"] = get("test_original_labels", chosen)
    det = external_images(model, out_dir / "external", enhance=enhance, imgsz=imgsz, **EVAL_MODES[chosen][1])
    summary["external images"] = {img: [f"{r['class']} {r['conf']:.2f}" for _, r in g.iterrows()
                                        if pd.notna(r["class"])] for img, g in det.groupby("image")} if len(det) else {}

    table.to_csv(out_dir / "metrics_all_modes.csv", index=False)
    per_class.to_csv(out_dir / "per_class_test.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print_summary(summary, table, per_class)
    return summary


def fold_eval(run_dir, data_yaml, imgsz=640, batch=8, device="0"):
    """Cross-validation fold: best.pt on the fold's validation images in the three inference modes.

    Scored like the final test (crossval.py --final): model.predict() at validation settings (conf 0.001) and the
    Ultralytics AP code (ensemble.evaluate_predictions), so CV, test and ensemble numbers are directly comparable.
    (Ultralytics' own validator loads images differently and runs in FP16; on this data it reports about 0.01-0.02
    lower mAP50 for the same model. The AP computation itself is identical: checked on the validator's predictions.)
    Writes runs/<cv>/fold<k>/fold_eval.json: the metrics per mode, the epoch best.pt comes from and the training speed.
    Only validation images: the test split is evaluated once, at the very end.
    """
    from . import TRASH_CLASSES, ensemble

    use_fork_workers()
    run_dir = Path(run_dir)
    root = Path(yaml.safe_load(Path(data_yaml).read_text())["path"])
    paths = sorted((root / "images" / "val").glob("*.jpg"))
    truth = ensemble.ground_truth(root / "labels" / "val", [p.stem for p in paths])
    modes = {}
    for mode, (_, kw) in EVAL_MODES.items():
        preds = ensemble.predict(run_dir / "weights" / "best.pt", paths, conf=0.001, imgsz=imgsz, batch=batch,
                                 device=device, **kw)
        m, per_class = ensemble.evaluate_predictions(preds, truth, TRASH_CLASSES)
        modes[mode] = {**m, "per_class_mAP50": dict(zip(per_class.Class, per_class.mAP50))}
    hist = pd.read_csv(run_dir / "results.csv")
    hist.columns = [c.strip() for c in hist.columns]
    result = {"best_epoch": best_epoch_info(run_dir), "s_per_epoch": float(hist.time.diff().median()),
              "val_images": len(paths), "modes": modes}
    (run_dir / "fold_eval.json").write_text(json.dumps(result, indent=2))
    line = " | ".join(f"{k} mAP50 {v['mAP50']:.4f}" for k, v in modes.items())
    print(f"fold evaluation (val, best.pt = epoch {result['best_epoch']['epoch']}): {line}", flush=True)
    return result


def print_summary(summary, table, per_class):
    pd.set_option("display.width", 160)
    print("\n=== All evaluations ===")
    print(table.round(4).to_string(index=False))
    print(f"\n=== Per-class results on TEST ({summary['inference_mode']}) ===")
    print(per_class.round(4).to_string(index=False))
    b = summary["best_epoch"]
    print(f"\nbest.pt = epoch {b['epoch']} of {b['epochs_trained']} (highest smoothed val mAP50 {b['score']:.4f})"
          + (f"; at that epoch train mAP50 {b['train mAP50']:.4f}, gap {b['gap']:+.4f}" if "gap" in b else ""))
    print(f"Inference mode chosen on val: {summary['inference_mode']}")
    t = summary["test"]
    print(f"TEST  mAP50 {t['mAP50']:.4f} | mAP50-95 {t['mAP50-95']:.4f} | P {t['precision']:.4f} | "
          f"R {t['recall']:.4f} | F1 {t['F1']:.4f}")
    if "test with the original labels" in summary:
        print(f"TEST with the original RFT labels: mAP50 {summary['test with the original labels']['mAP50']:.4f}")
    print(f"Generalisation gap (NMS): train - val mAP50 {summary['gap train-val mAP50 (nms)']:+.4f}")
    print(f"Robustness: val turned by 90 degrees mAP50 {summary['val turned by 90 degrees (nms)']['mAP50']:.4f}")
    for img, dets in summary["external images"].items():
        print(f"External image {img}: {', '.join(dets) or 'no detection'}")
    print(f"Target test mAP50 >= {summary['target_mAP50']:.2f}: "
          f"{'REACHED' if summary['target_reached'] else 'NOT reached'}")


# ----------------------------------------------------------------------------------------------- final test (crossval)
def _predict_models(weights_list, paths, imgsz, batch, mode_kwargs):
    """Predictions of one model, or the WBF fusion of several (an ensemble), at validation settings (conf 0.001)."""
    from . import ensemble

    parts = [ensemble.predict(w, paths, conf=0.001, imgsz=imgsz, batch=batch, **mode_kwargs) for w in weights_list]
    return parts[0] if len(parts) == 1 else ensemble.fuse_predictions(parts)


def _enhanced_copies(paths, out_dir, enhance):
    """Copies of external images processed like the training images (Canny), so a file list can be predicted."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        cv2.imwrite(str(out_dir / f"{p.stem}.png"), enhance(img) if enhance else img)
        out.append(out_dir / f"{p.stem}.png")
    return out


def final_test(models, label_sets, out_dir, names, mode_kwargs, imgsz=640, batch=8, enhance=None, dev_yaml=None,
               cv_map50=None, check_model=None):
    """The one-time test evaluation of crossval.py --final.

    models     : {name: [weights]}; a list of several weights = their WBF ensemble
    label_sets : {name: dataset folder}; every model is scored on the test split of every dataset (same frames;
                 "corrected" = the reviewed labels, "original" = the merged RFT labels)
    Also: test turned by 90 degrees (corrected labels), the final model's in-sample mAP on all dev images vs the CV
    mAP (generalisation gap) and the external images. Writes test_results.csv, per_class_test.csv,
    predictions_<model>.csv and summary.json to out_dir. Returns the results table.
    """
    from . import ensemble
    from .viz import draw_boxes

    use_fork_workers()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, per_class = [], []
    for lbl, ds in label_sets.items():
        paths = sorted((Path(ds) / "images" / "test").glob("*.jpg"))
        truth = ensemble.ground_truth(Path(ds) / "labels" / "test", [p.stem for p in paths])
        for mname, weights in models.items():
            preds = _predict_models(weights, paths, imgsz, batch, mode_kwargs)
            summ, pc = ensemble.evaluate_predictions(preds, truth, names)
            rows.append({"model": mname, "labels": lbl, "images": len(paths),
                         "boxes": int(sum(len(c) for c, _ in truth.values())), **summ})
            per_class.append(pc.assign(model=mname, labels=lbl))
            if lbl == "corrected":
                preds.to_csv(out_dir / f"predictions_{mname}.csv", index=False)
            print(f"TEST [{lbl:9s} labels] {mname:28s} mAP50 {summ['mAP50']:.4f}  mAP50-95 {summ['mAP50-95']:.4f}  "
                  f"P {summ['precision']:.3f}  R {summ['recall']:.3f}", flush=True)

    corrected = Path(label_sets["corrected"])
    extra = {}
    if check_model:  # for reference: Ultralytics' own validator (FP16, its own image loading) on the same model
        from ultralytics import YOLO

        m = YOLO(str(check_model)).val(data=str(corrected / "data.yaml"), split="test", imgsz=imgsz, batch=batch,
                                       plots=False, verbose=False, workers=4, project=str(out_dir / "_check"),
                                       name="val", exist_ok=True, **mode_kwargs)
        own = next(r for r in rows if r["labels"] == "corrected" and r["model"] == "final model")
        extra["final model, test mAP50: Ultralytics validator vs predict() pipeline"] = [float(m.box.map50),
                                                                                         own["mAP50"]]
        shutil.rmtree(out_dir / "_check", ignore_errors=True)
        print(f"reference: Ultralytics validator mAP50 {m.box.map50:.4f} vs predict() pipeline {own['mAP50']:.4f} "
              "(same AP code; the validator runs FP16 with its own image loading)")

    tmp = out_dir / "_test_turned_90"  # robustness: every test image mirrored at its diagonal (turned by 90 degrees)
    turned = transposed_copy(corrected / "data.yaml", "test", tmp)
    tpaths = sorted((tmp / "images" / "test").glob("*.png"))
    ttruth = ensemble.ground_truth(tmp / "labels" / "test", [p.stem for p in tpaths])
    for mname in [n for n in models if n in ("ensemble (5 folds)", "final model")]:
        summ, _ = ensemble.evaluate_predictions(_predict_models(models[mname], tpaths, imgsz, batch, mode_kwargs),
                                                ttruth, names)
        rows.append({"model": mname, "labels": "corrected, turned 90°", "images": len(tpaths),
                     "boxes": int(sum(len(c) for c, _ in ttruth.values())), **summ})
    shutil.rmtree(tmp, ignore_errors=True)
    del turned

    if dev_yaml and "final model" in models:  # in-sample: the final model on the images it was trained on
        root = Path(yaml.safe_load(Path(dev_yaml).read_text())["path"])
        dpaths = sorted((root / "images" / "train").glob("*.jpg"))
        dtruth = ensemble.ground_truth(root / "labels" / "train", [p.stem for p in dpaths])
        summ, _ = ensemble.evaluate_predictions(_predict_models(models["final model"], dpaths, imgsz, batch,
                                                                mode_kwargs), dtruth, names)
        rows.append({"model": "final model", "labels": "corrected, dev images (trained on)", "images": len(dpaths),
                     "boxes": int(sum(len(c) for c, _ in dtruth.values())), **summ})
        if cv_map50 is not None:
            extra["generalisation gap: in-sample dev mAP50 - CV mAP50"] = summ["mAP50"] - cv_map50

    ext = sorted(p for p in EXAMPLES_DIR.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if ext:
        copies = _enhanced_copies(ext, out_dir / "_external_input", enhance)
        (out_dir / "external").mkdir(exist_ok=True)
        detections = {}
        for mname in [n for n in models if n in ("ensemble (5 folds)", "final model")]:
            preds = _predict_models(models[mname], copies, imgsz, batch, mode_kwargs)
            preds = preds[preds.conf >= 0.25]
            for p in ext:
                d = preds[preds.image == p.stem]
                img = cv2.imread(str(p), cv2.IMREAD_COLOR)
                cv2.imwrite(str(out_dir / "external" / f"{p.stem}_{mname.split()[0]}.jpg"),
                            draw_boxes(img, d.cls.tolist(), d[["x1", "y1", "x2", "y2"]].to_numpy(), names=names,
                                       scores=d.conf.tolist()))
                detections[f"{p.name} ({mname})"] = [f"{names[int(r.cls)]} {r.conf:.2f}" for r in d.itertuples()]
        extra["external images (conf >= 0.25)"] = detections
        shutil.rmtree(out_dir / "_external_input", ignore_errors=True)

    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "test_results.csv", index=False)
    pd.concat(per_class, ignore_index=True).to_csv(out_dir / "per_class_test.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps({"inference_kwargs": mode_kwargs, **extra}, indent=2,
                                                     default=float))
    pd.set_option("display.width", 160)
    print("\n=== TEST (evaluated once) ===")
    print(table.round(4).to_string(index=False))
    for k, v in extra.items():
        print(f"{k}: {v}")
    return table
