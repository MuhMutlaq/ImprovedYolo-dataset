"""Ensembles of detectors: weighted boxes fusion (WBF) and mAP from a table of predictions.

Why an ensemble: the 5 cross-validation fold models were each trained on a different 80 % of the dev images, so their
mistakes differ. Fusing their boxes averages out the individual errors; on small datasets this usually gives a few
points of mAP more than any single model.

Weighted boxes fusion (Solovyev et al., 2021): the boxes of all models are clustered per class (IoU > `iou_thr` with a
cluster's fused box); the fused box is the confidence-weighted mean of its cluster's boxes, its confidence the mean
confidence of the cluster times (number of models that found it / number of models). Unlike NMS, which keeps one box
and drops the others, WBF uses every model's box to place the fused one.

`evaluate_predictions` computes precision, recall, mAP50 and mAP50-95 exactly like Ultralytics' validator: the same
IoU thresholds (0.50, 0.55 ... 0.95), the same greedy prediction-to-label matching (`_match_iou`) and the same
`ap_per_class`, so ensemble numbers are comparable with `model.val()` numbers.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .rft import BOX_COLS, iou_matrix, read_yolo_labels

PRED_COLS = ["image", "cls", "conf", *BOX_COLS]


# ----------------------------------------------------------------------------------------------- predictions
def predict(weights, image_paths, conf=0.001, imgsz=640, batch=8, device=None, agnostic=False, max_det=300,
            **mode_kwargs):
    """Predictions of one model on a list of images: DataFrame image (stem), cls, conf, x1..y2 (pixels).

    The defaults are those of Ultralytics' validation (conf 0.001, up to 300 boxes per image), so the result can be
    scored with `evaluate_predictions`. `mode_kwargs`: the inference mode, e.g. augment=True (TTA) or nms=False.
    Images are fed in chunks of `batch`: Ultralytics stacks a whole list into ONE batch, which runs out of GPU memory.
    """
    import torch
    from ultralytics import YOLO

    model, rows, paths = YOLO(str(weights)), [], [str(p) for p in image_paths]
    for k in range(0, len(paths), batch):
        for r in model.predict(paths[k:k + batch], conf=conf, imgsz=imgsz, agnostic_nms=agnostic, max_det=max_det,
                               verbose=False, device=device, **mode_kwargs):
            b = r.boxes
            for c, s, box in zip(b.cls.tolist(), b.conf.tolist(), b.xyxy.tolist()):
                rows.append((Path(r.path).stem, int(c), float(s), *box))
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return pd.DataFrame(rows, columns=PRED_COLS)


# ----------------------------------------------------------------------------------------------- fusion
def weighted_boxes_fusion(boxes_list, scores_list, labels_list, iou_thr=0.55, skip_box_thr=0.0, weights=None):
    """Fuse the boxes of several models for ONE image.

    boxes_list  : per model an (n, 4) array x1, y1, x2, y2 (any unit, the same for all models)
    scores_list : per model an (n,) array of confidences;  labels_list: per model an (n,) array of class ids
    weights     : optional per-model weights (default all 1)
    Returns (boxes (m, 4), scores (m,), labels (m,)) sorted by descending score.
    """
    n_models = len(boxes_list)
    weights = np.ones(n_models) if weights is None else np.asarray(weights, float)
    rows = [(int(lab), float(s) * weights[m], *map(float, box))
            for m, (bx, sc, lb) in enumerate(zip(boxes_list, scores_list, labels_list))
            for box, s, lab in zip(np.asarray(bx).reshape(-1, 4), sc, lb) if s >= skip_box_thr]
    out_b, out_s, out_l = [], [], []
    if not rows:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
    a = np.array(rows)
    for lab in np.unique(a[:, 0]):
        g = a[a[:, 0] == lab]
        g = g[np.argsort(-g[:, 1], kind="stable")]
        fused, members = [], []  # fused box per cluster, (score, box) rows per cluster
        for s, *box in g[:, 1:]:
            box = np.array(box)
            if fused:
                iou = iou_matrix(box, np.array(fused))[0]
                j = int(iou.argmax())
                if iou[j] > iou_thr:
                    members[j].append((s, box))
                    sc = np.array([m[0] for m in members[j]])
                    fused[j] = (sc[:, None] * np.array([m[1] for m in members[j]])).sum(0) / sc.sum()
                    continue
            fused.append(box)
            members.append([(s, box)])
        for f, mem in zip(fused, members):
            sc = np.array([m[0] for m in mem])
            out_b.append(f)
            out_s.append(sc.mean() * min(len(mem), weights.sum()) / weights.sum())
            out_l.append(int(lab))
    order = np.argsort(-np.array(out_s), kind="stable")
    return np.array(out_b)[order], np.array(out_s)[order], np.array(out_l)[order]


def fuse_predictions(per_model, iou_thr=0.55, skip_box_thr=0.0, max_det=300):
    """WBF of several models' prediction tables (DataFrames with PRED_COLS) image by image. Returns one table."""
    images = sorted(set().union(*(set(p.image) for p in per_model)))
    groups = [dict(tuple(p.groupby("image"))) for p in per_model]
    rows = []
    empty = pd.DataFrame(columns=PRED_COLS)
    for img in images:
        parts = [g.get(img, empty) for g in groups]
        b, s, lab = weighted_boxes_fusion([p[BOX_COLS].to_numpy(float) for p in parts],
                                          [p.conf.to_numpy(float) for p in parts],
                                          [p.cls.to_numpy(int) for p in parts], iou_thr=iou_thr,
                                          skip_box_thr=skip_box_thr)
        rows += [(img, int(c), float(sc), *box) for box, sc, c in zip(b[:max_det], s[:max_det], lab[:max_det])]
    return pd.DataFrame(rows, columns=PRED_COLS)


# ----------------------------------------------------------------------------------------------- scoring
def ground_truth(label_dir, stems, width=416, height=416):
    """{stem: (class ids, pixel boxes)} from the YOLO label files of one split."""
    return {s: read_yolo_labels(Path(label_dir) / f"{s}.txt", width, height) for s in stems}


def evaluate_predictions(preds, truth, names):
    """Precision, recall, F1, mAP50, mAP50-95 (+ per class) of a prediction table against the ground truth.

    preds : DataFrame image, cls, conf, x1..y2 (pixels);  truth: {stem: (classes, boxes)} for EVERY evaluated image
    names : the class names (list, index = class id)
    """
    from ultralytics.utils.metrics import _match_iou, ap_per_class

    iouv = np.linspace(0.5, 0.95, 10)
    tps, confs, pcls, tcls = [], [], [], []
    by_image = dict(tuple(preds.groupby("image")))
    for stem, (gc, gb) in truth.items():
        p = by_image.get(stem)
        tcls.append(np.asarray(gc, int))
        if p is None or not len(p):
            continue
        p = p.sort_values("conf", ascending=False)
        pc, pb = p.cls.to_numpy(int), p[BOX_COLS].to_numpy(float)
        if len(gc):
            iou = iou_matrix(gb, pb) * (np.asarray(gc)[:, None] == pc[None, :])
            tps.append(_match_iou(iou, iouv))
        else:
            tps.append(np.zeros((len(p), len(iouv)), bool))
        confs.append(p.conf.to_numpy(float))
        pcls.append(pc)
    tcls = np.concatenate(tcls) if tcls else np.zeros(0, int)
    if not tps:
        return {"precision": 0.0, "recall": 0.0, "F1": 0.0, "mAP50": 0.0, "mAP50-95": 0.0}, pd.DataFrame()
    tp, conf, pc = np.concatenate(tps), np.concatenate(confs), np.concatenate(pcls)
    _, _, p, r, f1, ap, classes, *_ = ap_per_class(tp, conf, pc, tcls, names=dict(enumerate(names)))
    per_class = pd.DataFrame({"Class": [names[int(c)] for c in classes], "Instances": [int((tcls == c).sum())
                                                                                      for c in classes],
                              "precision": p, "recall": r, "mAP50": ap[:, 0], "mAP50-95": ap.mean(1)})
    mp, mr = float(p.mean()) if len(p) else 0.0, float(r.mean()) if len(r) else 0.0
    summary = {"precision": mp, "recall": mr, "F1": 2 * mp * mr / (mp + mr + 1e-9),
               "mAP50": float(ap[:, 0].mean()) if len(ap) else 0.0, "mAP50-95": float(ap.mean()) if len(ap) else 0.0}
    return summary, per_class


# ----------------------------------------------------------------------------------------------- analysis
def pr_curves(preds, truth, names):
    """Precision-recall curve of every class at IoU 0.5 (as plotted by Ultralytics).

    Returns (recall grid (1000,), precision (classes, 1000), class names, mAP50 per class)."""
    from ultralytics.utils.metrics import _match_iou, ap_per_class

    iouv = np.linspace(0.5, 0.95, 10)
    tps, confs, pcls, tcls = [], [], [], []
    by_image = dict(tuple(preds.groupby("image")))
    for stem, (gc, gb) in truth.items():
        tcls.append(np.asarray(gc, int))
        p = by_image.get(stem)
        if p is None or not len(p):
            continue
        p = p.sort_values("conf", ascending=False)
        pc = p.cls.to_numpy(int)
        iou = (iou_matrix(gb, p[BOX_COLS].to_numpy(float)) * (np.asarray(gc)[:, None] == pc[None, :])
               if len(gc) else np.zeros((0, len(p))))
        tps.append(_match_iou(iou, iouv) if len(gc) else np.zeros((len(p), 10), bool))
        confs.append(p.conf.to_numpy(float))
        pcls.append(pc)
    out = ap_per_class(np.concatenate(tps), np.concatenate(confs), np.concatenate(pcls), np.concatenate(tcls),
                       names=dict(enumerate(names)))
    ap, classes, x, prec = out[5], out[6], out[10], out[11]
    return x, np.asarray(prec), [names[int(c)] for c in classes], ap[:, 0]


def match_detections(preds, truth, names, conf=0.25, iou_thr=0.5):
    """Error analysis at a confidence threshold: every detection with conf >= `conf` is matched to at most one ground
    truth box (highest score first).

    result per row: correct (same class, IoU >= iou_thr), wrong class (IoU >= iou_thr with an unmatched box of another
    class), false alarm (no box there), missed (a ground-truth box no detection matched).
    Returns a DataFrame image, true_class, pred_class, result, conf.
    """
    rows = []
    by_image = dict(tuple(preds[preds.conf >= conf].groupby("image")))
    for stem, (gc, gb) in truth.items():
        p = by_image.get(stem, pd.DataFrame(columns=PRED_COLS)).sort_values("conf", ascending=False)
        pc, pb, ps = p.cls.to_numpy(int), p[BOX_COLS].to_numpy(float), p.conf.to_numpy(float)
        iou = iou_matrix(pb, gb) if len(pb) and len(gb) else np.zeros((len(pb), len(gb)))
        used = np.zeros(len(gb), bool)
        for i in range(len(pb)):
            same = np.where(~used & (np.asarray(gc) == pc[i]) & (iou[i] >= iou_thr))[0] if len(gb) else []
            if len(same):
                j = same[np.argmax(iou[i, same])]
                used[j] = True
                rows.append((stem, names[gc[j]], names[pc[i]], "correct", ps[i]))
                continue
            other = np.where(~used & (iou[i] >= iou_thr))[0] if len(gb) else []
            if len(other):
                j = other[np.argmax(iou[i, other])]
                used[j] = True
                rows.append((stem, names[gc[j]], names[pc[i]], "wrong class", ps[i]))
            else:
                rows.append((stem, None, names[pc[i]], "false alarm", ps[i]))
        rows += [(stem, names[c], None, "missed", np.nan) for c in np.asarray(gc)[~used]]
    return pd.DataFrame(rows, columns=["image", "true_class", "pred_class", "result", "conf"])
