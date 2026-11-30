"""Improving the annotations of the RFT trash datasets: completing missing boxes and auditing the existing ones.

The RFT annotators boxed only part of the trash in each frame (in cluttered scenes one box for a dozen visible pieces
is common), and some of their boxes are doubtful (wrong class, a box around several objects, a tiny fragment). A
detector trained on such labels is taught that unboxed trash is background, and on val / test its correct detections
of unboxed objects count as false alarms.

Procedure (driven by annotate.py; every decision is stored in annotations/ and can be edited by hand):

1. **Out-of-fold predictions.** Helper detectors fine-tuned on this dataset predict on images they were never trained
   on: round 1 used 2 folds of the training split, round 2 uses the 5 cross-validation folds of train + val
   (folds.py): each dev image is predicted by the fold model that did not see it, each test image by all 5 fold models
   fused with weighted boxes fusion. Test-time augmentation (flips + scales) raises recall. Open-vocabulary and COCO
   detectors (YOLOE-26x, YOLO26x) were tried first and rejected: seen from above on water they call bottles "boat",
   "kite" or "donut" and miss most of the trash.
2. **Review items.**
   * missing object: a prediction that overlaps no existing box (IoU and the share of either box inside the other
     below `max_overlap`) and no candidate of an earlier round. Of several candidates on one object only the most
     confident is kept.
   * audit of an existing box (from round 2): `class?` the out-of-fold model finds the object but confidently calls it
     another class; `unsupported` no prediction at all near the box (maybe not trash, or a bad box); `group` the box
     contains two or more separately detected objects; `tiny` a side shorter than 6 px.
3. **Visual review** on numbered review sheets (the crop with its surroundings, the item in yellow, the other boxes of
   the image in green), following one annotation guideline:
     * label every clearly visible man-made floating item whose box is at least ~8 px;
     * classes (the RFT conventions, checked on crops of every class): plastic / glass bottles AND drink cans =
       bottle; drink cartons = milk-box; bags, film, wrappers = plastic-bag; styrofoam, rigid plastic containers,
       cups and other plastic debris = plastic-garbage; balls and the RFT's round yellow / brown floaters = ball;
     * trash that is too blurred, too small or too hidden to classify = ignore;
     * vegetation, stones, sticks, foam, reflections, logos = background.
   Decisions:
     accept            (missing object) a real object of the proposed class
     keep              (existing box) the box is right
     relabel:<class>   a real object of another class
     reject            no trash object (or a bad / duplicate box): no label; an existing box is removed
     ignore            probably trash but ambiguous (class or extent unclear): no label AND the region is painted out
                       of the image (like the class conflicts of the raw labels), so it is taught neither as an object
                       nor as background
4. **Export.** 02_dataset_preparation.ipynb applies all rounds (`apply_reviews`) to all three splits (val / test too,
   so the evaluation counts found objects as correct). The `*_original` datasets keep the merged RFT labels, so
   test results are also reported on those.

Files per round N in annotations/: roundN_candidates.csv (every review item: id, kind, flags, split, image, class,
confidence, box in pixels of the 416 x 416 frame, target box id for audits, proposing model) and roundN_review.txt
(one "<id> <decision>" line per reviewed item). Items without a decision (not reviewed) change nothing.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import ANNOTATIONS_DIR
from .rft import BOX_COLS, iou_matrix, overlap

MISSING_DECISIONS = ("accept", "reject", "ignore")  # plus "relabel:<class>"
AUDIT_DECISIONS = ("keep", "reject", "ignore")  # plus "relabel:<class>"
ITEM_COLS = ["round", "cid", "kind", "flags", "split", "image", "cls", "conf", "model_cls", "target", *BOX_COLS,
             "model"]


# ----------------------------------------------------------------------------------------------- proposals
def predict(weights, image_paths, conf=0.05, tta=True, imgsz=640, batch=8, device=None):
    """Predictions of one detector (class-agnostic NMS: one box per object), boxes in pixels.

    Returns a DataFrame with columns image (file stem), cls (class id), conf, x1, y1, x2, y2.
    """
    from .ensemble import predict as _predict

    kw = {"augment": True} if tta else {}
    return _predict(weights, image_paths, conf=conf, imgsz=imgsz, batch=batch, device=device, agnostic=True, **kw)


def find_candidates(preds, known, max_overlap=0.3, min_side=4.0):
    """The predictions that overlap none of the `known` boxes (see `overlap`): possible missing objects.

    preds : DataFrame image, cls, conf, x1..y2 (pixels)
    known : dict image -> (n, 4) array of boxes that are already decided (labels, earlier candidates)
    """
    keep = []
    for image, p in preds.groupby("image", sort=True):
        boxes = p[BOX_COLS].to_numpy()
        ok = overlap(boxes, known.get(image, np.zeros((0, 4)))).max(1, initial=0) < max_overlap
        ok &= ((boxes[:, 2] - boxes[:, 0]) >= min_side) & ((boxes[:, 3] - boxes[:, 1]) >= min_side)
        keep.append(p[ok])
    out = pd.concat(keep, ignore_index=True) if keep else preds.iloc[:0].copy()
    return out.sort_values(["image", "conf"], ascending=[True, False]).reset_index(drop=True)


def suppress_duplicates(cands, max_overlap=0.6):
    """Within an image keep only the most confident of candidates that cover the same object (overlap >= max_overlap):
    test-time augmentation + class-agnostic NMS can still leave a box of the whole object next to one of a part."""
    keep = []
    for _, g in cands.sort_values("conf", ascending=False).groupby("image", sort=False):
        boxes, kept = g[BOX_COLS].to_numpy(), []
        for i in range(len(g)):
            if not kept or overlap(boxes[i], boxes[kept]).max() < max_overlap:
                kept.append(i)
        keep.append(g.iloc[kept])
    out = pd.concat(keep) if keep else cands.iloc[:0]
    return out.sort_values(["image", "conf"], ascending=[True, False]).reset_index(drop=True)


def _ioa(a, b):
    """Share of every box of a (n, 4) that lies inside every box of b (m, 4) -> (n, m)."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    return ix * iy / np.maximum((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]), 1e-9)[:, None]


def audit_boxes(existing, preds, names, class_conf=0.5, support_iou=0.3, group_conf=0.25, tiny=6.0):
    """Flag the doubtful existing boxes by comparing them with out-of-fold predictions of the same images.

    existing : DataFrame id, image, split, cls (name), x1..y2  (the current labels)
    preds    : DataFrame image, cls (id), conf, x1..y2  (out-of-fold, class-agnostic NMS, low confidence threshold)
    Returns one row per flagged box: the box with its flags ("class?", "unsupported", "group", "tiny"), the class
    and confidence of the best-matching prediction (model_cls, conf) and target = the box id.
    """
    rows, by_image = [], dict(tuple(preds.groupby("image")))
    for image, g in existing.groupby("image"):
        p = by_image.get(image)
        pb = p[BOX_COLS].to_numpy(float) if p is not None else np.zeros((0, 4))
        eb = g[BOX_COLS].to_numpy(float)
        iou = iou_matrix(eb, pb) if len(pb) else np.zeros((len(eb), 0))
        inside = _ioa(pb, eb).T if len(pb) else np.zeros((len(eb), 0))  # (existing, pred): share of pred inside box
        for i, e in enumerate(g.itertuples()):
            flags, j = [], int(iou[i].argmax()) if iou.shape[1] else -1
            best_iou = float(iou[i, j]) if j >= 0 else 0.0
            near = best_iou >= 0.1  # the model's opinion is only reported for a prediction near the box
            m_cls = names[int(p.cls.iloc[j])] if near else ""
            m_conf = float(p.conf.iloc[j]) if near else 0.0
            if best_iou < support_iou:
                flags.append("unsupported")
            elif best_iou >= 0.5 and m_cls != e.cls and m_conf >= class_conf:
                flags.append("class?")
            if len(pb):
                area_e = (e.x2 - e.x1) * (e.y2 - e.y1)
                area_p = (pb[:, 2] - pb[:, 0]) * (pb[:, 3] - pb[:, 1])
                parts = (inside[i] >= 0.7) & (p.conf.to_numpy() >= group_conf) & (area_p < 0.6 * area_e)
                if parts.sum() >= 2:
                    flags.append("group")
            if min(e.x2 - e.x1, e.y2 - e.y1) < tiny:
                flags.append("tiny")
            if flags:
                rows.append({"image": image, "split": e.split, "cls": e.cls, "conf": round(m_conf, 4),
                             "model_cls": m_cls, "target": e.id, "flags": ",".join(flags),
                             **{c: round(float(getattr(e, c)), 1) for c in BOX_COLS}})
    return pd.DataFrame(rows, columns=["image", "split", "cls", "conf", "model_cls", "target", "flags", *BOX_COLS])


# ----------------------------------------------------------------------------------------------- review sheets
def _crop_tile(img, box, label, others=(), tile=200, context=2.2, min_crop=72):
    """The item's box with its surroundings, scaled to tile x tile: the item in yellow, `others` (the other boxes of
    the image) in green, label on top."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    s = max(max(x2 - x1, y2 - y1) * context, min_crop)
    X1, Y1 = int(np.clip(cx - s / 2, 0, max(w - s, 0))), int(np.clip(cy - s / 2, 0, max(h - s, 0)))
    X2, Y2 = int(min(w, X1 + s)), int(min(h, Y1 + s))
    crop = img[Y1:Y2, X1:X2].copy()
    f = tile / max(crop.shape[:2])
    crop = cv2.resize(crop, (round(crop.shape[1] * f), round(crop.shape[0] * f)), interpolation=cv2.INTER_CUBIC)
    out = np.full((tile + 18, tile, 3), 30, np.uint8)
    out[18:18 + crop.shape[0], :crop.shape[1]] = crop

    def to_tile(b):
        return (round((b[0] - X1) * f), round((b[1] - Y1) * f) + 18, round((b[2] - X1) * f),
                round((b[3] - Y1) * f) + 18)

    for b in others:
        t = to_tile(b)
        cv2.rectangle(out, t[:2], t[2:], (0, 200, 0), 1)
    t = to_tile(box)
    cv2.rectangle(out, t[:2], t[2:], (0, 255, 255), 1)
    out[:18] = 30
    cv2.putText(out, label, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)
    return out


SHORT = {"bottle": "bottle", "milk-box": "milkbox", "plastic-bag": "bag", "plastic-garbage": "garbage", "ball": "ball"}


def item_label(r):
    """Tile caption: '2T014 bottle .62' for a missing object, '2AT003 class? bottle>bag .81' for an audit."""
    if getattr(r, "kind", "missing") == "audit":
        short = {"class?": "class?", "unsupported": "unsup", "group": "group", "tiny": "tiny"}
        flags = "+".join(short.get(f, f) for f in str(r.flags).split(","))
        model = (f">{SHORT.get(r.model_cls, r.model_cls)} {r.conf:.2f}" if isinstance(r.model_cls, str)
                 and r.model_cls else "")
        return f"{r.cid} {flags} {SHORT.get(r.cls, r.cls)}{model}"
    return f"{r.cid} {SHORT.get(r.cls, r.cls)} {r.conf:.2f}"


def review_sheets(items, image_dir, out_dir, known=None, per_sheet=30, ncols=6, prefix="sheet"):
    """Write numbered contact sheets of review items (columns cid, image, cls, conf, x1..y2, [kind, flags,
    model_cls, target]); `image_dir` holds <image>.jpg, `known` (dict image -> boxes) is drawn in green.
    Returns the paths of the sheets."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache, paths = {}, []
    for k in range(0, len(items), per_sheet):
        tiles = []
        for r in items.iloc[k:k + per_sheet].itertuples():
            if r.image not in cache:
                cache[r.image] = cv2.imread(str(Path(image_dir) / f"{r.image}.jpg"))
            box = (r.x1, r.y1, r.x2, r.y2)
            others = [b for b in (known or {}).get(r.image, ()) if overlap(b, np.array([box])).max() < 0.95]
            tiles.append(_crop_tile(cache[r.image], box, item_label(r), others))
        while len(tiles) % ncols:
            tiles.append(np.full_like(tiles[0], 30))
        sheet = np.vstack([np.hstack(tiles[i:i + ncols]) for i in range(0, len(tiles), ncols)])
        p = out_dir / f"{prefix}_{k // per_sheet:03d}.jpg"
        cv2.imwrite(str(p), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        paths.append(p)
    return paths


# ----------------------------------------------------------------------------------------------- decisions
def read_review(path):
    """roundN_review.txt -> {cid: decision}. Lines: '<cid> <decision>'; '#' starts a comment."""
    out = {}
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        cid, decision = line.split()
        if cid in out:
            raise ValueError(f"{path}:{n}: {cid} reviewed twice")
        out[cid] = decision
    return out


def rounds(annotations_dir=ANNOTATIONS_DIR):
    """The review rounds present in annotations/ (sorted)."""
    return sorted(int(p.name[5:].split("_")[0]) for p in Path(annotations_dir).glob("round*_candidates.csv"))


def load_reviewed(names, annotations_dir=ANNOTATIONS_DIR, upto=None):
    """All review items of all rounds (<= upto) with their decision and final class.

    Returns a DataFrame with the ITEM_COLS plus decision (missing objects: accept | reject | ignore | unreviewed;
    audits: keep | reject | ignore | unreviewed), final_cls and relabelled. relabel:<class> becomes accept (missing)
    or keep (audit) with final_cls = <class>.
    """
    parts = []
    for r in rounds(annotations_dir):
        if upto is not None and r > upto:
            continue
        c = pd.read_csv(Path(annotations_dir) / f"round{r}_candidates.csv", dtype={"image": str, "target": str})
        for col, default in (("kind", "missing"), ("flags", ""), ("model_cls", ""), ("target", "")):
            if col not in c:
                c[col] = default
        review = Path(annotations_dir) / f"round{r}_review.txt"
        decisions = read_review(review) if review.exists() else {}
        unknown = set(decisions) - set(c.cid)
        if unknown:
            raise ValueError(f"{review}: unknown ids {sorted(unknown)[:5]}")
        parts.append(c.assign(decision=c.cid.map(decisions).fillna("unreviewed")))
    if not parts:
        return pd.DataFrame(columns=[*ITEM_COLS, "decision", "final_cls", "relabelled"])
    out = pd.concat(parts, ignore_index=True)
    out[["flags", "model_cls", "target"]] = out[["flags", "model_cls", "target"]].fillna("")
    relabel = out.decision.str.startswith("relabel:")
    audit = out.kind == "audit"
    ok = (relabel | (out.decision == "unreviewed") | (~audit & out.decision.isin(MISSING_DECISIONS))
          | (audit & out.decision.isin(AUDIT_DECISIONS)))
    if not ok.all():
        bad = out[~ok]
        raise ValueError(f"invalid decisions: {sorted(set(bad.cid + ' ' + bad.decision))[:5]}")
    out["final_cls"] = out.cls
    out.loc[relabel, "final_cls"] = out.loc[relabel, "decision"].str.split(":", n=1).str[1]
    out["relabelled"] = relabel
    out.loc[relabel & ~audit, "decision"] = "accept"
    out.loc[relabel & audit, "decision"] = "keep"
    unknown = set(out.final_cls) - set(names)
    if unknown:
        raise ValueError(f"classes not in {names}: {unknown}")
    return out[[*ITEM_COLS, "decision", "final_cls", "relabelled"]]


def object_ids(objects):
    """Stable id of every merged RFT object: '<copy_group>:<object>' (e.g. '000402:3')."""
    return objects.copy_group.astype(str).str.zfill(6) + ":" + objects.object.astype(int).astype(str)


def apply_reviews(objects, reviewed):
    """Apply every reviewed decision to the merged RFT objects.

    objects  : rft.decide_labels() output (columns copy_group, object, cls, x1..y2, decision)
    reviewed : load_reviewed() output
    Returns (objects, completions) for rft.export_yolo:
    * objects with column `id`; audited boxes changed: reject -> decision 'removed: review', ignore -> 'ambiguous:
      review' (painted out), relabel -> new class;
    * completions: the accepted missing objects (decision keep) and the ignored ones (ambiguous, painted out), in the
      same format, id = the item's cid, with the later rounds' audits applied to them too.
    """
    obj = objects.copy()
    obj["id"] = object_ids(obj)
    obj["source"] = "RFT"
    miss = reviewed[(reviewed.kind == "missing") & reviewed.decision.isin(["accept", "ignore"])]
    comp = pd.DataFrame({"copy_group": miss.image.values, "object": -1, "cls": miss.final_cls.values,
                         **{c: miss[c].values for c in BOX_COLS},
                         "decision": np.where(miss.decision == "accept", "keep", "ambiguous: unclear (review)"),
                         "id": miss.cid.values, "source": [f"review round {k} ({c})" for k, c in
                                                           zip(miss["round"], miss.cid)]})
    audits = reviewed[(reviewed.kind == "audit") & (reviewed.decision != "unreviewed")].sort_values("round")
    for a in audits.itertuples():
        for table in (obj, comp):
            hit = table.id == a.target
            if not hit.any():
                continue
            if a.decision == "reject":
                table.loc[hit, "decision"] = f"removed: review round {a.round} ({a.cid})"
            elif a.decision == "ignore":
                table.loc[hit, "decision"] = f"ambiguous: review round {a.round} ({a.cid})"
            elif a.relabelled:
                table.loc[hit, "cls"] = a.final_cls
            break
        else:
            raise ValueError(f"audit {a.cid}: target box {a.target} not found")
    return obj, comp


def existing_boxes(objects, completions, frames_split, classes):
    """The boxes the labels currently contain (one row per box: id, image, split, cls, x1..y2), from the output of
    `apply_reviews`. frames_split: dict image stem -> split."""
    parts = []
    for t in (objects, completions):
        k = t[(t.decision == "keep") & t.cls.isin(classes)]
        parts.append(pd.DataFrame({"id": k.id.values, "image": k.copy_group.astype(str).str.zfill(6).values,
                                   "cls": k.cls.values, **{c: k[c].values for c in BOX_COLS}}))
    out = pd.concat(parts, ignore_index=True)
    out["split"] = out.image.map(frames_split)
    return out
