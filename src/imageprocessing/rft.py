"""RFT dataset: load the raw Pascal-VOC data, find duplicate / flipped / rotated copies, merge their labels into one
consensus label set, split by scene (no leakage), and export in YOLO format.

Why this is needed (measured on the raw data, see 01_dataset_preparation.ipynb):
* 1827 of the 2400 raw images are exact flips / 180-degree rotations of each other (usually 4 copies of one frame),
  so there are only ~1000 different scenes. A random image-level split puts copies of the same frame into train,
  val and test.
* Every copy was annotated separately and the copies disagree: an object is often boxed in one copy and left
  unlabelled in the others, so the same object is taught as "object" and as "background" at the same time.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import os
import warnings
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import CLASSES, DOWNLOAD_DIR, KAGGLE_DATASET, RAW_DIR, SPLITS, TRASH_CLASSES

BOX_COLS = ["x1", "y1", "x2", "y2"]


# ----------------------------------------------------------------------------------------------- download
def download_raw(dest: Path = DOWNLOAD_DIR, force: bool = False) -> Path:
    """Download the RFT dataset from Kaggle (public, no Kaggle account needed) and return the folder that holds
    images/ and xml/. Nothing is downloaded when the dataset is already there (unless force=True)."""
    dest = Path(dest)
    if not force and (dest / "datasets" / "RFT" / "xml").is_dir():
        return dest / "datasets" / "RFT"
    with warnings.catch_warnings():  # tqdm warns about missing notebook widgets
        warnings.simplefilter("ignore")
        import kagglehub  # only needed for the download

    print(f"downloading {KAGGLE_DATASET} from Kaggle (about 160 MB) ...", flush=True)
    with contextlib.redirect_stderr(io.StringIO()):  # hide the progress bar
        root = Path(kagglehub.dataset_download(KAGGLE_DATASET, output_dir=str(dest), force_download=force))
    found = [d for d in [root, *root.rglob("*")] if d.is_dir() and (d / "images").is_dir() and (d / "xml").is_dir()]
    if not found:
        raise FileNotFoundError(f"no folder with images/ and xml/ in the download {root}")
    return found[0]


# ----------------------------------------------------------------------------------------------- loading
def load_raw(raw_dir: Path = RAW_DIR):
    """Read every image and its VOC xml.

    Returns
    -------
    images : one row per image file (stem, path, source folder, width, height, md5, status)
    boxes  : one row per annotated object (stem, cls, x1, y1, x2, y2, plus problems found)
    """
    raw_dir = Path(raw_dir)
    img_rows = []
    for p in sorted(raw_dir.glob("images/*/*.jpg"), key=lambda p: p.stem):
        img = cv2.imread(str(p))
        row = {"stem": p.stem, "path": str(p), "folder": p.parent.name, "width": 0, "height": 0,
               "md5": hashlib.md5(p.read_bytes()).hexdigest(), "status": "ok"}
        if img is None:
            row["status"] = "unreadable"
        elif img.std() < 1:
            row["status"] = "blank"
        else:
            row["height"], row["width"] = img.shape[:2]
        img_rows.append(row)
    images = pd.DataFrame(img_rows)

    box_rows = []
    for f in sorted((raw_dir / "xml").glob("*.xml")):
        root = ET.parse(f).getroot()
        for o in root.findall("object"):
            bb = o.find("bndbox")
            box_rows.append({"stem": f.stem, "cls": o.findtext("name").strip(),
                             **{c: float(bb.findtext(k)) for c, k in
                                zip(BOX_COLS, ("xmin", "ymin", "xmax", "ymax"))},
                             "xml_width": int(root.findtext("size/width")),
                             "xml_height": int(root.findtext("size/height"))})
    boxes = pd.DataFrame(box_rows)
    return images, boxes


def check_boxes(images, boxes, min_side=2.0):
    """Clip boxes to the image and flag the ones that cannot be used. Returns (clean boxes, problem table)."""
    b = boxes.merge(images[["stem", "width", "height", "status"]], on="stem", how="left")
    problem = pd.Series("", index=b.index)
    problem[b["status"].isna()] = "xml without image"
    problem[(problem == "") & (b["status"] != "ok")] = "image " + b["status"].astype(str)
    problem[(problem == "") & ~b["cls"].isin(CLASSES)] = "unknown class"
    problem[(problem == "") & ((b.xml_width != b.width) | (b.xml_height != b.height))] = "xml size != image size"
    ok = problem == ""
    b.loc[ok, ["x1", "x2"]] = b.loc[ok, ["x1", "x2"]].clip(lower=0).clip(upper=b.loc[ok, "width"], axis=0)
    b.loc[ok, ["y1", "y2"]] = b.loc[ok, ["y1", "y2"]].clip(lower=0).clip(upper=b.loc[ok, "height"], axis=0)
    problem[ok & (((b.x2 - b.x1) < min_side) | ((b.y2 - b.y1) < min_side))] = "box too small"
    b["problem"] = problem
    return b[b.problem == ""].drop(columns=["problem", "status", "xml_width", "xml_height"]).reset_index(drop=True), \
        b[b.problem != ""].reset_index(drop=True)


# ------------------------------------------------------------------------------------------ the 8 flips / rotations
# t = 2*k + f : rotate k times by 90 degrees counter-clockwise (np.rot90), then mirror left-right if f == 1.
TRANSFORM_NAMES = ["identity", "mirror", "rot90", "rot90+mirror", "rot180", "flip up-down", "rot270", "rot270+mirror"]


def transform_image(img, t):
    out = np.rot90(img, t // 2)
    return np.ascontiguousarray(out[:, ::-1] if t % 2 else out)


def transform_boxes(b, t, width, height):
    """Apply transform t to (N,4) boxes x1,y1,x2,y2 of an image of size width x height."""
    b = np.asarray(b, np.float64).reshape(-1, 4).copy()
    w, h = width, height
    for _ in range(t // 2):  # 90 degrees counter-clockwise: (x, y) -> (y, w - x); the image becomes h x w
        b = np.stack([b[:, 1], w - b[:, 2], b[:, 3], w - b[:, 0]], 1)
        w, h = h, w
    if t % 2:
        b = np.stack([w - b[:, 2], b[:, 1], w - b[:, 0], b[:, 3]], 1)
    return b


def inverse_transform(t):
    return t if t % 2 else (2 * ((4 - t // 2) % 4))  # mirrors undo themselves, rotations by the opposite angle


def dhash(gray, n=16):
    """Difference hash: n*n bits saying whether each pixel of a tiny n x (n+1) copy is brighter than its neighbour."""
    s = cv2.resize(gray, (n + 1, n), interpolation=cv2.INTER_AREA).astype(np.int16)
    return (s[:, 1:] > s[:, :-1]).ravel()


def hamming_matrix(a, b):
    """Pairwise number of differing bits between the rows of two {0,1} matrices (fast, via matrix products)."""
    a, b = a.astype(np.float32), b.astype(np.float32)
    return np.rint(a @ (1 - b).T + (1 - a) @ b.T).astype(np.int32)


# ----------------------------------------------------------------------------------------------- duplicate groups
class _UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def find_copies(images, copy_bits=12, scene_bits=40, max_pixel_diff=6.0):
    """Group the images that show the same frame.

    Every image is compared with the 8 flipped / rotated versions of every other image using a 256-bit dHash.

    * copy group  : hash distance <= copy_bits AND, after undoing the flip / rotation, the mean absolute pixel
                    difference to the group's reference image is <= max_pixel_diff -> the same frame, the labels
                    of the copies can be merged.
    * scene group : hash distance <= scene_bits (also catches neighbouring video frames). Used for the split, so
                    no scene is in two splits.

    Returns `images` (status ok only) with columns copy_group, ref, t (transform member -> reference), pixel_diff,
    scene_group, and the matrix of hash distances (for plots).
    """
    imgs = images[images.status == "ok"].reset_index(drop=True).copy()
    grays = [cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in imgs.path]
    h0 = np.stack([dhash(g) for g in grays])
    n = len(imgs)
    dist = np.full((n, n), 10 ** 6, np.int32)
    best_t = np.zeros((n, n), np.int8)
    for t in range(8):  # dist[i, j] = min over t of distance(image i, transform t of image j)
        ht = np.stack([dhash(transform_image(g, t)) for g in grays])
        d = hamming_matrix(h0, ht)
        better = d < dist
        dist[better], best_t[better] = d[better], t
    np.fill_diagonal(dist, 0)

    copies, scenes = _UnionFind(n), _UnionFind(n)
    ii, jj = np.where(dist <= scene_bits)
    for i, j in zip(ii, jj):
        scenes.union(i, j)
        if dist[i, j] <= copy_bits:
            copies.union(i, j)

    imgs["copy_group"] = [copies.find(i) for i in range(n)]
    imgs["scene_group"] = [scenes.find(i) for i in range(n)]
    imgs["ref"], imgs["t"], imgs["pixel_diff"] = imgs.stem, 0, 0.0
    for _, g in imgs.groupby("copy_group"):
        if len(g) == 1:
            continue
        r = g.index.min()  # reference = lowest file number in the group
        for i in g.index:
            t = int(best_t[r, i])  # transform t of image i looks like the reference
            aligned = transform_image(grays[i], t)
            diff = float(np.abs(aligned.astype(np.int16) - grays[r].astype(np.int16)).mean()) \
                if aligned.shape == grays[r].shape else np.inf
            imgs.loc[i, ["ref", "t", "pixel_diff"]] = imgs.stem[r], t, diff
    # members that are not pixel-identical after alignment are not label-merged: they become their own copy group
    loose = imgs.pixel_diff > max_pixel_diff
    imgs.loc[loose, "copy_group"] = imgs.index[loose] + n
    imgs.loc[loose, "ref"] = imgs.stem[loose]
    imgs.loc[loose, "t"] = 0
    # readable group ids: the reference stem
    imgs["copy_group"] = imgs.groupby("copy_group").stem.transform("min")
    imgs["scene_group"] = imgs.groupby("scene_group").stem.transform("min")
    imgs["copies"] = imgs.groupby("copy_group").stem.transform("size")
    return imgs, dist


# ----------------------------------------------------------------------------------------------- label consensus
def iou_matrix(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    def area(x):
        return (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])

    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def merge_copy_labels(imgs, boxes, iou_thr=0.5):
    """Bring the boxes of every copy into the reference image's frame and cluster them (IoU >= iou_thr).

    One row per physical object of every copy group:
      copies     : how many copies the frame has
      votes      : in how many copies the object is boxed
      agreement  : votes / copies
      cls        : majority class, class_votes: all classes given to it, conflict: no class has a majority
      x1..y2     : median box over the copies (reference frame), box_iou: mean IoU between the copies' boxes
    """
    by_stem = {s: g[BOX_COLS + ["cls"]] for s, g in boxes.groupby("stem")}
    rows = []
    for group, g in imgs.groupby("copy_group"):
        clusters = []  # each cluster: list of (member stem, class, box in reference frame)
        for m in g.itertuples():
            if m.stem not in by_stem:
                continue
            mb = by_stem[m.stem]
            ref_boxes = transform_boxes(mb[BOX_COLS].to_numpy(), int(m.t), m.width, m.height)
            # one-to-one matching of this copy's boxes with the clusters built so far (best IoU first)
            if clusters:
                centers = np.stack([np.median([b for _, _, b in c], 0) for c in clusters])
                iou = iou_matrix(ref_boxes, centers)
            else:
                iou = np.zeros((len(ref_boxes), 0))
            taken_b, taken_c = set(), set()
            for bi, ci in sorted(np.ndindex(iou.shape), key=lambda ij: -iou[ij]):
                if iou[bi, ci] < iou_thr:
                    break
                if bi in taken_b or ci in taken_c:
                    continue
                clusters[ci].append((m.stem, mb.cls.iloc[bi], ref_boxes[bi]))
                taken_b.add(bi), taken_c.add(ci)
            for bi in range(len(ref_boxes)):
                if bi not in taken_b:
                    clusters.append([(m.stem, mb.cls.iloc[bi], ref_boxes[bi])])
        n_copies = len(g)
        for k, c in enumerate(clusters):
            votes = Counter(cls for _, cls, _ in c)
            (top, top_n), *rest = votes.most_common()
            bx = np.stack([b for _, _, b in c])
            pair_iou = iou_matrix(bx, bx)[np.triu_indices(len(bx), 1)]
            rows.append({"copy_group": group, "object": k, "copies": n_copies, "votes": len(c),
                         "agreement": len(c) / n_copies, "cls": top, "class_votes": dict(votes),
                         "conflict": bool(rest and rest[0][1] == top_n),
                         **dict(zip(BOX_COLS, np.median(bx, 0))),
                         "box_iou": float(pair_iou.mean()) if len(pair_iou) else np.nan,
                         "labelled_in": [s for s, _, _ in c]})
    return pd.DataFrame(rows)


def overlap(a, b):
    """max(IoU, share of a inside b, share of b inside a) for every pair of boxes (a: n x 4, b: m x 4)."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    def area(x):
        return np.maximum((x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1]), 1e-9)

    return np.maximum(iou_matrix(a, b), np.maximum(inter / area(a)[:, None], inter / area(b)[None, :]))


def _ioa(small, big):
    """Share of box `small` that lies inside box `big`."""
    ix = max(0.0, min(small[2], big[2]) - max(small[0], big[0]))
    iy = max(0.0, min(small[3], big[3]) - max(small[1], big[1]))
    return ix * iy / max((small[2] - small[0]) * (small[3] - small[1]), 1e-9)


def decide_labels(objects, min_agreement=0.0, nested_ioa=0.7):
    """Give every merged object a decision.

    * keep                       : a usable label
    * ambiguous: class conflict  : the copies gave it different classes and no class has a majority
    * ambiguous: too few votes   : boxed in fewer than `min_agreement` of the copies (off by default: a visual check
                                   showed that objects boxed in only one copy are real objects the others missed)
    * duplicate: other extent    : a same-class box lying >= `nested_ioa` inside another box of the same frame, i.e.
                                   the same object boxed with two different extents by different copies. The box with
                                   more votes is kept (the larger one on a tie), the other is dropped.

    Ambiguous objects are not just deleted from the labels (the object would stay visible and YOLO would learn it as
    background); `export_yolo` paints them out of the image instead.
    """
    o = objects.copy()
    o["decision"] = "keep"
    o.loc[o.agreement < min_agreement, "decision"] = "ambiguous: too few votes"
    o.loc[o.conflict, "decision"] = "ambiguous: class conflict"
    o["area"] = (o.x2 - o.x1) * (o.y2 - o.y1)
    for _, g in o[o.decision == "keep"].groupby("copy_group"):
        rank = g.sort_values(["votes", "area"], ascending=False)  # strongest box first
        kept = []
        for i, r in rank.iterrows():
            box = r[BOX_COLS].to_numpy(float)
            dup = next((k for k in kept if o.at[k, "cls"] == r.cls and max(
                _ioa(box, o.loc[k, BOX_COLS].to_numpy(float)), _ioa(o.loc[k, BOX_COLS].to_numpy(float), box))
                >= nested_ioa), None)
            if dup is None:
                kept.append(i)
            else:
                o.at[i, "decision"] = "duplicate: other extent"
                o.at[dup, "votes"] += r.votes
    return o.drop(columns="area")


# ----------------------------------------------------------------------------------------------- split
def split_scenes(frames, objects, ratios=(0.70, 0.15, 0.15), max_eval_scene=10, seed=42):
    """Assign whole scene groups to train / val / test.

    * a scene (all copies + neighbouring video frames) is never split, so nothing leaks between the splits;
    * scenes with more than `max_eval_scene` frames (long video sequences of one place) go to train, so val and
      test are made of many different places;
    * the rest is placed greedily, rarest classes first, so every split gets its share of the images AND of the
      boxes of every class.
    """
    rng = np.random.default_rng(seed)
    kept = objects[objects.decision == "keep"].merge(frames[["copy_group", "scene_group"]], on="copy_group")
    per_scene = kept.groupby(["scene_group", "cls"]).size().unstack(fill_value=0).reindex(columns=CLASSES, fill_value=0)
    per_scene = per_scene.reindex(frames.scene_group.unique(), fill_value=0)
    n_frames = frames.groupby("scene_group").size().reindex(per_scene.index)
    total_cls, total_img = per_scene.sum().clip(lower=1), n_frames.sum()
    target_cls = np.outer(ratios, total_cls)  # (3, classes)
    target_img = np.array(ratios) * total_img
    have_cls, have_img = np.zeros_like(target_cls, float), np.zeros(3)

    rarity = (per_scene > 0).mul(1 / total_cls).max(axis=1)  # scenes holding rare classes are placed first
    order = sorted(per_scene.index, key=lambda s: (n_frames[s] <= max_eval_scene, -rarity[s], -n_frames[s],
                                                   rng.random()))
    split_of = {}
    for s in order:
        c, n = per_scene.loc[s].to_numpy(), n_frames[s]
        if n > max_eval_scene:
            k = 0
        else:  # how much each split still needs of what this scene contains, relative to its target
            need = ((target_cls - have_cls) / np.maximum(target_cls, 1) * (c > 0)).sum(1) \
                + (target_img - have_img) / target_img
            k = int(np.argmax(need + 1e-6 * rng.random(3)))
        split_of[s] = SPLITS[k]
        have_cls[k] += c
        have_img[k] += n
    return frames.scene_group.map(split_of)


# ----------------------------------------------------------------------------------------------- export
def paint_out(img, box, pad=4):
    """Hide one region: replace it by a strongly blurred version of the image (keeps the scene colours, removes
    the object's shape so it is neither a positive nor a misleading negative example)."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1, x2, y2 = max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)
    if x2 <= x1 or y2 <= y1:
        return img
    k = int(max(x2 - x1, y2 - y1)) // 2 * 2 + 1
    blurred = cv2.GaussianBlur(img, (k, k), 0)
    mask = np.zeros((h, w), np.float32)
    mask[y1:y2, x1:x2] = 1
    mask = cv2.GaussianBlur(mask, (0, 0), 3)[..., None]
    return (img * (1 - mask) + blurred * mask).astype(np.uint8)


def yolo_lines(objs, width, height, classes=CLASSES):
    out = []
    for o in objs.itertuples():
        cx, cy = (o.x1 + o.x2) / 2 / width, (o.y1 + o.y2) / 2 / height
        bw, bh = (o.x2 - o.x1) / width, (o.y2 - o.y1) / height
        out.append(f"{classes.index(o.cls)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return out


def _write_if_changed(path, data: bytes):
    """Write atomically, and only when the content changed: re-running the export never touches unchanged files
    (safe while a training run is reading the dataset)."""
    if path.exists() and path.read_bytes() == data:
        return
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def export_yolo(frames, objects, out_dir, enhance=None, classes=TRASH_CLASSES, completions=None, jpeg_quality=95):
    """Write one image per copy group (the reference frame) with its consensus labels.

    frames      : one row per copy group with columns copy_group, path, width, height, split, scene_group, copies
    objects     : merged objects with a `decision` column (see decide_labels)
    enhance     : optional function image -> image (e.g. Canny enhancement) applied before saving
    classes     : the classes to keep, in the order of the YOLO class ids. Objects of other classes get no label (they
                  become background); frames left without a box are kept as background images.
    completions : optional reviewed missing objects (annotation.apply_reviews): `keep` rows are added to the labels,
                  `ambiguous` rows (reviewed as unclear) are painted out like the ambiguous raw annotations.
    Objects whose decision starts with "removed" (rejected by the review) get no label and are not painted out.
    Ambiguous regions are never painted over a labelled object (overlap >= 0.3, see `overlap`).
    """
    objects = objects.assign(source=objects.get("source", "RFT"))
    if completions is not None and len(completions):
        objects = pd.concat([objects, completions], ignore_index=True)
    out_dir = Path(out_dir)
    by_group = dict(tuple(objects.groupby("copy_group")))
    rows, written = [], {(sub, s): set() for sub in ("images", "labels") for s in SPLITS}
    for sub, s in written:
        (out_dir / sub / s).mkdir(parents=True, exist_ok=True)
    for f in frames.itertuples():
        o = by_group.get(f.copy_group, objects.iloc[:0])
        labelled, hide = o[o.decision == "keep"], o[o.decision.str.startswith("ambiguous")]
        keep = labelled[labelled.cls.isin(classes)]
        img = cv2.imread(f.path)
        for b in hide[BOX_COLS].to_numpy():
            if overlap(b, labelled[BOX_COLS].to_numpy()).max(initial=0) < 0.3:  # never hide a labelled object
                img = paint_out(img, b)
        if enhance is not None:
            img = enhance(img)
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        assert ok, f.path
        _write_if_changed(out_dir / "images" / f.split / f"{f.copy_group}.jpg", jpg.tobytes())
        text = "\n".join(yolo_lines(keep, f.width, f.height, classes)) + ("\n" if len(keep) else "")
        _write_if_changed(out_dir / "labels" / f.split / f"{f.copy_group}.txt", text.encode())
        written["images", f.split].add(f"{f.copy_group}.jpg")
        written["labels", f.split].add(f"{f.copy_group}.txt")
        from_review = keep.source.astype(str).str.startswith("review")
        removed = o.decision.str.startswith("removed") & o.cls.isin(classes)
        rows.append({"split": f.split, "image": f"{f.copy_group}.jpg", "scene": f.scene_group,
                     "copies_merged": f.copies, "boxes": len(keep), "boxes_original": int((~from_review).sum()),
                     "boxes_added": int(from_review.sum()), "boxes_removed": int(removed.sum()),
                     "painted_out": len(hide)})
    for (sub, s), names in written.items():  # remove files of an earlier export that no longer belong here
        for p in (out_dir / sub / s).iterdir():
            if p.name not in names:
                p.unlink()
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(classes))
    _write_if_changed(out_dir / "data.yaml", (f"path: {out_dir.resolve()}\ntrain: images/train\nval: images/val\n"
                                              f"test: images/test\nnc: {len(classes)}\nnames:\n{names}\n").encode())
    manifest = pd.DataFrame(rows)
    manifest.to_csv(out_dir / "manifest.csv", index=False)
    return manifest


def read_yolo_labels(label_file, width, height):
    """YOLO txt -> (class ids, pixel boxes x1,y1,x2,y2)."""
    p = Path(label_file)
    a = np.loadtxt(p, ndmin=2) if p.exists() and p.stat().st_size else np.zeros((0, 5))
    c, cx, cy, w, h = a.T
    return c.astype(int), np.stack([(cx - w / 2) * width, (cy - h / 2) * height,
                                    (cx + w / 2) * width, (cy + h / 2) * height], 1)
