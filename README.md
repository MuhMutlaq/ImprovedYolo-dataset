# Floating-trash detection on the RFT dataset

**YOLO26 + Canny edge enhancement + corrected annotations + 5-fold cross-validation**

The model detects **man-made floating trash** in river images, in five classes: **bottle, milk-box, plastic-bag,
plastic-garbage, ball**. It starts from the public RFT (River Floating Trash) dataset on Kaggle. The dataset's labels
turned out to be the main limit on accuracy, so most of the work is about the data:

1. **explore** the raw data and find what is wrong with it (`01_data_exploration.ipynb`),
2. **clean** it: remove the duplicated / flipped copies, merge their contradicting labels, split by scene
   (`02_dataset_preparation.ipynb`),
3. apply **Canny edge-guided enhancement**, the image-processing step of the project (same notebook),
4. **correct the annotations** with a cross-validated label audit: missing trash is added; wrong, doubtful and
   ambiguous boxes are fixed, removed or painted out (`annotate.py`, reviewed decisions in `annotations/`),
5. compare pretrained YOLO26 checkpoints with **5-fold cross-validation** (`crossval.py`),
6. train the **final model** and the **5-fold ensemble**, and test them once on held-out images (`crossval.py --final`),
7. **analyse** the results (`03_results.ipynb`).

```
 Kaggle ─► 01_data_exploration ─► 02_dataset_preparation ─► annotate.py ─► 02 again ─► crossval.py ─► crossval.py --final ─► 03_results
          (look, understand)      (clean, split, folds,     (audit labels,  (apply the   (5 folds per    (final model, ensemble,  (curves, tables,
                                   Canny, export)            review)         corrections) checkpoint)     one-time test)           errors)
```

---

## Contents

1. [Concepts explained: YOLO, training and the metrics](#1-concepts-explained-yolo-training-and-the-metrics)
2. [Project structure](#2-project-structure)
3. [Setup](#3-setup)
4. [Run order](#4-run-order)
5. [The steps in detail](#5-the-steps-in-detail)
6. [Watching a job and reading the training output](#6-watching-a-job-and-reading-the-training-output)
7. [Results](#7-results)
8. [Notes and limitations](#8-notes-and-limitations)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. Concepts explained: YOLO, training and the metrics

### 1.1 The task and the model

| term | meaning |
|---|---|
| **object detection** | find every object in an image and give it a **bounding box** (x1, y1, x2, y2), a **class** and a **confidence** (0–1, how sure the model is) |
| **YOLO** | "You Only Look Once": a convolutional neural network that predicts all boxes of an image in one pass. Fast and accurate; the standard for real-time detection |
| **YOLO26** | the current Ultralytics YOLO generation (package `ultralytics` 8.4). It has two heads: a *one-to-many* head whose overlapping boxes are thinned out by NMS, and a *one-to-one* (NMS-free) head that predicts one box per object directly |
| **model size** | YOLO26 comes in n, s, m, l, x. This project uses **l** (26 M parameters, 94 GFLOPs per 640 px image) for helper models and **x** (59 M parameters, 210 GFLOPs) for the final model: more capacity, slower |
| **pretrained weights** | a model that has already learned general visual features on a large dataset: **COCO** (80 everyday classes, ~118 000 images, `yolo26x.pt`) or **Objects365** (365 classes, many more images, `yolo26x-objv1-150.pt`). Ultralytics also copies the classifier rows of classes with the same name (here `bottle`) |
| **fine-tuning / transfer learning** | training such a pretrained model further on our small dataset, so it adapts to floating trash instead of learning to see from scratch |

### 1.2 Data

| term | meaning |
|---|---|
| **label / annotation** | the boxes and classes a person drew on an image; YOLO format = one text line per box: `class cx cy w h` (box centre and size, normalised to 0–1) |
| **train / val / test split** | **train** images teach the model; **val** (validation) images pick the best epoch and settings; **test** images are looked at **once at the end** to report an honest score. A choice made by looking at test would make the test score optimistic |
| **scene-grouped split** | RFT contains mirrored copies of the same video frame and neighbouring frames of the same video. All of them must be in the same split, otherwise the model is tested on (mirrored) images it has trained on |
| **background image** | an image without any box: it teaches the model what *not* to detect |
| **label noise** | wrong labels: missing boxes, wrong classes, boxes around several objects. A missing box teaches the model that the object is background |
| **ignore region / paint-out** | an ambiguous object (unclear class or extent) is blurred out of the image, so it is learned neither as trash nor as background |

### 1.3 Training

| term | meaning |
|---|---|
| **epoch** | one pass over all training images |
| **batch** | images processed together before one weight update. The 8 GB GPU fits 8 (YOLO26l) or 6 (YOLO26x) images; Ultralytics accumulates gradients up to a *nominal batch* of 64 |
| **image size (`imgsz`)** | images are resized to 640×640 for the network (the RFT images are 416×416, so they are enlarged: small objects get more pixels) |
| **augmentation** | random changes to every training image, new in every epoch, so the model never sees exactly the same image twice: **mosaic** (4 images in one), **mixup** (two images blended), random **scale** and **translation**, left-right and up-down **flips**, **90° turns** (transpose), colour jitter (**HSV**). Mosaic is switched off for the last 15 epochs (`close_mosaic`) so the model ends on normal images |
| **loss** | the error the training minimises. YOLO26 has three: **box loss** (how far the predicted boxes are from the labelled ones), **cls loss** (how wrong the class scores are), **l1 loss** (direct coordinate error). Lower is better; they are measured on train (augmented) and val images |
| **optimizer, learning rate** | AdamW updates the weights; the learning rate (0.001) sets the step size and falls along a cosine curve to 1 % of its start; 3 **warm-up** epochs start gently. **Weight decay** 0.05 pulls the weights towards zero (a regulariser against overfitting) |
| **EMA** | the saved model is an exponential moving average of the weights over the recent updates: smoother and more accurate than the raw weights |
| **`best.pt` / `last.pt`** | `best.pt` = the weights of the best epoch (here: the highest **5-epoch mean** of val mAP50, because one epoch's score jumps by about ±0.013); `last.pt` = the weights after the last epoch (used to resume) |
| **early stopping, patience** | training stops when the best.pt score has not improved for `patience` epochs (40 in cross-validation) |
| **overfitting** | the model memorises the training images instead of learning what trash looks like: train scores keep rising while val scores stop rising or fall, and val losses rise again. **Generalisation gap** = train mAP − val mAP |

### 1.4 Evaluation metrics

| term | meaning |
|---|---|
| **IoU** (intersection over union) | overlap of two boxes: area of their intersection / area of their union. 1 = identical, 0 = disjoint |
| **TP, FP, FN** | **true positive**: a detection with IoU ≥ threshold (usually 0.5) to an unmatched labelled box of the same class; **false positive** (false alarm): a detection without such a box; **false negative** (miss): a labelled box no detection matched |
| **precision** | TP / (TP + FP): the share of the detections that are correct |
| **recall** | TP / (TP + FN): the share of the labelled objects that are found |
| **F1** | 2·P·R / (P + R): one number balancing precision and recall |
| **confidence threshold** | detections below it are dropped. A high threshold gives high precision but low recall, a low one the reverse. Pictures use 0.25; the mAP uses every threshold |
| **precision-recall (PR) curve** | precision plotted against recall over all confidence thresholds |
| **AP** (average precision) | the area under the PR curve of one class (0–1): 1 = every object found with no false alarm at some threshold |
| **mAP50** | the mean AP over the classes, with a detection counted as correct at IoU ≥ 0.5. **The main metric of this project** (target ≥ 0.80) |
| **mAP50-95** | the mean AP averaged over the IoU thresholds 0.50, 0.55 … 0.95: also rewards *tight* boxes, so it is always lower than mAP50 |
| **confusion matrix** | rows = predicted class, columns = true class; the diagonal holds the correct detections, the `background` row the missed objects, the `background` column the false alarms |
| **NMS** (non-maximum suppression) | removes duplicate boxes of one object: of boxes overlapping with IoU > 0.7, the most confident is kept |
| **TTA** (test-time augmentation) | the image is also predicted flipped and rescaled and the boxes are merged: a little more accurate, about 3× slower |

### 1.5 The techniques of this project

| term | meaning |
|---|---|
| **k-fold cross-validation (CV)** | the 859 train + val frames are cut into k = 5 **folds** (whole scenes, balanced per class). 5 models are trained, each on 4 folds and validated on the 5th, so every frame is validated on once. The **mean ± standard deviation** of the 5 fold scores is a far steadier estimate than one 147-image val split, so two settings can be compared fairly (*paired*: on the same folds) |
| **out-of-fold (OOF) prediction** | a prediction for an image by the fold model that never trained on it; used to audit the labels without the model having memorised them |
| **label audit** | `annotate.py` compares the labels with OOF predictions: confident predictions where no box is (**missing objects**) and boxes the model disagrees with (**audit**: other class, nothing there, several objects in one box, tiny box). Every item is reviewed by eye |
| **ensemble, WBF** | the 5 fold models predict the same image and their boxes are fused by **weighted boxes fusion**: overlapping boxes of a class are averaged, weighted by confidence. Usually more accurate than any single model |
| **Canny edge-guided enhancement** | the image is sharpened only near its Canny edges (object outlines), not on flat water (`src/imageprocessing/canny.py`) |

---

## 2. Project structure

```
ImageProcessing/
├── README.md                     this guide
├── 01_data_exploration.ipynb     what is in the raw data and what is wrong with it (figures only)
├── 02_dataset_preparation.ipynb  download, clean, merge, split, folds, Canny, apply the label corrections, export, verify
├── 03_results.ipynb              training curves, cross-validation, test results, errors, external images
├── annotate.py                   label audit: out-of-fold helper models -> review items + review sheets
├── crossval.py                   5-fold cross-validation; --final: final model, 5-fold ensemble, one-time test
├── train.py                      one training run (used by both scripts; also for single train/val experiments)
├── annotations/                  the reviewed label corrections (versioned in git):
│   ├── round1_candidates.csv     round 1: 733 missing-object proposals
│   ├── round1_review.txt         ... and the decision for each (accept / relabel / reject / ignore)
│   ├── round2_candidates.csv     round 2: missing-object proposals + audit items of existing boxes
│   └── round2_review.txt         ... and the decisions (accept / keep / relabel / reject / ignore)
├── examples/image.png            an external image (in no split) to try the model on
├── src/imageprocessing/          the code used by the notebooks and scripts
│   ├── __init__.py               paths, Kaggle id, class names
│   ├── rft.py                    download, loading, copy detection, label merging, split, YOLO export
│   ├── canny.py                  Canny edge-guided unsharp masking
│   ├── annotation.py             label audit: candidates, audit flags, review sheets, applying decisions
│   ├── folds.py                  the cross-validation folds and fold datasets
│   ├── training.py               training configuration (TrainConfig, presets), epoch log, orientation augmentation
│   ├── trainer.py                the custom Ultralytics trainer (best.pt rule, train-gap measurement)
│   ├── evaluation.py             evaluation of a run, of a CV fold, and the final test comparison
│   ├── ensemble.py               predictions, weighted boxes fusion, mAP / PR curves / error analysis
│   ├── viz.py                    drawing helpers
│   └── gpu.py                    WSL-only CUDA workaround
├── pyproject.toml, uv.lock, .python-version     the Python environment (uv)
│
│   generated (not in git):
├── datasets/rft_raw/             the Kaggle download (2400 images + VOC xml)
├── datasets/rft_trash_canny/     Canny images, corrected labels   <- default training data
├── datasets/rft_trash/           original pixels, corrected labels
├── datasets/rft_trash_canny_original/, rft_trash_original/   the same with the merged RFT labels (comparison)
├── datasets/_label_helpers/      helper models, predictions and review sheets of annotate.py
├── datasets/_cv/                 the fold datasets (hard links, no extra disk space)
├── weights/                      pretrained checkpoints (downloaded automatically)
├── runs/                         training runs: cv_<name>/fold<k>/, cv_<name>/final/, older runs
├── logs/                         the output of every job
└── figures/                      PNG copies of the notebook figures (for the report)
```

---

## 3. Setup

| | |
|---|---|
| OS | Linux, or Windows with WSL2 (developed on WSL2 / Debian) |
| GPU | NVIDIA with ≥ 8 GB (developed on an RTX 3070 8 GB); driver supporting CUDA 13.2 |
| RAM | 16 GB |
| Python | 3.14 (pinned in `.python-version`), managed by [uv](https://docs.astral.sh/uv/) |
| Disk | about 2 GB for data, weights and runs, plus the Python environment |

```bash
cd ImageProcessing
uv sync                                   # creates .venv with the exact versions from uv.lock
.venv/bin/python -c "from imageprocessing.gpu import fix_wsl_cuda; fix_wsl_cuda(); import torch; \
print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# True NVIDIA GeForce RTX 3070
```

Main packages: torch 2.15.0 (CUDA 13.2), ultralytics 8.4.220, OpenCV, NumPy, pandas, matplotlib, kagglehub. Open the
notebooks in VS Code (Jupyter extension, kernel = `.venv`), or run `uv run --with jupyterlab jupyter lab`.

---

## 4. Run order

The label corrections of rounds 1 and 2 are already stored in `annotations/`, so **to reproduce the datasets only the
notebooks are needed (no GPU)**. Steps marked GPU need the graphics card and should run alone (no other heavy job).

| # | step | how | output | time (RTX 3070) | GPU |
|---|---|---|---|---|---|
| 1 | explore the data (downloads it from Kaggle) | `01_data_exploration.ipynb` | figures in `figures/exploration/` | 1 min | – |
| 2 | build the datasets (applies `annotations/`) | `02_dataset_preparation.ipynb` | `datasets/rft_trash*` | 2 min | – |
| 3 | *optional:* one more label-audit round | `annotate.py propose --round 3` → review → step 2 again | `annotations/round3_*` | 2 h + review | ✔ |
| 4 | cross-validate the COCO checkpoint | `crossval.py --model yolo26x.pt --name cv_yolo26x_coco` | `runs/cv_yolo26x_coco/` | ~6–7 h | ✔ |
| 5 | cross-validate the Objects365 checkpoint | `crossval.py --model yolo26x-objv1-150.pt --name cv_yolo26x_o365` | `runs/cv_yolo26x_o365/` | ~6–7 h | ✔ |
| 6 | compare the two | `crossval.py --compare cv_yolo26x_coco cv_yolo26x_o365` | printed | seconds | – |
| 7 | final model + ensemble + **test** | `crossval.py --final <winner of step 6>` | `runs/<winner>/final/` | ~1.5 h | ✔ |
| 8 | look at the results | `03_results.ipynb` | figures in `figures/results/` | 1 min | – |

Every command is run from the project folder as `.venv/bin/python <script> ...`. Every script first checks its inputs
and stops with a clear message if a previous step is missing. Long jobs can be interrupted and restarted with the same
command: finished folds are skipped and an interrupted fold continues from its last epoch.

**Quick checks** (a few minutes each, delete their `*_smoke` output afterwards):

```bash
.venv/bin/python train.py --smoke --clean                              # 1 epoch on 10 % + full evaluation
.venv/bin/python annotate.py propose --round 2 --smoke                 # 1-epoch helpers, review items, sheets
.venv/bin/python crossval.py --model yolo26l.pt --name cvtest --smoke  # 2 folds x 1 epoch
.venv/bin/python crossval.py --final cvtest_smoke --smoke              # final model + test comparison
```

---

## 5. The steps in detail

### 5.1 Step 1: explore the data (`01_data_exploration.ipynb`)

Downloads the dataset ([zhiaun/river-floating-trash-datasets](https://www.kaggle.com/datasets/zhiaun/river-floating-trash-datasets),
~160 MB, no Kaggle account needed) into `datasets/rft_raw/` and examines it: classes and their real content, object
sizes, shapes (orientation bias) and positions, image quality, duplicate copies and split leakage, label agreement
between copies, missing labels and ambiguous labels. Main findings:

* the 2400 images are only **1007 different frames** (mirrored / upside-down / 180°-rotated copies); 77 % of the raw
  val and 71 % of the raw test images have a copy in the raw train folder;
* the copies were annotated separately and **disagree**: only about half of the objects are boxed in every copy;
* much visible trash is **not boxed in any copy**, and some boxes are wrong or ambiguous;
* bottles are 48 % of the boxes, balls 1 %; most objects are small; bottles are mostly tall (filming direction).

### 5.2 Step 2: build the datasets (`02_dataset_preparation.ipynb`)

| § | step | details |
|---|---|---|
| 0–1 | download, load, integrity check | readable images, sizes, box validity, md5 duplicates |
| 2 | find the copies | 256-bit **dHash** compared against the **8 flips/rotations** of every other image; ≤ 12 differing bits + mean pixel difference ≤ 6 after undoing the transform = same frame |
| 3 | merge the labels | every copy's boxes are mapped into one reference frame and matched (IoU ≥ 0.5); merged box = median, class = majority vote |
| 4 | ambiguous raw labels | class ties between copies are **painted out**; the same object boxed with two extents is merged |
| 5 | split by scene | one image per frame; whole scenes (copies + neighbouring video frames) to one split; 70 / 15 / 15, stratified per class: train 712, val 147, test 148 frames |
| 5.1 | cross-validation folds | the 859 train + val frames in 5 scene-disjoint, class-balanced folds (`folds.csv`) |
| 6 | Canny enhancement | see below, with figures and measurements inside / outside the boxes |
| 7 | 5 trash classes | grass / branch / leaf are dropped (they become background); frames without a box stay as background images |
| 8 | label corrections | applies every reviewed decision of `annotations/` (all rounds) to all three splits |
| 9 | export | 4 datasets: Canny / original pixels × corrected / original labels |
| 10 | verification | every image readable and labelled, valid label rows, identical labels in both pixel variants, corrections exactly as reviewed, no scene in two splits or folds |

**Canny edge-guided unsharp masking** (`src/imageprocessing/canny.py`): the image is sharpened only around its Canny
edges, so object outlines get crisper while the flat water and sky stay untouched.

```
edges  = Canny(GaussianBlur(grey, 5×5), low 80, high 200, L2 gradient)
W      = GaussianBlur(dilate(edges, 3×3), σ = 1.5), scaled to 0..1
detail = image − GaussianBlur(image, σ = 2)
output = image + 1.5 · W · detail
```

Each dataset folder contains `data.yaml` (for Ultralytics), `images/{train,val,test}/`, `labels/{train,val,test}/`
(YOLO txt; empty file = background image), `manifest.csv` (per image: split, scene, boxes original / added / removed,
painted-out regions), `objects.csv` (every merged RFT object with its id), `folds.csv`, and in the corrected datasets
`reviewed_candidates.csv` (every review item with its decision).

### 5.3 Step 3: the label audit (`annotate.py`)

```bash
.venv/bin/python annotate.py status                 # what has been decided so far
.venv/bin/python annotate.py propose --round 3      # GPU, ~2 h: helpers, predictions, review items, sheets
.venv/bin/python annotate.py sheets --round 3       # redraw the review sheets only
```

1. One **helper model** (YOLO26l, 60 epochs) is trained per cross-validation fold, each in its own process. Every
   train / val image is predicted by the helper that never trained on it (**out-of-fold**), every test image by all 5
   helpers fused with WBF, with test-time augmentation.
2. **Missing objects**: confident predictions (> 0.15) that overlap no existing box, painted region or earlier review
   item. **Audit items**: existing boxes where the out-of-fold model sees another class (`class?`), nothing
   (`unsupported`), several objects (`group`), or the box is tiny (`tiny`).
3. The items are drawn on numbered **review sheets** (`datasets/_label_helpers/roundN/review/`): crop with
   surroundings, the item in yellow, the image's other boxes in green, caption `id flags class>model-class conf`.
4. Every item gets one line in `annotations/roundN_review.txt`: `<id> <decision>`.
   Missing objects: `accept`, `relabel:<class>`, `reject`, `ignore`. Existing boxes: `keep`, `relabel:<class>`,
   `reject` (box removed: no trash there), `ignore` (ambiguous: box removed and the region painted out).
5. Re-run `02_dataset_preparation.ipynb`: it applies all rounds and verifies the result.

**Annotation guideline** used for the review: box every clearly visible man-made floating item of at least ~8 px;
drink cans = `bottle`, drink cartons = `milk-box`, bags / film / wrappers = `plastic-bag`, styrofoam and rigid
plastic debris = `plastic-garbage`, balls and the round yellow / brown floaters = `ball` (the RFT annotators'
conventions); trash too blurred / hidden / small to classify = `ignore`; vegetation, stones, sticks, foam,
reflections = background.

Round 1 used 2 helpers on halves of the training split and only looked for missing objects; round 2 uses the 5
cross-validation folds and also audits every existing box. Any decision can be changed by editing the text file and
re-running notebook 02.

### 5.4 Steps 4–6: cross-validation (`crossval.py`)

```bash
.venv/bin/python crossval.py --model yolo26x.pt --name cv_yolo26x_coco
.venv/bin/python crossval.py --model yolo26x-objv1-150.pt --name cv_yolo26x_o365
.venv/bin/python crossval.py --compare cv_yolo26x_coco cv_yolo26x_o365
```

For each fold: a hard-linked dataset (train = the 4 other folds, val = this fold) is built in `datasets/_cv/`, then
`train.py --preset cv` trains in its own process (all GPU memory is freed between folds) and evaluates `best.pt` on
the fold in the three inference modes. At the end `cv_folds.csv` and `cv_summary.json` hold every fold, the mean ±
std, the **inference mode chosen by the CV** and the **median best epoch**. The test split is not touched.

The training recipe (`src/imageprocessing/training.py`, `TrainConfig`; every field is also a `train.py` option):

| setting | value | why |
|---|---|---|
| model | YOLO26x, COCO- or Objects365-pretrained | the largest YOLO26; the pretraining source is chosen by CV |
| image size | 640 (images are 416, enlarged) | more pixels for small objects |
| batch | auto: 6 for x, 8 for n–l on an 8 GB GPU | larger batches spill into shared memory (very slow under WSL) |
| epochs / patience | 120 / 40 per CV fold (150 / 50 for a single train/val run) | early stopping on the best.pt score |
| best.pt | highest 5-epoch mean val mAP50 | robust to the ±0.013 epoch-to-epoch noise |
| optimizer | AdamW, lr 0.001 → 0.00001 (cosine), 3 warm-up epochs, weight decay 0.05, EMA, mixed precision | 0.0005 (the SGD default) is practically no decay for AdamW |
| augmentation | mosaic 1.0 (off for the last 15 epochs), mixup 0.15, scale 0.7, translate 0.1, flips left-right / up-down 0.5, **transpose (90° turns) 0.5**, HSV jitter | floating trash has no natural "up"; without 90° turns the model barely finds objects lying across the image (val turned by 90°: mAP50 0.34 instead of 0.84) |
| data loader | 4 workers started with `fork`, images cached in RAM | Python 3.14 starts workers with `forkserver` by default: every worker re-imports torch (~370 MB) and the run ran out of RAM |
| seed | 42 | reproducible |

**Comparing two CV runs**: the per-fold differences on the same folds; a mean difference smaller than the standard
deviation of the per-fold differences is a tie (then the COCO checkpoint, the default, is kept).

### 5.5 Step 7: final model and test (`crossval.py --final`)

```bash
.venv/bin/python crossval.py --final cv_yolo26x_o365      # the CV run that won step 6
```

1. One model is trained on **all 859 train + val frames** for the CV's median best epoch (no validation, no early
   stopping: nothing is held out), `runs/<cv>/final/weights/last.pt`.
2. The **one-time test evaluation** (`runs/<cv>/final/test/`): the **5-fold ensemble** (the most accurate model,
   decided in advance), the final single model and the two older models, each on the **corrected** and on the
   **original** test labels; plus per-class AP, the test turned by 90°, the final model on its own training images
   (memorisation gap) and the external images.

All test and CV numbers are computed the same way: `model.predict()` at validation settings (confidence 0.001) scored
with Ultralytics' own AP code (`ap_per_class`). This was checked to give exactly Ultralytics' mAP when fed the
validator's predictions. Ultralytics' validator itself runs in FP16 with its own image loading and reports about 0.01–0.02 lower mAP50 for the same model; `summary.json` lists both for the final model.

### 5.6 Step 8: results (`03_results.ipynb`)

Reads `runs/` only (no GPU): training curves and the overfitting check of the folds, the CV table and the COCO vs
Objects365 comparison, the test table, AP per class, PR curves, confusion matrix, predictions vs ground truth,
error analysis (correct / wrong class / false alarm / missed), worst images, external images.

### 5.7 Single train / val runs and ablations (`train.py`)

`train.py` trains one model on the fixed train split and chooses best.pt on the val split, then evaluates it in all
inference modes on train, val, test and the external images (`runs/<name>/evaluation/`). Useful for quick experiments:

```bash
.venv/bin/python train.py --model yolo26l.pt                 # -> runs/yolo26l_canny_completed
.venv/bin/python train.py --variant plain                     # without the Canny enhancement
.venv/bin/python train.py --labels original                   # on the merged RFT labels (no corrections)
.venv/bin/python train.py --help                              # every setting
```

### 5.8 Using the model on new images

The models were trained on Canny-enhanced images, so new images must be enhanced the same way:

```python
from imageprocessing.gpu import fix_wsl_cuda
fix_wsl_cuda()                                   # WSL only, before importing ultralytics

import cv2
from ultralytics import YOLO
from imageprocessing.canny import canny_enhance

model = YOLO("runs/cv_yolo26x_o365/final/weights/last.pt")         # the final single model
img = cv2.imread("river.jpg")
result = model.predict(canny_enhance(img), conf=0.25, imgsz=640)[0]   # add augment=True if the CV chose "tta"
for box, cls, conf in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist()):
    print(f"{model.names[int(cls)]:16s} {conf:.2f} {[round(v) for v in box]}")
cv2.imwrite("river_pred.jpg", result.plot())
```

The ensemble: predict with every `runs/<cv>/fold*/weights/best.pt` (`imageprocessing.ensemble.predict` on image
files) and fuse with `imageprocessing.ensemble.fuse_predictions`.

---

## 6. Watching a job and reading the training output

GPU jobs are started in the terminal multiplexer **tmux**, session `rft`, with the output also written to
`logs/<job>.log`. Watch live from any terminal:

```bash
tmux attach -r -t rft        # read-only view of the running job; leave with Ctrl-b then d
tail -f logs/<job>.log       # or follow the log file
```

**The epoch line** (one per epoch):

```
[epoch  57/120] val mAP50 0.8412 (5-ep mean 0.8350) mAP50-95 0.5620 | cls loss train 0.520 val 0.880 | best.pt: epoch 51 (6/40) | 45 s/epoch, ETA 47 min | GPU peak 7.1/8.6 GB | RAM free 6.2 GB
```

* `val mAP50` this epoch and its 5-epoch mean (the best.pt score); `mAP50-95`;
* `cls loss` on train (augmented images) and val;
* `best.pt: epoch 51 (6/40)`: best.pt comes from epoch 51; 6 of the 40 patience epochs have passed since;
* time per epoch, remaining time; **peak GPU memory** (`FULL` = the 8 GB card spills into shared memory and
  becomes very slow) and **free RAM**.

**`results.csv`** (one row per epoch): `train/box_loss`, `train/cls_loss`, `train/l1_loss`; `metrics/precision(B)`,
`metrics/recall(B)`, `metrics/mAP50(B)`, `metrics/mAP50-95(B)` (val); `val/*_loss`; `select/score` (the 5-epoch
mean that chooses best.pt); `train_eval/mAP50(B)` and `gap/mAP50` (single runs: mAP on the training images and the
train − val gap); `lr/pg*` (learning rates).

**Ultralytics' files in a run folder**: `args.yaml` (all settings), `run_config.json` (our settings),
`weights/best.pt`, `weights/last.pt`, `results.png` (the curves), `labels.jpg` (label statistics), `train_batch*.jpg`
(augmented training batches: what the model really sees), `val_batch*_labels.jpg` / `_pred.jpg` (labels vs
predictions), `BoxPR_curve.png`, `BoxF1_curve.png`, `BoxP_curve.png`, `BoxR_curve.png` (PR, F1, precision and
recall over the confidence threshold), `confusion_matrix*.png`. CV folds also have `fold_eval.json`.

---

## 7. Results

*Filled in after the runs; every number comes from `runs/` and is shown in `03_results.ipynb`.*

| model | data | CV mAP50 (5 folds) | test mAP50, corrected labels | test mAP50, RFT labels |
|---|---|---|---|---|
| old: YOLO26l, RFT labels | train/val split | – | 0.852 | 0.836 |
| old: YOLO26l regularized | train/val split | – | 0.800 | 0.788 |
| YOLO26x COCO | 5-fold CV | *running* | | |
| YOLO26x Objects365 | 5-fold CV | *pending* | | |
| final model | all train + val | | | |
| 5-fold ensemble | | | | |

(The two older models' test numbers use the TTA inference mode and the same scoring as the new ones.)

---

## 8. Notes and limitations

* **Honest evaluation.** The test frames share no scene with the training frames; every choice (checkpoint,
  inference mode, best epoch, number of epochs) is made on the cross-validation folds; the test is evaluated once.
* **The corrected labels are model-assisted.** Missing objects were *proposed* by models and *decided* by eye, so the
  corrected val / test labels contain mainly objects that some model could find; objects no model proposed stay
  unlabelled. The original labels have the opposite bias (correct detections of unlabelled trash count as false
  alarms). Both are reported; the truth lies in between.
* **Small classes.** ball has only a handful of test objects, so its AP is noisy.
* **Reproducibility.** The dataset build is deterministic. GPU training is not bit-exact (`deterministic=False` for
  speed); differences below about 0.01–0.02 mAP50 between two runs are noise.

---

## 9. Troubleshooting

| problem | fix |
|---|---|
| `free(): invalid pointer` when torch starts (WSL) | Linux NVIDIA driver packages inside WSL shadow the Windows driver's PTX JIT library. `imageprocessing.gpu.fix_wsl_cuda()` (called by every script) preloads the right one |
| run stalls, RAM full, many `python` processes | data-loader workers started with `forkserver` (Python 3.14 default) each hold ~370 MB. The scripts switch to `fork` (`training.use_fork_workers`); keep `--workers 4` |
| CUDA out of memory in prediction | never pass a long list of images to `model.predict()` at once (Ultralytics stacks the whole list into one batch): use `imageprocessing.ensemble.predict` (chunks of 8) |
| epochs suddenly very slow | GPU memory spilled into shared memory (`FULL` in the epoch line): lower `--batch` (e.g. 4) |
| `CUDA out of memory` in training | `--batch 4`, or a smaller model `--model yolo26l.pt` |
| `... folds.csv not found` / `run 02_dataset_preparation.ipynb first` | run notebook 02 (it writes the datasets and the folds) |
| `annotate.py`: "boxes in the label files but ... after applying the reviews" | the datasets do not contain the latest review decisions: run notebook 02 |
| Kaggle download fails | download the zip from the Kaggle page and extract it so that `datasets/rft_raw/datasets/RFT/images/` and `.../xml/` exist |
| `03_results.ipynb` shows "not yet" | run `crossval.py` (and `--final`) first |
