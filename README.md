# Floating-Trash Detection on the RFT Dataset

**YOLO26x · Canny edge enhancement · reviewed annotations · 5-fold cross-validation · ensemble**

This project trains an object detector that finds **man-made floating trash in river images**. It detects five
classes: `bottle`, `milk-box`, `plastic-bag`, `plastic-garbage` and `ball`. It is built on the public
[River Floating Trash (RFT) dataset](https://www.kaggle.com/datasets/zhiaun/river-floating-trash-datasets).

An analysis of the dataset showed that its **annotations, not the model, limited the accuracy**. Most of the work
therefore went into the data:

* duplicate images were removed and contradicting labels were merged;
* our own offline data augmentation was removed after we found that YOLO already augments the images itself
  during training;
* the vegetation classes (`grass`, `branch`, `leaf`) were removed together with their annotations, because they are
  ambiguous and very hard for the model to predict properly;
* missing, wrong and ambiguous annotations were corrected in a cross-validated review.

The training recipe and the model were then chosen with 5-fold cross-validation. The best model is an
**ensemble of the five cross-validation models**.

---

## Results at a glance

**Best model: the 5-fold ensemble.** It consists of the five YOLO26x models in
`runs/cv_yolo26x_coco/fold{0..4}/weights/best.pt`. Each model predicts with test-time augmentation, and their
boxes are fused with weighted boxes fusion (WBF).

| Model | Test mAP50 | Test mAP50-95 | Precision | Recall | Test mAP50, original RFT labels |
|---|---|---|---|---|---|
| **5-fold ensemble** (best) | **0.953** | **0.715** | 0.909 | 0.901 | 0.835 |
| Final single model (trained on all train + val frames) | 0.945 | 0.685 | 0.865 | 0.927 | 0.808 |
| Earlier baseline: YOLO26l trained on the unreviewed labels | 0.852¹ | 0.614¹ | 0.862¹ | 0.793¹ | 0.836 |

* **Test set:** 148 held-out frames with 265 boxes, evaluated **once**. All scores use the corrected labels
  unless a column says otherwise. The project target was mAP50 ≥ 0.80.
* **Cross-validation estimate** for one model on unseen scenes: **mAP50 0.871 ± 0.026** (mean ± standard
  deviation over 5 folds).
* **Turned images:** if the test images are turned by 90°, the ensemble still scores 0.953, so it does not depend
  on how the camera is oriented.

¹ Measured on an earlier version of the corrected test labels (256 instead of 265 boxes), so this row is only
approximately comparable.

**Why the improvement shows on the corrected labels only:** on the corrected labels the new models are about 0.10
mAP50 better than the earlier baseline. On the original RFT labels the mAP50 is the same (0.835 vs 0.836). The new
models find more of the trash: recall rises from 0.733 to 0.819. But many of the extra objects were never boxed in
the original labels, so those labels count them as false alarms and precision falls from 0.900 to 0.806.
[Section 2.4](#24-interpreting-the-numbers) explains this in detail.

---

## Contents

1. [What was done to improve accuracy](#1-what-was-done-to-improve-accuracy)
2. [Results](#2-results)
3. [Key concepts: YOLO, training and the metrics](#3-key-concepts-yolo-training-and-the-metrics)
4. [Project structure](#4-project-structure)
5. [Setup](#5-setup)
6. [Reproducing the best model step by step](#6-reproducing-the-best-model-step-by-step)
7. [Running and monitoring long jobs](#7-running-and-monitoring-long-jobs)
8. [Using the best model in your own code](#8-using-the-best-model-in-your-own-code)
9. [Limitations](#9-limitations)
10. [Troubleshooting](#10-troubleshooting)

---

## 1. What was done to improve accuracy

**Starting point.** The first models, trained on the dataset as published plus our own augmented copies, reached
about 0.79 val mAP50. That
split leaked copies of training images into validation and test, so this number cannot be compared with the
results above. `01_data_exploration.ipynb` traced the limit to the data. The table lists every problem that was
found, how it was addressed and the evidence for the effect.

| # | Problem found | What was done | Code | Effect |
|---|---|---|---|---|
| 1 | The 2400 images are only **1007 different frames** (mirrored, flipped and rotated copies). 77 % of the val images and 71 % of the test images had a copy in the train folder | Copy detection; one image per frame; split by scene | `02_dataset_preparation.ipynb`, `rft.py` | Validation and test scores are honest (no leakage) |
| 2 | Before we studied how YOLO trains, we had added our own **offline data augmentation**: two extra augmented copies of every training image (flips, ±10° rotation). YOLO already augments every image itself during training | After reading the structure of the YOLO training pipeline, our offline augmentation was removed; augmentation now happens only inside YOLO | `training.py` | No double augmentation, tight boxes, epochs about 3× shorter ([section 1.3](#13-data-augmentation-is-done-by-yolo-itself)) |
| 3 | The copies of a frame were annotated separately and **disagree**: only about half of the objects are boxed in every copy | All copies' boxes mapped into one frame and merged; class conflicts painted out | `02_dataset_preparation.ipynb`, `rft.py` | Objects boxed in only some copies are recovered |
| 4 | The vegetation classes `grass`, `branch` and `leaf` (902 of the 3510 raw boxes) are **ambiguous** and very hard for the model to predict properly: plants have no clear outline, and these are the least consistently annotated classes | The three classes were removed with all their annotations; the plants stay in the images as background | `02_dataset_preparation.ipynb`, `TRASH_CLASSES` in `__init__.py` | The model learns 5 well-defined classes, without inconsistent vegetation targets |
| 5 | Much visible trash is **never boxed**, and some boxes are **wrong or ambiguous** | Cross-validated **label audit**: 856 model proposals reviewed by eye | `annotate.py`, `annotations/` | 1441 → **1787 boxes (+24 %)**, 52 class corrections, 175 ambiguous regions painted out |
| 6 | Objects were filmed in one direction (bottles mostly upright). Without 90° turns in training, a model scored only 0.34 val mAP50 on turned images (0.84 upright) | 90° turns (transpose) and flips added to the augmentation | `training.py` | Test turned by 90°: 0.953, the same as upright |
| 7 | One 147-image validation split is **too noisy** for decisions: ±0.013 mAP50 from epoch to epoch, ±0.02 between runs | 5-fold scene-grouped cross-validation; `best.pt` chosen by the 5-epoch mean val mAP50 | `crossval.py`, `trainer.py` | The epoch count and inference mode are chosen on 859 frames instead of 147 |
| 8 | The earlier YOLO26l model **memorised** its training images (train mAP50 0.996 vs val 0.855) | Larger COCO-pretrained YOLO26x; AdamW with effective weight decay 0.05; stronger augmentation | `training.py` | Part of the recipe validated by cross-validation (no separate ablation) |
| 9 | A single model's errors depend on the frames it was trained on | Ensemble of the 5 fold models (WBF) with test-time augmentation | `ensemble.py`, `evaluation.py` | Test mAP50 +0.008 and mAP50-95 +0.030 over the single final model; +0.027 mAP50 on the original labels |

### 1.1 Clean data and an honest split

* **Copy detection.** A 256-bit difference hash (dHash) of every image is compared with the 8 flips and rotations
  of every other image. Two images are the same frame when they differ in at most 12 bits and their mean pixel
  difference, after undoing the transform, is at most 6. The 2400 images reduce to **1007 frames**.
* **Label merging.** The boxes of all copies are mapped into one reference frame and matched at IoU ≥ 0.5. The
  merged box is the median of the matched boxes, and the class is the majority vote.
  * 22 objects that were boxed with two different extents were merged.
  * The 3 objects whose class was tied between copies were **painted out**: replaced by a strongly blurred version
    of the image, so they are taught neither as trash nor as background.
* **Scene-grouped split.** All copies and the neighbouring video frames of a scene go to the same split. The
  split is 70 / 15 / 15 and stratified per class: **train 712, val 147, test 148 frames**.
* **Removing the ambiguous vegetation classes.** The raw dataset has 8 classes. The three vegetation classes,
  `grass`, `branch` and `leaf`, were removed together with all their annotations (902 of the 3510 raw boxes),
  because they are ambiguous and very hard for the model to predict properly.
  * **The objects have no clear outline.** A `grass` box is usually an arbitrary rectangle drawn on a continuous
    strip of riverbank plants. Where a branch or a clump of leaves ends is a matter of opinion.
  * **So the labels are inconsistent.** Grass and branch are the least consistently annotated classes in the
    dataset: the people who labelled the copies of the same frame drew these boxes differently each time (table
    below). A model cannot learn to predict a target that changes from one annotation to the next. Keeping these
    classes would also have added noise to the training of the trash classes.
  * **They are not trash.** The project detects man-made floating trash.

  The plants are not erased from the images. They stay visible without a box, so the model learns them as
  background and does not report them as trash. Frames without any trash stay in the dataset as background
  images.

  | Class | Raw boxes | Boxed in every copy of its frame | Boxed in one copy only | Box overlap between copies (mean IoU) |
  |---|---|---|---|---|
  | `grass` (removed) | 201 | 30 % | 35 % | 0.70 |
  | `branch` (removed) | 434 | 25 % | 37 % | 0.75 |
  | `leaf` (removed) | 267 | 40 % | 31 % | 0.80 |
  | `bottle` (kept, for comparison) | 1691 | 58 % | 9 % | 0.80 |
  | `plastic-bag` (kept, for comparison) | 411 | 55 % | 16 % | 0.81 |

  Source: `01_data_exploration.ipynb`, sections 2, 6 and 8.

### 1.2 Corrected annotations: the cross-validated label audit

A model that is trained on images where visible trash is unlabelled learns to ignore that trash. The audit uses
models to find candidate corrections, and a person decides each one:

1. **Helper models.** One YOLO26l helper is trained per cross-validation fold (5 in total).
   * Every train and val frame is predicted by the helper that **never trained on it** (out-of-fold).
   * Every test frame is predicted by all 5 helpers, with their boxes fused by WBF.
2. **Review items.** Two kinds of items are collected:
   * **Missing objects**: confident predictions that overlap no existing box.
   * **Audit items**: existing boxes that the out-of-fold model disagrees with. The flags are another class
     (`class?`), nothing there (`unsupported`), several objects in one box (`group`) and very small boxes
     (`tiny`).
3. **Review sheets.** Every item is drawn on a review sheet and decided by eye. The decisions are stored as one
   line per item in `annotations/round1_review.txt`.

Decisions of round 1 (856 items):

| Item kind | Decision | Count | Effect on the dataset |
|---|---|---|---|
| Missing object (783) | `accept` / `relabel:<class>` | 351 (44 of them under a corrected class) | The box is added |
| | `reject` | 262 | Nothing is added (not trash: stones, leaves, reflections, people, logos …) |
| | `ignore` | 170 | Probably trash, but the class or extent is unclear: the region is painted out |
| Existing box (73) | `keep` / `relabel:<class>` | 68 (8 of them relabelled) | The box stays (with its new class) |
| | `ignore` | 5 | The box is removed and its region painted out |

Boxes per class (all splits), before and after the review:

| | bottle | milk-box | plastic-bag | plastic-garbage | ball | total | background images |
|---|---|---|---|---|---|---|---|
| Original (merged RFT labels) | 1028 | 126 | 174 | 94 | 19 | 1441 | 256 |
| **Corrected** | **1149** | **190** | **243** | **163** | **42** | **1787** | 235 |

**Annotation guideline used in the review.** The same rules are applied to every item:

* Box every clearly visible man-made floating item of at least ~8 px.
* Class conventions, following the RFT annotators:
  * drink cans → `bottle`;
  * cartons and juice boxes → `milk-box`;
  * bags, film, wrappers and black bags → `plastic-bag`;
  * styrofoam, cups, plates and rigid plastic debris → `plastic-garbage`;
  * balls and round yellow or brown floaters → `ball`.
* `ignore`: trash that is too blurred, too hidden or too cut off by the image edge to classify.
* Background (no box): vegetation, stones, sticks, foam and reflections.
* The same object is given the same class in every frame of a scene.

All conventions are listed at the top of `annotations/round1_review.txt`.

### 1.3 Data augmentation is done by YOLO itself

**Data augmentation** creates modified versions of the training images (flipped, rotated, rescaled, recoloured …),
so that the model learns what trash looks like instead of memorising the training images.

**What we did first.** Before we studied how YOLO trains, we implemented our own **offline** augmentation. Every
training image was saved as two extra augmented copies, with flips and a random rotation of up to ±10°.

**What we found.** After reading the structure of the YOLO training pipeline, we realised that YOLO already does
data augmentation by itself. It augments every image **on the fly**: each time an image is loaded, YOLO applies a
new random combination of mosaic, mixup, scaling, translation, flips and colour changes. Our own step therefore hurt
both the data and the model's accuracy instead of helping:

* **Every image was augmented twice.** YOLO augmented our already augmented copies. The result was unrealistic
  images, and every epoch took about three times longer.
* **The copies were fixed.** The model saw the same three versions of an image in every epoch. YOLO creates a new
  random version each time, which gives far more variety.
* **The rotation loosened the boxes.** Rotating an image by up to 10° turns every box into a larger axis-aligned
  box around the rotated object. The labels then no longer fit the objects tightly, which hurts localisation
  (mAP50-95).
* **Copies make leakage easy.** An augmented copy is a near-duplicate of its original. The earlier split also
  spread copies of the same frame over train, val and test (the RFT dataset itself was published with flipped and
  rotated copies, [section 1.1](#11-clean-data-and-an-honest-split)). The old score of about 0.79 was therefore
  partly measured on images the model had already trained on.

**What we changed.** We removed our offline augmentation completely. Augmentation now happens only inside YOLO's
training pipeline, configured through its settings (see the recipe in section 1.4). Every training image is seen as
a new random variant in every epoch: over 120 epochs, the model sees about 120 different versions of each image. The
only augmentation we added ourselves is the 90° turn (transpose), because YOLO's settings only offer small random
rotations. It is inserted into the same on-the-fly pipeline (`RandomTranspose` in `training.py`) and saves no extra
images.

### 1.4 Training recipe

All settings are in `src/imageprocessing/training.py` (`TrainConfig`). Every field is also a `train.py` option.

| Setting | Value | Reason |
|---|---|---|
| Model | YOLO26x, COCO-pretrained (`yolo26x.pt`) | The largest YOLO26; pretraining provides general visual features |
| Image size | 640 px (the RFT images are 416 px and are enlarged) | More pixels for small objects |
| Batch | 6 for YOLO26x on an 8 GB GPU (selected automatically) | Larger batches spill into shared memory, which is very slow under WSL |
| Epochs | 120 per fold with patience 40; the final model uses the CV median best epoch (101) | Early stopping on the `best.pt` score |
| `best.pt` | The epoch with the highest **5-epoch mean** val mAP50 | Robust to the ±0.013 noise from one epoch to the next |
| Optimizer | AdamW, learning rate 0.001 → 0.00001 (cosine), 3 warm-up epochs, weight decay 0.05, EMA, mixed precision | The default decay of 0.0005 has practically no effect with AdamW |
| Augmentation | mosaic 1.0 (off for the last 15 epochs), mixup 0.15, scale 0.7, translate 0.1, left-right and up-down flips 0.5, **transpose (90° turn) 0.5**, HSV colour jitter | Floating trash has no natural "up", and the dataset is small |
| Data loader | 4 workers started with `fork`, images cached in RAM | Python 3.14's default `forkserver` re-imports torch in every worker and ran out of RAM |
| Seed | 42 | Reproducibility |

### 1.5 Decisions made by cross-validation

The 859 train + val frames are split into **5 folds** of whole scenes, balanced per class (about 172 frames per
fold). Each fold model is trained on the other 4 folds and validated on its own fold, so every frame is validated
exactly once. The test frames belong to no fold. Cross-validation fixed the following, **without ever looking at
the test set**:

* **Inference mode**: test-time augmentation (TTA). Mean CV mAP50 of the three modes: TTA 0.871, NMS 0.865,
  NMS-free head 0.859.
* **Number of epochs for the final model**: 101, the median best epoch of the folds (120, 100, 96, 103, 101).
* **Expected accuracy on new scenes**: mAP50 0.871 ± 0.026.

### 1.6 Ensemble and inference

The five fold models are combined into one detector:

1. Every model predicts the Canny-enhanced image with TTA and keeps every box with confidence ≥ 0.001.
2. **Weighted boxes fusion** clusters the boxes of each class that overlap. The fused box is the
   confidence-weighted mean of its cluster. Its confidence is the mean confidence, scaled by the share of models
   that found the box.
3. Detections with confidence ≥ 0.25 are shown in pictures. The mAP uses every confidence threshold.

The ensemble was chosen as the deliverable **before** the test was run. The final single model, trained on all
859 frames, is the five-times-faster alternative.

### 1.7 Canny edge-guided enhancement (the image-processing step)

The image is sharpened only around its Canny edges, so object outlines become crisper while flat water and sky
stay untouched (`src/imageprocessing/canny.py`):

```
edges  = Canny(GaussianBlur(grey, 5×5), low 80, high 200, L2 gradient)
W      = GaussianBlur(dilate(edges, 3×3), σ = 1.5), scaled to 0..1        (where detail is added)
detail = image − GaussianBlur(image, σ = 2)                               (high frequencies)
output = image + 1.5 · W · detail
```

All models are trained and evaluated on enhanced images, and new images must be enhanced the same way. In an
earlier comparison, the detector scored about the same on plain and enhanced images. The enhancement is the
project's image-processing component; it is not a source of the accuracy gain. Both pixel variants are exported,
and `--variant plain` repeats the comparison.

---

## 2. Results

Every number below comes from `runs/cv_yolo26x_coco/` and is shown with figures in `03_results.ipynb`.

### 2.1 Cross-validation (YOLO26x COCO, TTA, one model per fold)

| Fold | Val frames | Best epoch | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| 0 | 171 | 120 | 0.917 | 0.783 | 0.836 | 0.644 |
| 1 | 172 | 100 | 0.804 | 0.869 | 0.859 | 0.633 |
| 2 | 172 | 96 | 0.913 | 0.828 | 0.905 | 0.652 |
| 3 | 172 | 103 | 0.890 | 0.818 | 0.870 | 0.649 |
| 4 | 172 | 101 | 0.899 | 0.851 | 0.886 | 0.678 |
| **Mean ± std** | 859 | 101 (median) | 0.885 | 0.830 | **0.871 ± 0.026** | **0.651 ± 0.017** |

CV mAP50 per class (mean over the folds): bottle 0.952, milk-box 0.880, plastic-bag 0.802,
plastic-garbage 0.725, ball 0.997.

### 2.2 Test (148 frames, evaluated once)

| Model | Labels | Boxes | Precision | Recall | F1 | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|---|
| **5-fold ensemble** | corrected | 265 | 0.909 | 0.901 | 0.905 | **0.953** | **0.715** |
| final single model | corrected | 265 | 0.865 | 0.927 | 0.895 | 0.945 | 0.685 |
| 5-fold ensemble | original RFT | 224 | 0.806 | 0.819 | 0.812 | 0.835 | 0.611 |
| final single model | original RFT | 224 | 0.807 | 0.826 | 0.816 | 0.808 | 0.573 |
| 5-fold ensemble | corrected, images turned 90° | 265 | 0.911 | 0.905 | 0.908 | 0.953 | 0.719 |
| final single model | corrected, images turned 90° | 265 | 0.881 | 0.906 | 0.893 | 0.941 | 0.688 |

**Checks:**

* **Memorisation:** the final model scores mAP50 0.976 on its own training frames, against 0.871 in
  cross-validation. The gap of 0.105 measures memorisation of the training frames.
* **Scoring code:** Ultralytics' own validator gives the final model a test mAP50 of 0.943, against 0.945 from
  this project's prediction-based scoring. The two pipelines agree.

### 2.3 Test AP50 per class (corrected labels)

| Class | Test objects | 5-fold ensemble | Final single model |
|---|---|---|---|
| bottle | 176 | 0.977 | 0.970 |
| milk-box | 30 | 0.952 | 0.934 |
| plastic-bag | 37 | 0.973 | 0.937 |
| plastic-garbage | 19 | 0.865 | 0.885 |
| ball | 3 | 1.000 | 1.000 |

`plastic-garbage` is the hardest class, in both cross-validation and the test. It covers the most varied objects:
styrofoam, cups and rigid fragments. The `ball` score rests on only 3 test objects and is therefore not
meaningful.

### 2.4 Interpreting the numbers

* **Corrected vs original labels.** The original labels miss trash that is clearly visible. A correct detection
  of such trash counts as a false alarm there, so the original labels underestimate precision and mAP. The
  corrected labels were built from model proposals, each checked by eye, so they slightly favour objects that a
  model can find. The true accuracy lies between the two scores; both are reported.
* **Comparison with the earlier baseline.**
  * On the original labels, the ensemble and the baseline have the same mAP50 (0.835 vs 0.836). The ensemble
    finds clearly more objects (recall 0.819 vs 0.733). Its lower precision there comes largely from detections of
    trash that the original labels never boxed.
  * On the corrected labels, the gain is about +0.10 mAP50 and +0.10 mAP50-95. This comparison is approximate,
    because the baseline was scored on an earlier version of those labels.
* **CV (0.871) vs test (0.945–0.953).** The test score is higher than the cross-validation mean. Likely reasons:
  * The test labels were completed with the fused proposals of all five helpers, while each train or val frame
    received proposals from a single helper. The test labels therefore match what the models detect more closely.
  * The test set is small (148 frames).

  **The CV mean is the more conservative estimate** for new frames from similar rivers and cameras. Photos from
  other cameras (`examples/`) are harder still.
* **Ensemble vs single model.** The ensemble is more precise (0.909 vs 0.865) at slightly lower recall. It gives
  tighter boxes (mAP50-95 +0.030) and holds up better on the original labels (+0.027 mAP50).

---

## 3. Key concepts: YOLO, training and the metrics

### 3.1 The task and the model

| Term | Meaning |
|---|---|
| **Object detection** | Finding every object in an image and giving it a **bounding box** (x1, y1, x2, y2), a **class** and a **confidence** (0–1, how sure the model is) |
| **YOLO** | "You Only Look Once": a convolutional neural network that predicts all boxes of an image in one pass. It is the standard for fast, accurate detection |
| **YOLO26** | The current Ultralytics YOLO generation (`ultralytics` 8.4). It has two heads: a *one-to-many* head whose duplicate boxes are removed by NMS, and a *one-to-one* (NMS-free) head that predicts one box per object directly |
| **Model size** | YOLO26 comes in sizes n, s, m, l and x. This project uses **l** for the label-audit helpers and **x** (59 M parameters) for the final models |
| **Pretrained weights** | A model that has already learned general visual features on a large dataset, here **COCO** (80 everyday classes, about 118,000 images). Fine-tuning adapts it to floating trash instead of learning from scratch |

### 3.2 Data

| Term | Meaning |
|---|---|
| **Label / annotation** | The boxes and classes a person drew on an image. In YOLO format each box is one text line: `class cx cy w h` (box centre and size, normalised to 0–1) |
| **Train / val / test split** | **Train** images teach the model. **Val** (validation) images choose the best epoch and the settings. **Test** images are evaluated **once at the end** to report an honest score |
| **Scene-grouped split** | Copies and neighbouring video frames of a scene stay in one split, so the model is never tested on (mirrored) images it trained on |
| **Background image** | An image without boxes. It teaches the model what *not* to detect |
| **Label noise** | Wrong labels: missing boxes, wrong classes, one box around several objects. A missing box teaches the model that the object is background |
| **Ignore region (paint-out)** | An ambiguous object is replaced by a strongly blurred patch, so it is learned neither as trash nor as background |

### 3.3 Training

| Term | Meaning |
|---|---|
| **Epoch** | One pass over all training images |
| **Batch** | The images processed together before one weight update. Ultralytics accumulates gradients up to a nominal batch of 64 |
| **Augmentation** | Random changes to every training image, new in every epoch: mosaic (4 images in one), mixup (two images blended), scaling, translation, flips, 90° turns and colour jitter. YOLO applies them on the fly while it trains; no augmented copies are saved (section 1.3) |
| **Loss** | The error that training minimises. YOLO26 has three: **box loss** (box position), **cls loss** (class scores) and **l1 loss** (direct coordinate error). Lower is better |
| **Learning rate, weight decay** | The step size of the weight updates, and a pull of the weights towards zero that counters overfitting |
| **EMA** | The saved model is an exponential moving average of the recent weights, which is smoother and more accurate |
| **`best.pt` / `last.pt`** | `best.pt` holds the weights of the best epoch (here: the highest 5-epoch mean val mAP50). `last.pt` holds the weights after the last epoch |
| **Early stopping, patience** | Training stops when the `best.pt` score has not improved for `patience` epochs |
| **Overfitting** | The model memorises the training images: train scores keep rising while validation scores stall or fall. The **generalisation gap** is train mAP minus val mAP |

### 3.4 Evaluation metrics

| Term | Meaning |
|---|---|
| **IoU** (intersection over union) | The overlap of two boxes: intersection area / union area. 1 = identical boxes, 0 = no overlap |
| **TP, FP, FN** | **True positive**: a detection with IoU ≥ 0.5 to an unmatched labelled box of the same class. **False positive** (false alarm): a detection without such a box. **False negative** (miss): a labelled box that no detection matched |
| **Precision** | TP / (TP + FP): the share of detections that are correct |
| **Recall** | TP / (TP + FN): the share of labelled objects that are found |
| **F1** | 2·P·R / (P + R): one number that balances precision and recall |
| **Confidence threshold** | Detections below it are dropped. A higher threshold gives higher precision and lower recall |
| **PR curve, AP** | Precision plotted against recall over all thresholds. The area under the curve is the **average precision** (AP) of one class |
| **mAP50** | The mean AP over the classes, counting a detection as correct at IoU ≥ 0.5. **This is the main metric of the project** |
| **mAP50-95** | The mean AP averaged over the IoU thresholds 0.50, 0.55 … 0.95. It also rewards *tight* boxes, so it is always lower than mAP50 |
| **Confusion matrix** | Predicted class against true class. The diagonal holds the correct detections, the `background` row the misses and the `background` column the false alarms |
| **NMS** | Non-maximum suppression: of several overlapping boxes, only the most confident one is kept |
| **TTA** | Test-time augmentation: the image is also predicted flipped and rescaled, and the boxes are merged. Slightly more accurate and about 3× slower |

### 3.5 Techniques used in this project

| Term | Meaning |
|---|---|
| **k-fold cross-validation (CV)** | The data is split into k folds. k models are trained, each validated on the one fold it did not train on. The mean ± std of the k scores is a much steadier estimate than a single validation split |
| **Out-of-fold (OOF) prediction** | A prediction for an image made by a model that never trained on it. It is used to audit the labels without the model having memorised them |
| **Ensemble, WBF** | Several models predict the same image, and **weighted boxes fusion** averages their overlapping boxes, weighted by confidence |

---

## 4. Project structure

```
ImageProcessing/
├── README.md                      this document
├── 01_data_exploration.ipynb      the raw data and its problems (figures only)
├── 02_dataset_preparation.ipynb   download, clean, merge, split, folds, Canny, apply the reviews, export, verify
├── 03_results.ipynb               training curves, cross-validation, test results, error analysis
├── prediction.ipynb               predict any .jpg / .png images with the best model (5-fold ensemble)
├── annotate.py                    label audit: out-of-fold helper models → review items and review sheets
├── crossval.py                    5-fold cross-validation; --final: final model, ensemble, one-time test
├── train.py                       one training run (used by both scripts; also for single experiments)
├── annotations/                   the manual review (keep it with the project, it cannot be regenerated)
│   ├── round1_candidates.csv      856 review items (783 missing objects, 73 audits of existing boxes)
│   └── round1_review.txt          the decision for every item
├── examples/                      external images from other sources (in no split, never used for choices)
├── src/imageprocessing/           the library used by the notebooks and scripts
│   ├── __init__.py                paths, Kaggle id, class names
│   ├── rft.py                     download, loading, copy detection, label merging, split, YOLO export, paint-out
│   ├── canny.py                   Canny edge-guided enhancement
│   ├── annotation.py              label audit: candidates, audit flags, review sheets, applying decisions
│   ├── folds.py                   cross-validation folds and fold datasets
│   ├── training.py                TrainConfig and presets, orientation augmentation, epoch log
│   ├── trainer.py                 custom Ultralytics trainer (best.pt rule)
│   ├── evaluation.py              evaluation of runs and folds, the final test
│   ├── ensemble.py                prediction, weighted boxes fusion, mAP, PR curves, error matching
│   ├── viz.py                     drawing helpers
│   └── gpu.py                     WSL CUDA workaround
├── pyproject.toml, .python-version    the Python environment (uv)
│
│   generated by the steps below:
├── datasets/rft_raw/              the Kaggle download (2400 images + Pascal VOC xml)
├── datasets/rft_trash_canny/      Canny images + corrected labels   ← the training data
├── datasets/rft_trash/            original pixels + corrected labels
├── datasets/rft_trash*_original/  the same with the merged RFT labels (for comparison)
├── datasets/_label_helpers/       helper models, predictions and review sheets of annotate.py
├── datasets/_cv/                  fold datasets (hard links, no extra disk space)
├── weights/                       pretrained checkpoints (downloaded automatically)
├── runs/cv_yolo26x_coco/          fold0..fold4 (the ensemble), final/ (final model and test results)
├── logs/                          saved job output
├── figures/                       PNG copies of the notebook figures (exploration, dataset, results, prediction)
│
│   archived (not used by the current pipeline, kept for reference):
└── old/
    ├── datasets/_label_helpers/round1/   round-1 label review: 5 helper models, their predictions, the review sheets
    ├── figures/prediction/               figures of the earlier prediction.ipynb (fold-4 model only)
    └── logs/round1.log                   log of the round-1 review run
```

`old/` keeps the original paths of its files. It holds the outputs of steps that are finished or have been replaced
by the 5-fold pipeline, and no script or notebook reads it. The round-1 review sheets in
`old/datasets/_label_helpers/round1/review/` are the visual record behind `annotations/round1_review.txt`. The whole
folder (about 645 MB) is excluded from git and can be deleted to free disk space.

Each exported dataset folder contains:

* `data.yaml` and `images/` and `labels/` for train, val and test (an empty label file marks a background image);
* `manifest.csv`, with per-image counts of boxes added, removed and painted out;
* `objects.csv` (the merged RFT objects) and `folds.csv`;
* `reviewed_candidates.csv` (every review item with its decision; corrected datasets only).

---

## 5. Setup

| Requirement | Version used |
|---|---|
| OS | Linux, or Windows with WSL2 (developed on WSL2) |
| GPU | NVIDIA with ≥ 8 GB memory (developed on an RTX 3070 8 GB), driver with CUDA 13.2 support |
| RAM | 16 GB |
| Python | 3.14 (pinned in `.python-version`), managed with [uv](https://docs.astral.sh/uv/) |
| Disk | about 3 GB for data, weights and runs (each YOLO26x checkpoint is about 120 MB) |

```bash
cd ImageProcessing
uv sync                                    # creates .venv with torch 2.15.0 (CUDA 13.2), ultralytics 8.4.220, OpenCV, …
.venv/bin/python -c "from imageprocessing.gpu import fix_wsl_cuda; fix_wsl_cuda(); import torch; \
print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# expected: True NVIDIA GeForce RTX 3070
```

Open the notebooks in VS Code (Jupyter extension, with `.venv` as the kernel) or with
`uv run --with jupyterlab jupyter lab`. Run all scripts from the project folder as `.venv/bin/python <script>`.

---

## 6. Reproducing the best model step by step

| Step | What | How | Output | Time (RTX 3070) | GPU |
|---|---|---|---|---|---|
| 1 | Explore the raw data | `01_data_exploration.ipynb` | `figures/exploration/` | ~1 min | – |
| 2 | Build the datasets (applies `annotations/`) | `02_dataset_preparation.ipynb` | `datasets/rft_trash*` | ~2 min | – |
| 3 | Label audit (**already done**; optional further round) | `annotate.py` + review + step 2 | `annotations/roundN_*` | ~1.5 h + review | ✔ |
| 4 | Smoke tests (optional) | `--smoke` commands | deleted afterwards | minutes | ✔ |
| 5 | **Cross-validation (the 5 fold models)** | `crossval.py --model yolo26x.pt --name cv_yolo26x_coco` | `runs/cv_yolo26x_coco/fold0..4/` | ~5.5 h | ✔ |
| 6 | Compare with a second checkpoint (optional) | `crossval.py --compare …` | printed | seconds | – |
| 7 | **Final model, ensemble and one-time test** | `crossval.py --final cv_yolo26x_coco` | `runs/cv_yolo26x_coco/final/` | ~1.5 h | ✔ |
| 8 | Analyse the results | `03_results.ipynb` | `figures/results/` | ~1 min | – |
| 9 | Predict new images | `prediction.ipynb` | `figures/prediction/` | ~1 min | ✔ |

Notes for all steps:

* Run GPU steps **one at a time**, with no other heavy job on the GPU (this includes a notebook kernel that still
  holds a model).
* Every script checks its inputs and stops with a clear message if a previous step is missing.
* Long jobs can be interrupted and restarted with the same command. Finished folds are skipped, and an interrupted
  fold continues from its last epoch.

### Step 1: Explore the raw data

Open `01_data_exploration.ipynb` and choose **Run All**. It downloads the dataset from Kaggle (about 160 MB, no
account needed) into `datasets/rft_raw/` and examines the following:

* the classes and what they really contain;
* object sizes, shapes and positions;
* image quality;
* duplicate copies and split leakage;
* label agreement between copies;
* missing and ambiguous labels.

Its conclusions are the problems listed in [section 1](#1-what-was-done-to-improve-accuracy).

### Step 2: Build the datasets

Open `02_dataset_preparation.ipynb` and choose **Run All**. The notebook does the following, in order:

1. checks every image and box;
2. finds the copies of each frame and merges their labels;
3. paints out the ambiguous objects;
4. splits the frames by scene and assigns the 5 folds;
5. applies the Canny enhancement;
6. applies **every reviewed decision in `annotations/`**;
7. exports four datasets (Canny or original pixels × corrected or original labels).

**Check:** the verification section at the end must pass. It confirms that:

* every image is readable and labelled;
* the labels are identical in both pixel variants;
* the corrections were applied exactly as reviewed;
* no scene appears in two splits or two folds.

### Step 3: Label audit (already done; optional further round)

Round 1 is complete: its 856 decisions are in `annotations/round1_review.txt` and step 2 applies them. Its helper
models and review sheets are archived in `old/datasets/_label_helpers/round1/`. To check the state of the review,
or to run another round on the corrected labels:

```bash
.venv/bin/python annotate.py status                 # decisions per round, split and kind
.venv/bin/python annotate.py propose --round 2      # GPU, ~1.5 h: 5 helpers, out-of-fold predictions, review sheets
.venv/bin/python annotate.py sheets --round 2       # redraw the review sheets only
```

Each new round takes three steps:

1. **Review the sheets** in `datasets/_label_helpers/round2/review/`. Each tile shows a crop with its
   surroundings: the item in yellow, the image's other boxes in green, and the caption
   `id flags class>model-class conf`.
2. **Write the decisions** into `annotations/round2_review.txt`, one `<id> <decision>` line per item:
   * missing objects (`missing_*.jpg`): `accept`, `relabel:<class>`, `reject` or `ignore`;
   * existing boxes (`audit_*.jpg`): `keep`, `relabel:<class>`, `reject` or `ignore`.
3. **Run step 2 again.** It applies all rounds.

After the datasets change, steps 5 and 7 must be repeated with a new run name.

### Step 4: Smoke tests (optional)

These commands take a few minutes each and check that everything runs. Delete their `*_smoke` output afterwards.

```bash
.venv/bin/python train.py --smoke --clean                              # 1 epoch on 10 % + full evaluation
.venv/bin/python crossval.py --model yolo26l.pt --name cvtest --smoke  # 2 folds × 1 epoch
.venv/bin/python crossval.py --final cvtest_smoke --smoke              # final model + test pipeline
```

### Step 5: Cross-validation, the 5 fold models

```bash
.venv/bin/python crossval.py --model yolo26x.pt --name cv_yolo26x_coco
```

The script processes each of the 5 folds in turn:

1. It builds a hard-linked dataset in `datasets/_cv/`, with the other 4 folds as train and this fold as val.
2. It trains YOLO26x for up to 120 epochs (patience 40) **in its own process**, so all GPU memory is freed
   between folds.
3. It evaluates `best.pt` on the fold in the three inference modes (NMS, NMS-free, TTA).

Each fold takes about 66 minutes (about 33 s per epoch). The test split is not touched.

Output in `runs/cv_yolo26x_coco/`:

* `fold0` … `fold4`: one training run each. Their `weights/best.pt` files **are the five models of the ensemble**.
* `cv_folds.csv`: every fold in every inference mode.
* `cv_summary.json`: mean ± std, the chosen inference mode and the median best epoch.

**Check:** `cv_summary.json` should show `"folds_done": [0, 1, 2, 3, 4]`. The result of this project was
mAP50 0.871 ± 0.026, mode `tta`, median best epoch 101.

### Step 6: Compare with a second checkpoint (optional)

To test whether another pretrained checkpoint is better, cross-validate it on the same folds and compare the two
runs fold by fold:

```bash
.venv/bin/python crossval.py --model yolo26x-objv1-150.pt --name cv_yolo26x_o365   # Objects365-pretrained, ~5.5 h
.venv/bin/python crossval.py --compare cv_yolo26x_coco cv_yolo26x_o365
```

A mean difference smaller than the standard deviation of the per-fold differences counts as a tie, and then the
COCO run is kept. This comparison was not run for the results above. The best model is the COCO run.

### Step 7: Final model, ensemble and the one-time test

```bash
.venv/bin/python crossval.py --final cv_yolo26x_coco
```

1. **Final model.** One model is trained on **all 859 train + val frames** for the CV median best epoch (101). It
   has no validation and no early stopping, because no frame is held out. Output:
   `runs/cv_yolo26x_coco/final/weights/last.pt` (about 63 min).
2. **One-time test** (`runs/cv_yolo26x_coco/final/test/`). It evaluates:
   * the **5-fold ensemble** (the `best.pt` of each fold, fused with WBF);
   * the final single model.

   Both are scored on the corrected and on the original test labels, and also on the test images turned by 90°.
   The final model is also scored on its own training frames, to measure memorisation. The models also predict
   the images in `examples/`. The output files are:
   * `test_results.csv` and `per_class_test.csv`;
   * `predictions_<model>.csv`;
   * `summary.json`;
   * `external/`, with the predictions on the example images.

Run this step **only once**, after the cross-validation is final. A choice made after looking at the test set
would make the test score optimistic.

### Step 8: Analyse the results

Open `03_results.ipynb` and choose **Run All**. It reads `runs/` only and needs no GPU. It shows:

* the training curves and the overfitting check of every fold;
* the CV table;
* the test table, AP per class and the precision-recall curves;
* the confusion matrix and the predictions next to the ground truth;
* the error analysis (correct, wrong class, false alarm, missed) and the worst test images.

### Step 9: Predict new images

Open `prediction.ipynb`, list the images or folders in `IMAGES`, and choose **Run All**. The notebook:

* loads the same 5-fold ensemble as `03_results.ipynb`;
* processes each image exactly like the test images (Canny enhancement, TTA, WBF);
* shows the detections for every image. If the image has a label file, the ground truth is shown next to them and
  every detection is marked correct, wrong class or false alarm, with missed objects marked too.

Set `MODEL = "final model"` to use the faster single model instead.

---

## 7. Running and monitoring long jobs

Run GPU jobs in a terminal session that survives a closed window, and save their output:

```bash
tmux new -s rft                                       # start a session (reattach later: tmux attach -t rft)
mkdir -p logs
.venv/bin/python crossval.py --model yolo26x.pt --name cv_yolo26x_coco 2>&1 | tee logs/cv_yolo26x_coco.log
# Ctrl-b then d detaches; from another terminal: tail -f logs/cv_yolo26x_coco.log
```

**The epoch line.** One line is printed per epoch:

```
[epoch  57/120] val mAP50 0.8412 (5-ep mean 0.8350) mAP50-95 0.5620 | cls loss train 0.520 val 0.880 | best.pt: epoch 51 (6/40) | 33 s/epoch, ETA 35 min | GPU peak 7.1/8.6 GB | RAM free 6.2 GB
```

It reads as follows:

* `val mAP50` is this epoch's score, and the 5-epoch mean in brackets is the `best.pt` score; then `mAP50-95`.
* `cls loss` is shown on train (augmented images) and on val.
* `best.pt: epoch 51 (6/40)` means `best.pt` comes from epoch 51, and 6 of the 40 patience epochs have passed
  since.
* The time per epoch and the remaining time follow.
* **GPU peak** is the peak GPU memory. If it reads `FULL`, the 8 GB card spills into shared memory and becomes
  very slow.
* **RAM free** is the free system memory.

The final model (step 7) has no validation, so its line shows the training losses instead.

**`results.csv`** (one row per epoch in every run folder):

| Column | Meaning |
|---|---|
| `train/box_loss`, `train/cls_loss`, `train/l1_loss` | Training losses (on augmented images) |
| `metrics/precision(B)`, `metrics/recall(B)`, `metrics/mAP50(B)`, `metrics/mAP50-95(B)` | Validation metrics |
| `val/*_loss` | Validation losses |
| `select/score` | The 5-epoch mean that chooses `best.pt` |
| `lr/pg*` | The learning rates |

**Other files in a run folder:**

| File | Contents |
|---|---|
| `args.yaml` | All Ultralytics settings |
| `run_config.json` | This project's settings |
| `weights/best.pt`, `weights/last.pt` | The saved models |
| `results.png` | The training curves |
| `train_batch*.jpg` | Augmented training batches: what the model really sees |
| `val_batch*_labels.jpg`, `val_batch*_pred.jpg` | Labels next to predictions |
| `BoxPR_curve.png`, `BoxF1_curve.png` | Precision-recall and F1 curves |
| `confusion_matrix*.png` | Confusion matrices |
| `fold_eval.json` | CV folds only: the fold's scores in the three inference modes |

---

## 8. Using the best model in your own code

The models were trained on Canny-enhanced images, so new images must be enhanced the same way. The ensemble
predicts with each fold model and fuses the boxes:

```python
from imageprocessing.gpu import fix_wsl_cuda
fix_wsl_cuda()                                    # WSL only; before torch / ultralytics are imported

from pathlib import Path
import cv2
from imageprocessing import TRASH_CLASSES, ensemble
from imageprocessing.canny import canny_enhance

cv2.imwrite("river_canny.png", canny_enhance(cv2.imread("river.jpg")))      # same preprocessing as in training
folds = sorted(Path("runs/cv_yolo26x_coco").glob("fold*/weights/best.pt"))  # the 5 models of the ensemble
parts = [ensemble.predict(w, ["river_canny.png"], conf=0.001, imgsz=640, augment=True) for w in folds]  # TTA
boxes = ensemble.fuse_predictions(parts)                                    # weighted boxes fusion
for r in boxes[boxes.conf >= 0.25].itertuples():
    print(f"{TRASH_CLASSES[r.cls]:16s} {r.conf:.2f} {[round(v) for v in (r.x1, r.y1, r.x2, r.y2)]}")
```

For the single final model, use `ultralytics.YOLO("runs/cv_yolo26x_coco/final/weights/last.pt")` and call
`model.predict(canny_enhance(img), imgsz=640, conf=0.25, augment=True)`. Pass image lists to `model.predict` in
small chunks (see [Troubleshooting](#10-troubleshooting)).

---

## 9. Limitations

* **The corrected labels are model-assisted.** Missing objects were *proposed* by models and *decided* by eye, so
  trash that no model proposed stays unlabelled. Both label sets are reported for this reason (section 2.4).
* **Small dataset and rare classes.** There are 148 test frames. `ball` has 3 test objects, and `plastic-garbage`
  has 19. Per-class scores of rare classes are noisy.
* **Domain.** All frames come from the RFT cameras. The external images in `examples/` (other cameras, close-ups,
  stock photos) are harder, and their results are an illustration, not a measurement.
* **Training length.** Fold 0 reached its best score at its last epoch (120), so a longer schedule might add a
  little accuracy.
* **Reproducibility.** The dataset build is deterministic. GPU training is not bit-exact (`deterministic=False`
  for speed), so differences below about 0.01–0.02 mAP50 between two runs are noise.

---

## 10. Troubleshooting

| Problem | Fix |
|---|---|
| `free(): invalid pointer` when torch starts (WSL) | NVIDIA driver packages inside WSL shadow the Windows driver's PTX JIT library. `imageprocessing.gpu.fix_wsl_cuda()`, which every script calls, preloads the correct one. Call it first in your own code |
| Training stalls, RAM is full, many `python` processes | Data-loader workers started with `forkserver` (the Python 3.14 default) each hold about 370 MB. The scripts switch to `fork` (`training.use_fork_workers`); keep `--workers 4` |
| CUDA out of memory during prediction | Never pass a long list of images to `model.predict()` at once: Ultralytics stacks the whole list into one batch. Use `imageprocessing.ensemble.predict`, which feeds chunks of 8 |
| Epochs suddenly become very slow | GPU memory spilled into shared memory (`FULL` in the epoch line). Lower `--batch` (for example to 4) and close other GPU users, such as notebook kernels |
| CUDA out of memory in training | Use `--batch 4`, or the smaller model `--model yolo26l.pt` |
| `folds.csv not found` / `run 02_dataset_preparation.ipynb first` | Run notebook 02 (step 2) |
| `annotate.py` reports boxes that differ from the applied reviews | The datasets do not contain the latest decisions. Run notebook 02 again |
| `03_results.ipynb` or `prediction.ipynb` says "not yet" / "no tested model" | Run steps 5 and 7 first |
| The Kaggle download fails | Download the zip from the Kaggle page and extract it so that `datasets/rft_raw/datasets/RFT/images/` and `.../xml/` exist |
