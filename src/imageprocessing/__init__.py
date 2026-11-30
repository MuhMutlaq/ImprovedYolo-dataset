"""Floating-trash detection on the RFT (River Floating Trash) dataset.

Modules
-------
rft         : download the RFT dataset from Kaggle, load the raw Pascal-VOC data, find flipped / rotated copies, merge
              their labels, split by scene, export in YOLO format
canny       : Canny edge-guided image enhancement (the image-processing step)
annotation  : completing the missing annotations (out-of-fold proposals, review sheets, reviewed decisions)
training    : training configuration and the custom Ultralytics trainer (orientation augmentation, best.pt rule)
evaluation  : evaluation of a trained run on train / val / test, robustness and external images
viz         : drawing helpers for the notebooks
gpu         : WSL-only CUDA workaround (must run before torch is imported)
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASETS_DIR = PROJECT_ROOT / "datasets"
ANNOTATIONS_DIR = PROJECT_ROOT / "annotations"          # reviewed label completions (in git)
RUNS_DIR = PROJECT_ROOT / "runs"
WEIGHTS_DIR = PROJECT_ROOT / "weights"                  # pretrained checkpoints (downloaded automatically)
FIGURES_DIR = PROJECT_ROOT / "figures"
EXAMPLES_DIR = PROJECT_ROOT / "examples"                # external images: never used for training or model choice

KAGGLE_DATASET = "zhiaun/river-floating-trash-datasets"  # https://www.kaggle.com/datasets/zhiaun/river-floating-trash-datasets
DOWNLOAD_DIR = DATASETS_DIR / "rft_raw"                  # the Kaggle archive is extracted here
RAW_DIR = DOWNLOAD_DIR / "datasets" / "RFT"               # images/{train,val,test}/*.jpg + xml/*.xml inside the archive

CLASSES = ["bottle", "grass", "branch", "milk-box", "plastic-bag", "plastic-garbage", "ball", "leaf"]  # raw RFT classes
TRASH_CLASSES = ["bottle", "milk-box", "plastic-bag", "plastic-garbage", "ball"]  # the model's classes (man-made)
SPLITS = ("train", "val", "test")


def dataset_dir(variant: str = "canny", labels: str = "completed") -> Path:
    """Folder of one exported dataset.

    variant : "canny" (Canny edge-enhanced images, default) or "plain" (original pixels)
    labels  : "completed" (original + reviewed missing boxes, default) or "original" (the RFT labels merged over the
              copies of each frame, without the completion)
    """
    if variant not in ("canny", "plain") or labels not in ("completed", "original"):
        raise ValueError(f"unknown dataset variant={variant!r} labels={labels!r}")
    return DATASETS_DIR / ("rft_trash" + ("_canny" if variant == "canny" else "") +
                           ("_original" if labels == "original" else ""))
