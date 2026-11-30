"""Training configuration and the custom Ultralytics trainer.

Everything that defines a training run is one `TrainConfig`. Its defaults are the final recipe; `PRESETS` holds the
variants (the helper models of the label completion). The resolved configuration is saved as run_config.json in the
run folder, so a run documents itself and an interrupted run resumes with the same settings.

Measures against overfitting, i.e. for generalisation to new rivers, cameras and object orientations (README §5.1):
* completed labels: every visible trash object is a positive example (annotation.py), so the model is not taught
  to ignore unboxed trash;
* a COCO-pretrained model (YOLO26x by default) fine-tuned end to end with AdamW + decoupled weight decay 0.05, a cosine
  learning-rate schedule and an exponential moving average of the weights (Ultralytics' EMA);
* strong on-the-fly augmentation, new for every epoch: mosaic (switched off for the last epochs), mixup, random
  scale / translation, colour jitter and all 8 orientations (left-right flip, up-down flip and RandomTranspose);
* best.pt = the epoch with the highest 5-epoch mean validation mAP50 (robust to the epoch-to-epoch noise of the small
  val split), with early stopping on the same score;
* the train mAP50 on the clean training images and the train - val gap are measured every epoch and logged.
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import pandas as pd

from . import WEIGHTS_DIR

RUN_CONFIG = "run_config.json"  # in the run folder


# ----------------------------------------------------------------------------------------------- configuration
def _f(default, help):  # noqa: A002 - dataclass field with a help text (used for the command line)
    return field(default=default, metadata={"help": help})


@dataclass
class TrainConfig:
    # data
    variant: str = _f("canny", "canny = Canny edge-enhanced images, plain = original pixels")
    labels: str = _f("completed", "completed = original + reviewed missing boxes, original = without the completion")
    data: str = _f("", "explicit data.yaml (overrides --variant / --labels)")
    # model
    model: str = _f("yolo26x.pt", "COCO-pretrained checkpoint: yolo26{n,s,m,l,x}.pt (x = largest, most accurate)")
    imgsz: int = _f(640, "training / inference size (the 416 px images are upscaled: more pixels for small objects)")
    # schedule and optimiser
    epochs: int = _f(150, "maximum number of epochs")
    patience: int = _f(50, "early stopping: epochs without a better best.pt score")
    batch: int = _f(0, "0 = auto from the GPU memory (8 GB: 8 for n-l, 6 for x); gradients are accumulated to 64")
    optimizer: str = _f("AdamW", "AdamW (decoupled weight decay); 'auto' = Ultralytics' choice")
    lr0: float = _f(0.001, "initial learning rate")
    lrf: float = _f(0.01, "final learning rate = lr0 * lrf (cosine decay)")
    weight_decay: float = _f(0.05, "AdamW weight decay (0.0005, the SGD default, is practically no decay for AdamW)")
    warmup_epochs: float = _f(3.0, "linear warm-up epochs")
    freeze: int = _f(0, "freeze the first N layers (0 = train everything, 10 = keep the COCO backbone fixed)")
    cls_pw: float = _f(0.0, "class weights (1 / train boxes per class) ** cls_pw for the rare classes; 0 = off")
    # augmentation (on the fly, new every epoch)
    mosaic: float = _f(1.0, "mosaic probability")
    close_mosaic: int = _f(15, "last N epochs without mosaic (fine-tuning on whole, undistorted images)")
    mixup: float = _f(0.15, "mixup probability")
    scale: float = _f(0.7, "random resize +- scale (objects x0.3 .. x1.7)")
    translate: float = _f(0.1, "random translation (fraction of the image)")
    fliplr: float = _f(0.5, "left-right flip probability")
    flipud: float = _f(0.5, "up-down flip probability (floating trash has no natural 'up')")
    transpose: float = _f(0.5, "probability of mirroring at the diagonal (90-degree turns, see RandomTranspose)")
    hsv_h: float = _f(0.015, "hue jitter")
    hsv_s: float = _f(0.7, "saturation jitter")
    hsv_v: float = _f(0.4, "brightness jitter")
    # model selection and logging
    smooth: int = _f(5, "best.pt = highest mean val mAP50 over this many consecutive epochs (1 = single best epoch)")
    train_eval: bool = _f(True, "measure the train mAP50 on the clean training images every epoch (train - val gap)")
    val: bool = _f(True, "validate every epoch; off = only after the last epoch (final model trained on train+val, "
                         "fixed number of epochs)")
    # system
    seed: int = _f(42, "random seed")
    cache: str = _f("ram", "cache decoded images: ram, disk or none")
    workers: int = _f(4, "data-loader processes of the training loader (Ultralytics' val loaders use twice as many)")
    device: str = _f("0", "GPU index, or 'cpu' (slow, tests only)")
    fraction: float = _f(1.0, "share of the training images to use (smoke test)")

    def to_json(self):
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def ultralytics_args(self):
        """The keyword arguments for YOLO.train() (everything except data / project / name)."""
        return dict(
            epochs=self.epochs, patience=self.patience, imgsz=self.imgsz, batch=self.batch,
            optimizer=self.optimizer, lr0=self.lr0, lrf=self.lrf, weight_decay=self.weight_decay,
            warmup_epochs=self.warmup_epochs, cos_lr=True, freeze=self.freeze or None, cls_pw=self.cls_pw,
            mosaic=self.mosaic, close_mosaic=self.close_mosaic, mixup=self.mixup, scale=self.scale,
            translate=self.translate, fliplr=self.fliplr, flipud=self.flipud, degrees=0.0,
            hsv_h=self.hsv_h, hsv_s=self.hsv_s, hsv_v=self.hsv_v,
            val=self.val, seed=self.seed, deterministic=False, amp=True,
            cache=False if self.cache == "none" else self.cache,
            workers=self.workers, device=self.device, fraction=self.fraction, plots=True, exist_ok=True,
        )


PRESETS = {
    "final": {},  # the TrainConfig defaults (one run on the train / val split)
    # helper models of the label audit (annotate.py): smaller and shorter, no per-epoch train evaluation
    "helper": {"model": "yolo26l.pt", "epochs": 60, "patience": 60, "close_mosaic": 10, "train_eval": False},
    # one cross-validation fold (crossval.py): shorter schedule, the fold's validation part chooses best.pt
    "cv": {"epochs": 120, "patience": 40, "train_eval": False},
    # the final model on all train + val images (crossval.py --final): fixed epochs from the CV, nothing held out
    "dev": {"val": False, "train_eval": False},
}


def auto_batch(model, gpu_gb):
    """Largest batch that fits comfortably: an 8 GB card spills into shared system memory (very slow) beyond it."""
    big = "x" in Path(model).stem.replace("yolo", "")
    if gpu_gb >= 20:
        return 16
    if gpu_gb >= 12:
        return 12 if big else 16
    return 6 if big else 8


def use_fork_workers():
    """Start the data-loader workers with fork (call before any data loader is built).

    Python 3.14 changed the default start method on Linux to forkserver: every worker is then a fresh Python process
    that imports torch again (about 370 MB of RAM each) and receives a pickled copy of the dataset, including the
    images cached in RAM. Ultralytics keeps its loaders' workers alive (train: `workers`, val: 2 x `workers`), so a run
    with the per-epoch train evaluation held 38 workers = 11.8 GB of a 16 GB machine and stalled. With fork the
    workers share the parent's memory (copy-on-write), as on Linux with Python <= 3.13. They never use CUDA, so
    forking after CUDA has started is safe.
    """
    import multiprocessing

    import torch.multiprocessing

    if multiprocessing.get_start_method(allow_none=True) != "fork":
        torch.multiprocessing.set_start_method("fork", force=True)


def weights_path(model):
    """A checkpoint path: an existing file as given, else weights/<name> (Ultralytics downloads it there)."""
    WEIGHTS_DIR.mkdir(exist_ok=True)
    return str(model) if Path(model).exists() else str(WEIGHTS_DIR / Path(model).name)


# ----------------------------------------------------------------------------------------------- augmentation
class RandomTranspose:
    """Mirror the image at its main diagonal (swap x and y) with probability p; the boxes are swapped exactly.

    Together with the up-down and left-right flips this produces all 8 orientations of an image (rotations by 0, 90,
    180 and 270 degrees, each with and without mirroring). Floating trash has no natural "up", but the RFT videos were
    filmed with the river flowing along the image: 51 % of the training bottles are tall and only 11 % wide, and the
    raw dataset's own copies were only mirrored / turned by 180 degrees, never by 90. Without this augmentation the
    model barely finds objects lying across the image (val turned by 90 degrees: mAP50 0.34 instead of 0.84).
    """

    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, labels):
        if random.random() >= self.p:
            return labels
        labels["img"] = np.ascontiguousarray(np.swapaxes(labels["img"], 0, 1))
        inst = labels["instances"]
        # xyxy, xywh and ltwh all swap the same way; normalised coordinates stay normalised (x / w becomes y / h)
        inst._bboxes.bboxes = np.ascontiguousarray(inst.bboxes[:, [1, 0, 3, 2]])
        if len(inst.segments):
            inst.segments = np.ascontiguousarray(inst.segments[..., ::-1])
        if inst.keypoints is not None:
            inst.keypoints[..., [0, 1]] = inst.keypoints[..., [1, 0]]
        return labels


# ----------------------------------------------------------------------------------------------- trainer
def make_trainer_class():
    """The Ultralytics trainer class (in trainer.py, imported lazily: importing this module needs no torch)."""
    from .trainer import RobustTrainer

    return RobustTrainer


def memory_status():
    """'GPU peak 5.1/8.0 GB | RAM free 7.9 GB': the peak GPU memory reserved since the last call (an 8 GB card that
    runs full spills into shared system memory under WSL, which makes training very slow) and the free system RAM."""
    import psutil
    import torch

    parts = []
    if torch.cuda.is_available():
        peak = torch.cuda.max_memory_reserved() / 1e9
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        torch.cuda.reset_peak_memory_stats()
        parts.append(f"GPU peak {peak:.1f}/{total:.1f} GB" + (" (FULL: spills into shared memory)"
                                                              if peak > 0.95 * total else ""))
    parts.append(f"RAM free {psutil.virtual_memory().available / 1e9:.1f} GB")
    return " | ".join(parts)


def epoch_logger(smooth):
    """One summary line per epoch: val mAP (single epoch and smoothed), train mAP50 on the clean training images and
    the gap, train vs val classification loss, the epoch best.pt currently comes from, time, ETA, GPU / RAM use."""
    state = {"t0": None, "first": None}

    def on_fit_epoch_end(trainer):
        ep = trainer.epoch + 1
        validated = trainer.args.val or ep >= trainer.epochs
        if state.get("last") == ep or ep > trainer.epochs or (validated and not any(k.startswith("val/")
                                                                                  for k in trainer.metrics)):
            return  # Ultralytics' final validation of best.pt fires this callback once more
        state["last"] = ep
        if state["t0"] is None:
            state["t0"], state["first"] = time.time(), ep
            per_epoch = time.time() - trainer.train_time_start
        else:
            per_epoch = (time.time() - state["t0"]) / max(ep - state["first"], 1)
        m = trainer.metrics
        tl = trainer.label_loss_items(trainer.tloss) if trainer.tloss is not None else {}
        if not validated:  # final model on train + val: nothing to validate on, show the training losses
            losses = " ".join(f"{k.split('/')[1].replace('_loss', '')} {v:.3f}" for k, v in tl.items())
            print(f"[epoch {ep:3d}/{trainer.epochs}] train losses: {losses} (no validation: every image is trained on)"
                  f" | {per_epoch:.0f} s/epoch, ETA {per_epoch * (trainer.epochs - ep) / 60:.0f} min"
                  f" | {memory_status()}", flush=True)
            return
        stop = trainer.stopper
        train = (f" | train mAP50 {m['train_eval/mAP50(B)']:.4f} gap {m['gap/mAP50']:+.4f}" if "gap/mAP50" in m
                 else "")
        print(f"[epoch {ep:3d}/{trainer.epochs}] val mAP50 {m.get('metrics/mAP50(B)', 0):.4f} "
              f"({smooth}-ep mean {m.get('select/score', 0):.4f}) mAP50-95 {m.get('metrics/mAP50-95(B)', 0):.4f}{train}"
              f" | cls loss train {tl.get('train/cls_loss', 0):.3f} val {m.get('val/cls_loss', 0):.3f}"
              f" | best.pt: epoch {stop.best_epoch} ({ep - stop.best_epoch}/{stop.patience})"
              f" | {per_epoch:.0f} s/epoch, ETA {per_epoch * (trainer.epochs - ep) / 60:.0f} min"
              f" | {memory_status()}", flush=True)

    return on_fit_epoch_end


# ----------------------------------------------------------------------------------------------- run
def run_state(run_dir):
    """new | resume | finished"""
    import torch

    last = Path(run_dir) / "weights" / "last.pt"
    if not last.exists():
        return "new"
    ckpt = torch.load(last, map_location="cpu", weights_only=False)
    return "finished" if ckpt.get("optimizer") is None or ckpt.get("epoch", -1) == -1 else "resume"


def train(cfg: TrainConfig, data_yaml, run_dir):
    """Train (or resume) one run. Returns the run folder."""
    from ultralytics import YOLO

    run_dir = Path(run_dir)
    state = run_state(run_dir)
    if state == "finished":
        print(f"Run already finished: {run_dir} (give a new --name to train again with other settings)")
        return run_dir
    cfg_file = run_dir / RUN_CONFIG
    if state == "resume" and cfg_file.exists():
        saved = TrainConfig.from_dict(json.loads(cfg_file.read_text()))
        if saved != cfg:
            print(f"Note: resuming with the settings the run was started with ({cfg_file})")
        cfg = saved
    Trainer = make_trainer_class()
    Trainer.smooth, Trainer.train_eval, Trainer.transpose = cfg.smooth, cfg.train_eval, cfg.transpose
    if state == "resume":
        print(f"Resuming {run_dir / 'weights' / 'last.pt'}")
        model = YOLO(str(run_dir / "weights" / "last.pt"))
        model.add_callback("on_fit_epoch_end", epoch_logger(cfg.smooth))
        model.train(resume=True, trainer=Trainer, data=str(data_yaml), workers=cfg.workers,
                    cache=False if cfg.cache == "none" else cfg.cache, batch=cfg.batch)
        return run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text(cfg.to_json())
    print(f"Training {cfg.model} on {data_yaml} -> {run_dir}\n{cfg.to_json()}")
    model = YOLO(weights_path(cfg.model))
    model.add_callback("on_fit_epoch_end", epoch_logger(cfg.smooth))
    model.train(trainer=Trainer, data=str(data_yaml), project=str(run_dir.parent), name=run_dir.name,
                **cfg.ultralytics_args())
    return run_dir


def best_epoch_info(run_dir):
    """The epoch best.pt comes from and the numbers at that epoch (from results.csv)."""
    hist = pd.read_csv(Path(run_dir) / "results.csv")
    hist.columns = [c.strip() for c in hist.columns]
    i = hist["select/score"].idxmax()  # first one on a tie, like the trainer
    info = {"epoch": int(hist.loc[i, "epoch"]), "epochs_trained": int(hist.epoch.max()),
            "score": float(hist.loc[i, "select/score"]), "val mAP50": float(hist.loc[i, "metrics/mAP50(B)"])}
    if "gap/mAP50" in hist:
        info.update({"train mAP50": float(hist.loc[i, "train_eval/mAP50(B)"]), "gap": float(hist.loc[i, "gap/mAP50"])})
    return info
