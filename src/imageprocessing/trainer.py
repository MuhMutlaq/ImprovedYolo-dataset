"""The custom Ultralytics trainer (see training.py for the recipe).

Module-level classes on purpose: if the data-loader workers are started with spawn / forkserver (the Python 3.14
default; train.py switches to fork, see training.use_fork_workers), the dataset is pickled, so its class must be
importable by name.
"""
import logging
from copy import copy

import numpy as np
import pandas as pd
from ultralytics.data import build as data_build
from ultralytics.data.augment import RandomFlip
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.utils import LOGGER

from .training import RandomTranspose


class OrientationDataset(YOLODataset):
    """YOLODataset whose training augmentation also contains RandomTranspose (inserted before the flips)."""

    transpose = 0.0

    def build_transforms(self, hyp=None):
        transforms = super().build_transforms(hyp)
        if self.augment and self.transpose > 0:  # also called again when mosaic is switched off (close_mosaic)
            i = next(i for i, t in enumerate(transforms.transforms) if isinstance(t, RandomFlip))
            transforms.insert(i, RandomTranspose(self.transpose))
        return transforms


class RobustTrainer(DetectionTrainer):
    """DetectionTrainer with (1) the orientation augmentation, (2) best.pt and early stopping chosen by the
    SMOOTHED val mAP50 and (3) the train mAP50 measured on the clean training images every epoch.

    (2) The val split is small and val mAP50 moves by about 0.013 from one epoch to the next, so the single best
    epoch is partly luck. The score of an epoch is the mean val mAP50 of the last `smooth` epochs: best.pt is the
    model at the end of the best stretch. On a tie the earlier epoch is kept.
    (3) The train images are evaluated exactly like the val images (no augmentation, same NMS), so the gap is
    comparable (the training losses are not: they are measured on augmented mosaics). Logged, not used for choices.
    Per-epoch values go to results.csv: select/score, train_eval/mAP50(B), train_eval/mAP50-95(B), gap/mAP50.
    """

    smooth, train_eval, transpose = 5, True, 0.0  # set from the TrainConfig before training

    def build_dataset(self, img_path, mode="train", batch=None):
        if mode != "train" or self.transpose <= 0:
            return super().build_dataset(img_path, mode, batch)
        OrientationDataset.transpose = self.transpose
        original = data_build.YOLODataset
        data_build.YOLODataset = OrientationDataset  # build_yolo_dataset() picks the class by this module name
        try:
            return super().build_dataset(img_path, mode, batch)
        finally:
            data_build.YOLODataset = original

    def validate(self):
        metrics = self.validator(self)
        if metrics is None:
            return None, None
        metrics.pop("fitness", None)
        if getattr(self, "_val_history", None) is None:  # a resumed run continues the history from results.csv
            self._val_history = []
            if self.csv.exists():
                h = pd.read_csv(self.csv)
                h.columns = [c.strip() for c in h.columns]
                self._val_history = h.loc[h.epoch <= self.epoch, "metrics/mAP50(B)"].tolist()
        self._val_history.append(metrics["metrics/mAP50(B)"])
        score = float(np.mean(self._val_history[-self.smooth:]))
        if self.best_fitness is None or score > self.best_fitness:
            self.best_fitness = score  # Ultralytics saves best.pt when fitness == best_fitness
        elif score == self.best_fitness:
            score -= 1e-9  # a tie keeps the earlier epoch
        metrics["select/score"] = score
        if self.train_eval:
            train = self._evaluate_train_images()
            metrics.update({"train_eval/mAP50(B)": train["metrics/mAP50(B)"],
                            "train_eval/mAP50-95(B)": train["metrics/mAP50-95(B)"],
                            "gap/mAP50": train["metrics/mAP50(B)"] - metrics["metrics/mAP50(B)"]})
        return metrics, score

    def save_metrics(self, metrics):
        """Write results.csv rows in one fixed column order. Ultralytics writes the values by position under the header
        of the first row, and epochs without validation (val=False) lack the select/score and train_eval columns."""
        if getattr(self, "_csv_keys", None) is None:
            if self.csv.exists():
                self._csv_keys = [k.strip() for k in self.csv.read_text().splitlines()[0].split(",")[2:]]
            else:
                extra = ["select/score"] + (["train_eval/mAP50(B)", "train_eval/mAP50-95(B)", "gap/mAP50"]
                                            if self.train_eval else [])
                keys = [k for k in metrics if not k.startswith("lr/")]
                lr = [k for k in metrics if k.startswith("lr/")]
                self._csv_keys = keys + [k for k in extra if k not in keys] + lr
        super().save_metrics({k: metrics.get(k, float("nan")) for k in self._csv_keys})

    def _evaluate_train_images(self):
        level = LOGGER.level
        LOGGER.setLevel(logging.WARNING)  # no second progress bar and results table every epoch
        try:
            if getattr(self, "_train_validator", None) is None:
                workers = self.args.workers
                self.args.workers = max(1, workers // 2)  # get_dataloader doubles the workers of val-mode loaders
                try:
                    loader = self.get_dataloader(self.data["train"], batch_size=self.batch_size * 2, rank=-1,
                                                 mode="val")
                finally:
                    self.args.workers = workers
                self._train_validator = DetectionValidator(loader, save_dir=self.save_dir, args=copy(self.args))
                self._train_validator.args.plots = False
            return self._train_validator(self)
        finally:
            LOGGER.setLevel(level)
