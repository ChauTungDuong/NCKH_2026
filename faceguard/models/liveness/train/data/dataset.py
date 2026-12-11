"""PyTorch dataset over ``manifest_crops.csv`` (needs torch)."""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from faceguard.models.liveness.preprocess import preprocess
from faceguard.models.liveness.train.data.augment import augment, synthetic_attack
from faceguard.models.liveness.train.data.manifest import read_manifest


class CropDataset(Dataset):
    """Items are ``(tensor (3,S,S), label float, index)``. label 1 = real, 0 = attack.

    ``synth_p``: chance that a REAL training image is replaced by a synthetic attack made from
    it (label 0). Only applied when ``train=True``.
    """

    def __init__(
        self,
        root: str | Path,
        split: str,
        size: int = 224,
        train: bool = False,
        synth_p: float = 0.0,
        seed: int = 0,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        manifest: str = "manifest_crops.csv",
        datasets: tuple[str, ...] | None = None,
    ) -> None:
        self.root, self.size, self.train, self.synth_p = Path(root), size, train, synth_p
        self.mean, self.std, self.seed = mean, std, seed
        rows = [r for r in read_manifest(self.root / manifest) if r["split"] == split]
        if datasets:
            rows = [r for r in rows if r["dataset"] in datasets]
        self.rows = rows
        self.labels = np.array([int(r["label"]) for r in rows], dtype=np.int64)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch  # different augmentation every epoch, still reproducible

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        row = self.rows[i]
        img = cv2.imread(str(self.root / row["path"]))
        if img is None:
            raise FileNotFoundError(self.root / row["path"])
        label = float(row["label"])
        if self.train:
            rng = np.random.default_rng([self.seed, self.epoch, i])
            if label == 1.0 and rng.random() < self.synth_p:
                img, _ = synthetic_attack(img, rng)
                label = 0.0
            img = augment(img, rng)
        x = preprocess([img], self.size, self.mean, self.std, "rgb")[0]
        return torch.from_numpy(x), torch.tensor(label, dtype=torch.float32), i
