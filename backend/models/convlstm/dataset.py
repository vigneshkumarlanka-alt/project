"""
PyTorch Dataset Loader — Phase 3C Stage 3 (International / Australia)
======================================================================

Loads the Australia NPZ sequences produced by Phase 3C Stage 2.

File layout
-----------
data/datasets/international/v1/
  train_L3.npz    → X: (N, L, H, W) uint8,  y: (N, H, W) uint8
  train_L5.npz
  val_L3.npz
  val_L5.npz
  test_L3.npz
  test_L5.npz

Tensor format
-------------
The ConvLSTM expects   [B, T, C, H, W]  with C=1.
The NPZ files contain  [N, T, H, W]     (no channel dimension).

This loader adds the channel dimension explicitly:
  X_npz [N, T, H, W]  →  X_tensor [N, T, 1, H, W]  (float32)
  y_npz [N, H, W]     →  y_tensor [N, 1, H, W]      (float32)

The target y is [N, 1, H, W] to match the model output [B, 1, H, W]
used with BCEWithLogitsLoss(reduction='mean').

Example
-------
>>> from models.convlstm.dataset import AustraliaFireDataset, make_dataloaders
>>> train_ds = AustraliaFireDataset('data/datasets/international/v1/train_L3.npz')
>>> X, y = train_ds[0]
>>> print(X.shape)   # torch.Size([3, 1, 128, 128])
>>> print(y.shape)   # torch.Size([1, 128, 128])
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger("firesight.models.convlstm.dataset")


class AustraliaFireDataset(Dataset):
    """
    PyTorch Dataset wrapping a single Australia NPZ sequence file.

    Parameters
    ----------
    npz_path:   Path to the .npz file (e.g. train_L3.npz).
    usable_only: If True (default), load only usable sequences
                 (sequences where at least one input frame has fire).
                 The full NPZ always contains all sequences; this flag
                 relies on the saved padding_mask or simply returns all.
                 NOTE: The Stage 2 NPZ stores ALL sequences (usable and
                 non-usable) together in a single array. The metadata JSON
                 has the is_usable flag per sequence. For simplicity and
                 to avoid a metadata dependency, this loader uses ALL
                 sequences and relies on pos_weight in the loss function
                 to handle class imbalance. Pass usable_only=False
                 (the only option here) unless you filter externally.
    """

    def __init__(self, npz_path: Path) -> None:
        npz_path = Path(npz_path)
        if not npz_path.exists():
            raise FileNotFoundError(f"NPZ file not found: {npz_path}")

        with np.load(npz_path, allow_pickle=False) as data:
            # X: [N, T, H, W]  uint8 (0 or 1)
            # y: [N, H, W]     uint8 (0 or 1)
            self._X = data["X"].astype(np.float32)  # keep on CPU as numpy
            self._y = data["y"].astype(np.float32)

        n, t, h, w = self._X.shape
        logger.info(
            f"Loaded {npz_path.name}: N={n}, T={t}, H={h}, W={w} "
            f"| fire cells={int(self._y.sum())} / {self._y.size}"
        )

    def __len__(self) -> int:
        return len(self._X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        X: float32 tensor [T, 1, H, W]  — input sequence (channel dim added)
        y: float32 tensor [1, H, W]     — next-day binary fire mask (channel dim added)
        """
        X_np = self._X[idx]   # [T, H, W]
        y_np = self._y[idx]   # [H, W]

        # Add channel dimension
        X = torch.from_numpy(X_np).unsqueeze(1)   # [T, 1, H, W]
        y = torch.from_numpy(y_np).unsqueeze(0)   # [1, H, W]

        return X, y

    @property
    def seq_len(self) -> int:
        return self._X.shape[1]

    @property
    def spatial_shape(self) -> Tuple[int, int]:
        return self._X.shape[2], self._X.shape[3]

    @property
    def n_fire_cells(self) -> int:
        return int(self._y.sum())

    @property
    def n_total_cells(self) -> int:
        return self._y.size

    @property
    def pos_ratio(self) -> float:
        return self.n_fire_cells / max(1, self.n_total_cells)


def compute_pos_weight(dataset: AustraliaFireDataset, cap: float = 200.0) -> torch.Tensor:
    """
    Compute the positive-class weight for BCEWithLogitsLoss.

    The raw imbalance ratio (neg/pos) for Australia data is extremely high
    (~19,000 for train_L3) because spatial patches are mostly background.
    An uncapped weight causes gradient instability and mode collapse.

    Strategy: compute raw neg/pos ratio, then cap at `cap`.
    This is justified by the fact that training with extreme weights
    causes the model to predict fire everywhere (trivial solution).
    A cap of 200 gives fire cells ~200× the gradient signal of background
    cells while remaining numerically stable.

    The cap value is recorded in the experiment configuration for reproducibility.

    Parameters
    ----------
    dataset:  AustraliaFireDataset from which to compute the ratio.
    cap:      Maximum allowed weight (default 200).

    Returns
    -------
    pos_weight: scalar torch.Tensor
    """
    n_pos = dataset.n_fire_cells
    n_neg = dataset.n_total_cells - n_pos
    raw_weight = n_neg / max(1, n_pos)
    capped_weight = min(raw_weight, cap)

    logger.info(
        f"Class imbalance: n_pos={n_pos}, n_neg={n_neg}, "
        f"raw_weight={raw_weight:.1f}, capped_weight={capped_weight:.1f} (cap={cap})"
    )
    return torch.tensor([capped_weight], dtype=torch.float32)


def make_dataloaders(
    data_dir: Path,
    seq_len: int,
    batch_size: int = 16,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> Dict[str, DataLoader]:
    """
    Convenience factory: create train/val/test DataLoaders for a given sequence length.

    Parameters
    ----------
    data_dir:    Path to data/datasets/international/v1/
    seq_len:     Sequence length (3 or 5)
    batch_size:  Batch size (default 16 — conservative for 128×128 spatial patches on CPU)
    num_workers: DataLoader workers (0 = main process)
    pin_memory:  Pin memory for GPU transfer (False for CPU-only)

    Returns
    -------
    Dict with keys 'train', 'val', 'test', each a DataLoader.
    Also stores 'train_dataset' for pos_weight computation.
    """
    data_dir = Path(data_dir)

    splits = ["train", "val", "test"]
    loaders: Dict[str, DataLoader] = {}

    for split in splits:
        npz_path = data_dir / f"{split}_L{seq_len}.npz"
        ds = AustraliaFireDataset(npz_path)
        shuffle = (split == "train")
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
        )
        loaders[f"{split}_dataset"] = ds   # type: ignore[assignment]

    return loaders
