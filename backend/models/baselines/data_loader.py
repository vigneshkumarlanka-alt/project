"""
Data loader for Phase 3A numpy sequence files.
"""
import json
import logging
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

logger = logging.getLogger("firesight.models.baselines.data_loader")


class DatasetLoader:
    """Loads dataset sequences for a specific configuration."""
    
    def __init__(self, data_dir: Path, version: str = "v1"):
        self.data_dir = data_dir
        self.dataset_dir = self.data_dir / "datasets" / version
        
        if not self.dataset_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {self.dataset_dir}")
            
    def load_region_split(self, region: str, split: str, seq_len: int) -> Tuple[np.ndarray, np.ndarray, list]:
        """
        Load sequences for a region, split, and sequence length.
        
        Returns:
            X: Input array (N, L, H, W)
            y: Target array (N, H, W)
            meta: List of metadata dicts
        """
        dir_path = self.dataset_dir / region / split
        npz_path = dir_path / f"sequences_L{seq_len}.npz"
        meta_path = dir_path / f"sequences_L{seq_len}_meta.json"
        
        if not npz_path.exists() or not meta_path.exists():
            logger.warning(f"Files not found for {region}/{split} L={seq_len}: {npz_path}")
            return np.array([]), np.array([]), []
            
        with np.load(npz_path) as data:
            X = data["X"]
            y = data["y"]
            
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
            
        return X, y, meta
        
    def load_all_regions(self, split: str, seq_len: int, regions: list[str]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load and concatenate sequences from multiple regions for a given split.
        Useful for training a global non-spatial model like Random Forest.
        
        Note: Regions have different H,W dimensions. To pool them for a pixel-wise
        model, we need to flatten the spatial dimensions after loading.
        
        Returns:
            X_flat: (TotalPixels, L)
            y_flat: (TotalPixels,)
        """
        X_all = []
        y_all = []
        
        for region in regions:
            X, y, _ = self.load_region_split(region, split, seq_len)
            if len(X) == 0:
                continue
                
            # X is (N, L, H, W) -> we want (N*H*W, L)
            # 1. Transpose to (N, H, W, L)
            X_transposed = np.transpose(X, (0, 2, 3, 1))
            # 2. Reshape
            X_flat = X_transposed.reshape(-1, seq_len)
            
            # y is (N, H, W) -> we want (N*H*W,)
            y_flat = y.reshape(-1)
            
            X_all.append(X_flat)
            y_all.append(y_flat)
            
        if not X_all:
            return np.array([]), np.array([])
            
        return np.concatenate(X_all, axis=0), np.concatenate(y_all, axis=0)
