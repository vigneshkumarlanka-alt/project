"""
Random Forest Baseline.

A pixel-wise classical machine learning model.
Uses L days of fire history as features to predict day L+1.
"""
import logging
from typing import Optional

import numpy as np
from sklearn.ensemble import RandomForestClassifier

logger = logging.getLogger("firesight.models.baselines.random_forest")


class RandomForestBaseline:
    """
    Pixel-wise Random Forest.
    
    Treats each grid cell as an independent sample.
    Features: [x_{t-L+1}, ..., x_t]
    Target: y_t+1
    """
    
    def __init__(self, n_estimators: int = 100, max_depth: int = 8, random_state: int = 42):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            class_weight="balanced",
            n_jobs=-1,  # Use all available CPU cores
        )
        self.is_trained = False
        
    def _reshape_X(self, X: np.ndarray) -> np.ndarray:
        """
        Reshape (N, L, H, W) to (N*H*W, L).
        """
        if len(X) == 0:
            return np.array([])
        # Transpose to (N, H, W, L) then flatten
        return np.transpose(X, (0, 2, 3, 1)).reshape(-1, X.shape[1])
        
    def _reshape_y(self, y: np.ndarray) -> np.ndarray:
        """
        Reshape (N, H, W) to (N*H*W,).
        """
        if len(y) == 0:
            return np.array([])
        return y.reshape(-1)
        
    def _subsample_negatives(self, X_flat: np.ndarray, y_flat: np.ndarray, ratio: int = 10, random_state: int = 42) -> tuple:
        """
        Subsample the dominant negative class to speed up training.
        Maintains all positive examples.
        """
        pos_idx = np.where(y_flat == 1)[0]
        neg_idx = np.where(y_flat == 0)[0]
        
        n_pos = len(pos_idx)
        n_neg = len(neg_idx)
        
        if n_pos == 0:
            return X_flat, y_flat
            
        n_neg_target = min(n_neg, n_pos * ratio)
        
        np.random.seed(random_state)
        neg_idx_sampled = np.random.choice(neg_idx, size=n_neg_target, replace=False)
        
        keep_idx = np.concatenate([pos_idx, neg_idx_sampled])
        np.random.shuffle(keep_idx)
        
        return X_flat[keep_idx], y_flat[keep_idx]
        
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Train the model.
        
        Args:
            X: Can be (N, L, H, W) or already flattened (N*H*W, L)
            y: Can be (N, H, W) or already flattened (N*H*W,)
        """
        if X.ndim == 4:
            X_flat = self._reshape_X(X)
            y_flat = self._reshape_y(y)
        else:
            X_flat = X
            y_flat = y
            
        if len(X_flat) == 0:
            return
            
        logger.info(f"RF training size before subsampling: {len(y_flat)} pixels (pos: {y_flat.sum()})")
        
        # Subsample negatives for faster training, but class_weight="balanced" handles the rest
        X_train, y_train = self._subsample_negatives(X_flat, y_flat)
        
        logger.info(f"RF training size after subsampling: {len(y_train)} pixels (pos: {y_train.sum()})")
        
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
    def predict_proba(self, X: np.ndarray, original_shape: Optional[tuple] = None) -> np.ndarray:
        """
        Predict probabilities.
        
        Args:
            X: Can be (N, L, H, W) or flattened (N_samples, L)
            original_shape: (N, H, W) to reshape output if X is passed in flat
            
        Returns:
            If X was 4D, returns (N, H, W)
            If X was 2D, returns (N_samples,) unless original_shape is provided
        """
        if not self.is_trained:
            raise RuntimeError("Model is not trained yet.")
            
        was_4d = (X.ndim == 4)
        
        if was_4d:
            N, L, H, W = X.shape
            X_flat = self._reshape_X(X)
        else:
            X_flat = X
            
        if len(X_flat) == 0:
            return np.array([])
            
        # Get probabilities for class 1
        probs_flat = self.model.predict_proba(X_flat)[:, 1]
        
        if was_4d:
            # probs is (N*H*W,) -> need (N, H, W)
            return probs_flat.reshape(N, H, W)
        elif original_shape is not None:
            return probs_flat.reshape(original_shape)
        else:
            return probs_flat
            
    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Predict binary labels."""
        probs = self.predict_proba(X)
        return (probs >= threshold).astype(np.uint8)
