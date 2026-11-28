"""
Persistence Baseline.

Prediction at t+1 = observed fire state at t.
Requires no training.
"""
import numpy as np


class PersistenceModel:
    """
    Simple persistence baseline.
    Predicts the last observed state as the target state.
    """
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict probabilities.
        
        Args:
            X: Input array of shape (N, L, H, W)
            
        Returns:
            y_pred: Output array of shape (N, H, W)
        """
        if len(X) == 0:
            return np.array([])
            
        # The probability of fire at t+1 is exactly the observed state at t (the last step L-1)
        # Since X is binary, the "probabilities" are just 0.0 or 1.0
        return X[:, -1, :, :].astype(np.float32)
        
    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        Predict binary labels.
        """
        probs = self.predict_proba(X)
        return (probs >= threshold).astype(np.uint8)
