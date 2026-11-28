"""
Metrics for baseline evaluation.

Includes standard segmentation / binary classification metrics:
- Precision, Recall, F1
- Intersection over Union (IoU)
- ROC-AUC, PR-AUC (where applicable)

For highly imbalanced data (fire vs background), accuracy is misleading,
so we rely on F1, IoU, and PR-AUC.
"""
import logging
from typing import Dict, Union

import numpy as np
import sklearn.metrics as skm

logger = logging.getLogger("firesight.models.baselines.metrics")


def calculate_metrics(y_true: np.ndarray, y_pred_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, Union[float, str]]:
    """
    Calculate classification metrics.
    
    Args:
        y_true: Binary ground truth array (any shape, will be flattened)
        y_pred_prob: Predicted probabilities [0, 1] (same shape as y_true)
        threshold: Decision threshold to convert probabilities to binary predictions
        
    Returns:
        Dict of metric names to values. Undefined metrics are returned as 'undefined'.
    """
    y_true_flat = y_true.flatten()
    y_pred_prob_flat = y_pred_prob.flatten()
    y_pred_bin = (y_pred_prob_flat >= threshold).astype(np.uint8)

    # Class balance
    total = len(y_true_flat)
    positives = int(y_true_flat.sum())
    negatives = total - positives

    metrics: Dict[str, Union[float, str]] = {
        "n_total": total,
        "n_positives": positives,
        "n_negatives": negatives,
        "pos_ratio": float(positives / total) if total > 0 else 0.0,
    }

    # If there are no positive examples in the ground truth, some metrics are undefined
    if positives == 0:
        metrics["precision"] = "undefined"
        metrics["recall"] = "undefined"
        metrics["f1"] = "undefined"
        metrics["iou"] = "undefined"
        metrics["roc_auc"] = "undefined"
        metrics["pr_auc"] = "undefined"
        
        # We can still calculate precision if the model predicted some positives, but usually it's undefined
        # For our purposes, it's safer to mark as undefined if ground truth has no positives.
        return metrics

    # Precision, Recall, F1
    # zero_division=0 to avoid warnings if model predicts all zeros
    precision = float(skm.precision_score(y_true_flat, y_pred_bin, zero_division=0))
    recall = float(skm.recall_score(y_true_flat, y_pred_bin, zero_division=0))
    f1 = float(skm.f1_score(y_true_flat, y_pred_bin, zero_division=0))

    # Intersection over Union (IoU) for positive class (Jaccard Index)
    iou = float(skm.jaccard_score(y_true_flat, y_pred_bin, zero_division=0))

    metrics["precision"] = precision
    metrics["recall"] = recall
    metrics["f1"] = f1
    metrics["iou"] = iou

    # AUC metrics require both classes to be present in ground truth
    if negatives > 0:
        try:
            roc_auc = float(skm.roc_auc_score(y_true_flat, y_pred_prob_flat))
            # PR-AUC via average_precision_score is more robust for imbalanced data
            pr_auc = float(skm.average_precision_score(y_true_flat, y_pred_prob_flat))
            
            metrics["roc_auc"] = roc_auc
            metrics["pr_auc"] = pr_auc
        except ValueError:
            metrics["roc_auc"] = "undefined"
            metrics["pr_auc"] = "undefined"
    else:
        metrics["roc_auc"] = "undefined"
        metrics["pr_auc"] = "undefined"

    return metrics


def find_optimal_threshold(y_true: np.ndarray, y_pred_prob: np.ndarray) -> float:
    """
    Find threshold that maximizes F1 score on validation set.
    """
    y_true_flat = y_true.flatten()
    y_pred_prob_flat = y_pred_prob.flatten()
    
    if y_true_flat.sum() == 0 or y_true_flat.sum() == len(y_true_flat):
        return 0.5
        
    precisions, recalls, thresholds = skm.precision_recall_curve(y_true_flat, y_pred_prob_flat)
    
    # Calculate F1 for all thresholds
    # Add epsilon to denominator to avoid division by zero
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
    
    # Get index of highest F1
    best_idx = np.argmax(f1_scores)
    
    # precision_recall_curve returns thresholds of len N-1
    if best_idx < len(thresholds):
        return float(thresholds[best_idx])
    else:
        # If max is the last point, it corresponds to predicting 1 for everything
        # or precision=1, recall=0. Just return a high threshold.
        return 0.99
