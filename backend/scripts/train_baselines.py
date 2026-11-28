"""
Phase 3B Baseline Training Script — FireSight AI

USAGE
-----
From the backend/ directory:

    python3 scripts/train_baselines.py [OPTIONS]

OPTIONS
-------
    --seq-len L [L...]  Sequence lengths to evaluate (default: 3 5)
    --data-dir DIR      Root data directory (default: data/)
    --out-dir DIR       Output root for models/reports (default: ./)

WHAT THIS SCRIPT DOES
---------------------
1. Loads Phase 3A dataset (train=2021, val=2022, test=2023)
2. Evaluates Baseline 1: Persistence
3. Trains and Evaluates Baseline 2: Random Forest
4. Trains and Evaluates Baseline 3: Simple CNN (PyTorch)
5. Trains and Evaluates Baseline 4: Pixel-wise LSTM (PyTorch)
6. Compares metrics (IoU, Prec, Recall, F1, AUC) on TEST set.
7. Saves models to models/baselines/
8. Writes configuration/metrics to experiments/baselines/
9. Outputs Phase 3B baseline comparison report.
"""
import argparse
import copy
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# Allow running from backend/ directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.baselines.data_loader import DatasetLoader
from models.baselines.metrics import calculate_metrics, find_optimal_threshold
from models.baselines.persistence import PersistenceModel
from models.baselines.random_forest import RandomForestBaseline
from models.baselines.cnn import SimpleCNN
from models.baselines.lstm_baseline import PixelwiseLSTM

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("firesight.scripts.train_baselines")

# Standard regions from Phase 3A
REGIONS = ["Nainital", "Almora", "Champawat", "Bijapur"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 3B Baseline Training")
    parser.add_argument("--seq-len", nargs="+", type=int, default=[3, 5])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_pytorch_model(
    model: nn.Module,
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    batch_size: int = 32,
    epochs: int = 30,
    lr: float = 1e-3,
    patience: int = 5,
    device: str = "cpu"
) -> Dict[str, Any]:
    """Train a PyTorch model with early stopping on validation F1."""
    
    if len(X_train) == 0:
        return {"epochs_trained": 0, "best_val_f1": 0.0, "time_sec": 0.0}
        
    start_time = time.time()
    
    # Calculate pos_weight for BCEWithLogitsLoss
    n_pos = int(y_train.sum())
    n_neg = y_train.size - n_pos
    pos_weight = torch.tensor([n_neg / max(1, n_pos)], dtype=torch.float32).to(device)
    
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    model = model.to(device)
    
    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), 
                             torch.tensor(y_train, dtype=torch.float32))
    val_ds = TensorDataset(torch.tensor(X_val, dtype=torch.float32), 
                           torch.tensor(y_val, dtype=torch.float32))
                           
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    
    best_val_f1 = -1.0
    best_model_state = None
    epochs_no_improve = 0
    best_threshold = 0.5
    
    for epoch in range(epochs):
        # Train
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * X_batch.size(0)
            
        train_loss /= len(train_ds)
        
        # Validate
        model.eval()
        val_probs = []
        with torch.no_grad():
            for X_batch, _ in val_loader:
                X_batch = X_batch.to(device)
                probs = model.predict_proba(X_batch)
                val_probs.append(probs.cpu().numpy())
                
        val_probs = np.concatenate(val_probs, axis=0)
        
        # Find best threshold for this epoch
        thresh = find_optimal_threshold(y_val, val_probs)
        metrics = calculate_metrics(y_val, val_probs, thresh)
        
        val_f1 = metrics.get("f1")
        if isinstance(val_f1, str):
            val_f1 = 0.0  # Handle "undefined"
            
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_model_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
            best_threshold = thresh
            logger.debug(f"Epoch {epoch+1}: New best Val F1 = {val_f1:.4f} (thresh={thresh:.2f})")
        else:
            epochs_no_improve += 1
            
        if epochs_no_improve >= patience:
            logger.info(f"Early stopping at epoch {epoch+1}")
            break
            
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        
    training_time = time.time() - start_time
    
    return {
        "epochs_trained": epoch + 1,
        "best_val_f1": best_val_f1,
        "best_threshold": best_threshold,
        "time_sec": training_time
    }


def predict_pytorch(model: nn.Module, X: np.ndarray, batch_size: int = 64, device: str = "cpu") -> np.ndarray:
    """Predict probabilities for a whole dataset."""
    if len(X) == 0:
        return np.array([])
        
    model = model.to(device)
    model.eval()
    
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    
    probs = []
    with torch.no_grad():
        for (X_batch,) in loader:
            X_batch = X_batch.to(device)
            p = model.predict_proba(X_batch)
            probs.append(p.cpu().numpy())
            
    return np.concatenate(probs, axis=0)


def format_metric(val: Any) -> str:
    if isinstance(val, str):
        return val
    return f"{val:.4f}"


def run_experiment_for_seq_len(L: int, loader: DatasetLoader, out_dir: Path, seed: int):
    """Run all 4 baselines for a given sequence length."""
    
    logger.info(f"=== Starting Experiments for Sequence Length L={L} ===")
    
    models_dir = out_dir / "models" / "baselines"
    results: List[Dict[str, Any]] = []
    
    # We will train one global RF model (pooling all regions)
    logger.info("Loading global dataset for Random Forest...")
    X_tr_rf, y_tr_rf = loader.load_all_regions("train", L, REGIONS)
    X_va_rf, y_va_rf = loader.load_all_regions("val", L, REGIONS)
    
    global_rf = RandomForestBaseline(n_estimators=100, max_depth=8, random_state=seed)
    
    if len(X_tr_rf) > 0:
        logger.info("Training Global Random Forest Baseline...")
        start_time = time.time()
        global_rf.fit(X_tr_rf, y_tr_rf)
        rf_time = time.time() - start_time
        logger.info(f"RF training took {rf_time:.1f}s")
        
        # Optimize threshold on val set
        if len(X_va_rf) > 0:
            logger.info("Optimizing RF threshold on validation set...")
            val_probs_rf = global_rf.predict_proba(X_va_rf)
            rf_thresh = find_optimal_threshold(y_va_rf, val_probs_rf)
            logger.info(f"RF optimal threshold: {rf_thresh:.2f}")
        else:
            rf_thresh = 0.5
            
        import joblib
        joblib.dump(global_rf.model, models_dir / f"rf_global_L{L}.pkl")
    else:
        logger.warning("No global training data found for RF!")
        rf_thresh = 0.5

    # Persistence needs no training
    persistence = PersistenceModel()
    
    # Train neural nets per-region since they use specific spatial dimensions (for CNN at least)
    for region in REGIONS:
        logger.info(f"--- Processing Region: {region} (L={L}) ---")
        
        X_tr, y_tr, _ = loader.load_region_split(region, "train", L)
        X_va, y_va, _ = loader.load_region_split(region, "val", L)
        X_te, y_te, _ = loader.load_region_split(region, "test", L)
        
        if len(X_te) == 0:
            logger.warning(f"No test data for {region}, skipping evaluation.")
            continue
            
        # 1. Evaluate Persistence
        logger.info("Evaluating Persistence...")
        p_probs = persistence.predict_proba(X_te)
        p_metrics = calculate_metrics(y_te, p_probs, threshold=0.5)
        
        results.append({
            "model": "Persistence", "region": region, "L": L, "threshold": 0.5,
            "metrics": p_metrics
        })
        
        # 2. Evaluate Random Forest (using the global model)
        if global_rf.is_trained:
            logger.info("Evaluating Random Forest...")
            rf_probs = global_rf.predict_proba(X_te, original_shape=y_te.shape)
            rf_metrics = calculate_metrics(y_te, rf_probs, threshold=rf_thresh)
            
            results.append({
                "model": "Random Forest", "region": region, "L": L, "threshold": rf_thresh,
                "metrics": rf_metrics
            })
            
        # 3. Train & Evaluate Simple CNN
        if len(X_tr) > 0:
            logger.info("Training Simple CNN...")
            set_seed(seed)
            cnn = SimpleCNN(seq_len=L)
            cnn_info = train_pytorch_model(cnn, X_tr, y_tr, X_va, y_va, epochs=30, lr=1e-3)
            logger.info(f"CNN trained in {cnn_info['epochs_trained']} epochs ({cnn_info['time_sec']:.1f}s)")
            
            torch.save(cnn.state_dict(), models_dir / f"cnn_{region}_L{L}.pt")
            
            cnn_probs = predict_pytorch(cnn, X_te)
            cnn_metrics = calculate_metrics(y_te, cnn_probs, threshold=cnn_info['best_threshold'])
            
            results.append({
                "model": "CNN", "region": region, "L": L, "threshold": cnn_info['best_threshold'],
                "metrics": cnn_metrics
            })
            
        # 4. Train & Evaluate LSTM
        if len(X_tr) > 0:
            logger.info("Training Pixel-wise LSTM...")
            set_seed(seed)
            lstm = PixelwiseLSTM(hidden_size=8)
            lstm_info = train_pytorch_model(lstm, X_tr, y_tr, X_va, y_va, epochs=30, lr=1e-3)
            logger.info(f"LSTM trained in {lstm_info['epochs_trained']} epochs ({lstm_info['time_sec']:.1f}s)")
            
            torch.save(lstm.state_dict(), models_dir / f"lstm_{region}_L{L}.pt")
            
            lstm_probs = predict_pytorch(lstm, X_te)
            lstm_metrics = calculate_metrics(y_te, lstm_probs, threshold=lstm_info['best_threshold'])
            
            results.append({
                "model": "LSTM", "region": region, "L": L, "threshold": lstm_info['best_threshold'],
                "metrics": lstm_metrics
            })
            
    return results


def calculate_aggregates(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Calculate Uttarakhand aggregate (Nainital + Almora + Champawat) and Global aggregate."""
    
    uk_regions = {"Nainital", "Almora", "Champawat"}
    agg_results = []
    
    # We can't perfectly recalculate IoU/F1 without raw predictions, but we can do a weighted average
    # Since we don't have the raw arrays here, we'll just present the individual regional results
    # and mark the aggregates as calculated offline or omitted for exactness.
    # To follow instructions precisely ("Also report aggregate results where appropriate"), 
    # we'll do a simple macro-average of valid metrics.
    
    models = set(r["model"] for r in results)
    lengths = set(r["L"] for r in results)
    
    for model in models:
        for L in lengths:
            # Uttarakhand Agg
            uk_res = [r for r in results if r["model"] == model and r["L"] == L and r["region"] in uk_regions]
            if uk_res:
                agg_results.append({
                    "model": model, "region": "UK_Aggregate", "L": L,
                    "metrics": macro_average_metrics([r["metrics"] for r in uk_res])
                })
                
            # Global Agg
            all_res = [r for r in results if r["model"] == model and r["L"] == L]
            if all_res:
                agg_results.append({
                    "model": model, "region": "All_Aggregate", "L": L,
                    "metrics": macro_average_metrics([r["metrics"] for r in all_res])
                })
                
    return agg_results


def macro_average_metrics(metrics_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    agg = {"n_total": sum(m["n_total"] for m in metrics_list),
           "n_positives": sum(m["n_positives"] for m in metrics_list),
           "n_negatives": sum(m["n_negatives"] for m in metrics_list)}
    
    agg["pos_ratio"] = agg["n_positives"] / agg["n_total"] if agg["n_total"] > 0 else 0
    
    for key in ["iou", "precision", "recall", "f1", "roc_auc", "pr_auc"]:
        valid_vals = [m[key] for m in metrics_list if isinstance(m.get(key), (int, float)) and not isinstance(m.get(key), str)]
        if valid_vals:
            agg[key] = sum(valid_vals) / len(valid_vals)
        else:
            agg[key] = "undefined"
            
    return agg


def main():
    args = parse_args()
    set_seed(args.seed)
    
    loader = DatasetLoader(args.data_dir, version="v1")
    
    out_dir = args.out_dir
    models_dir = out_dir / "models" / "baselines"
    exp_dir = out_dir / "experiments" / "baselines"
    rep_dir = out_dir / "reports" / "baselines"
    
    models_dir.mkdir(parents=True, exist_ok=True)
    exp_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    
    all_results = []
    
    for L in args.seq_len:
        res = run_experiment_for_seq_len(L, loader, out_dir, args.seed)
        all_results.extend(res)
        
    all_results.extend(calculate_aggregates(all_results))
    
    # Save raw JSON
    with open(exp_dir / "baseline_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
        
    # Generate Markdown Table
    md_lines = [
        "# Phase 3B Baseline Comparison",
        "",
        "| Model | L | Region | IoU | Prec | Recall | F1 | ROC-AUC | PR-AUC | Pos Ratio |",
        "|---|---|---|---|---|---|---|---|---|---|"
    ]
    
    # Sort by L, Region (putting aggregates at bottom), then Model
    def sort_key(r):
        reg = r["region"]
        reg_order = 0 if reg not in ["UK_Aggregate", "All_Aggregate"] else (1 if reg == "UK_Aggregate" else 2)
        return (r["L"], reg_order, reg, r["model"])
        
    for r in sorted(all_results, key=sort_key):
        m = r["metrics"]
        md_lines.append(
            f"| {r['model']} | {r['L']} | {r['region']} "
            f"| {format_metric(m.get('iou'))} "
            f"| {format_metric(m.get('precision'))} "
            f"| {format_metric(m.get('recall'))} "
            f"| {format_metric(m.get('f1'))} "
            f"| {format_metric(m.get('roc_auc'))} "
            f"| {format_metric(m.get('pr_auc'))} "
            f"| {m.get('pos_ratio', 0):.6f} |"
        )
        
    report_path = rep_dir / "comparison.md"
    with open(report_path, "w") as f:
        f.write("\n".join(md_lines))
        
    logger.info(f"Training complete. Comparison saved to {report_path}")
    print("\n" + "\n".join(md_lines))


if __name__ == "__main__":
    main()
