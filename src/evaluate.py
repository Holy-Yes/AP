"""
Evaluation Script
=================
Computes accuracy, precision, recall, F1, F2, AUC-ROC,
and generates confusion matrix on the test set.

Usage:
    python src/evaluate.py
    python src/evaluate.py --split val
"""
import sys
import json
import argparse
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, fbeta_score, roc_auc_score,
    confusion_matrix, classification_report
)

sys.path.insert(0, str(Path(__file__).parent.parent))
import yaml
from src.dataset import build_dataloaders, get_val_transforms
from src.model import build_model, PestClassifier


def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def compute_metrics(y_true, y_pred, y_probs=None) -> dict:
    """Compute all evaluation metrics."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    metrics = {
        "accuracy":       float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred,
                                  average="macro", zero_division=0)),
        "recall_macro":   float(recall_score(y_true, y_pred,
                                  average="macro", zero_division=0)),
        "f1_macro":       float(f1_score(y_true, y_pred,
                                  average="macro", zero_division=0)),
        "f2_macro":       float(fbeta_score(y_true, y_pred, beta=2,
                                  average="macro", zero_division=0)),
    }
    
    # Per-class metrics
    n_classes = len(np.unique(y_true))
    metrics["precision_per_class"] = precision_score(
        y_true, y_pred, average=None, zero_division=0).tolist()
    metrics["recall_per_class"] = recall_score(
        y_true, y_pred, average=None, zero_division=0).tolist()
    metrics["f1_per_class"] = f1_score(
        y_true, y_pred, average=None, zero_division=0).tolist()
    
    # AUC-ROC (one-vs-rest)
    if y_probs is not None:
        y_probs = np.array(y_probs)
        try:
            if n_classes == 2:
                auc = roc_auc_score(y_true, y_probs[:, 1])
            else:
                auc = roc_auc_score(y_true, y_probs, multi_class="ovr",
                                    average="macro")
            metrics["auc_roc"] = float(auc)
        except Exception:
            metrics["auc_roc"] = None
    
    return metrics


def plot_confusion_matrix(y_true, y_pred, classes, save_path):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("#1a1a2e")
    
    for ax, data, title, fmt in [
        (axes[0], cm,      "Confusion Matrix (Counts)",       "d"),
        (axes[1], cm_norm, "Confusion Matrix (Normalized)",   ".2f"),
    ]:
        ax.set_facecolor("#16213e")
        sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues",
                    xticklabels=classes, yticklabels=classes,
                    ax=ax, linewidths=0.5,
                    annot_kws={"size": 13, "color": "white"})
        ax.set_title(title, color="white", fontsize=13, pad=12)
        ax.set_xlabel("Predicted", color="#a0aec0", fontsize=11)
        ax.set_ylabel("Actual",    color="#a0aec0", fontsize=11)
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#4a5568")
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  📊 Confusion matrix saved to {save_path}")


def print_report(metrics, classes, split="test"):
    print(f"\n{'='*60}")
    print(f"  EVALUATION REPORT — {split.upper()} SET")
    print(f"{'='*60}")
    
    print(f"\n  Overall Metrics:")
    print(f"  {'Accuracy':<25} {metrics['accuracy']*100:>7.2f}%")
    print(f"  {'Precision (macro)':<25} {metrics['precision_macro']*100:>7.2f}%")
    print(f"  {'Recall (macro)':<25} {metrics['recall_macro']*100:>7.2f}%")
    print(f"  {'F1 Score (macro)':<25} {metrics['f1_macro']:>8.4f}")
    print(f"  {'F2 Score (macro)':<25} {metrics['f2_macro']:>8.4f}")
    if metrics.get("auc_roc") is not None:
        print(f"  {'AUC-ROC':<25} {metrics['auc_roc']:>8.4f}")
    
    print(f"\n  Per-Class Metrics:")
    print(f"  {'Class':<20} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print(f"  {'-'*20} {'-'*10} {'-'*10} {'-'*10}")
    for i, cls in enumerate(classes):
        p = metrics["precision_per_class"][i] if i < len(metrics["precision_per_class"]) else 0
        r = metrics["recall_per_class"][i]    if i < len(metrics["recall_per_class"])    else 0
        f = metrics["f1_per_class"][i]        if i < len(metrics["f1_per_class"])        else 0
        print(f"  {cls:<20} {p*100:>9.2f}% {r*100:>9.2f}% {f:>10.4f}")
    
    # PRD acceptance check
    print(f"\n  PRD Acceptance Criteria:")
    acc_ok  = metrics["accuracy"] >= 0.92
    rec_ok  = metrics["recall_macro"] >= 0.88
    f2_ok   = metrics["f2_macro"] >= 0.87
    
    print(f"  {'Overall Accuracy ≥ 92%':<35} "
          f"{'✅' if acc_ok else '❌'} ({metrics['accuracy']*100:.2f}%)")
    print(f"  {'Recall ≥ 88% (macro)':<35} "
          f"{'✅' if rec_ok else '❌'} ({metrics['recall_macro']*100:.2f}%)")
    print(f"  {'F2 Score ≥ 0.87':<35} "
          f"{'✅' if f2_ok else '❌'} ({metrics['f2_macro']:.4f})")
    
    if acc_ok and rec_ok and f2_ok:
        print(f"\n  🎉 Model meets ALL PRD acceptance criteria!")
    else:
        print(f"\n  ⚠️  Model does not yet meet all criteria. Continue training.")
    
    print(f"{'='*60}\n")


@torch.no_grad()
def run_evaluation(config, split="test"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = config["classes"]
    
    # Load model
    model_path = Path(config["paths"]["models_dir"]) / "best_model.pth"
    if not model_path.exists():
        print(f"❌ Model not found at {model_path}. Run train.py first.")
        sys.exit(1)
    
    model, _ = build_model(config, device)
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"✅ Loaded model from epoch {ckpt['epoch']}")
    
    # Build loader
    loaders = build_dataloaders(config)
    loader = loaders[split]
    
    print(f"🔍 Evaluating on {split} set ({len(loader.dataset):,} images)...")
    
    all_preds, all_labels, all_probs = [], [], []
    
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        if device.type == "cuda":
            with torch.amp.autocast("cuda"):
                logits = model(images)
        else:
            logits = model(images)
        
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())
    
    metrics = compute_metrics(all_labels, all_preds, all_probs)
    
    # Print report
    print_report(metrics, classes, split)
    
    # Save outputs
    out_dir = Path(config["paths"]["outputs_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Confusion matrix
    cm_path = out_dir / f"confusion_matrix_{split}.png"
    plot_confusion_matrix(all_labels, all_preds, classes, cm_path)
    
    # JSON report
    report = {"split": split, "metrics": metrics,
              "classes": classes, "epoch": ckpt["epoch"]}
    report_path = out_dir / f"evaluation_report_{split}.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  📄 Report saved to {report_path}")
    
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--split", default="test",
                        choices=["train", "val", "test"])
    args = parser.parse_args()
    
    config = load_config(args.config)
    run_evaluation(config, split=args.split)
