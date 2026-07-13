"""
Training Script
===============
Two-phase EfficientNet-B3 fine-tuning with GPU acceleration.
Phase 1: Train head only (5 warm-up epochs)
Phase 2: Fine-tune all layers with cosine LR decay

Usage:
    python src/train.py                  # Full training
    python src/train.py --quick          # 5 epochs, 20% data (validation)
    python src/train.py --epochs 30      # Custom epoch count
"""
import os
import sys
import csv
import json
import math
import time
import argparse
from pathlib import Path

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
from src.dataset import build_dataloaders
from src.model import build_model
from src.evaluate import compute_metrics


def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def get_cosine_schedule_with_warmup(optimizer, warmup_epochs, total_epochs):
    """Linear warmup then cosine decay."""
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = float(epoch - warmup_epochs) / float(
            max(1, total_epochs - warmup_epochs))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return LambdaLR(optimizer, lr_lambda)


def train_one_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc=f"Epoch {epoch:3d} [Train]", leave=False,
                ncols=90)
    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        optimizer.zero_grad(set_to_none=True)
        
        # Mixed precision on GPU
        if device.type == "cuda":
            with torch.amp.autocast("cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
        else:
            logits = model(images)
            loss = criterion(logits, labels)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)
        
        pbar.set_postfix(loss=f"{loss.item():.4f}",
                         acc=f"{correct/total:.3f}")
    
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels, all_probs = [], [], []
    
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        if device.type == "cuda":
            with torch.amp.autocast("cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
        else:
            logits = model(images)
            loss = criterion(logits, labels)
        
        total_loss += loss.item() * images.size(0)
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())
    
    avg_loss = total_loss / len(loader.dataset)
    metrics = compute_metrics(all_labels, all_preds, all_probs)
    return avg_loss, metrics


def save_checkpoint(model, optimizer, epoch, metrics, path):
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
    }, path)


def train(config, quick=False, epochs_override=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n🚀 Training on: {device}")
    if device.type == "cuda":
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
    
    # Build data loaders
    loaders = build_dataloaders(config, quick=quick)
    train_loader = loaders["train"]
    val_loader   = loaders["val"]
    class_weights = loaders["class_weights"]
    classes = loaders["classes"]
    
    print(f"\n📊 Dataset sizes:")
    print(f"   Train: {len(train_loader.dataset):,} images")
    print(f"   Val:   {len(val_loader.dataset):,} images")
    
    # Build model
    model, criterion = build_model(config, device, class_weights)
    
    # Training config
    total_epochs  = epochs_override or config["training"]["epochs"]
    warmup_epochs = config["training"]["warmup_epochs"]
    lr            = config["training"]["learning_rate"]
    wd            = config["training"]["weight_decay"]
    patience      = config["training"]["early_stopping_patience"]
    
    if quick:
        total_epochs = min(total_epochs, 5)
        print(f"\n⚡ Quick mode: {total_epochs} epochs")
    
    # Phase 1: freeze backbone
    model.freeze_backbone()
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=wd
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, warmup_epochs, total_epochs)
    
    # Mixed precision scaler (GPU only)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    
    # Logging
    log_dir   = Path(config["paths"]["logs_dir"])
    model_dir = Path(config["paths"]["models_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    
    log_path  = log_dir / "training_log.csv"
    best_path = model_dir / "best_model.pth"
    last_path = model_dir / "last_model.pth"
    
    log_fields = ["epoch", "phase", "train_loss", "train_acc",
                  "val_loss", "val_acc", "val_f1", "val_f2",
                  "val_recall", "lr", "time_s"]
    
    with open(log_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=log_fields)
        writer.writeheader()
    
    best_f2 = 0.0
    no_improve = 0
    
    print(f"\n{'='*65}")
    print(f"  Starting training — {total_epochs} epochs, "
          f"warmup {warmup_epochs} epochs")
    print(f"{'='*65}\n")
    
    for epoch in range(1, total_epochs + 1):
        t0 = time.time()
        
        # Phase 2: unfreeze after warmup
        if epoch == warmup_epochs + 1:
            model.unfreeze_backbone()
            # Rebuild optimizer with all params
            optimizer = optim.AdamW(model.parameters(), lr=lr * 0.1,
                                    weight_decay=wd)
            scheduler = get_cosine_schedule_with_warmup(
                optimizer, 0, total_epochs - warmup_epochs)
        
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch)
        val_loss, val_metrics = evaluate_epoch(
            model, val_loader, criterion, device)
        
        scheduler.step()
        elapsed = time.time() - t0
        
        phase = "warmup" if epoch <= warmup_epochs else "finetune"
        current_lr = optimizer.param_groups[0]["lr"]
        
        val_f2  = val_metrics.get("f2_macro", 0.0)
        val_f1  = val_metrics.get("f1_macro", 0.0)
        val_acc = val_metrics.get("accuracy", 0.0)
        val_rec = val_metrics.get("recall_macro", 0.0)
        
        # Log
        row = {
            "epoch": epoch, "phase": phase,
            "train_loss": f"{train_loss:.4f}",
            "train_acc":  f"{train_acc:.4f}",
            "val_loss":   f"{val_loss:.4f}",
            "val_acc":    f"{val_acc:.4f}",
            "val_f1":     f"{val_f1:.4f}",
            "val_f2":     f"{val_f2:.4f}",
            "val_recall": f"{val_rec:.4f}",
            "lr":         f"{current_lr:.6f}",
            "time_s":     f"{elapsed:.1f}",
        }
        with open(log_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=log_fields).writerow(row)
        
        print(f"Epoch {epoch:3d}/{total_epochs} [{phase:8s}] | "
              f"Loss {train_loss:.4f}→{val_loss:.4f} | "
              f"Acc {train_acc:.3f}→{val_acc:.3f} | "
              f"F2 {val_f2:.3f} | "
              f"Rec {val_rec:.3f} | "
              f"{elapsed:.0f}s")
        
        # Save best model
        if val_f2 > best_f2:
            best_f2 = val_f2
            no_improve = 0
            save_checkpoint(model, optimizer, epoch, val_metrics, best_path)
            print(f"  ✅ New best F2={best_f2:.4f} — model saved")
        else:
            no_improve += 1
        
        # Save last model
        save_checkpoint(model, optimizer, epoch, val_metrics, last_path)
        
        # Early stopping
        if no_improve >= patience and epoch > warmup_epochs:
            print(f"\n⏹️  Early stopping at epoch {epoch} "
                  f"(no improvement for {patience} epochs)")
            break
    
    print(f"\n{'='*65}")
    print(f"  Training complete! Best val F2: {best_f2:.4f}")
    print(f"  Model saved to: {best_path}")
    print(f"{'='*65}\n")
    
    return best_f2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train CNN pest detection model")
    parser.add_argument("--config", default="config.yaml",
                        help="Path to config.yaml")
    parser.add_argument("--quick", action="store_true",
                        help="Quick mode: 5 epochs, 20%% data")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override number of epochs")
    args = parser.parse_args()
    
    config = load_config(args.config)
    train(config, quick=args.quick, epochs_override=args.epochs)
