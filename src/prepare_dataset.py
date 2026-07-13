"""
Dataset Preparation Script
===========================
Maps PlantVillage folders to pest classes and creates train/val/test splits.
Copies images into data/{split}/{class}/ directory structure.
"""
import os
import sys
import yaml
import shutil
import random
import json
from pathlib import Path
from collections import defaultdict


def load_config(config_path="config.yaml"):
    with open(config_path) as f:
        return yaml.safe_load(f)


def collect_images(config):
    """Collect all image paths per class from PlantVillage folders."""
    dataset_root = Path(config["paths"]["dataset_root"])
    class_mapping = config["class_mapping"]
    
    # Scan both root and nested PlantVillage/PlantVillage
    search_roots = [dataset_root, dataset_root / "PlantVillage"]
    
    class_images = defaultdict(list)
    
    for root in search_roots:
        if not root.exists():
            continue
        for folder_name, class_label in class_mapping.items():
            folder_path = root / folder_name
            if folder_path.exists():
                imgs = [str(f) for f in folder_path.iterdir()
                        if f.suffix.lower() in {'.jpg', '.jpeg', '.png'}]
                class_images[class_label].extend(imgs)
    
    # Deduplicate by filename
    for cls in class_images:
        seen = set()
        unique = []
        for p in class_images[cls]:
            fname = os.path.basename(p)
            if fname not in seen:
                seen.add(fname)
                unique.append(p)
        class_images[cls] = unique
    
    return class_images


def split_images(class_images, config):
    """Stratified train/val/test split."""
    seed = config["splits"]["random_seed"]
    train_ratio = config["splits"]["train"]
    val_ratio = config["splits"]["val"]
    
    random.seed(seed)
    
    splits = {"train": defaultdict(list), "val": defaultdict(list), "test": defaultdict(list)}
    
    for cls, images in class_images.items():
        shuffled = images.copy()
        random.shuffle(shuffled)
        n = len(shuffled)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        
        splits["train"][cls] = shuffled[:n_train]
        splits["val"][cls] = shuffled[n_train:n_train + n_val]
        splits["test"][cls] = shuffled[n_train + n_val:]
    
    return splits


def copy_splits(splits, config):
    """Copy images into data/{split}/{class}/ folders."""
    data_dir = Path(config["paths"]["data_dir"])
    
    print("\n📂 Creating dataset splits...")
    
    total_copied = 0
    split_stats = {}
    
    for split_name, class_dict in splits.items():
        split_stats[split_name] = {}
        for cls, images in class_dict.items():
            dest_dir = data_dir / split_name / cls
            dest_dir.mkdir(parents=True, exist_ok=True)
            
            copied = 0
            for src_path in images:
                fname = os.path.basename(src_path)
                dest_path = dest_dir / fname
                if not dest_path.exists():
                    shutil.copy2(src_path, dest_path)
                copied += 1
            
            split_stats[split_name][cls] = copied
            total_copied += copied
            print(f"  ✅ {split_name}/{cls}: {copied:,} images")
    
    return split_stats, total_copied


def compute_class_weights(splits, config):
    """Compute inverse-frequency class weights for training."""
    train_counts = {cls: len(imgs) for cls, imgs in splits["train"].items()}
    total = sum(train_counts.values())
    classes = config["classes"]
    
    weights = {}
    for cls in classes:
        count = train_counts.get(cls, 1)
        weights[cls] = total / (len(classes) * count)
    
    # Normalize so max weight = 1
    max_w = max(weights.values())
    weights = {cls: w / max_w for cls, w in weights.items()}
    
    return weights


def save_metadata(splits, class_weights, config):
    """Save split stats and class weights to JSON."""
    data_dir = Path(config["paths"]["data_dir"])
    
    metadata = {
        "classes": config["classes"],
        "class_weights": class_weights,
        "split_counts": {
            split: {cls: len(imgs) for cls, imgs in class_dict.items()}
            for split, class_dict in splits.items()
        }
    }
    
    meta_path = data_dir / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\n💾 Metadata saved to {meta_path}")
    return metadata


def print_summary(split_stats, class_weights, config):
    print("\n" + "="*60)
    print("  DATASET PREPARATION COMPLETE")
    print("="*60)
    
    classes = config["classes"]
    
    print(f"\n{'Split':<10}", end="")
    for cls in classes:
        print(f"  {cls:<15}", end="")
    print(f"  {'Total':>8}")
    print("-" * (10 + 18 * len(classes) + 10))
    
    for split in ["train", "val", "test"]:
        print(f"{split:<10}", end="")
        row_total = 0
        for cls in classes:
            count = split_stats.get(split, {}).get(cls, 0)
            print(f"  {count:<15,}", end="")
            row_total += count
        print(f"  {row_total:>8,}")
    
    print(f"\n📊 Class weights (for Focal Loss):")
    for cls, w in class_weights.items():
        print(f"  {cls}: {w:.4f}")
    
    print("="*60 + "\n")


if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    config = load_config(config_path)
    
    print("🔍 Collecting images from PlantVillage dataset...")
    class_images = collect_images(config)
    
    for cls, imgs in class_images.items():
        print(f"  Found {len(imgs):,} images for class '{cls}'")
    
    if not class_images:
        print("❌ No images found! Check config.yaml paths.")
        sys.exit(1)
    
    print("\n✂️  Splitting dataset (70/15/15)...")
    splits = split_images(class_images, config)
    
    split_stats, total = copy_splits(splits, config)
    
    class_weights = compute_class_weights(splits, config)
    metadata = save_metadata(splits, class_weights, config)
    
    print_summary(split_stats, class_weights, config)
    print(f"✅ Total images prepared: {total:,}")
