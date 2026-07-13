"""
Dataset Analysis Script
=======================
Scans the PlantVillage dataset and reports image counts per class.
"""
import os
import sys
import yaml
from pathlib import Path
from collections import defaultdict


def load_config(config_path="config.yaml"):
    with open(config_path) as f:
        return yaml.safe_load(f)


def scan_dataset(config):
    dataset_root = Path(config["paths"]["dataset_root"])
    class_mapping = config["class_mapping"]
    
    # Scan both PlantVillage root and nested PlantVillage/PlantVillage
    search_roots = [dataset_root, dataset_root / "PlantVillage"]
    
    class_counts = defaultdict(int)
    folder_counts = {}
    
    for root in search_roots:
        if not root.exists():
            continue
        for folder_name, class_label in class_mapping.items():
            folder_path = root / folder_name
            if folder_path.exists():
                imgs = [f for f in folder_path.iterdir() 
                        if f.suffix.lower() in {'.jpg', '.jpeg', '.png'}]
                count = len(imgs)
                key = f"{root.name}/{folder_name}"
                folder_counts[key] = (class_label, count)
                class_counts[class_label] += count
    
    return class_counts, folder_counts


def print_report(class_counts, folder_counts):
    print("\n" + "="*60)
    print("  CNN PEST DETECTION - DATASET ANALYSIS REPORT")
    print("="*60)
    
    print("\n📁 Folder-level breakdown:")
    print(f"  {'Folder':<55} {'Class':<15} {'Images':>8}")
    print(f"  {'-'*55} {'-'*15} {'-'*8}")
    for folder, (cls, count) in sorted(folder_counts.items()):
        print(f"  {folder:<55} {cls:<15} {count:>8,}")
    
    print(f"\n📊 Class-level summary:")
    print(f"  {'Class':<20} {'Images':>10} {'%':>8}")
    print(f"  {'-'*20} {'-'*10} {'-'*8}")
    total = sum(class_counts.values())
    for cls, count in sorted(class_counts.items()):
        pct = count / total * 100 if total > 0 else 0
        print(f"  {cls:<20} {count:>10,} {pct:>7.1f}%")
    print(f"  {'TOTAL':<20} {total:>10,} {'100.0%':>8}")
    
    print(f"\n✅ Total images available: {total:,}")
    
    # Class balance check
    if len(class_counts) >= 2:
        counts = list(class_counts.values())
        ratio = max(counts) / min(counts) if min(counts) > 0 else float('inf')
        if ratio > 2:
            print(f"\n⚠️  Class imbalance detected (ratio {ratio:.1f}:1). "
                  f"Class weights will be applied during training.")
        else:
            print(f"\n✅ Classes are reasonably balanced (ratio {ratio:.1f}:1).")
    
    print("="*60 + "\n")
    return total


if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    config = load_config(config_path)
    class_counts, folder_counts = scan_dataset(config)
    total = print_report(class_counts, folder_counts)
    
    if total == 0:
        print("❌ No images found! Check your dataset path and config.yaml.")
        sys.exit(1)
