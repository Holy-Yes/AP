"""
PyTorch Dataset with Albumentations Augmentation
=================================================
Loads images from data/{split}/{class}/ folders.
Applies drone-specific augmentation during training.
"""
import os
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_train_transforms(image_size: int = 224) -> A.Compose:
    """Full augmentation pipeline for training — simulates drone flight conditions."""
    return A.Compose([
        A.RandomResizedCrop(size=(image_size, image_size),
                            scale=(0.7, 1.0), ratio=(0.75, 1.33)),
        # Geometric
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.Rotate(limit=30, p=0.5),
        A.Perspective(scale=(0.05, 0.1), p=0.3),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1,
                           rotate_limit=15, p=0.3),
        # Photometric
        A.RandomBrightnessContrast(brightness_limit=0.3,
                                   contrast_limit=0.2, p=0.6),
        A.HueSaturationValue(hue_shift_limit=10,
                             sat_shift_limit=20,
                             val_shift_limit=20, p=0.4),
        A.ImageCompression(quality_range=(70, 100), p=0.3),
        A.ColorJitter(brightness=0.2, contrast=0.2,
                      saturation=0.2, hue=0.05, p=0.3),
        # Drone-specific: motion blur, altitude zoom, lighting
        A.GaussianBlur(blur_limit=(3, 7), p=0.3),
        A.MotionBlur(blur_limit=5, p=0.2),
        A.RandomFog(p=0.1),
        A.RandomShadow(p=0.1),
        # Noise
        A.GaussNoise(p=0.2),
        # Normalize + tensor
        A.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def get_val_transforms(image_size: int = 224) -> A.Compose:
    """Minimal transforms for validation/test — no augmentation."""
    return A.Compose([
        A.Resize(height=image_size, width=image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def get_tta_transforms(image_size: int = 224) -> list:
    """5 TTA transforms for test-time augmentation."""
    base = [
        A.Resize(height=image_size, width=image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ]
    return [
        A.Compose(base),
        A.Compose([A.HorizontalFlip(p=1.0)] + base),
        A.Compose([A.VerticalFlip(p=1.0)] + base),
        A.Compose([A.RandomBrightnessContrast(
            brightness_limit=0.1, contrast_limit=0.1, p=1.0)] + base),
        A.Compose([A.GaussianBlur(blur_limit=(3, 5), p=1.0)] + base),
    ]


class PestDataset(Dataset):
    """
    Loads images from data/{split}/{class}/ directory structure.
    
    Args:
        data_dir: Path to data/ folder
        split: 'train', 'val', or 'test'
        classes: list of class names (order = label index)
        transform: Albumentations transform pipeline
    """
    def __init__(self, data_dir: str, split: str, classes: list,
                 transform=None):
        self.data_dir = Path(data_dir) / split
        self.classes = classes
        self.class_to_idx = {cls: i for i, cls in enumerate(classes)}
        self.transform = transform
        
        self.samples = []  # list of (image_path, label)
        self._load_samples()
    
    def _load_samples(self):
        for cls in self.classes:
            cls_dir = self.data_dir / cls
            if not cls_dir.exists():
                continue
            label = self.class_to_idx[cls]
            for img_path in cls_dir.iterdir():
                if img_path.suffix.lower() in {'.jpg', '.jpeg', '.png'}:
                    self.samples.append((str(img_path), label))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        # Load as RGB numpy array (Albumentations expects HWC uint8)
        image = np.array(Image.open(img_path).convert('RGB'))
        
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
        
        return image, label
    
    def class_counts(self) -> dict:
        counts = {cls: 0 for cls in self.classes}
        for _, label in self.samples:
            counts[self.classes[label]] += 1
        return counts


def build_dataloaders(config: dict, quick: bool = False):
    """
    Build train/val/test DataLoaders from config.
    
    Args:
        config: loaded config.yaml dict
        quick: if True, use 20% of training data for rapid validation
    
    Returns:
        dict with 'train', 'val', 'test' DataLoaders and 'class_weights' tensor
    """
    import torch
    import platform
    
    data_dir = config["paths"]["data_dir"]
    classes = config["classes"]
    img_size = config["model"]["image_size"]
    
    # Detect GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = (config["training"]["batch_size"] if device.type == "cuda"
                  else config["training"]["batch_size_cpu"])
    
    # Windows: num_workers > 0 causes multiprocessing issues with DataLoader
    if platform.system() == "Windows":
        num_workers = 0
    else:
        num_workers = config["training"]["num_workers"] if device.type == "cuda" else 0
    
    train_ds = PestDataset(data_dir, "train", classes,
                           transform=get_train_transforms(img_size))
    val_ds   = PestDataset(data_dir, "val",   classes,
                           transform=get_val_transforms(img_size))
    test_ds  = PestDataset(data_dir, "test",  classes,
                           transform=get_val_transforms(img_size))
    
    if quick:
        # Use 20% of training data
        n = max(1, len(train_ds) // 5)
        indices = torch.randperm(len(train_ds))[:n].tolist()
        train_ds = torch.utils.data.Subset(train_ds, indices)
        print(f"⚡ Quick mode: using {n} training samples")
    
    # Load class weights from metadata
    meta_path = Path(data_dir) / "metadata.json"
    class_weights = None
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)
        weights = [meta["class_weights"].get(cls, 1.0) for cls in classes]
        class_weights = torch.tensor(weights, dtype=torch.float32)
    
    pin_memory = device.type == "cuda"
    
    loaders = {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                            num_workers=num_workers, pin_memory=pin_memory,
                            persistent_workers=num_workers > 0),
        "val":   DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin_memory,
                            persistent_workers=num_workers > 0),
        "test":  DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin_memory,
                            persistent_workers=num_workers > 0),
        "class_weights": class_weights,
        "classes": classes,
        "device": device,
    }
    
    return loaders
