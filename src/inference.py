"""
Inference Engine
================
GPU-accelerated inference with Test-Time Augmentation (TTA).
Outputs JSON-serializable pest detection results.

Usage:
    from src.inference import PestInferenceEngine
    engine = PestInferenceEngine("config.yaml")
    result = engine.predict("path/to/image.jpg")
    results = engine.predict_batch("path/to/folder/")
"""
import sys
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))
import yaml
from src.dataset import get_val_transforms, get_tta_transforms
from src.model import PestClassifier, quantize_model


def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


class PestInferenceEngine:
    """
    Production inference engine for pest detection.
    
    Features:
    - GPU-accelerated inference (auto-detects CUDA)
    - Test-Time Augmentation (TTA) for improved accuracy
    - JSON output with confidence scores and severity levels
    - Batch processing support
    """
    
    def __init__(self, config_path: str = "config.yaml", quantized: bool = False):
        self.config = load_config(config_path)
        self.classes = self.config["classes"]
        self.img_size = self.config["model"]["image_size"]
        self.threshold = self.config["inference"]["alert_threshold"]
        self.tta_steps = self.config["inference"]["tta_steps"]
        self.severity_cfg = self.config["inference"]["severity"]
        self.is_quantized = quantized
        
        if quantized:
            self.device = torch.device("cpu")
            print("⚡ Quantized mode active: forcing CPU device")
        else:
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu")
        
        self._load_model()
        self._val_transform = get_val_transforms(self.img_size)
        self._tta_transforms = get_tta_transforms(self.img_size)
        
        print(f"✅ PestInferenceEngine ready on {self.device}")
        if self.device.type == "cuda":
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
    
    def _load_model(self):
        model_path = (Path(self.config["paths"]["models_dir"])
                      / "best_model.pth")
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}. Run train.py first.")
        
        self.model = PestClassifier(
            num_classes=self.config["model"]["num_classes"],
            pretrained=False,
            dropout=0.0,  # No dropout at inference
        ).to(self.device)
        
        ckpt = torch.load(model_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        
        self._trained_epoch = ckpt.get("epoch", "?")
        print(f"   Model loaded (epoch {self._trained_epoch})")

    def enable_quantization(self):
        """Triggers Int8 static quantization on the current model."""
        print("🛠️ Transforming model for Edge (Int8 Quantization)...")
        self.model = quantize_model(self.model)
        self.is_quantized = True
        self.device = torch.device("cpu")
        print("✅ Engine optimized for CPU/Edge deployment")
    
    def _preprocess(self, image_path: str) -> torch.Tensor:
        """Load and preprocess a single image."""
        img = np.array(Image.open(image_path).convert("RGB"))
        aug = self._val_transform(image=img)
        return aug["image"].unsqueeze(0).to(self.device)
    
    def _preprocess_tta(self, image_path: str) -> list:
        """Load image and apply all TTA transforms."""
        img = np.array(Image.open(image_path).convert("RGB"))
        tensors = []
        for t in self._tta_transforms[:self.tta_steps]:
            aug = t(image=img)
            tensors.append(aug["image"].unsqueeze(0))
        return torch.cat(tensors, dim=0).to(self.device)
    
    def _get_severity(self, confidence: float, predicted_class: str) -> str:
        """Map confidence to severity level."""
        if predicted_class == "Healthy":
            return "None"
        low_range  = self.severity_cfg["low"]
        med_range  = self.severity_cfg["medium"]
        if confidence >= med_range[1]:
            return "High"
        elif confidence >= low_range[1]:
            return "Medium"
        elif confidence >= low_range[0]:
            return "Low"
        return "None"
    
    @torch.no_grad()
    def predict(self, image_path: str, use_tta: bool = True,
                gps: dict = None) -> dict:
        """
        Run inference on a single image.
        
        Args:
            image_path: Path to JPEG/PNG image
            use_tta: Whether to use Test-Time Augmentation
            gps: Optional GPS dict {"lat": ..., "lon": ...}
        
        Returns:
            dict with prediction results
        """
        t0 = time.perf_counter()
        
        if use_tta:
            batch = self._preprocess_tta(image_path)
            if self.device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    logits = self.model(batch)
            else:
                logits = self.model(batch)
            probs = torch.softmax(logits, dim=1).mean(dim=0)
        else:
            tensor = self._preprocess(image_path)
            if self.device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    logits = self.model(tensor)
            else:
                logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0)
        
        probs_np = probs.cpu().numpy()
        pred_idx = int(probs_np.argmax())
        pred_class = self.classes[pred_idx]
        confidence = float(probs_np[pred_idx])
        
        elapsed_ms = (time.perf_counter() - t0) * 1000
        
        alert = (pred_class != "Healthy" and confidence >= self.threshold)
        severity = self._get_severity(confidence, pred_class)
        
        return {
            "image": Path(image_path).name,
            "predicted_class": pred_class,
            "confidence_scores": {
                cls: float(f"{probs_np[i]:.4f}")
                for i, cls in enumerate(self.classes)
            },
            "alert": alert,
            "severity": severity,
            "confidence": round(confidence, 4),
            "gps_coordinates": gps,
            "inference_time_ms": round(elapsed_ms, 2),
            "tta_used": use_tta,
        }
    
    def predict_batch(self, folder_path: str,
                      use_tta: bool = True) -> list:
        """
        Run inference on all images in a folder.
        
        Returns:
            list of prediction dicts, sorted by alert severity
        """
        folder = Path(folder_path)
        image_paths = [
            str(p) for p in folder.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]
        
        if not image_paths:
            return []
        
        print(f"🔍 Processing {len(image_paths)} images from {folder}...")
        results = []
        for img_path in image_paths:
            try:
                result = self.predict(img_path, use_tta=use_tta)
                results.append(result)
            except Exception as e:
                results.append({
                    "image": Path(img_path).name,
                    "error": str(e)
                })
        
        # Sort: alerts first, then by confidence descending
        results.sort(key=lambda r: (
            not r.get("alert", False),
            -r.get("confidence", 0)
        ))
        
        return results
    
    def predict_from_bytes(self, image_bytes: bytes,
                           filename: str = "upload.jpg") -> dict:
        """Run inference on raw image bytes (for Flask API)."""
        import io
        img = np.array(Image.open(io.BytesIO(image_bytes)).convert("RGB"))
        
        t0 = time.perf_counter()
        
        aug = self._val_transform(image=img)
        tensor = aug["image"].unsqueeze(0).to(self.device)
        
        if self.device.type == "cuda":
            with torch.amp.autocast("cuda"):
                logits = self.model(tensor)
        else:
            logits = self.model(tensor)
        
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        pred_idx = int(probs.argmax())
        pred_class = self.classes[pred_idx]
        confidence = float(probs[pred_idx])
        elapsed_ms = (time.perf_counter() - t0) * 1000
        
        alert = (pred_class != "Healthy" and confidence >= self.threshold)
        severity = self._get_severity(confidence, pred_class)
        
        return {
            "image": filename,
            "predicted_class": pred_class,
            "confidence_scores": {
                cls: float(f"{probs[i]:.4f}")
                for i, cls in enumerate(self.classes)
            },
            "alert": alert,
            "severity": severity,
            "confidence": round(confidence, 4),
            "gps_coordinates": None,
            "inference_time_ms": round(elapsed_ms, 2),
            "tta_used": False,
        }

    def generate_heatmap_bytes(self, image_bytes: bytes) -> bytes:
        """
        Generates a Grad-CAM heatmap overlay for the given image bytes.
        Returns the overlay image as JPEG bytes.
        """
        import io
        import cv2
        
        # Load and preprocess
        img_pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img_np = np.array(img_pil)
        
        aug = self._val_transform(image=img_np)
        tensor = aug["image"].unsqueeze(0).to(self.device)
        
        # Generate CAM
        # We need gradients enabled for Grad-CAM
        with torch.set_grad_enabled(True):
            cam_mask = self.model.generate_cam(tensor).cpu().numpy()
        
        # Resize mask to original image size
        cam_mask = cv2.resize(cam_mask, (img_np.shape[1], img_np.shape[0]))
        
        # Color map
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_mask), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Overlay
        overlay = cv2.addWeighted(img_np, 0.6, heatmap, 0.4, 0)
        
        # Convert back to bytes
        result_pil = Image.fromarray(overlay)
        buf = io.BytesIO()
        result_pil.save(buf, format="JPEG")
        return buf.getvalue()
