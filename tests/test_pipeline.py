"""
Unit Tests for Inference Pipeline
===================================
Run with: python -m pytest tests/ -v
"""
import sys
import json
import tempfile
import numpy as np
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).parent.parent))


# ── Dataset Tests ──────────────────────────────────────────────────────────────

def test_config_loads():
    """Config file must be loadable and have required keys."""
    import yaml
    with open("config.yaml") as f:
        config = yaml.safe_load(f)
    assert "classes" in config
    assert "paths" in config
    assert "model" in config
    assert "training" in config
    assert len(config["classes"]) >= 2


def test_focal_loss_shape():
    """FocalLoss must return scalar loss."""
    import torch
    from src.model import FocalLoss
    
    loss_fn = FocalLoss(gamma=2.0)
    logits = torch.randn(8, 2)
    labels = torch.randint(0, 2, (8,))
    loss = loss_fn(logits, labels)
    
    assert loss.ndim == 0, "Loss must be a scalar"
    assert loss.item() > 0, "Loss must be positive"


def test_focal_loss_with_weights():
    """FocalLoss with class weights must work."""
    import torch
    from src.model import FocalLoss
    
    weights = torch.tensor([1.0, 2.0])
    loss_fn = FocalLoss(gamma=2.0, alpha=weights)
    logits = torch.randn(4, 2)
    labels = torch.randint(0, 2, (4,))
    loss = loss_fn(logits, labels)
    
    assert not torch.isnan(loss), "Loss must not be NaN"


def test_model_forward_pass():
    """Model must produce correct output shape."""
    import torch
    from src.model import PestClassifier
    
    model = PestClassifier(num_classes=2, pretrained=False, dropout=0.0)
    model.eval()
    
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
    
    assert out.shape == (2, 2), f"Expected (2, 2), got {out.shape}"


def test_model_freeze_unfreeze():
    """Freeze/unfreeze must correctly toggle parameter gradients."""
    import torch
    from src.model import PestClassifier
    
    model = PestClassifier(num_classes=2, pretrained=False)
    
    model.freeze_backbone()
    backbone_params = list(model.backbone.parameters())
    assert all(not p.requires_grad for p in backbone_params), \
        "All backbone params must be frozen"
    
    model.unfreeze_backbone()
    assert all(p.requires_grad for p in backbone_params), \
        "All backbone params must be unfrozen"


def test_train_transforms():
    """Train transforms must return correct tensor shape."""
    import torch
    from src.dataset import get_train_transforms
    
    transform = get_train_transforms(image_size=224)
    img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    result = transform(image=img)
    tensor = result["image"]
    
    assert tensor.shape == (3, 224, 224), f"Expected (3,224,224), got {tensor.shape}"
    assert tensor.dtype == torch.float32


def test_val_transforms():
    """Val transforms must return correct tensor shape."""
    import torch
    from src.dataset import get_val_transforms
    
    transform = get_val_transforms(image_size=224)
    img = np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)
    result = transform(image=img)
    tensor = result["image"]
    
    assert tensor.shape == (3, 224, 224)


def test_compute_metrics():
    """Metrics computation must return expected keys."""
    from src.evaluate import compute_metrics
    
    y_true = [0, 0, 1, 1, 0, 1]
    y_pred = [0, 1, 1, 1, 0, 0]
    y_probs = [[0.9, 0.1], [0.3, 0.7], [0.2, 0.8],
               [0.1, 0.9], [0.8, 0.2], [0.6, 0.4]]
    
    metrics = compute_metrics(y_true, y_pred, y_probs)
    
    assert "accuracy" in metrics
    assert "recall_macro" in metrics
    assert "f1_macro" in metrics
    assert "f2_macro" in metrics
    assert "auc_roc" in metrics
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["f2_macro"] <= 1.0


def test_inference_output_format():
    """Inference result must have all required JSON fields."""
    import torch
    from src.inference import PestInferenceEngine
    
    # Mock the model loading
    with patch.object(PestInferenceEngine, '_load_model') as mock_load:
        engine = PestInferenceEngine.__new__(PestInferenceEngine)
        engine.config = {
            "classes": ["Healthy", "Spider_Mite"],
            "model": {"image_size": 224, "num_classes": 2, "dropout": 0.0},
            "paths": {"models_dir": "models"},
            "inference": {
                "alert_threshold": 0.60,
                "tta_steps": 5,
                "severity": {"low": [0.60, 0.75], "medium": [0.75, 0.90], "high": [0.90, 1.01]}
            }
        }
        engine.classes = ["Healthy", "Spider_Mite"]
        engine.img_size = 224
        engine.threshold = 0.60
        engine.tta_steps = 5
        engine.severity_cfg = {"low": [0.60, 0.75], "medium": [0.75, 0.90], "high": [0.90, 1.01]}
        engine.device = torch.device("cpu")
        
        # Mock model
        mock_model = MagicMock()
        mock_model.return_value = torch.tensor([[2.0, -1.0]])
        engine.model = mock_model
        
        from src.dataset import get_val_transforms
        engine._val_transform = get_val_transforms(224)
        
        # Create a temp image
        from PIL import Image
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            img = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
            img.save(f.name)
            
            result = engine.predict_from_bytes(open(f.name, 'rb').read())
        
        required_keys = ["image", "predicted_class", "confidence_scores",
                         "alert", "severity", "confidence", "inference_time_ms"]
        for key in required_keys:
            assert key in result, f"Missing key: {key}"
        
        assert result["predicted_class"] in ["Healthy", "Spider_Mite"]
        assert isinstance(result["alert"], bool)
        assert 0.0 <= result["confidence"] <= 1.0


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
