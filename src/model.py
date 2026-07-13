"""
Model Definition
================
EfficientNet-B3 fine-tuned for pest classification.
Includes Focal Loss for recall optimization.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class FocalLoss(nn.Module):
    """
    Focal Loss for binary/multi-class classification.
    Penalizes easy negatives, improves recall on hard examples.
    
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """
    def __init__(self, gamma: float = 2.0, alpha=None, reduction: str = "mean"):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha  # tensor of per-class weights
        self.reduction = reduction
    
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Cross-entropy per sample
        ce_loss = F.cross_entropy(logits, targets, weight=self.alpha,
                                  reduction="none")
        # p_t = probability of the true class
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


class PestClassifier(nn.Module):
    """
    EfficientNet-B3 fine-tuned for pest detection.
    
    Two-phase training:
      Phase 1: freeze backbone, train head only (fast convergence)
      Phase 2: unfreeze all layers (fine-tuning)
    """
    def __init__(self, num_classes: int = 2, pretrained: bool = True,
                 dropout: float = 0.3):
        super().__init__()
        
        # Load EfficientNet-B3 from timm
        self.backbone = timm.create_model(
            "efficientnet_b3",
            pretrained=pretrained,
            num_classes=0,          # Remove original head
            global_pool="avg",
        )
        
        # Get feature dimension
        in_features = self.backbone.num_features  # 1536 for B3
        
        # Custom classification head
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout / 2),
            nn.Linear(256, num_classes),
        )
        
        self.num_classes = num_classes
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.classifier(features)

    def generate_cam(self, x: torch.Tensor, target_class: int = None) -> torch.Tensor:
        """
        Generates a Grad-CAM heatmap for the input image.
        Uses the last convolutional layer of the EfficientNet backbone.
        """
        self.eval()
        
        # Get the last conv layer (conv_head in timm EfficientNet)
        last_conv = self.backbone.conv_head
        
        # Buffers for activations and gradients
        activations = None
        gradients = None
        
        def save_activation(module, input, output):
            nonlocal activations
            activations = output
            
        def save_gradient(module, grad_input, grad_output):
            nonlocal gradients
            gradients = grad_output[0]
            
        # Register hooks
        handle_a = last_conv.register_forward_hook(save_activation)
        handle_g = last_conv.register_full_backward_hook(save_gradient)
        
        # Forward pass
        logits = self.forward(x)
        
        if target_class is None:
            target_class = logits.argmax(dim=1).item()
            
        # Backward pass
        self.zero_grad()
        one_hot = torch.zeros_like(logits)
        one_hot[0][target_class] = 1
        logits.backward(gradient=one_hot, retain_graph=True)
        
        # Clean up hooks
        handle_a.remove()
        handle_g.remove()
        
        # Compute Grad-CAM
        # Average gradients across spatial dimensions (GAP)
        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)
        # Weighted sum of activations
        cam = torch.sum(weights * activations, dim=1, keepdim=True)
        # ReLU to keep only positive contributions
        cam = F.relu(cam)
        
        # Rescale to [0, 1]
        cam -= cam.min()
        cam /= (cam.max() + 1e-7)
        
        # Resize to input dimensions
        cam = F.interpolate(cam, size=x.shape[2:], mode='bilinear', align_corners=False)
        return cam.squeeze()
    
    def freeze_backbone(self):
        """Freeze backbone parameters — train head only."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        print("🔒 Backbone frozen — training head only")
    
    def unfreeze_backbone(self):
        """Unfreeze all parameters for full fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        print("🔓 Backbone unfrozen — fine-tuning all layers")
    
    def count_parameters(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable,
                "frozen": total - trainable}


def build_model(config: dict, device: torch.device,
                class_weights: torch.Tensor = None):
    """
    Build model and loss function from config.
    
    Returns:
        model: PestClassifier on device
        criterion: FocalLoss with class weights
    """
    num_classes = config["model"]["num_classes"]
    pretrained  = config["model"]["pretrained"]
    dropout     = config["model"]["dropout"]
    gamma       = config["training"]["focal_loss_gamma"]
    
    model = PestClassifier(
        num_classes=num_classes,
        pretrained=pretrained,
        dropout=dropout,
    ).to(device)
    
    # Move class weights to device
    alpha = class_weights.to(device) if class_weights is not None else None
    criterion = FocalLoss(gamma=gamma, alpha=alpha)
    
    params = model.count_parameters()
    print(f"\n🏗️  Model: EfficientNet-B3")
    print(f"   Total parameters:     {params['total']:,}")
    print(f"   Trainable parameters: {params['trainable']:,}")
    print(f"   Device: {device}")
    if device.type == "cuda":
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    return model, criterion


def quantize_model(model: nn.Module) -> nn.Module:
    """
    Performs static Int8 quantization on the model for CPU inference.
    Reduces memory footprint by ~4x and speeds up CPU inference.
    """
    import copy
    model_to_quantize = copy.deepcopy(model)
    model_to_quantize.eval()
    model_to_quantize.to("cpu")
    
    # Define quantization config
    model_to_quantize.qconfig = torch.quantization.get_default_qconfig('fbgemm')
    
    # Prepare for static quantization
    torch.quantization.prepare(model_to_quantize, inplace=True)
    
    # Calibration is normally done here with a small subset of data.
    # For this implementation, we use dummy data for structural setup.
    dummy_input = torch.randn(1, 3, 224, 224)
    model_to_quantize(dummy_input)
    
    # Convert to quantized version
    quantized_model = torch.quantization.convert(model_to_quantize, inplace=False)
    
    print("💎 Model quantized to Int8 (Static)")
    return quantized_model
