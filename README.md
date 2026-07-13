# CNN Pest Detection Module v1.0

GPU-accelerated CNN pest detection system built on **EfficientNet-B3** fine-tuned on PlantVillage data. Detects **Spider Mite** infestations vs. **Healthy** plants with ≥92% accuracy target.

## Project Structure

```
AP/
├── config.yaml              # Central configuration
├── requirements.txt         # Python dependencies
├── app.py                   # Flask web dashboard API
├── run_pipeline.ps1         # One-command pipeline runner
├── src/
│   ├── dataset_analysis.py  # Dataset statistics
│   ├── prepare_dataset.py   # Train/val/test split creation
│   ├── dataset.py           # PyTorch Dataset + Albumentations
│   ├── model.py             # EfficientNet-B3 + Focal Loss
│   ├── train.py             # GPU training script
│   ├── inference.py         # Inference engine (TTA + JSON)
│   ├── benchmark.py         # Latency benchmark
│   └── report_generator.py  # Professional PDF reporting
├── dashboard/
│   └── index.html           # Premium dark-mode web UI
├── tests/
│   └── test_pipeline.py     # Unit tests
├── data/                    # Auto-created by prepare_dataset.py
├── models/                  # Saved model checkpoints
├── logs/                    # Training CSV logs
└── outputs/                 # Confusion matrices, reports
```

## Setup

### 1. Install Dependencies

```powershell
pip install -r requirements.txt
```

> **GPU Note**: Ensure you have CUDA-compatible PyTorch installed. The system auto-detects your RTX 4050 GPU.

### 2. Run the Full Pipeline

```powershell
.\run_pipeline.ps1
```

Or step by step:

```powershell
# Step 1: Analyze dataset
python src/dataset_analysis.py

# Step 2: Prepare train/val/test splits
python src/prepare_dataset.py

# Step 3: Train model (GPU-accelerated)
python src/train.py

# Step 4: Evaluate on test set
python src/evaluate.py

# Step 5: Benchmark inference latency
python src/benchmark.py

# Step 6: Generate professional PDF report
python src/evaluate.py --split train
python src/report_generator.py

# Step 7: Launch web dashboard
python app.py
```

### Quick Validation (5 epochs, 20% data)

```powershell
python src/train.py --quick
```

## Training Configuration

| Parameter | Value |
|---|---|
| Architecture | EfficientNet-B3 (ImageNet pretrained) |
| Loss Function | Focal Loss (γ=2, class-weighted) |
| Optimizer | AdamW (lr=3e-4, wd=1e-4) |
| LR Schedule | 5-epoch warmup → cosine decay |
| Batch Size | 64 (GPU) |
| Epochs | 50 (early stopping patience=10) |
| Image Size | 224×224 |
| Augmentation | Flip, Rotate, Blur, Brightness, Perspective |

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Web dashboard |
| `GET` | `/health` | Model status |
| `POST` | `/predict` | Single image upload |
| `POST` | `/predict_batch` | Batch folder inference |

### Example API Call

```bash
curl -X POST http://localhost:5000/predict \
  -F "image=@field_photo.jpg"
```

**Response:**
```json
{
  "predicted_class": "Spider_Mite",
  "confidence_scores": {"Healthy": 0.08, "Spider_Mite": 0.92},
  "alert": true,
  "severity": "High",
  "confidence": 0.92,
  "inference_time_ms": 45.2
}
```

#### `POST /api/explain`
Returns a Grad-CAM heatmap overlay for the uploaded image.
```bash
curl -X POST http://localhost:5000/api/explain \
  -F "image=@leaf.jpg" --output diagnostic.jpg
```

## Performance Targets (PRD)

| Metric | Target | Status |
|---|---|---|
| Overall Accuracy | ≥ 92% | Evaluated after training |
| Recall (macro) | ≥ 88% | Evaluated after training |
| F2 Score | ≥ 0.87 | Evaluated after training |
| Inference Latency P95 | < 1000ms | Benchmarked after training |

## Extending to More Classes

When aphid/locust images become available:
1. Add folders to `PlantVillage/` directory
2. Update `class_mapping` in `config.yaml`
3. Update `classes` list in `config.yaml`
4. Re-run `prepare_dataset.py` and `train.py`

## Features

- **Real-time Dashboard**: Premium dark-mode UI with live status and history.
- **Demo Mode**: Built-in samples to test the model instantly.
- **AI Explainability**: Grad-CAM heatmaps to visualize defect attribution.
- **Automated Reporting**: Generates professional PDF reports with confusion matrices.
- **Docker Ready**: One-command production deployment.
- **GPU Acceleration**: Optimized for high-throughput inference on NVIDIA hardware.

## Production Deployment (Docker)

```bash
docker build -t agropest-ai .
docker run -p 5000:5000 agropest-ai
```

## Phase 3 Roadmap (Planned)

- [ ] **Quantization**: Int8 quantization for edge device deployment (Mobile/Embedded).
- [ ] **Batch PDF reports**: Generate a summary report for a folder of field images.
- [ ] **Cloud Integration**: AWS S3/Azure Blob Storage hooks for automated data logging.
