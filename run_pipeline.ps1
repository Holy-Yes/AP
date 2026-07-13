# AgroPest AI — Full Pipeline Runner
# =====================================
# Run this script to execute the complete pest detection pipeline.
# Usage: .\run_pipeline.ps1
# Usage (quick): .\run_pipeline.ps1 -Quick

param(
    [switch]$Quick,
    [switch]$SkipInstall,
    [switch]$DashboardOnly
)

$ErrorActionPreference = "Stop"
$ProjectRoot = $PSScriptRoot

Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  AgroPest AI — CNN Pest Detection Pipeline" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

Set-Location $ProjectRoot

# ── Step 0: Install dependencies ─────────────────────────────────────────────
if (-not $SkipInstall -and -not $DashboardOnly) {
    Write-Host "📦 Step 0: Installing Python dependencies..." -ForegroundColor Yellow
    pip install -r requirements.txt --quiet
    if ($LASTEXITCODE -ne 0) { Write-Host "❌ pip install failed" -ForegroundColor Red; exit 1 }
    Write-Host "✅ Dependencies installed" -ForegroundColor Green
    Write-Host ""
}

if ($DashboardOnly) {
    Write-Host "🌐 Starting web dashboard..." -ForegroundColor Cyan
    python app.py
    exit 0
}

# ── Step 1: Dataset Analysis ──────────────────────────────────────────────────
Write-Host "🔍 Step 1: Analyzing dataset..." -ForegroundColor Yellow
python src/dataset_analysis.py
if ($LASTEXITCODE -ne 0) { Write-Host "❌ Dataset analysis failed" -ForegroundColor Red; exit 1 }

# ── Step 2: Prepare Dataset ───────────────────────────────────────────────────
Write-Host "✂️  Step 2: Preparing train/val/test splits..." -ForegroundColor Yellow
python src/prepare_dataset.py
if ($LASTEXITCODE -ne 0) { Write-Host "❌ Dataset preparation failed" -ForegroundColor Red; exit 1 }

# ── Step 3: Train Model ───────────────────────────────────────────────────────
Write-Host ""
if ($Quick) {
    Write-Host "⚡ Step 3: Quick training (5 epochs, 20% data)..." -ForegroundColor Yellow
    python src/train.py --quick
}
else {
    Write-Host "🚀 Step 3: Training EfficientNet-B3 on GPU..." -ForegroundColor Yellow
    python src/train.py
}
if ($LASTEXITCODE -ne 0) { Write-Host "❌ Training failed" -ForegroundColor Red; exit 1 }

# ── Step 4: Evaluate ──────────────────────────────────────────────────────────
Write-Host ""
Write-Host "📊 Step 4: Evaluating on test set..." -ForegroundColor Yellow
python src/evaluate.py
if ($LASTEXITCODE -ne 0) { Write-Host "❌ Evaluation failed" -ForegroundColor Red; exit 1 }

# ── Step 5: Benchmark ─────────────────────────────────────────────────────────
Write-Host ""
Write-Host "⏱️  Step 5: Benchmarking inference latency..." -ForegroundColor Yellow
python src/benchmark.py
if ($LASTEXITCODE -ne 0) { Write-Host "❌ Benchmark failed" -ForegroundColor Red; exit 1 }

# ── Step 6: Generate PDF Report ───────────────────────────────────────────────
Write-Host ""
Write-Host "📄 Step 6: Generating professional PDF report..." -ForegroundColor Yellow
python src/evaluate.py --split train
python src/report_generator.py
if ($LASTEXITCODE -ne 0) { Write-Host "❌ Report generation failed" -ForegroundColor Red; exit 1 }

# ── Step 7: Launch Dashboard ──────────────────────────────────────────────────
Write-Host ""
Write-Host "============================================================" -ForegroundColor Green
Write-Host "  ✅ Pipeline complete!" -ForegroundColor Green
Write-Host "  Check outputs/ for confusion matrix and reports." -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Green
Write-Host ""
Write-Host "🌐 Starting web dashboard at http://localhost:5000 ..." -ForegroundColor Cyan
Write-Host "   Press Ctrl+C to stop." -ForegroundColor Gray
Write-Host ""
python app.py
