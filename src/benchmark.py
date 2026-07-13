"""
Inference Benchmark Script
===========================
Measures latency over 100 test images.
Reports avg, p50, p95, p99 latency and throughput.

Usage:
    python src/benchmark.py
"""
import sys
import json
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
import yaml
from src.inference import PestInferenceEngine


def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def run_benchmark(config, n_images: int = 100):
    engine = PestInferenceEngine()
    
    # Collect test images
    data_dir = Path(config["paths"]["data_dir"]) / "test"
    image_paths = []
    for cls_dir in data_dir.iterdir():
        if cls_dir.is_dir():
            for img in cls_dir.iterdir():
                if img.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    image_paths.append(str(img))
    
    if not image_paths:
        print("❌ No test images found. Run prepare_dataset.py first.")
        return
    
    # Sample up to n_images
    import random
    random.shuffle(image_paths)
    image_paths = image_paths[:n_images]
    
    print(f"\n⏱️  Benchmarking inference on {len(image_paths)} images...")
    print(f"   Device: {engine.device}")
    print(f"   TTA: disabled for latency benchmark\n")
    
    # Warm-up (3 runs)
    for p in image_paths[:3]:
        engine.predict(p, use_tta=False)
    
    # Benchmark
    latencies = []
    for i, img_path in enumerate(image_paths):
        t0 = time.perf_counter()
        result = engine.predict(img_path, use_tta=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        latencies.append(elapsed_ms)
        
        if (i + 1) % 20 == 0:
            print(f"  Processed {i+1}/{len(image_paths)} images...")
    
    latencies = np.array(latencies)
    
    results = {
        "n_images": len(latencies),
        "device": str(engine.device),
        "latency_ms": {
            "mean":  float(np.mean(latencies)),
            "std":   float(np.std(latencies)),
            "min":   float(np.min(latencies)),
            "p50":   float(np.percentile(latencies, 50)),
            "p95":   float(np.percentile(latencies, 95)),
            "p99":   float(np.percentile(latencies, 99)),
            "max":   float(np.max(latencies)),
        },
        "throughput_fps": float(1000 / np.mean(latencies)),
        "meets_1s_target": bool(np.percentile(latencies, 95) < 1000),
    }
    
    # Print report
    print(f"\n{'='*55}")
    print(f"  INFERENCE BENCHMARK RESULTS")
    print(f"{'='*55}")
    print(f"  Images tested:    {results['n_images']}")
    print(f"  Device:           {results['device']}")
    print(f"\n  Latency (single image, no TTA):")
    print(f"  {'Mean':<20} {results['latency_ms']['mean']:>8.1f} ms")
    print(f"  {'Std Dev':<20} {results['latency_ms']['std']:>8.1f} ms")
    print(f"  {'P50 (median)':<20} {results['latency_ms']['p50']:>8.1f} ms")
    print(f"  {'P95':<20} {results['latency_ms']['p95']:>8.1f} ms")
    print(f"  {'P99':<20} {results['latency_ms']['p99']:>8.1f} ms")
    print(f"  {'Max':<20} {results['latency_ms']['max']:>8.1f} ms")
    print(f"\n  Throughput:       {results['throughput_fps']:.1f} FPS")
    
    target_ok = results["meets_1s_target"]
    print(f"\n  PRD Target (<1s at P95): "
          f"{'✅ PASS' if target_ok else '❌ FAIL'} "
          f"({results['latency_ms']['p95']:.0f}ms)")
    print(f"{'='*55}\n")
    
    # Save
    out_dir = Path(config["paths"]["outputs_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "benchmark_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  💾 Results saved to {out_path}")
    
    return results


if __name__ == "__main__":
    config = load_config()
    run_benchmark(config)
