"""
Flask REST API for Pest Detection
===================================
Serves the web dashboard and provides REST endpoints for inference.

Endpoints:
    GET  /              → Dashboard UI
    POST /predict       → Single image upload → JSON result
    POST /predict_batch → Folder path → batch results
    GET  /health        → Health check
    GET  /classes       → Available classes

Usage:
    python app.py
    # Open http://localhost:5000
"""
import sys
import json
import traceback
from pathlib import Path
from src.batch_reporter import generate_batch_report

from flask import Flask, request, jsonify, send_from_directory, Response, send_file

sys.path.insert(0, str(Path(__file__).parent))
import yaml

app = Flask(__name__, static_folder="dashboard")

# Global inference engine (lazy-loaded)
_engine = None
_config = None


def get_config():
    global _config
    if _config is None:
        with open("config.yaml") as f:
            _config = yaml.safe_load(f)
    return _config


def get_engine():
    global _engine
    if _engine is None:
        from src.inference import PestInferenceEngine
        _engine = PestInferenceEngine("config.yaml")
    return _engine


# ─── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("dashboard", "index.html")


@app.route("/health")
def health():
    config = get_config()
    model_exists = (Path(config["paths"]["models_dir"]) / "best_model.pth").exists()
    return jsonify({
        "status": "ok",
        "model_loaded": model_exists,
        "classes": config["classes"],
        "device": "cuda" if _engine and _engine.device.type == "cuda" else "cpu",
    })


@app.route("/classes")
def classes():
    config = get_config()
    return jsonify({"classes": config["classes"]})


@app.route("/predict", methods=["POST"])
def predict():
    """
    Single image prediction.
    Accepts multipart/form-data with 'image' file field.
    Optional form fields: lat, lon (GPS coordinates)
    """
    if "image" not in request.files:
        return jsonify({"error": "No image file provided"}), 400
    
    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400
    
    allowed = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    if Path(file.filename).suffix.lower() not in allowed:
        return jsonify({"error": f"Unsupported file type. Use: {allowed}"}), 400
    
    try:
        engine = get_engine()
        image_bytes = file.read()
        result = engine.predict_from_bytes(image_bytes, filename=file.filename)
        
        # Attach GPS if provided
        lat = request.form.get("lat")
        lon = request.form.get("lon")
        if lat and lon:
            result["gps_coordinates"] = {"lat": float(lat), "lon": float(lon)}
        
        return jsonify(result)
    
    except FileNotFoundError as e:
        return jsonify({"error": str(e), "hint": "Run train.py first"}), 503
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    """
    Batch prediction from a folder path.
    JSON body: {"folder_path": "/path/to/images", "use_tta": true}
    """
    data = request.get_json()
    if not data or "folder_path" not in data:
        return jsonify({"error": "JSON body with 'folder_path' required"}), 400
    
    folder_path = data["folder_path"]
    use_tta = data.get("use_tta", False)
    
    if not Path(folder_path).exists():
        return jsonify({"error": f"Folder not found: {folder_path}"}), 404
    
    try:
        engine = get_engine()
        results = engine.predict_batch(folder_path, use_tta=use_tta)
        
        alerts = [r for r in results if r.get("alert")]
        return jsonify({
            "total": len(results),
            "alerts": len(alerts),
            "results": results,
        })
    
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/explain", methods=["POST"])
def explain():
    """Generates a Grad-CAM heatmap for the uploaded image."""
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
    
    file = request.files["image"]
    img_bytes = file.read()
    
    try:
        engine = get_engine()
        heatmap_bytes = engine.generate_heatmap_bytes(img_bytes)
        return Response(heatmap_bytes, mimetype="image/jpeg")
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/optimize", methods=["POST"])
def optimize():
    """Triggers Int8 quantization on the engine."""
    try:
        engine = get_engine()
        engine.enable_quantization()
        return jsonify({"status": "optimized", "device": "cpu", "precision": "int8"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/batch-report", methods=["POST"])
def batch_report():
    """Generates a batch report from provided results."""
    data = request.json
    if not data or "results" not in data:
        return jsonify({"error": "No results provided"}), 400
    
    output_path = Path("outputs/latest_batch_summary.pdf")
    try:
        generate_batch_report(data["results"], str(output_path))
        return send_file(str(output_path), as_attachment=True)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/samples/<path:filename>")
def get_sample_image(filename):
    """Serves sample images from the PlantVillage dataset."""
    dataset_root = get_config()["paths"]["dataset_root"]
    return send_from_directory(dataset_root, filename)


@app.route("/api/demo-samples")
def demo_samples():
    """Returns metadata about available demo images."""
    samples = [
        {
            "id": "healthy_tomato",
            "name": "Healthy Tomato Leaf",
            "path": "Tomato_healthy/000146ff-92a4-4db6-90ad-8fce2ae4fddd___GH_HL Leaf 259.1.JPG",
            "label": "Healthy"
        },
        {
            "id": "spider_mite_tomato",
            "name": "Spider Mite Infestation",
            "path": "Tomato_Spider_mites_Two_spotted_spider_mite/002835d1-c18e-4471-aa6e-8d8c29585e9b___Com.G_SpM_FL 8584.JPG",
            "label": "Spider Mite"
        }
    ]
    return jsonify(samples)


@app.route("/dashboard/<path:filename>")
def dashboard_static(filename):
    return send_from_directory("dashboard", filename)


# ─── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    config = get_config()
    host  = config["dashboard"]["host"]
    port  = config["dashboard"]["port"]
    debug = config["dashboard"]["debug"]
    
    print(f"\n🌐 Starting Pest Detection Dashboard")
    print(f"   URL: http://localhost:{port}")
    print(f"   API: http://localhost:{port}/predict")
    
    import sys
    arg_port = int(sys.argv[sys.argv.index('--port') + 1]) if '--port' in sys.argv else port
    app.run(host=host, port=arg_port, debug=debug)
