"""
EcoMind AI — Flask REST API
============================
Exposes the AI models as HTTP endpoints.

Endpoints:
  POST /predict-image   → Classify a waste image
  POST /predict-zone    → Predict zone risk level
  GET  /health          → Health check + model status
  GET  /classes         → List all waste classes
  GET  /zones           → List all monitored zones

Run with:
  python api/app.py

The API runs on http://localhost:5001 by default.
"""

import os
import sys
import json
import io
import base64
import traceback
from datetime import datetime

# Add parent directory to Python path so we can import our modules
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image

# ── Import our AI modules ─────────────────────────────────────────────────────
try:
    from waste_classifier import predict_image, WASTE_CLASSES
    CLASSIFIER_LOADED = True
except Exception as e:
    print(f"[API] ⚠️  Could not load image classifier: {e}")
    CLASSIFIER_LOADED = False

try:
    from zone_predictor import predict_zone, ZONE_LIST
    ZONE_MODEL_LOADED = True
except Exception as e:
    print(f"[API] ⚠️  Could not load zone predictor: {e}")
    ZONE_MODEL_LOADED = False

# ── Flask app setup ───────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})  # Allow all origins (for dev)

# ── Request logging middleware ────────────────────────────────────────────────
@app.before_request
def log_request():
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {request.method} {request.path}")

# ── Helper: error response ────────────────────────────────────────────────────
def error_response(message: str, status: int = 400) -> tuple:
    return jsonify({"success": False, "error": message}), status

def success_response(data: dict, status: int = 200) -> tuple:
    return jsonify({"success": True, "timestamp": datetime.utcnow().isoformat(), **data}), status

# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    """
    Health check endpoint.
    Returns model loading status and API version.
    """
    return success_response({
        "status":           "running",
        "version":          "1.0.0",
        "project":          "EcoMind AI",
        "classifier_ready": CLASSIFIER_LOADED,
        "zone_model_ready": ZONE_MODEL_LOADED,
        "waste_classes":    WASTE_CLASSES if CLASSIFIER_LOADED else [],
        "zones":            ZONE_LIST if ZONE_MODEL_LOADED else [],
    })


@app.route("/classes", methods=["GET"])
def get_classes():
    """Return all waste categories the classifier knows."""
    return success_response({"classes": WASTE_CLASSES})


@app.route("/zones", methods=["GET"])
def get_zones():
    """Return all geographic zones the zone model covers."""
    return success_response({"zones": ZONE_LIST})


@app.route("/predict-image", methods=["POST"])
def predict_image_endpoint():
    """
    Classify a waste image.

    Accepts (multipart form OR JSON with base64):
      - Form: file field named 'image'
      - JSON: { "image_base64": "data:image/jpeg;base64,..." }

    Returns:
      {
        "class": "plastic",
        "confidence": 0.87,
        "probabilities": { "plastic": 0.87, ... }
      }
    """
    if not CLASSIFIER_LOADED:
        return error_response("Image classifier model not loaded. Run training first.", 503)

    img = None

    # ── Option 1: multipart file upload ──────────────────────────────────────
    if "image" in request.files:
        file = request.files["image"]
        if file.filename == "":
            return error_response("No file selected.")
        try:
            img = Image.open(file.stream).convert("RGB")
        except Exception:
            return error_response("Invalid image file. Supported formats: JPEG, PNG, WebP.")

    # ── Option 2: base64 JSON payload ─────────────────────────────────────────
    elif request.is_json:
        data = request.get_json()
        b64  = data.get("image_base64", "")
        if not b64:
            return error_response("Missing 'image_base64' field in JSON body.")
        try:
            # Strip data URL prefix if present
            if "," in b64:
                b64 = b64.split(",", 1)[1]
            img_bytes = base64.b64decode(b64)
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        except Exception:
            return error_response("Could not decode base64 image.")

    else:
        return error_response(
            "Send image as multipart form-data (field: 'image') "
            "or JSON body with 'image_base64'."
        )

    # ── Run prediction ────────────────────────────────────────────────────────
    try:
        result = predict_image(img)
        return success_response(result)
    except Exception as e:
        traceback.print_exc()
        return error_response(f"Prediction failed: {str(e)}", 500)


@app.route("/predict-zone", methods=["POST"])
def predict_zone_endpoint():
    """
    Predict waste accumulation risk for a zone.

    Body (JSON):
      {
        "zone":          "Zone_A1",         (required)
        "month":         7,                 (1–12)
        "day_of_week":   5,                 (0=Mon, 6=Sun)
        "temperature":   35.0,              (°C)
        "rainfall_mm":   0.0,
        "population":    85000,
        "events_nearby": 3,
        "prev_week_kg":  1200.0
      }

    Returns:
      {
        "risk_level": "HIGH",
        "confidence": 0.91,
        "estimated_waste_kg": 1823.5,
        "probabilities": { "HIGH": 0.91, "MEDIUM": 0.07, "LOW": 0.02 },
        "top_factors": [...]
      }
    """
    if not ZONE_MODEL_LOADED:
        return error_response("Zone predictor model not loaded. Run training first.", 503)

    if not request.is_json:
        return error_response("Content-Type must be application/json.")

    data = request.get_json()

    # Validate required field
    zone = data.get("zone")
    if not zone:
        return error_response("Missing required field: 'zone'.")
    if zone not in ZONE_LIST:
        return error_response(
            f"Unknown zone '{zone}'. Valid zones: {ZONE_LIST}"
        )

    try:
        result = predict_zone(data)
        return success_response(result)
    except Exception as e:
        traceback.print_exc()
        return error_response(f"Zone prediction failed: {str(e)}", 500)


@app.route("/batch-predict-zones", methods=["POST"])
def batch_predict_zones():
    """
    Predict risk for multiple zones in one request.
    Body: { "zones": [ {zone data}, {zone data}, ... ] }
    """
    if not ZONE_MODEL_LOADED:
        return error_response("Zone predictor not loaded.", 503)

    if not request.is_json:
        return error_response("Content-Type must be application/json.")

    data  = request.get_json()
    zones = data.get("zones", [])
    if not zones or not isinstance(zones, list):
        return error_response("Missing or invalid 'zones' array.")

    results = []
    for z in zones:
        try:
            results.append({"success": True, **predict_zone(z)})
        except Exception as e:
            results.append({"success": False, "zone": z.get("zone"), "error": str(e)})

    return success_response({"results": results, "count": len(results)})


# ── 404 / 500 handlers ────────────────────────────────────────────────────────
@app.errorhandler(404)
def not_found(e):
    return error_response("Endpoint not found.", 404)

@app.errorhandler(500)
def internal_error(e):
    return error_response("Internal server error.", 500)

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("AI_API_PORT", 5001))
    print(f"\n{'='*50}")
    print(f"  EcoMind AI — Flask API")
    print(f"  Running on http://localhost:{port}")
    print(f"  Classifier: {'✅ Ready' if CLASSIFIER_LOADED else '❌ Not loaded'}")
    print(f"  Zone Model: {'✅ Ready' if ZONE_MODEL_LOADED else '❌ Not loaded'}")
    print(f"{'='*50}\n")
    app.run(host="0.0.0.0", port=port, debug=True)
