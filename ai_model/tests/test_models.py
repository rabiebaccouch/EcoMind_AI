"""
EcoMind AI — Model Test Suite
===============================
Verifies that both AI models are trained, loadable, and produce correct outputs.
Run: python tests/test_models.py
"""

import sys
import os
import json
import numpy as np
from PIL import Image
import io

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

# ── Test colors ───────────────────────────────────────────────────────────────
GREEN = "\033[92m"
RED   = "\033[91m"
BLUE  = "\033[94m"
RESET = "\033[0m"
BOLD  = "\033[1m"

passed = 0
failed = 0

def test(name, fn):
    global passed, failed
    try:
        fn()
        print(f"  {GREEN}✅ PASS{RESET}  {name}")
        passed += 1
    except AssertionError as e:
        print(f"  {RED}❌ FAIL{RESET}  {name}")
        print(f"         → {e}")
        failed += 1
    except Exception as e:
        print(f"  {RED}❌ ERROR{RESET} {name}")
        print(f"         → {type(e).__name__}: {e}")
        failed += 1

def assert_eq(a, b, msg=""):
    assert a == b, f"{msg} — expected {b!r}, got {a!r}"

def assert_range(v, lo, hi, msg=""):
    assert lo <= v <= hi, f"{msg} — {v} not in [{lo}, {hi}]"

def assert_keys(d, keys, msg=""):
    for k in keys:
        assert k in d, f"{msg} — missing key {k!r}"

# ── Create a small test image ─────────────────────────────────────────────────
def make_test_image(color=(100, 180, 200)):
    """Returns a PIL Image with a solid color (like a plastic-colored waste)."""
    arr = np.full((64, 64, 3), color, dtype=np.uint8)
    return Image.fromarray(arr, "RGB")

def make_test_bytes(color=(100, 180, 200)):
    """Returns a JPEG byte string."""
    img = make_test_image(color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()

# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{BOLD}{BLUE}{'='*50}{RESET}")
print(f"{BOLD}{BLUE}  EcoMind AI — Model Test Suite{RESET}")
print(f"{BOLD}{BLUE}{'='*50}{RESET}\n")

# ── Suite 1: Image Classifier ─────────────────────────────────────────────────
print(f"{BOLD}Suite 1: Waste Image Classifier{RESET}")

def test_classifier_import():
    from waste_classifier import predict_image, WASTE_CLASSES, load_model
    assert len(WASTE_CLASSES) > 0, "WASTE_CLASSES is empty"
test("Classifier module imports without error", test_classifier_import)

def test_model_files_exist():
    assert os.path.exists("models/waste_classifier.pkl"), "waste_classifier.pkl not found — run training first"
    assert os.path.exists("models/label_encoder.pkl"),    "label_encoder.pkl not found"
    assert os.path.exists("models/classifier_meta.json"), "classifier_meta.json not found"
test("Model files exist on disk", test_model_files_exist)

def test_classifier_meta():
    with open("models/classifier_meta.json") as f:
        meta = json.load(f)
    assert_keys(meta, ["classes","n_features","test_accuracy","cv_mean"], "classifier_meta")
    assert_range(meta["test_accuracy"], 0.70, 1.0, "test_accuracy")
    assert meta["n_features"] == 105, f"Expected 105 features, got {meta['n_features']}"
test("Classifier metadata is valid", test_classifier_meta)

def test_predict_from_pil():
    from waste_classifier import predict_image, WASTE_CLASSES
    img    = make_test_image()
    result = predict_image(img)
    assert_keys(result, ["class","confidence","probabilities"], "predict_image result")
    assert result["class"] in WASTE_CLASSES, f"Unknown class: {result['class']}"
    assert_range(result["confidence"], 0.0, 1.0, "confidence")
    assert len(result["probabilities"]) == len(WASTE_CLASSES), "Wrong number of probabilities"
    assert abs(sum(result["probabilities"].values()) - 1.0) < 0.01, "Probabilities don't sum to ~1"
test("Predict from PIL.Image works", test_predict_from_pil)

def test_predict_from_bytes():
    from waste_classifier import predict_image
    img_bytes = make_test_bytes()
    result    = predict_image(img_bytes)
    assert_keys(result, ["class","confidence","probabilities"], "bytes prediction")
    assert_range(result["confidence"], 0.0, 1.0, "confidence from bytes")
test("Predict from raw bytes works", test_predict_from_bytes)

def test_predict_from_path():
    from waste_classifier import predict_image
    # Use one of the generated training images
    test_path = "data/images/plastic/plastic_0000.png"
    if os.path.exists(test_path):
        result = predict_image(test_path)
        assert_keys(result, ["class","confidence","probabilities"])
        # plastic image should be classified as plastic (high confidence on clean data)
        assert result["class"] == "plastic", f"Expected plastic, got {result['class']}"
test("Predict from file path works", test_predict_from_path)

def test_all_classes_predictable():
    """Every class should be predictable from a generated sample image."""
    from waste_classifier import predict_image, WASTE_CLASSES
    for cls in WASTE_CLASSES:
        path = f"data/images/{cls}/{cls}_0001.png"
        if os.path.exists(path):
            result = predict_image(path)
            assert result["class"] == cls, f"Wrong prediction for {cls}: got {result['class']}"
test("All waste classes predict correctly", test_all_classes_predictable)

# ── Suite 2: Zone Predictor ───────────────────────────────────────────────────
print(f"\n{BOLD}Suite 2: Zone Waste Predictor{RESET}")

def test_zone_import():
    from zone_predictor import predict_zone, ZONE_LIST
    assert len(ZONE_LIST) > 0, "ZONE_LIST is empty"
test("Zone predictor module imports", test_zone_import)

def test_zone_files_exist():
    assert os.path.exists("models/zone_classifier.pkl"), "zone_classifier.pkl not found"
    assert os.path.exists("models/zone_regressor.pkl"),  "zone_regressor.pkl not found"
    assert os.path.exists("models/zone_encoder.pkl"),    "zone_encoder.pkl not found"
    assert os.path.exists("models/zone_meta.json"),      "zone_meta.json not found"
test("Zone model files exist on disk", test_zone_files_exist)

def test_zone_meta():
    with open("models/zone_meta.json") as f:
        meta = json.load(f)
    assert_keys(meta, ["features","classes","accuracy","mae_kg","feature_importance"])
    assert_range(meta["accuracy"], 0.70, 1.0, "zone accuracy")
    assert meta["mae_kg"] < 500, f"MAE too high: {meta['mae_kg']} kg"
test("Zone metadata is valid", test_zone_meta)

SAMPLE_INPUT = {
    "zone": "Zone_A1", "month": 7, "day_of_week": 5,
    "temperature": 35.0, "rainfall_mm": 0.0,
    "population": 85000, "events_nearby": 3, "prev_week_kg": 1200.0,
}

def test_zone_predict_output_shape():
    from zone_predictor import predict_zone
    result = predict_zone(SAMPLE_INPUT)
    assert_keys(result, ["zone","risk_level","confidence","estimated_waste_kg",
                          "probabilities","top_factors","input_summary"])
test("predict_zone returns correct keys", test_zone_predict_output_shape)

def test_zone_risk_valid():
    from zone_predictor import predict_zone
    result = predict_zone(SAMPLE_INPUT)
    assert result["risk_level"] in ["LOW","MEDIUM","HIGH"], f"Invalid risk: {result['risk_level']}"
    assert_range(result["confidence"], 0.0, 1.0, "confidence")
    assert result["estimated_waste_kg"] >= 0, "Negative waste estimate"
test("predict_zone returns valid risk level", test_zone_risk_valid)

def test_zone_probabilities_sum():
    from zone_predictor import predict_zone
    result = predict_zone(SAMPLE_INPUT)
    prob_sum = sum(result["probabilities"].values())
    assert abs(prob_sum - 1.0) < 0.02, f"Probabilities sum to {prob_sum}, expected ~1.0"
test("Zone probabilities sum to ~1.0", test_zone_probabilities_sum)

def test_all_zones_work():
    from zone_predictor import predict_zone, ZONE_LIST
    for zone in ZONE_LIST:
        inp = {**SAMPLE_INPUT, "zone": zone}
        result = predict_zone(inp)
        assert result["risk_level"] in ["LOW","MEDIUM","HIGH"], f"Bad risk for {zone}"
test("All zones can be predicted", test_all_zones_work)

def test_high_risk_scenario():
    """Hot day + big crowd + no rain should predict HIGH risk."""
    from zone_predictor import predict_zone
    hot_input = {
        "zone": "Zone_A1", "month": 7, "day_of_week": 6,
        "temperature": 42, "rainfall_mm": 0,
        "population": 120000, "events_nearby": 5, "prev_week_kg": 2000,
    }
    result = predict_zone(hot_input)
    # We expect HIGH, but at minimum MEDIUM
    assert result["risk_level"] in ["HIGH","MEDIUM"], \
        f"Expected HIGH/MEDIUM for extreme input, got {result['risk_level']}"
test("Extreme input → HIGH/MEDIUM risk (sanity check)", test_high_risk_scenario)

def test_low_risk_scenario():
    """Small town, rainy day, no events → LOW risk."""
    from zone_predictor import predict_zone
    calm_input = {
        "zone": "Zone_C1", "month": 1, "day_of_week": 2,
        "temperature": 12, "rainfall_mm": 40,
        "population": 5000, "events_nearby": 0, "prev_week_kg": 80,
    }
    result = predict_zone(calm_input)
    assert result["risk_level"] in ["LOW","MEDIUM"], \
        f"Expected LOW/MEDIUM for calm input, got {result['risk_level']}"
test("Calm input → LOW/MEDIUM risk (sanity check)", test_low_risk_scenario)

# ── Suite 3: Feature Extraction ───────────────────────────────────────────────
print(f"\n{BOLD}Suite 3: Feature Extraction{RESET}")

def test_feature_dim():
    from waste_classifier import extract_features
    img    = make_test_image()
    feats  = extract_features(img)
    assert feats.shape == (105,), f"Expected (105,), got {feats.shape}"
test("Feature vector has 105 dimensions", test_feature_dim)

def test_features_different_classes():
    """Different colored images should produce different feature vectors."""
    from waste_classifier import extract_features
    blue_img  = make_test_image((70, 130, 180))    # plastic
    green_img = make_test_image((34, 139,  34))    # organic
    f1 = extract_features(blue_img)
    f2 = extract_features(green_img)
    dist = np.linalg.norm(f1 - f2)
    assert dist > 5, f"Feature vectors too similar (dist={dist:.2f}) — extraction may be broken"
test("Different classes produce different features", test_features_different_classes)

# ── Summary ───────────────────────────────────────────────────────────────────
total = passed + failed
print(f"\n{BOLD}{'='*50}{RESET}")
print(f"{BOLD}Results: {GREEN}{passed} passed{RESET} / {RED if failed else GREEN}{failed} failed{RESET} / {total} total{RESET}")
if failed == 0:
    print(f"{GREEN}{BOLD}🎉 All tests passed! Models are production-ready.{RESET}")
else:
    print(f"{RED}❌ Some tests failed. Check training output above.{RESET}")
    sys.exit(1)
print(f"{BOLD}{'='*50}{RESET}\n")
