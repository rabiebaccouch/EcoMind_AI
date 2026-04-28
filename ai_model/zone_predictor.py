"""
EcoMind AI — Zone Waste Accumulation Predictor
================================================
Predicts whether a geographic zone will experience HIGH, MEDIUM, or LOW
waste accumulation based on contextual features.

Model: Gradient Boosting Classifier (scikit-learn)
  - Handles non-linear interactions between features
  - Robust to outliers and missing values
  - Provides feature importance for explainability

Input features:
  zone, month, day_of_week, temperature, rainfall_mm,
  population, events_nearby, prev_week_kg

Output:
  risk_level: HIGH | MEDIUM | LOW
  confidence: 0.0 – 1.0
  estimated_waste_kg: regression estimate
  top_factors: ranked feature importances
"""

import os
import json
import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import GradientBoostingClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, accuracy_score, mean_absolute_error
from sklearn.pipeline import Pipeline

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(__file__)
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR  = os.path.join(BASE_DIR, "data")
os.makedirs(MODEL_DIR, exist_ok=True)

CLF_PATH      = os.path.join(MODEL_DIR, "zone_classifier.pkl")
REG_PATH      = os.path.join(MODEL_DIR, "zone_regressor.pkl")
ZONE_ENC_PATH = os.path.join(MODEL_DIR, "zone_encoder.pkl")
ZONE_META_PATH= os.path.join(MODEL_DIR, "zone_meta.json")

# ── Feature Engineering ───────────────────────────────────────────────────────
ZONE_LIST = ["Zone_A1","Zone_A2","Zone_B1","Zone_B2","Zone_C1","Zone_C2","Zone_D1","Zone_D2"]
FEATURE_COLS = [
    "zone_enc",           # encoded zone index
    "month",              # 1–12: captures seasonality
    "day_of_week",        # 0–6: weekends generate more waste
    "temperature",        # °C: heat → more waste
    "rainfall_mm",        # rain → less outdoor waste
    "population_k",       # population in thousands
    "events_nearby",      # public events → spike in waste
    "prev_week_kg",       # strong autocorrelation
    "is_weekend",         # engineered: 1 if Sat/Sun
    "is_summer",          # engineered: 1 if Jun–Aug
    "pop_x_temp",         # interaction: hot dense zone = more risk
]

def engineer_features(df: pd.DataFrame, zone_encoder: LabelEncoder) -> pd.DataFrame:
    """
    Apply feature engineering to raw input DataFrame.
    This function is called both during training and inference.
    """
    df = df.copy()

    # Encode zone names as integers
    df["zone_enc"]    = zone_encoder.transform(df["zone"])

    # Derived features
    df["population_k"] = df["population"] / 1000
    df["is_weekend"]   = (df["day_of_week"] >= 5).astype(int)
    df["is_summer"]    = df["month"].isin([6, 7, 8]).astype(int)
    df["pop_x_temp"]   = df["population_k"] * df["temperature"]

    return df[FEATURE_COLS]

# ── Training ──────────────────────────────────────────────────────────────────

def train():
    """Full training pipeline for zone predictor."""
    print("\n" + "="*60)
    print("  EcoMind AI — Zone Waste Predictor Training")
    print("="*60 + "\n")

    csv_path = os.path.join(DATA_DIR, "zone_dataset.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Zone dataset not found at {csv_path}. "
            "Run: python data/generate_dataset.py first."
        )

    df = pd.read_csv(csv_path)
    print(f"[ZoneModel] Dataset: {len(df)} rows")
    print(f"[ZoneModel] Risk distribution:\n{df['risk_level'].value_counts()}\n")

    # ── Zone label encoding ───────────────────────────────────────────────────
    zone_enc = LabelEncoder()
    zone_enc.fit(ZONE_LIST)   # fit on ALL zones to avoid unseen-label issues
    joblib.dump(zone_enc, ZONE_ENC_PATH)

    # ── Feature engineering ───────────────────────────────────────────────────
    X = engineer_features(df, zone_enc)
    y_risk = df["risk_level"].values         # classification target
    y_kg   = df["waste_kg"].values           # regression target

    # ── Train/test split ──────────────────────────────────────────────────────
    X_train, X_test, yr_train, yr_test, yk_train, yk_test = train_test_split(
        X, y_risk, y_kg, test_size=0.2, stratify=y_risk, random_state=42
    )

    # ── Classifier: risk level (HIGH/MEDIUM/LOW) ──────────────────────────────
    print("[ZoneModel] Training Gradient Boosting Classifier...")
    clf = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.08,
        max_depth=5,
        subsample=0.85,
        random_state=42
    )
    clf.fit(X_train, yr_train)

    y_pred_risk = clf.predict(X_test)
    acc = accuracy_score(yr_test, y_pred_risk)
    print(f"[ZoneModel] ✅ Classifier Accuracy: {acc*100:.1f}%")
    print(classification_report(yr_test, y_pred_risk))

    cv = cross_val_score(clf, X, y_risk, cv=5, scoring="accuracy")
    print(f"[ZoneModel] 5-Fold CV: {cv.mean()*100:.1f}% ± {cv.std()*100:.1f}%")

    # ── Regressor: estimated kg ───────────────────────────────────────────────
    print("\n[ZoneModel] Training Random Forest Regressor (kg estimation)...")
    reg = RandomForestRegressor(
        n_estimators=150,
        max_depth=None,
        random_state=42,
        n_jobs=-1
    )
    reg.fit(X_train, yk_train)
    y_pred_kg = reg.predict(X_test)
    mae = mean_absolute_error(yk_test, y_pred_kg)
    print(f"[ZoneModel] ✅ Regressor MAE: {mae:.1f} kg")

    # ── Feature importance ────────────────────────────────────────────────────
    importances = dict(zip(FEATURE_COLS, clf.feature_importances_))
    top_features = sorted(importances.items(), key=lambda x: x[1], reverse=True)
    print("\n[ZoneModel] Top Feature Importances (classifier):")
    for feat, imp in top_features[:6]:
        bar = "█" * int(imp * 40)
        print(f"  {feat:<20} {imp:.3f}  {bar}")

    # ── Save ──────────────────────────────────────────────────────────────────
    joblib.dump(clf, CLF_PATH)
    joblib.dump(reg, REG_PATH)

    meta = {
        "features":         FEATURE_COLS,
        "classes":          clf.classes_.tolist(),
        "accuracy":         float(round(acc, 4)),
        "cv_mean":          float(round(cv.mean(), 4)),
        "mae_kg":           float(round(mae, 1)),
        "feature_importance": {k: float(round(v, 4)) for k, v in top_features},
        "zones":            ZONE_LIST,
    }
    with open(ZONE_META_PATH, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n[ZoneModel] Classifier saved → {CLF_PATH}")
    print(f"[ZoneModel] Regressor saved  → {REG_PATH}")
    return clf, reg

# ── Inference ─────────────────────────────────────────────────────────────────

def _load_models():
    """Load all zone model artifacts from disk."""
    if not os.path.exists(CLF_PATH):
        raise RuntimeError("Zone model not found. Run zone_predictor.py --train first.")
    clf      = joblib.load(CLF_PATH)
    reg      = joblib.load(REG_PATH)
    zone_enc = joblib.load(ZONE_ENC_PATH)
    with open(ZONE_META_PATH) as f:
        meta = json.load(f)
    return clf, reg, zone_enc, meta

def predict_zone(input_data: dict) -> dict:
    """
    Predict waste risk for a zone.

    Args:
        input_data: dict with keys:
          zone (str), month (int), day_of_week (int),
          temperature (float), rainfall_mm (float),
          population (int), events_nearby (int), prev_week_kg (float)

    Returns:
        {
          "zone": "Zone_A1",
          "risk_level": "HIGH",
          "confidence": 0.91,
          "estimated_waste_kg": 1823.5,
          "probabilities": {"HIGH": 0.91, "MEDIUM": 0.07, "LOW": 0.02},
          "top_factors": [{"feature": "population_k", "importance": 0.34}, ...]
        }
    """
    clf, reg, zone_enc, meta = _load_models()

    # Build a single-row DataFrame for feature engineering
    row = {
        "zone":         input_data.get("zone", "Zone_A1"),
        "month":        int(input_data.get("month", 6)),
        "day_of_week":  int(input_data.get("day_of_week", 2)),
        "temperature":  float(input_data.get("temperature", 28)),
        "rainfall_mm":  float(input_data.get("rainfall_mm", 5)),
        "population":   int(input_data.get("population", 50000)),
        "events_nearby":int(input_data.get("events_nearby", 1)),
        "prev_week_kg": float(input_data.get("prev_week_kg", 800)),
    }
    df_row = pd.DataFrame([row])
    X      = engineer_features(df_row, zone_enc)

    # Predictions
    risk_proba = clf.predict_proba(X)[0]
    risk_cls   = clf.predict(X)[0]
    est_kg     = float(reg.predict(X)[0])

    # Build probabilities dict
    proba_dict = {cls: float(round(p, 4)) for cls, p in zip(clf.classes_, risk_proba)}

    # Feature importances (top 5 for explainability)
    fi = meta["feature_importance"]
    top_factors = [{"feature": k, "importance": v}
                   for k, v in sorted(fi.items(), key=lambda x: x[1], reverse=True)[:5]]

    return {
        "zone":               row["zone"],
        "risk_level":         risk_cls,
        "confidence":         float(round(risk_proba.max(), 4)),
        "estimated_waste_kg": float(round(est_kg, 1)),
        "probabilities":      proba_dict,
        "top_factors":        top_factors,
        "input_summary":      row,
    }

# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if "--train" in sys.argv or len(sys.argv) == 1:
        train()
    elif "--predict" in sys.argv:
        sample = {
            "zone": "Zone_B2", "month": 7, "day_of_week": 6,
            "temperature": 35, "rainfall_mm": 0,
            "population": 85000, "events_nearby": 3, "prev_week_kg": 1200,
        }
        result = predict_zone(sample)
        print(json.dumps(result, indent=2))
