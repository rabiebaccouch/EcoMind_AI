"""
EcoMind AI — Dataset Generator
================================
Generates synthetic training data for:
  1. Waste image classification (using simulated feature vectors)
  2. Zone-level waste accumulation prediction

In a real project, you would replace this with:
  - TrashNet dataset (http://cs.stanford.edu/people/garmi/trashnet/)
  - Kaggle Waste Classification dataset
  - Your own labelled images from the field
"""

import numpy as np
import pandas as pd
import os
import json
from PIL import Image, ImageDraw, ImageFilter
import random

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# ── Constants ─────────────────────────────────────────────────────────────────
WASTE_CLASSES = ["plastic", "paper", "organic", "metal", "glass", "electronic"]
CLASS_TO_IDX  = {c: i for i, c in enumerate(WASTE_CLASSES)}
DATA_DIR       = os.path.dirname(__file__)
IMG_DIR        = os.path.join(DATA_DIR, "images")
os.makedirs(IMG_DIR, exist_ok=True)

# ── Part 1: Synthetic Waste Images ───────────────────────────────────────────
# Each class gets a distinctive color palette so the CNN can learn
CLASS_COLORS = {
    "plastic":    [(173, 216, 230), (135, 206, 235), (70, 130, 180)],   # blues
    "paper":      [(245, 245, 220), (255, 250, 205), (240, 230, 140)],   # yellows
    "organic":    [(34,  139,  34), (107, 142,  35), (85, 107,  47)],    # greens
    "metal":      [(169, 169, 169), (192, 192, 192), (128, 128, 128)],   # grays
    "glass":      [(173, 255, 174), (144, 238, 144), (152, 251, 152)],   # light greens
    "electronic": [(255, 140,   0), (255, 165,   0), (210, 105,  30)],   # oranges
}

def generate_synthetic_image(waste_class: str, idx: int, img_size: int = 64) -> str:
    """
    Generate a fake 64×64 RGB image for a waste class.
    Uses class-specific colors + random noise + shapes to create variety.
    Returns the saved file path.
    """
    colors = CLASS_COLORS[waste_class]
    base_color = random.choice(colors)

    # Create base image with solid color + Gaussian noise
    img_array = np.full((img_size, img_size, 3), base_color, dtype=np.uint8)
    noise = np.random.randint(-30, 30, img_array.shape)
    img_array = np.clip(img_array.astype(int) + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(img_array, "RGB")

    # Add random shapes to simulate object structure
    draw = ImageDraw.Draw(img)
    for _ in range(random.randint(2, 6)):
        shape_color = tuple(np.clip(np.array(base_color) + np.random.randint(-50, 50, 3), 0, 255))
        x1, y1 = random.randint(0, img_size//2), random.randint(0, img_size//2)
        x2, y2 = random.randint(img_size//2, img_size), random.randint(img_size//2, img_size)
        if random.random() > 0.5:
            draw.rectangle([x1, y1, x2, y2], fill=shape_color)
        else:
            draw.ellipse([x1, y1, x2, y2], fill=shape_color)

    # Slight blur to simulate real photo texture
    img = img.filter(ImageFilter.GaussianBlur(radius=0.5))

    # Save
    class_dir = os.path.join(IMG_DIR, waste_class)
    os.makedirs(class_dir, exist_ok=True)
    path = os.path.join(class_dir, f"{waste_class}_{idx:04d}.png")
    img.save(path)
    return path

def build_image_dataset(n_per_class: int = 100) -> pd.DataFrame:
    """
    Build a synthetic image dataset.
    Returns a DataFrame with columns: [path, label, class_idx]
    """
    print(f"[Dataset] Generating {n_per_class} images per class ({len(WASTE_CLASSES)} classes)...")
    records = []
    for cls in WASTE_CLASSES:
        for i in range(n_per_class):
            path = generate_synthetic_image(cls, i)
            records.append({"path": path, "label": cls, "class_idx": CLASS_TO_IDX[cls]})
    df = pd.DataFrame(records)
    csv_path = os.path.join(DATA_DIR, "image_dataset.csv")
    df.to_csv(csv_path, index=False)
    print(f"[Dataset] ✅ Image dataset saved → {csv_path}  ({len(df)} samples)")
    return df

# ── Part 2: Zone Prediction Tabular Dataset ───────────────────────────────────
ZONES = [f"Zone_{z}" for z in ["A1", "A2", "B1", "B2", "C1", "C2", "D1", "D2"]]

def generate_zone_dataset(n_rows: int = 2000) -> pd.DataFrame:
    """
    Generate synthetic historical data for waste accumulation prediction.
    Features:
      - zone         : geographic zone identifier
      - month        : 1–12
      - day_of_week  : 0 (Mon) – 6 (Sun)
      - temperature  : °C (simulates seasonal effect)
      - rainfall_mm  : mm of rain (reduces outdoor waste)
      - population   : zone population density (proxy)
      - events_nearby: number of public events that week
      - prev_week_kg : waste collected previous week
    Target:
      - waste_kg_predicted: kilograms of waste accumulated this period (HIGH/MEDIUM/LOW)
    """
    print(f"[Dataset] Generating zone prediction dataset ({n_rows} rows)...")
    records = []
    for _ in range(n_rows):
        zone        = random.choice(ZONES)
        month       = random.randint(1, 12)
        day_of_week = random.randint(0, 6)
        temperature = np.random.normal(25, 8)                    # mean 25°C
        rainfall    = max(0, np.random.exponential(10))          # mm
        population  = random.randint(5_000, 120_000)
        events      = random.randint(0, 5)
        prev_week   = max(0, np.random.normal(800, 200))         # kg

        # Simulate realistic waste accumulation
        base = (population / 1000) * 6.5                        # kg per 1000 people
        base += events * 150                                     # events add waste
        base += (temperature / 35) * 100                        # hot weather → more waste
        base -= (rainfall / 50) * 80                            # rain → less outdoor waste
        base += 0.35 * prev_week                                 # autocorrelation
        base += np.random.normal(0, 50)                         # noise
        waste_kg = max(0, base)

        # Risk label: LOW < 500, MEDIUM 500–1500, HIGH > 1500
        if waste_kg < 500:
            risk = "LOW"
        elif waste_kg < 1500:
            risk = "MEDIUM"
        else:
            risk = "HIGH"

        records.append({
            "zone": zone, "month": month, "day_of_week": day_of_week,
            "temperature": round(temperature, 1), "rainfall_mm": round(rainfall, 1),
            "population": population, "events_nearby": events,
            "prev_week_kg": round(prev_week, 1), "waste_kg": round(waste_kg, 1),
            "risk_level": risk,
        })

    df = pd.DataFrame(records)
    csv_path = os.path.join(DATA_DIR, "zone_dataset.csv")
    df.to_csv(csv_path, index=False)
    print(f"[Dataset] ✅ Zone dataset saved → {csv_path}  ({len(df)} rows)")
    print(df["risk_level"].value_counts())
    return df

if __name__ == "__main__":
    build_image_dataset(n_per_class=80)
    generate_zone_dataset(n_rows=2000)
    print("\n[Dataset] All datasets generated successfully!")
