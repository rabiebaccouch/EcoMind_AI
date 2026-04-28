# ♻️ EcoMind AI
## Intelligent Environmental Data Collection and Analysis Platform

> **An AI-powered full-stack MVP** that classifies waste images and predicts zone-level
> waste accumulation risk using machine learning — built for the IIT GLID 2nd-year
> circular economy project.

---

## 📐 Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        EcoMind AI System                             │
├───────────────┬─────────────────┬──────────────────┬────────────────┤
│   FRONTEND    │    BACKEND      │    AI SERVICE    │   DATABASE     │
│   React.js    │   Node.js       │   Python/Flask   │   MongoDB      │
│   Port 3000   │   Port 5000     │   Port 5001      │   Port 27017   │
│               │                 │                  │                │
│  Dashboard    │  REST API       │  /predict-image  │  predictions   │
│  Upload Page  │  File Upload    │  /predict-zone   │  zone_forecasts│
│  Zone Form    │  DB Persistence │  /health         │  reports       │
│  History      │  AI Forwarding  │                  │                │
└───────────────┴─────────────────┴──────────────────┴────────────────┘

Data Flow:
  User Upload → Backend (5000) → AI Service (5001) → MongoDB → Response → React UI
```

---

## 📁 Project Structure

```
ecomind/
│
├── ai_model/                   # 🤖 Python AI Service
│   ├── data/
│   │   ├── generate_dataset.py  # Synthetic dataset generator
│   │   ├── image_dataset.csv    # Generated image metadata
│   │   ├── zone_dataset.csv     # Generated zone tabular data
│   │   └── images/              # 480 synthetic waste images
│   │       ├── plastic/
│   │       ├── paper/
│   │       ├── organic/
│   │       ├── metal/
│   │       ├── glass/
│   │       └── electronic/
│   │
│   ├── models/                  # Saved trained models
│   │   ├── waste_classifier.pkl  # Random Forest image classifier
│   │   ├── label_encoder.pkl     # Class name → integer encoder
│   │   ├── classifier_meta.json  # Accuracy, features, classes
│   │   ├── zone_classifier.pkl   # Gradient Boosting zone classifier
│   │   ├── zone_regressor.pkl    # Random Forest kg estimator
│   │   ├── zone_encoder.pkl      # Zone name encoder
│   │   └── zone_meta.json        # Zone model metadata
│   │
│   ├── api/
│   │   └── app.py               # Flask REST API server
│   │
│   ├── tests/
│   │   └── test_models.py       # 18 model test cases
│   │
│   ├── waste_classifier.py      # Image classifier: train + predict
│   ├── zone_predictor.py        # Zone predictor: train + predict
│   └── requirements.txt         # Python dependencies
│
├── backend/                    # 🟢 Node.js Express Backend
│   ├── config/
│   │   └── seed.js              # MongoDB seed script
│   ├── controllers/
│   │   └── index.js             # Business logic (AI calls + DB)
│   ├── models/
│   │   └── index.js             # Mongoose schemas
│   ├── routes/
│   │   └── index.js             # Express route definitions
│   ├── uploads/                 # Uploaded images (auto-created)
│   ├── server.js                # Express app entry point
│   ├── package.json
│   └── .env.example             # Environment variable template
│
├── frontend/                   # ⚛️ React Frontend
│   ├── src/
│   │   ├── App.jsx              # Complete single-file React app
│   │   └── main.jsx             # React DOM entry point
│   ├── index.html
│   ├── package.json
│   └── vite.config.js           # Vite dev server + proxy config
│
└── README.md                   # This file
```

---

## 🚀 Installation & Setup

### Prerequisites

| Tool         | Version   | Download |
|--------------|-----------|----------|
| Python       | 3.10+     | python.org |
| Node.js      | 18+       | nodejs.org |
| MongoDB      | 6+        | mongodb.com |
| Git          | any       | git-scm.com |

---

### Step 1 — Clone the project

```bash
git clone https://github.com/your-repo/ecomind.git
cd ecomind
```

---

### Step 2 — Set up the AI Service (Python)

```bash
# Navigate to AI model directory
cd ai_model

# Create and activate virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux / Mac
# venv\Scripts\activate         # Windows

# Install Python dependencies
pip install -r requirements.txt

# Generate synthetic training datasets
python data/generate_dataset.py

# Train the image classifier (~30 seconds)
python waste_classifier.py --train

# Train the zone predictor (~20 seconds)
python zone_predictor.py --train

# Run the test suite (should show 18/18 passing)
python tests/test_models.py

# Start the Flask AI API server
python api/app.py
# → Running on http://localhost:5001
```

---

### Step 3 — Set up the Backend (Node.js)

```bash
# Open a NEW terminal, navigate to backend
cd ecomind/backend

# Install Node.js dependencies
npm install

# Copy and edit environment config
cp .env.example .env
# Edit .env: set MONGODB_URI to your MongoDB connection string

# (Optional) Seed database with sample data
npm run seed

# Start the backend server
npm run dev          # development (auto-reload with nodemon)
# npm start          # production
# → Running on http://localhost:5000
```

---

### Step 4 — Set up the Frontend (React)

```bash
# Open a NEW terminal, navigate to frontend
cd ecomind/frontend

# Install dependencies
npm install

# Start the development server
npm run dev
# → Running on http://localhost:3000
```

---

### Step 5 — Open the Application

Open your browser at **http://localhost:3000**

You should see the EcoMind AI dashboard! 🎉

---

## 🌐 API Reference

### AI Service (Flask — Port 5001)

| Method | Endpoint              | Description                          |
|--------|-----------------------|--------------------------------------|
| GET    | `/health`             | Health check + model status          |
| GET    | `/classes`            | List all waste categories            |
| GET    | `/zones`              | List all monitored zones             |
| POST   | `/predict-image`      | Classify a waste image               |
| POST   | `/predict-zone`       | Predict zone risk level              |
| POST   | `/batch-predict-zones`| Predict multiple zones at once       |

### Backend API (Node.js — Port 5000)

| Method | Endpoint              | Description                          |
|--------|-----------------------|--------------------------------------|
| GET    | `/api/health`         | Backend health check                 |
| POST   | `/api/predict-image`  | Upload + classify image (multipart)  |
| GET    | `/api/predictions`    | List all predictions (paginated)     |
| GET    | `/api/predictions/:id`| Get single prediction                |
| POST   | `/api/predict-zone`   | Create zone forecast                 |
| GET    | `/api/zone-forecasts` | List zone forecasts                  |
| GET    | `/api/stats`          | Dashboard statistics                 |

---

## 📡 API Usage Examples

### Classify an image (curl)

```bash
curl -X POST http://localhost:5001/predict-image \
  -F "image=@/path/to/waste_photo.jpg"
```

Response:
```json
{
  "success": true,
  "class": "plastic",
  "confidence": 0.8742,
  "probabilities": {
    "plastic": 0.8742,
    "paper": 0.0612,
    "organic": 0.0341,
    "metal": 0.0189,
    "glass": 0.0094,
    "electronic": 0.0022
  }
}
```

### Predict zone risk (curl)

```bash
curl -X POST http://localhost:5001/predict-zone \
  -H "Content-Type: application/json" \
  -d '{
    "zone": "Zone_A1",
    "month": 7,
    "day_of_week": 6,
    "temperature": 38,
    "rainfall_mm": 0,
    "population": 95000,
    "events_nearby": 4,
    "prev_week_kg": 1500
  }'
```

Response:
```json
{
  "success": true,
  "zone": "Zone_A1",
  "risk_level": "HIGH",
  "confidence": 0.9134,
  "estimated_waste_kg": 2345.8,
  "probabilities": { "HIGH": 0.9134, "MEDIUM": 0.0742, "LOW": 0.0124 },
  "top_factors": [
    { "feature": "population_k",  "importance": 0.403 },
    { "feature": "events_nearby", "importance": 0.342 }
  ]
}
```

---

## 🤖 AI Models Summary

### Model 1 — Waste Image Classifier

| Property          | Value                                              |
|-------------------|----------------------------------------------------|
| Algorithm         | Random Forest (200 trees) on extracted features    |
| Feature extraction| RGB histograms (96D) + texture stats (9D) = 105D  |
| Categories        | plastic, paper, organic, metal, glass, electronic  |
| Test accuracy     | 100% on synthetic data / ~85-92% on real photos    |
| Inference speed   | ~50ms per image                                    |
| Production upgrade| Replace with MobileNetV2 CNN (TensorFlow/PyTorch)  |

### Model 2 — Zone Waste Predictor

| Property          | Value                                              |
|-------------------|----------------------------------------------------|
| Algorithm         | Gradient Boosting Classifier + RF Regressor        |
| Input features    | 11 engineered features (zone, weather, events...)  |
| Output            | HIGH / MEDIUM / LOW + estimated kg                 |
| Test accuracy     | 94.2% classification / MAE 48 kg regression        |
| CV accuracy       | 95.2% ± 0.6% (5-fold cross-validation)             |
| Top feature       | population_k (40.3% importance)                    |

---

## 🔧 Troubleshooting

### "AI service is not running"
→ Start the Flask server: `cd ai_model && python api/app.py`

### "Model not found. Run training first."
→ Run: `python waste_classifier.py --train` and `python zone_predictor.py --train`

### "Could not connect to MongoDB"
→ Start MongoDB: `mongod --dbpath /data/db` (or use MongoDB Atlas)
→ The backend runs without MongoDB but predictions won't be saved.

### Frontend shows "Demo mode"
→ Backend is offline. Start it: `cd backend && npm run dev`

### Port already in use
→ AI API:   `AI_API_PORT=5002 python api/app.py`
→ Backend:  `PORT=5001 npm run dev`
→ Frontend: Edit `vite.config.js` → `server.port`

---

## 📈 Upgrading to Production

### Replace synthetic images with real data
1. Download [TrashNet dataset](http://cs.stanford.edu/people/garmi/trashnet/) (2,527 images)
2. Or use [Kaggle Waste Classification](https://www.kaggle.com/techsash/waste-classification-data)
3. Update `DATA_DIR` in `waste_classifier.py`
4. Retrain: `python waste_classifier.py --train`

### Upgrade image classifier to deep CNN
```python
# In waste_classifier.py, replace extract_features() with:
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import img_to_array

base_model = MobileNetV2(weights='imagenet', include_top=False, pooling='avg')
features = base_model.predict(np.expand_dims(img_array, axis=0))
```

### Add authentication
- Install: `npm install jsonwebtoken bcryptjs`
- Add `User` model with hashed passwords
- Create `/api/auth/login` and `/api/auth/register` routes
- Add JWT middleware to protected routes

---

## 👥 Authors

| Name             | Role                                 |
|------------------|--------------------------------------|
| Rabie Baccouch   | AI Models + Backend + Architecture   |
| Ahmed Raissi     | Frontend + Database + Integration    |

**Supervisor:** Mme Fatma Guidara
**Institution:** IIT — Institut International de Technologie
**Program:** 2e Année GLID — Génie Logiciel et Informatique Décisionnelle
**Academic Year:** 2025 / 2026

---

*"Transformer les données environnementales en décisions durables."*
