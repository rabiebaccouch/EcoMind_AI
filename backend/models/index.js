/**
 * EcoMind AI — MongoDB Models (Mongoose)
 * ========================================
 * Three collections:
 *   1. Prediction  — image classification results
 *   2. ZoneForecast — zone risk predictions
 *   3. Report      — aggregated stats
 */

const mongoose = require("mongoose");

// ── 1. Image Prediction ───────────────────────────────────────────────────────
const PredictionSchema = new mongoose.Schema(
  {
    // Unique ID for tracking this prediction
    predictionId: {
      type: String,
      required: true,
      unique: true,
      index: true,
    },

    // Uploaded image info
    image: {
      originalName: String,
      storedName:   String,      // filename on disk
      mimetype:     String,
      sizeBytes:    Number,
      url:          String,      // relative URL to serve the image
    },

    // AI result
    result: {
      class:         { type: String, required: true },  // e.g. "plastic"
      confidence:    { type: Number, required: true },  // 0.0 – 1.0
      probabilities: { type: Map, of: Number },         // { plastic: 0.87, ... }
    },

    // Optional: user-provided metadata
    meta: {
      location:    String,    // free-text location description
      reportedBy:  String,    // username / device ID
      notes:       String,
    },

    // Processing info
    processingMs: Number,     // time AI took to respond
    apiVersion:   { type: String, default: "1.0.0" },
  },
  {
    timestamps: true,   // adds createdAt, updatedAt
    collection: "predictions",
  }
);

// ── 2. Zone Forecast ──────────────────────────────────────────────────────────
const ZoneForecastSchema = new mongoose.Schema(
  {
    forecastId: {
      type: String,
      required: true,
      unique: true,
      index: true,
    },

    // Input features used for prediction
    input: {
      zone:          { type: String, required: true },
      month:         Number,
      dayOfWeek:     Number,
      temperature:   Number,
      rainfallMm:    Number,
      population:    Number,
      eventsNearby:  Number,
      prevWeekKg:    Number,
    },

    // AI result
    result: {
      riskLevel:         { type: String, enum: ["LOW", "MEDIUM", "HIGH"] },
      confidence:        Number,
      estimatedWasteKg:  Number,
      probabilities:     { type: Map, of: Number },
      topFactors: [
        {
          feature:    String,
          importance: Number,
        }
      ],
    },

    requestedBy: String,
    processingMs: Number,
  },
  {
    timestamps: true,
    collection: "zone_forecasts",
  }
);

// ── 3. Report (aggregated analytics) ─────────────────────────────────────────
const ReportSchema = new mongoose.Schema(
  {
    period:       { type: String, required: true },  // e.g. "2024-01"
    zone:         String,
    totalPredictions: Number,
    classCounts:  { type: Map, of: Number },         // { plastic: 45, paper: 12 }
    riskCounts:   { type: Map, of: Number },         // { HIGH: 5, MEDIUM: 20, LOW: 3 }
    avgConfidence: Number,
    totalWasteKgEstimate: Number,
  },
  {
    timestamps: true,
    collection: "reports",
  }
);

// ── Indexes for common queries ────────────────────────────────────────────────
PredictionSchema.index({ "result.class": 1 });
PredictionSchema.index({ createdAt: -1 });
ZoneForecastSchema.index({ "input.zone": 1, createdAt: -1 });
ZoneForecastSchema.index({ "result.riskLevel": 1 });

// ── Export models ─────────────────────────────────────────────────────────────
const Prediction   = mongoose.model("Prediction",   PredictionSchema);
const ZoneForecast = mongoose.model("ZoneForecast", ZoneForecastSchema);
const Report       = mongoose.model("Report",       ReportSchema);

module.exports = { Prediction, ZoneForecast, Report };
