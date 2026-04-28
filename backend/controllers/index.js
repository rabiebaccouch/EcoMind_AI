/**
 * EcoMind AI — API Controllers
 * ==============================
 * Business logic for each route.
 * Controllers call the AI Flask API and persist results to MongoDB.
 */

const axios      = require("axios");
const FormData   = require("form-data");
const fs         = require("fs");
const path       = require("path");
const { v4: uuidv4 } = require("uuid");
const { Prediction, ZoneForecast } = require("../models");

// Base URL for the Python Flask AI API
const AI_API = process.env.AI_API_URL || "http://localhost:5001";

// ── Helper: call Flask AI API with timeout ────────────────────────────────────
async function callAI(endpoint, data, options = {}) {
  const url = `${AI_API}${endpoint}`;
  const response = await axios({
    url,
    timeout: 30_000,   // 30 second timeout
    ...options,
    data,
  });
  return response.data;
}

// ─────────────────────────────────────────────────────────────────────────────
// IMAGE PREDICTION
// ─────────────────────────────────────────────────────────────────────────────

/**
 * POST /api/predict-image
 * Upload an image → classify waste type via AI API → save to DB → return result.
 */
exports.predictImage = async (req, res) => {
  const startTime = Date.now();

  try {
    // multer puts the file at req.file
    if (!req.file) {
      return res.status(400).json({ success: false, error: "No image file uploaded." });
    }

    const file = req.file;
    const { location, reportedBy, notes } = req.body;

    // ── Forward image to Flask AI API ─────────────────────────────────────────
    const form = new FormData();
    form.append("image", fs.createReadStream(file.path), {
      filename:    file.originalname,
      contentType: file.mimetype,
    });

    let aiResult;
    try {
      const aiResponse = await callAI("/predict-image", form, {
        method: "POST",
        headers: form.getHeaders(),
      });
      aiResult = aiResponse;
    } catch (aiError) {
      // If AI API is down, return informative error
      const msg = aiError.code === "ECONNREFUSED"
        ? "AI service is not running. Start the Flask API first."
        : `AI API error: ${aiError.message}`;
      return res.status(503).json({ success: false, error: msg });
    }

    const processingMs = Date.now() - startTime;

    // ── Build relative URL for the uploaded image ────────────────────────────
    const imageUrl = `/uploads/${file.filename}`;

    // ── Save prediction to MongoDB ────────────────────────────────────────────
    const prediction = new Prediction({
      predictionId: uuidv4(),
      image: {
        originalName: file.originalname,
        storedName:   file.filename,
        mimetype:     file.mimetype,
        sizeBytes:    file.size,
        url:          imageUrl,
      },
      result: {
        class:         aiResult.class,
        confidence:    aiResult.confidence,
        probabilities: aiResult.probabilities || {},
      },
      meta: { location, reportedBy, notes },
      processingMs,
    });
    await prediction.save();

    return res.status(201).json({
      success:      true,
      predictionId: prediction.predictionId,
      imageUrl,
      result: {
        class:         aiResult.class,
        confidence:    aiResult.confidence,
        probabilities: aiResult.probabilities,
      },
      processingMs,
    });

  } catch (err) {
    console.error("[Controller] predictImage error:", err.message);
    return res.status(500).json({ success: false, error: "Internal server error." });
  }
};

/**
 * GET /api/predictions
 * List all image predictions with optional filtering.
 * Query params: class, limit, page
 */
exports.listPredictions = async (req, res) => {
  try {
    const { class: wasteClass, limit = 20, page = 1 } = req.query;
    const filter = {};
    if (wasteClass) filter["result.class"] = wasteClass;

    const [predictions, total] = await Promise.all([
      Prediction.find(filter)
        .sort({ createdAt: -1 })
        .limit(Number(limit))
        .skip((Number(page) - 1) * Number(limit))
        .lean(),
      Prediction.countDocuments(filter),
    ]);

    return res.json({
      success: true,
      total,
      page: Number(page),
      pages: Math.ceil(total / Number(limit)),
      predictions,
    });
  } catch (err) {
    console.error("[Controller] listPredictions error:", err.message);
    return res.status(500).json({ success: false, error: "Internal server error." });
  }
};

/**
 * GET /api/predictions/:id
 * Get a single prediction by predictionId.
 */
exports.getPrediction = async (req, res) => {
  try {
    const prediction = await Prediction.findOne({
      predictionId: req.params.id,
    }).lean();
    if (!prediction) {
      return res.status(404).json({ success: false, error: "Prediction not found." });
    }
    return res.json({ success: true, prediction });
  } catch (err) {
    return res.status(500).json({ success: false, error: "Internal server error." });
  }
};

// ─────────────────────────────────────────────────────────────────────────────
// ZONE FORECAST
// ─────────────────────────────────────────────────────────────────────────────

/**
 * POST /api/predict-zone
 * Call AI zone predictor → save result → return forecast.
 */
exports.predictZone = async (req, res) => {
  const startTime = Date.now();

  try {
    const {
      zone, month, day_of_week, temperature,
      rainfall_mm, population, events_nearby, prev_week_kg,
      requestedBy,
    } = req.body;

    if (!zone) {
      return res.status(400).json({ success: false, error: "Missing required field: zone." });
    }

    // ── Call Flask AI API ─────────────────────────────────────────────────────
    let aiResult;
    try {
      const payload = {
        zone, month, day_of_week, temperature,
        rainfall_mm, population, events_nearby, prev_week_kg,
      };
      const aiResponse = await callAI("/predict-zone", payload, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
      });
      aiResult = aiResponse;
    } catch (aiError) {
      const msg = aiError.code === "ECONNREFUSED"
        ? "AI service is not running. Start the Flask API first."
        : `AI API error: ${aiError.message}`;
      return res.status(503).json({ success: false, error: msg });
    }

    const processingMs = Date.now() - startTime;

    // ── Save to MongoDB ───────────────────────────────────────────────────────
    const forecast = new ZoneForecast({
      forecastId: uuidv4(),
      input: {
        zone, month, dayOfWeek: day_of_week,
        temperature, rainfallMm: rainfall_mm,
        population, eventsNearby: events_nearby,
        prevWeekKg: prev_week_kg,
      },
      result: {
        riskLevel:        aiResult.risk_level,
        confidence:       aiResult.confidence,
        estimatedWasteKg: aiResult.estimated_waste_kg,
        probabilities:    aiResult.probabilities || {},
        topFactors:       aiResult.top_factors || [],
      },
      requestedBy,
      processingMs,
    });
    await forecast.save();

    return res.status(201).json({
      success:    true,
      forecastId: forecast.forecastId,
      result: {
        zone:               aiResult.zone,
        riskLevel:          aiResult.risk_level,
        confidence:         aiResult.confidence,
        estimatedWasteKg:   aiResult.estimated_waste_kg,
        probabilities:      aiResult.probabilities,
        topFactors:         aiResult.top_factors,
      },
      processingMs,
    });

  } catch (err) {
    console.error("[Controller] predictZone error:", err.message);
    return res.status(500).json({ success: false, error: "Internal server error." });
  }
};

/**
 * GET /api/zone-forecasts
 * List zone forecasts with optional zone filter.
 */
exports.listZoneForecasts = async (req, res) => {
  try {
    const { zone, risk, limit = 20, page = 1 } = req.query;
    const filter = {};
    if (zone) filter["input.zone"] = zone;
    if (risk)  filter["result.riskLevel"] = risk.toUpperCase();

    const [forecasts, total] = await Promise.all([
      ZoneForecast.find(filter)
        .sort({ createdAt: -1 })
        .limit(Number(limit))
        .skip((Number(page) - 1) * Number(limit))
        .lean(),
      ZoneForecast.countDocuments(filter),
    ]);

    return res.json({ success: true, total, forecasts });
  } catch (err) {
    return res.status(500).json({ success: false, error: "Internal server error." });
  }
};

// ─────────────────────────────────────────────────────────────────────────────
// DASHBOARD STATS
// ─────────────────────────────────────────────────────────────────────────────

/**
 * GET /api/stats
 * Return aggregated statistics for the dashboard.
 */
exports.getStats = async (req, res) => {
  try {
    const [
      totalPredictions,
      totalForecasts,
      classBreakdown,
      riskBreakdown,
      recentActivity,
      highRiskZones,
    ] = await Promise.all([
      Prediction.countDocuments(),
      ZoneForecast.countDocuments(),

      // Group predictions by waste class
      Prediction.aggregate([
        { $group: { _id: "$result.class", count: { $sum: 1 } } },
        { $sort: { count: -1 } },
      ]),

      // Group zone forecasts by risk level
      ZoneForecast.aggregate([
        { $group: { _id: "$result.riskLevel", count: { $sum: 1 } } },
      ]),

      // Last 5 events (predictions + forecasts merged)
      Prediction.find()
        .sort({ createdAt: -1 })
        .limit(5)
        .select("predictionId result.class result.confidence createdAt image.url")
        .lean(),

      // Zones with most HIGH risk forecasts
      ZoneForecast.aggregate([
        { $match: { "result.riskLevel": "HIGH" } },
        { $group: { _id: "$input.zone", count: { $sum: 1 }, avgKg: { $avg: "$result.estimatedWasteKg" } } },
        { $sort: { count: -1 } },
        { $limit: 5 },
      ]),
    ]);

    // Format class breakdown as { plastic: 45, paper: 12, ... }
    const classCounts = {};
    classBreakdown.forEach(({ _id, count }) => { classCounts[_id] = count; });

    const riskCounts = {};
    riskBreakdown.forEach(({ _id, count }) => { riskCounts[_id] = count; });

    return res.json({
      success: true,
      stats: {
        totalPredictions,
        totalForecasts,
        classCounts,
        riskCounts,
        highRiskZones,
        recentActivity,
      },
    });
  } catch (err) {
    console.error("[Controller] getStats error:", err.message);
    return res.status(500).json({ success: false, error: "Internal server error." });
  }
};
