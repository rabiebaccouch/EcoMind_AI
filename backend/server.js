/**
 * EcoMind AI — Backend Server
 * ============================
 * Express.js server that:
 *   - Connects to MongoDB
 *   - Serves static uploaded images
 *   - Mounts all API routes
 *   - Forwards requests to the Flask AI API
 *
 * Run: node server.js  (or npm run dev with nodemon)
 */

require("dotenv").config();
const express   = require("express");
const cors      = require("cors");
const morgan    = require("morgan");
const helmet    = require("helmet");
const mongoose  = require("mongoose");
const path      = require("path");
const fs        = require("fs");

const routes = require("./routes");

const app  = express();
const PORT = process.env.PORT || 5000;

// ── Middleware ────────────────────────────────────────────────────────────────
app.use(helmet({ crossOriginResourcePolicy: { policy: "cross-origin" } }));
app.use(cors({ origin: "*" }));            // allow all origins in dev
app.use(morgan("dev"));                   // HTTP request logger
app.use(express.json({ limit: "20mb" })); // parse JSON bodies
app.use(express.urlencoded({ extended: true }));

// ── Static file serving ───────────────────────────────────────────────────────
// Uploaded images are served at /uploads/<filename>
const UPLOAD_DIR = process.env.UPLOAD_DIR || path.join(__dirname, "uploads");
fs.mkdirSync(UPLOAD_DIR, { recursive: true });
app.use("/uploads", express.static(UPLOAD_DIR));

// ── API Routes ────────────────────────────────────────────────────────────────
app.use("/api", routes);

// ── Root ──────────────────────────────────────────────────────────────────────
app.get("/", (req, res) => {
  res.json({
    project:     "EcoMind AI",
    description: "Intelligent Environmental Data Collection & Analysis Platform",
    version:     "1.0.0",
    endpoints: {
      health:        "GET  /api/health",
      predictImage:  "POST /api/predict-image  (multipart: image)",
      predictions:   "GET  /api/predictions",
      predictZone:   "POST /api/predict-zone   (JSON body)",
      zoneForecasts: "GET  /api/zone-forecasts",
      stats:         "GET  /api/stats",
    },
  });
});

// ── Global error handler ──────────────────────────────────────────────────────
app.use((err, req, res, next) => {
  console.error("[Server]", err.message);
  res.status(err.status || 500).json({
    success: false,
    error:   err.message || "Unexpected server error",
  });
});

// ── MongoDB connection ────────────────────────────────────────────────────────
const MONGODB_URI = process.env.MONGODB_URI || "mongodb://localhost:27017/ecomind";

async function startServer() {
  try {
    await mongoose.connect(MONGODB_URI);
    console.log(`[MongoDB] ✅ Connected to ${MONGODB_URI}`);
  } catch (err) {
    console.warn(`[MongoDB] ⚠️  Could not connect: ${err.message}`);
    console.warn("[MongoDB] Running without database — predictions will not be persisted.");
  }

  app.listen(PORT, () => {
    console.log(`\n${"=".repeat(50)}`);
    console.log(`  EcoMind AI — Backend Server`);
    console.log(`  Running on http://localhost:${PORT}`);
    console.log(`  Environment: ${process.env.NODE_ENV || "development"}`);
    console.log(`${"=".repeat(50)}\n`);
  });
}

startServer();

module.exports = app;
