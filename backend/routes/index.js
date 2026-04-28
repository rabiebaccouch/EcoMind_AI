/**
 * EcoMind AI — Express Routes
 * ============================
 * Mounts all API endpoints with input validation.
 */

const express   = require("express");
const multer    = require("multer");
const path      = require("path");
const fs        = require("fs");
const { body, query, validationResult } = require("express-validator");

const {
  predictImage,
  listPredictions,
  getPrediction,
  predictZone,
  listZoneForecasts,
  getStats,
} = require("../controllers");

const router = express.Router();

// ── Multer: configure file upload storage ─────────────────────────────────────
const UPLOAD_DIR = process.env.UPLOAD_DIR || path.join(__dirname, "..", "uploads");
fs.mkdirSync(UPLOAD_DIR, { recursive: true });

const storage = multer.diskStorage({
  destination: (req, file, cb) => cb(null, UPLOAD_DIR),
  filename:    (req, file, cb) => {
    // e.g. plastic_1703124567_abc123.jpg
    const ts   = Date.now();
    const ext  = path.extname(file.originalname).toLowerCase();
    const base = file.originalname.replace(/[^a-z0-9]/gi, "_").toLowerCase();
    cb(null, `${base}_${ts}${ext}`);
  },
});

const fileFilter = (req, file, cb) => {
  const allowed = ["image/jpeg", "image/png", "image/webp", "image/gif"];
  if (allowed.includes(file.mimetype)) {
    cb(null, true);
  } else {
    cb(new Error("Only JPEG, PNG, WebP, and GIF images are allowed."), false);
  }
};

const upload = multer({
  storage,
  fileFilter,
  limits: { fileSize: (parseInt(process.env.MAX_FILE_SIZE_MB) || 10) * 1024 * 1024 },
});

// ── Validation middleware ─────────────────────────────────────────────────────
const validate = (req, res, next) => {
  const errors = validationResult(req);
  if (!errors.isEmpty()) {
    return res.status(422).json({ success: false, errors: errors.array() });
  }
  next();
};

// ── Routes ────────────────────────────────────────────────────────────────────

// Health check
router.get("/health", (req, res) => {
  res.json({
    success: true,
    service: "EcoMind AI Backend",
    version: "1.0.0",
    uptime:  process.uptime(),
    env:     process.env.NODE_ENV || "development",
  });
});

// Image prediction
router.post(
  "/predict-image",
  upload.single("image"),
  predictImage
);

// List predictions
router.get(
  "/predictions",
  [
    query("limit").optional().isInt({ min: 1, max: 100 }),
    query("page").optional().isInt({ min: 1 }),
  ],
  validate,
  listPredictions
);

// Get single prediction
router.get("/predictions/:id", getPrediction);

// Zone forecast
router.post(
  "/predict-zone",
  [
    body("zone").notEmpty().withMessage("zone is required"),
    body("month").optional().isInt({ min: 1, max: 12 }),
    body("day_of_week").optional().isInt({ min: 0, max: 6 }),
    body("temperature").optional().isFloat({ min: -10, max: 60 }),
    body("rainfall_mm").optional().isFloat({ min: 0 }),
    body("population").optional().isInt({ min: 0 }),
    body("events_nearby").optional().isInt({ min: 0 }),
    body("prev_week_kg").optional().isFloat({ min: 0 }),
  ],
  validate,
  predictZone
);

// List zone forecasts
router.get("/zone-forecasts", listZoneForecasts);

// Dashboard stats
router.get("/stats", getStats);

// ── Multer error handler ──────────────────────────────────────────────────────
router.use((err, req, res, next) => {
  if (err instanceof multer.MulterError) {
    if (err.code === "LIMIT_FILE_SIZE") {
      return res.status(413).json({
        success: false,
        error: `File too large. Maximum size: ${process.env.MAX_FILE_SIZE_MB || 10}MB`,
      });
    }
  }
  if (err.message && err.message.includes("Only")) {
    return res.status(415).json({ success: false, error: err.message });
  }
  next(err);
});

module.exports = router;
