/**
 * EcoMind AI — MongoDB Seed Script
 * ==================================
 * Populates the database with realistic sample data so you can explore
 * the dashboard without running real predictions first.
 *
 * Run: node config/seed.js
 *
 * WARNING: This script drops and recreates the seed collections.
 *          Do NOT run in production.
 */

require("dotenv").config({ path: require("path").join(__dirname, "..", ".env.example") });
const mongoose = require("mongoose");
const { v4: uuidv4 } = require("uuid");
const { Prediction, ZoneForecast } = require("../models");

const MONGODB_URI = process.env.MONGODB_URI || "mongodb://localhost:27017/ecomind";

const WASTE_CLASSES = ["plastic", "paper", "organic", "metal", "glass", "electronic"];
const ZONES = ["Zone_A1","Zone_A2","Zone_B1","Zone_B2","Zone_C1","Zone_C2","Zone_D1","Zone_D2"];
const RISK_LEVELS = ["LOW","MEDIUM","HIGH"];

// ── Helpers ───────────────────────────────────────────────────────────────────
const rand     = (min, max) => Math.random() * (max - min) + min;
const randInt  = (min, max) => Math.floor(rand(min, max + 1));
const randItem = (arr) => arr[Math.floor(Math.random() * arr.length)];

function pastDate(hoursAgo) {
  return new Date(Date.now() - hoursAgo * 3_600_000);
}

// ── Seed predictions (image classifications) ──────────────────────────────────
async function seedPredictions(n = 50) {
  console.log(`[Seed] Creating ${n} image predictions...`);
  await Prediction.deleteMany({ "meta.reportedBy": "seed-script" });

  const docs = Array.from({ length: n }, (_, i) => {
    const cls  = randItem(WASTE_CLASSES);
    const conf = rand(0.68, 0.99);

    // Build a plausible probability distribution
    const probs = {};
    let remaining = 1 - conf;
    WASTE_CLASSES.forEach((c) => {
      if (c === cls) {
        probs[c] = conf;
      } else {
        const p = Math.random() * remaining * 0.6;
        probs[c] = parseFloat(p.toFixed(4));
        remaining -= p;
      }
    });

    return {
      predictionId: uuidv4(),
      image: {
        originalName: `waste_sample_${i}.jpg`,
        storedName:   `waste_sample_${i}_${Date.now()}.jpg`,
        mimetype:     "image/jpeg",
        sizeBytes:    randInt(80_000, 800_000),
        url:          `/uploads/sample_${i}.jpg`,
      },
      result: {
        class:         cls,
        confidence:    parseFloat(conf.toFixed(4)),
        probabilities: probs,
      },
      meta: {
        location:   `${randItem(ZONES)} — Sector ${randInt(1,5)}`,
        reportedBy: "seed-script",
        notes:      "Seeded sample data",
      },
      processingMs: randInt(120, 800),
      createdAt:    pastDate(randInt(0, 168)),   // last 7 days
    };
  });

  await Prediction.insertMany(docs);
  console.log(`[Seed] ✅ ${n} predictions created.`);
}

// ── Seed zone forecasts ───────────────────────────────────────────────────────
async function seedForecasts(n = 40) {
  console.log(`[Seed] Creating ${n} zone forecasts...`);
  await ZoneForecast.deleteMany({ requestedBy: "seed-script" });

  const docs = Array.from({ length: n }, () => {
    const zone  = randItem(ZONES);
    const risk  = randItem(RISK_LEVELS);
    const conf  = rand(0.72, 0.97);
    const estKg = risk === "HIGH" ? randInt(1500, 3500)
                : risk === "MEDIUM" ? randInt(500, 1499)
                : randInt(50, 499);

    const probs = {
      HIGH:   risk === "HIGH"   ? conf : rand(0.01, 0.15),
      MEDIUM: risk === "MEDIUM" ? conf : rand(0.05, 0.30),
      LOW:    risk === "LOW"    ? conf : rand(0.01, 0.10),
    };

    return {
      forecastId: uuidv4(),
      input: {
        zone,
        month:        randInt(1, 12),
        dayOfWeek:    randInt(0, 6),
        temperature:  parseFloat(rand(15, 42).toFixed(1)),
        rainfallMm:   parseFloat(rand(0, 50).toFixed(1)),
        population:   randInt(10_000, 120_000),
        eventsNearby: randInt(0, 5),
        prevWeekKg:   parseFloat(rand(200, 2000).toFixed(1)),
      },
      result: {
        riskLevel:        risk,
        confidence:       parseFloat(conf.toFixed(4)),
        estimatedWasteKg: estKg,
        probabilities:    probs,
        topFactors: [
          { feature: "population_k",  importance: 0.403 },
          { feature: "events_nearby", importance: 0.342 },
          { feature: "prev_week_kg",  importance: 0.142 },
          { feature: "pop_x_temp",    importance: 0.059 },
          { feature: "temperature",   importance: 0.018 },
        ],
      },
      requestedBy:  "seed-script",
      processingMs: randInt(80, 400),
      createdAt:    pastDate(randInt(0, 168)),
    };
  });

  await ZoneForecast.insertMany(docs);
  console.log(`[Seed] ✅ ${n} zone forecasts created.`);
}

// ── Main ──────────────────────────────────────────────────────────────────────
async function main() {
  console.log("\n[Seed] Connecting to MongoDB...");
  try {
    await mongoose.connect(MONGODB_URI);
    console.log("[Seed] ✅ Connected\n");

    await seedPredictions(50);
    await seedForecasts(40);

    console.log("\n[Seed] 🎉 Database seeded successfully!");
    console.log("[Seed] You can now view the dashboard with real data.");
  } catch (err) {
    console.error("[Seed] ❌ Error:", err.message);
    process.exit(1);
  } finally {
    await mongoose.disconnect();
  }
}

main();
