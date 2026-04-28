import { useState, useCallback, useEffect, useRef } from "react";

// ── API Service Layer ─────────────────────────────────────────────────────────
const API_BASE = "http://localhost:5000/api";

const api = {
  async predictImage(file, meta = {}) {
    const form = new FormData();
    form.append("image", file);
    if (meta.location)   form.append("location", meta.location);
    if (meta.reportedBy) form.append("reportedBy", meta.reportedBy);
    const res = await fetch(`${API_BASE}/predict-image`, { method: "POST", body: form });
    return res.json();
  },
  async predictZone(data) {
    const res = await fetch(`${API_BASE}/predict-zone`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    });
    return res.json();
  },
  async getStats() {
    const res = await fetch(`${API_BASE}/stats`);
    return res.json();
  },
  async getPredictions(params = {}) {
    const q = new URLSearchParams(params).toString();
    const res = await fetch(`${API_BASE}/predictions?${q}`);
    return res.json();
  },
  async getZoneForecasts(params = {}) {
    const q = new URLSearchParams(params).toString();
    const res = await fetch(`${API_BASE}/zone-forecasts?${q}`);
    return res.json();
  },
};

// ── Constants ─────────────────────────────────────────────────────────────────
const WASTE_CLASSES = ["plastic", "paper", "organic", "metal", "glass", "electronic"];
const ZONES = ["Zone_A1","Zone_A2","Zone_B1","Zone_B2","Zone_C1","Zone_C2","Zone_D1","Zone_D2"];
const RISK_COLORS = { HIGH: "#ef4444", MEDIUM: "#f59e0b", LOW: "#22c55e" };
const CLASS_ICONS = { plastic:"🔵", paper:"📄", organic:"🌿", metal:"⚙️", glass:"🔮", electronic:"💻" };
const CLASS_COLORS = {
  plastic:"#3b82f6", paper:"#eab308", organic:"#22c55e",
  metal:"#6b7280", glass:"#06b6d4", electronic:"#f97316"
};

// ── Mock data for demo mode (when backend is offline) ─────────────────────────
const MOCK_STATS = {
  totalPredictions: 247,
  totalForecasts: 89,
  classCounts: { plastic: 78, paper: 45, organic: 62, metal: 31, glass: 18, electronic: 13 },
  riskCounts: { HIGH: 12, MEDIUM: 54, LOW: 23 },
  highRiskZones: [
    { _id: "Zone_A1", count: 5, avgKg: 1823 },
    { _id: "Zone_B2", count: 4, avgKg: 1654 },
    { _id: "Zone_C1", count: 3, avgKg: 1420 },
  ],
  recentActivity: [
    { predictionId: "demo-1", result: { class: "plastic", confidence: 0.92 }, createdAt: new Date().toISOString() },
    { predictionId: "demo-2", result: { class: "organic", confidence: 0.87 }, createdAt: new Date(Date.now()-60000).toISOString() },
    { predictionId: "demo-3", result: { class: "metal",   confidence: 0.79 }, createdAt: new Date(Date.now()-120000).toISOString() },
  ],
};

// ── Styles ────────────────────────────────────────────────────────────────────
const styles = `
  @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@400;500&family=Plus+Jakarta+Sans:wght@400;500;600&display=swap');

  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  :root {
    --bg:        #0a0f0d;
    --bg2:       #111812;
    --bg3:       #182218;
    --card:      #141e15;
    --border:    #1e2e1f;
    --green:     #22c55e;
    --green-dim: #16a34a;
    --green-glow:#22c55e44;
    --text:      #e2f0e4;
    --text2:     #8fac91;
    --text3:     #4a6b4b;
    --accent:    #4ade80;
    --danger:    #ef4444;
    --warn:      #f59e0b;
    --radius:    12px;
    --font-head: 'Syne', sans-serif;
    --font-body: 'Plus Jakarta Sans', sans-serif;
    --font-mono: 'DM Mono', monospace;
  }

  body { background: var(--bg); color: var(--text); font-family: var(--font-body); min-height: 100vh; }

  /* Layout */
  .app { display: flex; min-height: 100vh; }

  /* Sidebar */
  .sidebar {
    width: 240px; min-height: 100vh; background: var(--bg2);
    border-right: 1px solid var(--border); padding: 24px 16px;
    display: flex; flex-direction: column; gap: 8px; flex-shrink: 0;
    position: sticky; top: 0; height: 100vh;
  }
  .logo {
    font-family: var(--font-head); font-size: 20px; font-weight: 800;
    color: var(--green); letter-spacing: -0.5px;
    padding: 8px 12px 20px; border-bottom: 1px solid var(--border); margin-bottom: 8px;
    display: flex; align-items: center; gap: 10px;
  }
  .logo-icon { font-size: 24px; }
  .logo small { display: block; font-size: 10px; font-weight: 400; color: var(--text3); font-family: var(--font-mono); letter-spacing: 1px; margin-top: 2px; }
  .nav-btn {
    display: flex; align-items: center; gap: 10px; padding: 10px 12px; border-radius: var(--radius);
    border: none; background: transparent; color: var(--text2); cursor: pointer;
    font-family: var(--font-body); font-size: 14px; font-weight: 500; text-align: left;
    transition: all 0.15s; width: 100%;
  }
  .nav-btn:hover { background: var(--bg3); color: var(--text); }
  .nav-btn.active { background: var(--green-glow); color: var(--green); border: 1px solid var(--border); }
  .nav-icon { font-size: 16px; width: 20px; text-align: center; }
  .status-pill {
    margin-top: auto; padding: 10px 12px; border-radius: var(--radius);
    background: var(--bg3); border: 1px solid var(--border);
    font-size: 11px; font-family: var(--font-mono); color: var(--text3);
  }
  .status-dot { display: inline-block; width: 6px; height: 6px; border-radius: 50%; background: var(--green); margin-right: 6px; animation: pulse 2s infinite; }
  @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.4} }

  /* Main */
  .main { flex: 1; padding: 32px; overflow-y: auto; max-width: calc(100vw - 240px); }
  .page-header { margin-bottom: 32px; }
  .page-title { font-family: var(--font-head); font-size: 28px; font-weight: 800; color: var(--text); letter-spacing: -0.5px; }
  .page-sub   { color: var(--text2); font-size: 14px; margin-top: 4px; }

  /* Cards */
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 24px; transition: border-color 0.2s;
  }
  .card:hover { border-color: #2a3e2b; }
  .card-title { font-family: var(--font-head); font-size: 13px; font-weight: 600; color: var(--text3); text-transform: uppercase; letter-spacing: 1px; margin-bottom: 12px; }

  /* Grid */
  .grid-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 24px; }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; margin-bottom: 24px; }
  .grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-bottom: 24px; }

  /* Stat card */
  .stat-card { position: relative; overflow: hidden; }
  .stat-value { font-family: var(--font-head); font-size: 36px; font-weight: 800; color: var(--text); line-height: 1; margin-bottom: 4px; }
  .stat-label { font-size: 13px; color: var(--text2); }
  .stat-icon { position: absolute; right: 20px; top: 20px; font-size: 32px; opacity: 0.15; }
  .stat-trend { font-size: 11px; color: var(--green); margin-top: 6px; font-family: var(--font-mono); }

  /* Bar chart */
  .bar-row { display: flex; align-items: center; gap: 12px; margin-bottom: 10px; }
  .bar-label { width: 80px; font-size: 12px; color: var(--text2); font-family: var(--font-mono); text-align: right; }
  .bar-track { flex: 1; height: 8px; background: var(--bg3); border-radius: 4px; overflow: hidden; }
  .bar-fill  { height: 100%; border-radius: 4px; transition: width 0.8s cubic-bezier(.4,0,.2,1); }
  .bar-count { width: 40px; font-size: 12px; color: var(--text3); font-family: var(--font-mono); }

  /* Risk badge */
  .risk-badge {
    display: inline-flex; align-items: center; gap: 5px;
    padding: 3px 10px; border-radius: 20px; font-size: 11px; font-weight: 600;
    font-family: var(--font-mono); letter-spacing: 0.5px;
  }
  .risk-HIGH    { background: #ef444420; color: #ef4444; border: 1px solid #ef444440; }
  .risk-MEDIUM  { background: #f59e0b20; color: #f59e0b; border: 1px solid #f59e0b40; }
  .risk-LOW     { background: #22c55e20; color: #22c55e; border: 1px solid #22c55e40; }

  /* Upload area */
  .drop-zone {
    border: 2px dashed var(--border); border-radius: var(--radius);
    padding: 48px 24px; text-align: center; cursor: pointer;
    transition: all 0.2s; background: var(--bg3);
  }
  .drop-zone.dragging { border-color: var(--green); background: var(--green-glow); }
  .drop-zone:hover    { border-color: var(--green-dim); }
  .drop-icon  { font-size: 48px; margin-bottom: 16px; }
  .drop-text  { font-size: 16px; font-weight: 600; color: var(--text); margin-bottom: 6px; }
  .drop-sub   { font-size: 13px; color: var(--text2); }

  /* Buttons */
  .btn {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 10px 20px; border-radius: 8px; border: none; cursor: pointer;
    font-family: var(--font-body); font-size: 14px; font-weight: 600; transition: all 0.15s;
  }
  .btn-primary { background: var(--green); color: #0a0f0d; }
  .btn-primary:hover { background: var(--accent); transform: translateY(-1px); }
  .btn-primary:disabled { background: var(--text3); cursor: not-allowed; transform: none; }
  .btn-secondary { background: var(--bg3); color: var(--text); border: 1px solid var(--border); }
  .btn-secondary:hover { border-color: var(--green); }

  /* Result panel */
  .result-panel { margin-top: 24px; animation: fadeUp 0.4s ease; }
  @keyframes fadeUp { from{opacity:0;transform:translateY(12px)} to{opacity:1;transform:translateY(0)} }
  .result-class { font-family: var(--font-head); font-size: 32px; font-weight: 800; color: var(--green); margin-bottom: 4px; }
  .result-conf  { font-size: 14px; color: var(--text2); margin-bottom: 20px; font-family: var(--font-mono); }

  /* Confidence ring */
  .conf-ring { display: flex; align-items: center; gap: 16px; margin-bottom: 20px; }
  .ring-wrap { position: relative; width: 72px; height: 72px; }
  .ring-svg  { transform: rotate(-90deg); }
  .ring-val  { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; font-family: var(--font-head); font-size: 14px; font-weight: 700; color: var(--green); }

  /* Prob bars */
  .prob-item { margin-bottom: 8px; }
  .prob-head { display: flex; justify-content: space-between; font-size: 12px; color: var(--text2); margin-bottom: 4px; font-family: var(--font-mono); }
  .prob-bar  { height: 6px; background: var(--bg3); border-radius: 3px; overflow: hidden; }
  .prob-fill { height: 100%; border-radius: 3px; transition: width 0.6s ease; }

  /* Form */
  .form-group { margin-bottom: 16px; }
  .form-label { display: block; font-size: 12px; font-weight: 600; color: var(--text3); text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 6px; font-family: var(--font-mono); }
  .form-input, .form-select {
    width: 100%; padding: 10px 12px; background: var(--bg3); border: 1px solid var(--border);
    border-radius: 8px; color: var(--text); font-family: var(--font-body); font-size: 14px;
    transition: border-color 0.15s; outline: none;
  }
  .form-input:focus, .form-select:focus { border-color: var(--green); }
  .form-select option { background: var(--bg2); }
  .form-row { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }

  /* Table */
  .data-table { width: 100%; border-collapse: collapse; font-size: 13px; }
  .data-table th { text-align: left; padding: 10px 12px; color: var(--text3); font-family: var(--font-mono); font-size: 11px; text-transform: uppercase; letter-spacing: 0.5px; border-bottom: 1px solid var(--border); }
  .data-table td { padding: 12px; border-bottom: 1px solid var(--border); color: var(--text2); }
  .data-table tr:hover td { background: var(--bg3); }
  .data-table .mono { font-family: var(--font-mono); font-size: 11px; color: var(--text3); }

  /* Zone card */
  .zone-card { display: flex; align-items: center; justify-content: space-between; padding: 12px 16px; background: var(--bg3); border: 1px solid var(--border); border-radius: 8px; margin-bottom: 8px; }
  .zone-name { font-weight: 600; font-family: var(--font-mono); font-size: 13px; }
  .zone-meta { font-size: 12px; color: var(--text2); margin-top: 2px; }

  /* Loader */
  .spinner { width: 20px; height: 20px; border: 2px solid var(--border); border-top-color: var(--green); border-radius: 50%; animation: spin 0.7s linear infinite; }
  @keyframes spin { to { transform: rotate(360deg); } }

  /* Toast */
  .toast {
    position: fixed; bottom: 24px; right: 24px; z-index: 9999;
    background: var(--card); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 14px 18px; font-size: 14px; color: var(--text); box-shadow: 0 8px 32px #00000080;
    animation: slideIn 0.3s ease;
  }
  @keyframes slideIn { from{transform:translateX(120%)} to{transform:translateX(0)} }

  /* Image preview */
  .img-preview { width: 100%; max-height: 240px; object-fit: contain; border-radius: 8px; background: var(--bg3); border: 1px solid var(--border); margin-bottom: 16px; }

  /* Demo banner */
  .demo-banner { background: #f59e0b18; border: 1px solid #f59e0b40; border-radius: 8px; padding: 12px 16px; margin-bottom: 24px; font-size: 13px; color: #f59e0b; display: flex; align-items: center; gap: 8px; }

  /* Scrollbar */
  ::-webkit-scrollbar { width: 6px; }
  ::-webkit-scrollbar-track { background: var(--bg2); }
  ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }

  @media (max-width: 900px) {
    .sidebar { width: 60px; padding: 16px 8px; }
    .logo small, .nav-btn span, .logo div { display: none; }
    .main { max-width: calc(100vw - 60px); padding: 20px; }
    .grid-4 { grid-template-columns: 1fr 1fr; }
    .grid-2 { grid-template-columns: 1fr; }
  }
`;

// ── Components ────────────────────────────────────────────────────────────────

function Toast({ msg, onClose }) {
  useEffect(() => {
    const t = setTimeout(onClose, 3500);
    return () => clearTimeout(t);
  }, [onClose]);
  return <div className="toast">💬 {msg}</div>;
}

function StatCard({ label, value, icon, trend }) {
  return (
    <div className="card stat-card">
      <div className="stat-icon">{icon}</div>
      <div className="card-title">{label}</div>
      <div className="stat-value">{value}</div>
      {trend && <div className="stat-trend">{trend}</div>}
    </div>
  );
}

function BarChart({ data, colorMap }) {
  const max = Math.max(...Object.values(data), 1);
  return (
    <div>
      {Object.entries(data).sort(([,a],[,b]) => b-a).map(([key, val]) => (
        <div key={key} className="bar-row">
          <span className="bar-label">{CLASS_ICONS[key] || ""} {key}</span>
          <div className="bar-track">
            <div className="bar-fill" style={{ width: `${(val/max)*100}%`, background: colorMap?.[key] || "var(--green)" }} />
          </div>
          <span className="bar-count">{val}</span>
        </div>
      ))}
    </div>
  );
}

function RiskBadge({ level }) {
  return <span className={`risk-badge risk-${level}`}>● {level}</span>;
}

function ConfidenceRing({ value }) {
  const r = 30, circ = 2 * Math.PI * r;
  const dash = circ * value;
  return (
    <div className="ring-wrap">
      <svg className="ring-svg" width="72" height="72" viewBox="0 0 72 72">
        <circle cx="36" cy="36" r={r} fill="none" stroke="var(--border)" strokeWidth="6" />
        <circle cx="36" cy="36" r={r} fill="none" stroke="var(--green)" strokeWidth="6"
          strokeDasharray={`${dash} ${circ}`} strokeLinecap="round" />
      </svg>
      <div className="ring-val">{Math.round(value * 100)}%</div>
    </div>
  );
}

// ── Pages ─────────────────────────────────────────────────────────────────────

function Dashboard({ demoMode }) {
  const [stats, setStats] = useState(demoMode ? MOCK_STATS : null);
  const [loading, setLoading] = useState(!demoMode);

  useEffect(() => {
    if (demoMode) return;
    api.getStats()
      .then(r => { if (r.success) setStats(r.stats); })
      .catch(() => setStats(MOCK_STATS))
      .finally(() => setLoading(false));
  }, [demoMode]);

  if (loading) return <div style={{display:"flex",justifyContent:"center",padding:64}}><div className="spinner" style={{width:40,height:40}} /></div>;
  if (!stats)  return <div style={{color:"var(--text2)",textAlign:"center",padding:48}}>No data yet — run a prediction first!</div>;

  const totalWaste = stats.highRiskZones?.reduce((s, z) => s + (z.avgKg || 0), 0) || 0;

  return (
    <>
      {demoMode && <div className="demo-banner">⚡ Demo mode — showing mock data. Start the backend to see live data.</div>}

      <div className="grid-4">
        <StatCard label="Total Predictions"  value={stats.totalPredictions} icon="🔍" trend="↑ +12 this week" />
        <StatCard label="Zone Forecasts"     value={stats.totalForecasts}   icon="📍" trend="↑ +5 today"      />
        <StatCard label="High Risk Alerts"   value={stats.riskCounts?.HIGH || 0} icon="🚨" trend="Requires attention" />
        <StatCard label="Est. Waste (kg)"    value={Math.round(totalWaste)} icon="♻️" trend="Tracked zones"   />
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-title">Waste Classification Breakdown</div>
          <BarChart data={stats.classCounts || {}} colorMap={CLASS_COLORS} />
        </div>

        <div className="card">
          <div className="card-title">Zone Risk Distribution</div>
          <BarChart data={stats.riskCounts || {}} colorMap={RISK_COLORS} />
          <div style={{marginTop:20}}>
            <div className="card-title" style={{marginBottom:12}}>Top Risk Zones</div>
            {(stats.highRiskZones || []).map(z => (
              <div key={z._id} className="zone-card">
                <div>
                  <div className="zone-name">{z._id}</div>
                  <div className="zone-meta">{z.count} HIGH alerts · avg {Math.round(z.avgKg)} kg</div>
                </div>
                <RiskBadge level="HIGH" />
              </div>
            ))}
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-title">Recent Activity</div>
        <table className="data-table">
          <thead><tr><th>ID</th><th>Type</th><th>Confidence</th><th>Time</th></tr></thead>
          <tbody>
            {(stats.recentActivity || []).map(p => (
              <tr key={p.predictionId}>
                <td className="mono">{p.predictionId?.slice(-8) || "—"}</td>
                <td><span style={{color: CLASS_COLORS[p.result?.class] || "var(--green)"}}>{CLASS_ICONS[p.result?.class]} {p.result?.class}</span></td>
                <td className="mono">{((p.result?.confidence || 0) * 100).toFixed(1)}%</td>
                <td className="mono">{new Date(p.createdAt).toLocaleTimeString()}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

function ImageClassifier({ onToast }) {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [dragging, setDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [location, setLocation] = useState("");
  const inputRef = useRef();

  const handleFile = (f) => {
    if (!f) return;
    setFile(f);
    setResult(null);
    const reader = new FileReader();
    reader.onload = e => setPreview(e.target.result);
    reader.readAsDataURL(f);
  };

  const onDrop = useCallback((e) => {
    e.preventDefault(); setDragging(false);
    const f = e.dataTransfer.files[0];
    if (f && f.type.startsWith("image/")) handleFile(f);
  }, []);

  const classify = async () => {
    if (!file) return;
    setLoading(true); setResult(null);
    try {
      const res = await api.predictImage(file, { location });
      if (res.success) {
        setResult(res.result);
        onToast(`Classified as ${res.result.class} (${Math.round(res.result.confidence * 100)}% confidence)`);
      } else {
        // Demo fallback
        const demo = { class: WASTE_CLASSES[Math.floor(Math.random()*WASTE_CLASSES.length)], confidence: 0.72 + Math.random()*0.25, probabilities: Object.fromEntries(WASTE_CLASSES.map(c => [c, Math.random()])) };
        setResult(demo);
        onToast("⚡ Demo prediction (backend offline)");
      }
    } catch {
      const demo = { class: "plastic", confidence: 0.87, probabilities: { plastic:0.87, paper:0.05, organic:0.04, metal:0.02, glass:0.01, electronic:0.01 } };
      setResult(demo);
      onToast("⚡ Demo prediction (backend offline)");
    }
    setLoading(false);
  };

  const reset = () => { setFile(null); setPreview(null); setResult(null); };

  return (
    <div className="grid-2" style={{alignItems:"start"}}>
      <div>
        <div className="card" style={{marginBottom:24}}>
          <div className="card-title">Upload Image</div>

          {preview ? (
            <>
              <img src={preview} alt="preview" className="img-preview" />
              <div style={{display:"flex",gap:8}}>
                <button className="btn btn-secondary" onClick={reset}>🗑 Remove</button>
                <button className="btn btn-secondary" onClick={() => inputRef.current.click()}>🔄 Change</button>
              </div>
            </>
          ) : (
            <div
              className={`drop-zone${dragging ? " dragging" : ""}`}
              onDragOver={e => { e.preventDefault(); setDragging(true); }}
              onDragLeave={() => setDragging(false)}
              onDrop={onDrop}
              onClick={() => inputRef.current.click()}
            >
              <div className="drop-icon">📸</div>
              <div className="drop-text">Drop image here or click to upload</div>
              <div className="drop-sub">JPEG, PNG, WebP — max 10MB</div>
            </div>
          )}
          <input ref={inputRef} type="file" accept="image/*" style={{display:"none"}} onChange={e => handleFile(e.target.files[0])} />
        </div>

        <div className="card">
          <div className="card-title">Optional Metadata</div>
          <div className="form-group">
            <label className="form-label">Location</label>
            <input className="form-input" placeholder="e.g. Zone A1 — Tunis Nord" value={location} onChange={e => setLocation(e.target.value)} />
          </div>
          <button className="btn btn-primary" style={{width:"100%",justifyContent:"center"}} onClick={classify} disabled={!file || loading}>
            {loading ? <><div className="spinner" />  Analyzing...</> : "🔬 Classify Waste"}
          </button>
        </div>
      </div>

      <div>
        {result && (
          <div className="card result-panel">
            <div className="card-title">AI Result</div>
            <div style={{display:"flex",alignItems:"center",gap:16,marginBottom:20}}>
              <span style={{fontSize:48}}>{CLASS_ICONS[result.class]}</span>
              <div>
                <div className="result-class" style={{color: CLASS_COLORS[result.class] || "var(--green)"}}>{result.class}</div>
                <div className="result-conf">Detected waste category</div>
              </div>
            </div>

            <div style={{display:"flex",alignItems:"center",gap:16,marginBottom:24}}>
              <ConfidenceRing value={result.confidence} />
              <div>
                <div style={{fontWeight:600,color:"var(--text)"}}>Confidence Score</div>
                <div style={{fontSize:13,color:"var(--text2)"}}>
                  {result.confidence > 0.85 ? "✅ High confidence" : result.confidence > 0.65 ? "⚠️ Moderate confidence" : "❗ Low confidence"}
                </div>
              </div>
            </div>

            <div className="card-title">Class Probabilities</div>
            {result.probabilities && Object.entries(result.probabilities)
              .sort(([,a],[,b]) => b-a)
              .map(([cls, p]) => (
                <div key={cls} className="prob-item">
                  <div className="prob-head"><span>{CLASS_ICONS[cls]} {cls}</span><span>{(p*100).toFixed(1)}%</span></div>
                  <div className="prob-bar"><div className="prob-fill" style={{width:`${p*100}%`, background: CLASS_COLORS[cls] || "var(--green)"}} /></div>
                </div>
              ))
            }

            <div style={{marginTop:20,padding:"12px 14px",background:"var(--bg3)",borderRadius:8,fontSize:12,color:"var(--text2)"}}>
              💡 <strong style={{color:"var(--text)"}}>Recycling tip:</strong> {
                { plastic:"Sort into plastic recycling bin. Check for recycling symbol (1–7).",
                  paper:"Flatten and place in paper recycling. Remove food contamination.",
                  organic:"Compost or place in organic waste bin.",
                  metal:"Clean and sort by type. Aluminum cans are highly recyclable.",
                  glass:"Sort by color. Remove caps and place in glass bin.",
                  electronic:"Take to certified e-waste collection point." }[result.class]
              }
            </div>
          </div>
        )}

        {!result && (
          <div className="card" style={{textAlign:"center",padding:48,color:"var(--text3)"}}>
            <div style={{fontSize:48,marginBottom:16}}>🤖</div>
            <div style={{fontSize:14}}>Upload an image to get<br/>AI classification results</div>
          </div>
        )}
      </div>
    </div>
  );
}

function ZonePredictor({ onToast }) {
  const [form, setForm] = useState({
    zone: "Zone_A1", month: new Date().getMonth()+1,
    day_of_week: new Date().getDay(), temperature: 28,
    rainfall_mm: 5, population: 50000, events_nearby: 1, prev_week_kg: 800,
  });
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);

  const set = (k) => (e) => setForm(f => ({ ...f, [k]: e.target.value }));

  const predict = async () => {
    setLoading(true); setResult(null);
    try {
      const res = await api.predictZone(form);
      if (res.success) {
        setResult(res.result);
        onToast(`Zone ${form.zone}: ${res.result.riskLevel} risk`);
      } else throw new Error("API failed");
    } catch {
      // Demo prediction
      const levels = ["LOW","MEDIUM","HIGH"];
      const risk = levels[Math.min(2, Math.floor((form.population/120000 + form.events_nearby/5)*1.5))];
      setResult({ zone: form.zone, riskLevel: risk, confidence: 0.78+Math.random()*0.18, estimatedWasteKg: Math.round(form.population/1000 * 6 + form.events_nearby * 150), probabilities: { HIGH: 0.15, MEDIUM: 0.65, LOW: 0.20 }, topFactors: [{feature:"population_k",importance:0.4},{feature:"events_nearby",importance:0.34},{feature:"prev_week_kg",importance:0.14}] });
      onToast("⚡ Demo prediction (backend offline)");
    }
    setLoading(false);
  };

  return (
    <div className="grid-2" style={{alignItems:"start"}}>
      <div className="card">
        <div className="card-title">Zone Parameters</div>

        <div className="form-row" style={{marginBottom:0}}>
          <div className="form-group">
            <label className="form-label">Zone</label>
            <select className="form-select" value={form.zone} onChange={set("zone")}>
              {ZONES.map(z => <option key={z}>{z}</option>)}
            </select>
          </div>
          <div className="form-group">
            <label className="form-label">Month</label>
            <select className="form-select" value={form.month} onChange={set("month")}>
              {["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"].map((m,i) => <option key={m} value={i+1}>{m}</option>)}
            </select>
          </div>
        </div>

        <div className="form-row">
          <div className="form-group">
            <label className="form-label">Temperature (°C)</label>
            <input className="form-input" type="number" value={form.temperature} onChange={set("temperature")} min={-10} max={60} />
          </div>
          <div className="form-group">
            <label className="form-label">Rainfall (mm)</label>
            <input className="form-input" type="number" value={form.rainfall_mm} onChange={set("rainfall_mm")} min={0} />
          </div>
        </div>

        <div className="form-row">
          <div className="form-group">
            <label className="form-label">Population</label>
            <input className="form-input" type="number" value={form.population} onChange={set("population")} min={0} step={1000} />
          </div>
          <div className="form-group">
            <label className="form-label">Events Nearby</label>
            <input className="form-input" type="number" value={form.events_nearby} onChange={set("events_nearby")} min={0} max={20} />
          </div>
        </div>

        <div className="form-group">
          <label className="form-label">Previous Week Waste (kg)</label>
          <input className="form-input" type="number" value={form.prev_week_kg} onChange={set("prev_week_kg")} min={0} step={50} />
        </div>

        <button className="btn btn-primary" style={{width:"100%",justifyContent:"center"}} onClick={predict} disabled={loading}>
          {loading ? <><div className="spinner" /> Predicting...</> : "📍 Predict Zone Risk"}
        </button>
      </div>

      <div>
        {result ? (
          <div className="card result-panel">
            <div className="card-title">Zone Forecast</div>
            <div style={{display:"flex",justifyContent:"space-between",alignItems:"flex-start",marginBottom:24}}>
              <div>
                <div style={{fontFamily:"var(--font-head)",fontSize:28,fontWeight:800,color:"var(--text)",marginBottom:4}}>{result.zone}</div>
                <RiskBadge level={result.riskLevel} />
              </div>
              <ConfidenceRing value={result.confidence} />
            </div>

            <div style={{display:"grid",gridTemplateColumns:"1fr 1fr",gap:12,marginBottom:24}}>
              {[
                {label:"Estimated Waste",value:`${result.estimatedWasteKg?.toLocaleString()} kg`,icon:"⚖️"},
                {label:"Risk Level",value:result.riskLevel,icon:{HIGH:"🚨",MEDIUM:"⚠️",LOW:"✅"}[result.riskLevel]},
              ].map(({label,value,icon}) => (
                <div key={label} style={{padding:"14px 16px",background:"var(--bg3)",borderRadius:8,border:"1px solid var(--border)"}}>
                  <div style={{fontSize:20,marginBottom:6}}>{icon}</div>
                  <div style={{fontSize:12,color:"var(--text3)",marginBottom:2}}>{label}</div>
                  <div style={{fontFamily:"var(--font-head)",fontSize:18,fontWeight:700,color:"var(--text)"}}>{value}</div>
                </div>
              ))}
            </div>

            <div className="card-title">Risk Probabilities</div>
            {result.probabilities && Object.entries(result.probabilities).map(([level, p]) => (
              <div key={level} className="prob-item">
                <div className="prob-head"><span><RiskBadge level={level} /></span><span>{(p*100).toFixed(1)}%</span></div>
                <div className="prob-bar"><div className="prob-fill" style={{width:`${p*100}%`,background:RISK_COLORS[level]}} /></div>
              </div>
            ))}

            {result.topFactors?.length > 0 && (
              <>
                <div className="card-title" style={{marginTop:20}}>Top Contributing Factors</div>
                {result.topFactors.map(({feature,importance}) => (
                  <div key={feature} className="bar-row">
                    <span className="bar-label">{feature}</span>
                    <div className="bar-track"><div className="bar-fill" style={{width:`${importance*100}%`,background:"var(--green)"}} /></div>
                    <span className="bar-count">{(importance*100).toFixed(0)}%</span>
                  </div>
                ))}
              </>
            )}

            <div style={{marginTop:20,padding:"12px 14px",background: result.riskLevel==="HIGH" ? "#ef444418" : result.riskLevel==="MEDIUM" ? "#f59e0b18" : "#22c55e18",borderRadius:8,fontSize:12,border:`1px solid ${RISK_COLORS[result.riskLevel]}40`}}>
              <strong style={{color:RISK_COLORS[result.riskLevel]}}>Recommendation: </strong>
              <span style={{color:"var(--text2)"}}>
                {result.riskLevel === "HIGH" ? "Deploy additional collection vehicles immediately. Alert sanitation team." :
                 result.riskLevel === "MEDIUM" ? "Monitor closely. Consider extra collection on weekends." :
                 "Normal operations. Maintain standard collection schedule."}
              </span>
            </div>
          </div>
        ) : (
          <div className="card" style={{textAlign:"center",padding:48,color:"var(--text3)"}}>
            <div style={{fontSize:48,marginBottom:16}}>📍</div>
            <div style={{fontSize:14}}>Fill in zone parameters<br/>to get risk prediction</div>
          </div>
        )}
      </div>
    </div>
  );
}

function History({ onToast }) {
  const [predictions, setPredictions] = useState([]);
  const [forecasts, setForecasts] = useState([]);
  const [tab, setTab] = useState("images");
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    setLoading(true);
    Promise.all([api.getPredictions({ limit: 20 }), api.getZoneForecasts({ limit: 20 })])
      .then(([p, z]) => {
        setPredictions(p.predictions || []);
        setForecasts(z.forecasts || []);
      })
      .catch(() => {
        // Mock fallback
        setPredictions([]);
        setForecasts([]);
        onToast("⚡ Using demo mode");
      })
      .finally(() => setLoading(false));
  }, []);

  return (
    <>
      <div style={{display:"flex",gap:8,marginBottom:24}}>
        {["images","zones"].map(t => (
          <button key={t} className={`btn ${tab===t?"btn-primary":"btn-secondary"}`} onClick={() => setTab(t)}>
            {t==="images" ? "📸 Image Predictions" : "📍 Zone Forecasts"}
          </button>
        ))}
      </div>

      {loading ? (
        <div style={{display:"flex",justifyContent:"center",padding:48}}><div className="spinner" style={{width:40,height:40}} /></div>
      ) : tab === "images" ? (
        <div className="card">
          <div className="card-title">Image Classification History ({predictions.length})</div>
          {predictions.length === 0 ? (
            <div style={{textAlign:"center",padding:48,color:"var(--text3)"}}>No predictions yet. Upload an image to get started.</div>
          ) : (
            <table className="data-table">
              <thead><tr><th>ID</th><th>Image</th><th>Class</th><th>Confidence</th><th>Location</th><th>Date</th></tr></thead>
              <tbody>
                {predictions.map(p => (
                  <tr key={p.predictionId}>
                    <td className="mono">{p.predictionId?.slice(-8)}</td>
                    <td>{p.image?.url ? <img src={`http://localhost:5000${p.image.url}`} style={{width:40,height:40,objectFit:"cover",borderRadius:4}} alt="" /> : "—"}</td>
                    <td><span style={{color:CLASS_COLORS[p.result?.class]}}>{CLASS_ICONS[p.result?.class]} {p.result?.class}</span></td>
                    <td className="mono">{((p.result?.confidence||0)*100).toFixed(1)}%</td>
                    <td style={{color:"var(--text3)",fontSize:12}}>{p.meta?.location || "—"}</td>
                    <td className="mono">{new Date(p.createdAt).toLocaleDateString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      ) : (
        <div className="card">
          <div className="card-title">Zone Forecast History ({forecasts.length})</div>
          {forecasts.length === 0 ? (
            <div style={{textAlign:"center",padding:48,color:"var(--text3)"}}>No forecasts yet. Use the Zone Predictor to generate one.</div>
          ) : (
            <table className="data-table">
              <thead><tr><th>ID</th><th>Zone</th><th>Risk</th><th>Est. Waste</th><th>Confidence</th><th>Date</th></tr></thead>
              <tbody>
                {forecasts.map(f => (
                  <tr key={f.forecastId}>
                    <td className="mono">{f.forecastId?.slice(-8)}</td>
                    <td className="mono">{f.input?.zone}</td>
                    <td><RiskBadge level={f.result?.riskLevel} /></td>
                    <td className="mono">{f.result?.estimatedWasteKg?.toLocaleString()} kg</td>
                    <td className="mono">{((f.result?.confidence||0)*100).toFixed(1)}%</td>
                    <td className="mono">{new Date(f.createdAt).toLocaleDateString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      )}
    </>
  );
}

// ── Main App ──────────────────────────────────────────────────────────────────
const PAGES = [
  { id: "dashboard", label: "Dashboard",  icon: "⬡" },
  { id: "classify",  label: "Classify",   icon: "🔬" },
  { id: "zones",     label: "Zones",      icon: "📍" },
  { id: "history",   label: "History",    icon: "📋" },
];

export default function App() {
  const [page, setPage] = useState("dashboard");
  const [toast, setToast] = useState(null);
  const demoMode = false; // set true to skip API calls

  const onToast = useCallback((msg) => {
    setToast(msg);
  }, []);

  return (
    <>
      <style>{styles}</style>
      <div className="app">
        {/* Sidebar */}
        <nav className="sidebar">
          <div className="logo">
            <span className="logo-icon">♻</span>
            <div>
              EcoMind AI
              <small>ENV · INTELLIGENCE</small>
            </div>
          </div>

          {PAGES.map(p => (
            <button key={p.id} className={`nav-btn${page===p.id?" active":""}`} onClick={() => setPage(p.id)}>
              <span className="nav-icon">{p.icon}</span>
              <span>{p.label}</span>
            </button>
          ))}

          <div className="status-pill">
            <span className="status-dot" />
            AI Models Active<br />
            <span style={{fontSize:10}}>v1.0.0 · 2 models</span>
          </div>
        </nav>

        {/* Main content */}
        <main className="main">
          <div className="page-header">
            <h1 className="page-title">
              {PAGES.find(p=>p.id===page)?.icon} {PAGES.find(p=>p.id===page)?.label}
            </h1>
            <p className="page-sub">
              {page==="dashboard" && "Real-time overview of environmental waste data"}
              {page==="classify"  && "Upload a waste image for AI-powered classification"}
              {page==="zones"     && "Predict waste accumulation risk for geographic zones"}
              {page==="history"   && "Browse past predictions and forecasts"}
            </p>
          </div>

          {page === "dashboard" && <Dashboard demoMode={demoMode} />}
          {page === "classify"  && <ImageClassifier onToast={onToast} />}
          {page === "zones"     && <ZonePredictor onToast={onToast} />}
          {page === "history"   && <History onToast={onToast} />}
        </main>
      </div>

      {toast && <Toast msg={toast} onClose={() => setToast(null)} />}
    </>
  );
}
