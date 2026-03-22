// SafeWatch — React Live Dashboard
// File: src/App.jsx
// Run: npm create vite@latest safewatch-dashboard -- --template react
//      cd safewatch-dashboard && npm install && npm run dev

import { useState, useEffect, useRef, useCallback } from "react";

const API  = "http://localhost:8000";
const WS_STREAM = "ws://localhost:8000/ws/stream";
const WS_ALERTS = "ws://localhost:8000/ws/alerts";

// ─── TIER CONFIG ──────────────────────────────────────────────────────────────

const TIER_STYLES = {
  CRITICAL: { bg: "#fef2f2", border: "#dc2626", text: "#dc2626", badge: "#dc2626" },
  HIGH:     { bg: "#fff7ed", border: "#ea580c", text: "#ea580c", badge: "#ea580c" },
  MEDIUM:   { bg: "#fefce8", border: "#ca8a04", text: "#ca8a04", badge: "#ca8a04" },
  LOW:      { bg: "#f8fafc", border: "#94a3b8", text: "#64748b", badge: "#94a3b8" },
  SAFE:     { bg: "#f0fdf4", border: "#16a34a", text: "#16a34a", badge: "#16a34a" },
};

const CLASS_LABELS = {
  fire:           "Fire",
  smoke:          "Smoke",
  zone_intrusion: "Zone breach",
  person_fall:    "Person fall",
  no_helmet:      "No helmet",
  no_vest:        "No vest",
  no_gloves:      "No gloves",
  no_goggles:     "No goggles",
};

// ─── HOOKS ────────────────────────────────────────────────────────────────────

function useWebSocket(url, onMessage) {
  const wsRef = useRef(null);
  useEffect(() => {
    const connect = () => {
      wsRef.current = new WebSocket(url);
      wsRef.current.onmessage = (e) => onMessage(JSON.parse(e.data));
      wsRef.current.onclose = () => setTimeout(connect, 2000);
    };
    connect();
    return () => wsRef.current?.close();
  }, [url]);
}

function useAPI(endpoint, interval = 3000) {
  const [data, setData] = useState(null);
  useEffect(() => {
    const fetch_ = () =>
      fetch(API + endpoint)
        .then((r) => r.json())
        .then(setData)
        .catch(() => {});
    fetch_();
    const id = setInterval(fetch_, interval);
    return () => clearInterval(id);
  }, [endpoint, interval]);
  return data;
}

// ─── COMPONENTS ───────────────────────────────────────────────────────────────

function UHPSGauge({ score, tier }) {
  const pct   = Math.min(100, (score / 10) * 100);
  const style = TIER_STYLES[tier] || TIER_STYLES.SAFE;
  return (
    <div style={{ padding: "16px 20px", background: style.bg,
      border: `1.5px solid ${style.border}`, borderRadius: 12 }}>
      <div style={{ display: "flex", justifyContent: "space-between",
        alignItems: "center", marginBottom: 8 }}>
        <span style={{ fontSize: 13, fontWeight: 500,
          color: "#374151" }}>Unified Hazard Priority Score</span>
        <span style={{ fontSize: 11, fontWeight: 500, padding: "2px 10px",
          borderRadius: 20, background: style.badge,
          color: "#fff" }}>{tier}</span>
      </div>
      <div style={{ background: "#e5e7eb", borderRadius: 6, height: 10,
        overflow: "hidden", marginBottom: 8 }}>
        <div style={{ width: `${pct}%`, height: "100%",
          background: style.border,
          transition: "width 0.3s ease", borderRadius: 6 }} />
      </div>
      <div style={{ display: "flex", justifyContent: "space-between" }}>
        <span style={{ fontSize: 28, fontWeight: 500,
          color: style.text }}>{score.toFixed(1)}</span>
        <span style={{ fontSize: 13, color: "#9ca3af",
          alignSelf: "flex-end", paddingBottom: 4 }}>/ 10</span>
      </div>
    </div>
  );
}

function MetricCard({ label, value, unit = "", color = "#374151" }) {
  return (
    <div style={{ background: "#f9fafb", borderRadius: 10,
      border: "0.5px solid #e5e7eb", padding: "12px 16px" }}>
      <div style={{ fontSize: 11, color: "#9ca3af",
        textTransform: "uppercase", letterSpacing: "0.06em",
        marginBottom: 4 }}>{label}</div>
      <div style={{ fontSize: 22, fontWeight: 500, color }}>
        {value}<span style={{ fontSize: 13, color: "#9ca3af" }}> {unit}</span>
      </div>
    </div>
  );
}

function HazardBadge({ name, contribution }) {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 6,
      background: "#fef2f2", border: "0.5px solid #fca5a5",
      borderRadius: 6, padding: "4px 10px", fontSize: 12 }}>
      <span style={{ color: "#dc2626", fontWeight: 500 }}>
        {CLASS_LABELS[name] || name}
      </span>
      <span style={{ color: "#9ca3af" }}>{contribution.toFixed(1)}</span>
    </div>
  );
}

function IncidentRow({ incident }) {
  const style = TIER_STYLES[incident.tier] || TIER_STYLES.LOW;
  const time  = new Date(incident.timestamp).toLocaleTimeString();
  return (
    <tr style={{ borderBottom: "0.5px solid #f3f4f6" }}>
      <td style={{ padding: "8px 12px", fontSize: 12,
        color: "#6b7280" }}>{time}</td>
      <td style={{ padding: "8px 12px" }}>
        <span style={{ fontSize: 11, fontWeight: 500, padding: "2px 8px",
          borderRadius: 20, background: style.badge,
          color: "#fff" }}>{incident.tier}</span>
      </td>
      <td style={{ padding: "8px 12px", fontSize: 13,
        fontWeight: 500 }}>{incident.uhps_score.toFixed(1)}</td>
      <td style={{ padding: "8px 12px", fontSize: 12, color: "#374151" }}>
        {incident.hazards.map((h) => CLASS_LABELS[h.class] || h.class).join(", ")}
      </td>
    </tr>
  );
}

function SeverityConfig({ weights, onUpdate }) {
  const [local, setLocal] = useState(weights || {});
  useEffect(() => { if (weights) setLocal(weights); }, [weights]);

  const save = () =>
    fetch(`${API}/config/severity`, {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify(local),
    }).then(() => onUpdate(local));

  return (
    <div style={{ background: "#fff", border: "0.5px solid #e5e7eb",
      borderRadius: 12, padding: 16 }}>
      <div style={{ fontSize: 13, fontWeight: 500, marginBottom: 12,
        color: "#374151" }}>Severity weight configuration</div>
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr",
        gap: 8 }}>
        {Object.entries(local).map(([key, val]) => (
          <div key={key} style={{ display: "flex", alignItems: "center",
            gap: 8 }}>
            <label style={{ fontSize: 12, color: "#6b7280",
              width: 100 }}>{CLASS_LABELS[key] || key}</label>
            <input
              type="range" min="1" max="10" step="1"
              value={val}
              onChange={(e) =>
                setLocal((p) => ({ ...p, [key]: Number(e.target.value) }))
              }
              style={{ flex: 1 }}
            />
            <span style={{ fontSize: 12, fontWeight: 500,
              minWidth: 16, color: "#374151" }}>{val}</span>
          </div>
        ))}
      </div>
      <button onClick={save}
        style={{ marginTop: 12, padding: "6px 16px", fontSize: 12,
          fontWeight: 500, borderRadius: 6, background: "#2563eb",
          color: "#fff", border: "none", cursor: "pointer" }}>
        Save weights
      </button>
    </div>
  );
}

// ─── MAIN APP ─────────────────────────────────────────────────────────────────

export default function App() {
  const [frameSrc,    setFrameSrc]    = useState(null);
  const [uhps,        setUhps]        = useState(0);
  const [tier,        setTier]        = useState("SAFE");
  const [fps,         setFps]         = useState(0);
  const [hazards,     setHazards]     = useState([]);
  const [incidents,   setIncidents]   = useState([]);
  const [analytics,   setAnalytics]   = useState(null);
  const [weights,     setWeights]     = useState(null);
  const [isRunning,   setIsRunning]   = useState(false);
  const [source,      setSource]      = useState("0");
  const [modelPath,   setModelPath]   = useState(
    "runs/safewatch/train/weights/best.pt"
  );
  const [activeTab,   setActiveTab]   = useState("live");

  // WebSocket: live frame stream
  useWebSocket(WS_STREAM, useCallback((data) => {
    setFrameSrc(`data:image/jpeg;base64,${data.frame}`);
    setUhps(data.uhps);
    setTier(data.tier);
    setFps(data.fps);
    setHazards(data.hazards || []);
  }, []));

  // WebSocket: alert events
  useWebSocket(WS_ALERTS, useCallback((incident) => {
    setIncidents((prev) => [incident, ...prev].slice(0, 100));
  }, []));

  // Poll analytics
  const analyticsData = useAPI("/analytics", 5000);
  useEffect(() => { if (analyticsData) setAnalytics(analyticsData); }, [analyticsData]);

  // Poll severity config
  const configData = useAPI("/config/severity", 30000);
  useEffect(() => {
    if (configData?.weights) setWeights(configData.weights);
  }, [configData]);

  const startInference = () =>
    fetch(`${API}/start`, {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source, model_path: modelPath, conf: 0.4, iou: 0.45 }),
    }).then(() => setIsRunning(true));

  const stopInference = () =>
    fetch(`${API}/stop`, { method: "POST" })
      .then(() => setIsRunning(false));

  const tierStyle = TIER_STYLES[tier] || TIER_STYLES.SAFE;

  return (
    <div style={{ minHeight: "100vh", background: "#f8fafc",
      fontFamily: "system-ui, sans-serif" }}>

      {/* ── Header ── */}
      <div style={{ background: "#fff", borderBottom: "0.5px solid #e5e7eb",
        padding: "12px 24px", display: "flex",
        alignItems: "center", gap: 16 }}>
        <div style={{ fontWeight: 500, fontSize: 16 }}>SafeWatch</div>
        <div style={{ fontSize: 12, color: "#9ca3af" }}>
          Multi-Hazard Safety Monitor
        </div>
        <div style={{ marginLeft: "auto", display: "flex", gap: 8 }}>
          {["live", "incidents", "analytics", "config"].map((tab) => (
            <button key={tab}
              onClick={() => setActiveTab(tab)}
              style={{ padding: "5px 14px", fontSize: 12, borderRadius: 6,
                border: "0.5px solid",
                borderColor: activeTab === tab ? "#2563eb" : "#e5e7eb",
                background: activeTab === tab ? "#eff6ff" : "#fff",
                color: activeTab === tab ? "#2563eb" : "#6b7280",
                cursor: "pointer", textTransform: "capitalize" }}>
              {tab}
            </button>
          ))}
        </div>
      </div>

      <div style={{ maxWidth: 1200, margin: "0 auto", padding: 20 }}>

        {/* ── Live Tab ── */}
        {activeTab === "live" && (
          <div style={{ display: "grid",
            gridTemplateColumns: "1fr 340px", gap: 16 }}>

            {/* Camera feed */}
            <div style={{ background: "#111827", borderRadius: 12,
              overflow: "hidden", minHeight: 400, display: "flex",
              alignItems: "center", justifyContent: "center" }}>
              {frameSrc ? (
                <img src={frameSrc} alt="live feed"
                  style={{ width: "100%", display: "block" }} />
              ) : (
                <div style={{ color: "#6b7280", fontSize: 13 }}>
                  No feed — click Start to begin
                </div>
              )}
            </div>

            {/* Right panel */}
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>

              {/* Control */}
              <div style={{ background: "#fff", borderRadius: 12,
                border: "0.5px solid #e5e7eb", padding: 16 }}>
                <div style={{ fontSize: 13, fontWeight: 500,
                  marginBottom: 10, color: "#374151" }}>Camera source</div>
                <input value={source}
                  onChange={(e) => setSource(e.target.value)}
                  placeholder="0 = webcam, or RTSP/video path"
                  style={{ width: "100%", marginBottom: 8, padding: "6px 10px",
                    fontSize: 12, borderRadius: 6, border: "0.5px solid #e5e7eb" }}
                />
                <button
                  onClick={isRunning ? stopInference : startInference}
                  style={{ width: "100%", padding: "8px 0", fontSize: 13,
                    fontWeight: 500, borderRadius: 6, border: "none",
                    cursor: "pointer",
                    background: isRunning ? "#dc2626" : "#2563eb",
                    color: "#fff" }}>
                  {isRunning ? "Stop" : "Start monitoring"}
                </button>
              </div>

              {/* UHPS Gauge */}
              <UHPSGauge score={uhps} tier={tier} />

              {/* Metrics row */}
              <div style={{ display: "grid",
                gridTemplateColumns: "1fr 1fr", gap: 8 }}>
                <MetricCard label="FPS" value={fps.toFixed(1)} />
                <MetricCard label="Incidents today"
                  value={incidents.length} />
              </div>

              {/* Active hazards */}
              {hazards.length > 0 && (
                <div style={{ background: "#fff", border: "0.5px solid #e5e7eb",
                  borderRadius: 12, padding: 14 }}>
                  <div style={{ fontSize: 12, color: "#9ca3af",
                    marginBottom: 8, textTransform: "uppercase",
                    letterSpacing: "0.06em" }}>Active hazards</div>
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                    {hazards.map(([name, score]) => (
                      <HazardBadge key={name} name={name}
                        contribution={score} />
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>
        )}

        {/* ── Incidents Tab ── */}
        {activeTab === "incidents" && (
          <div style={{ background: "#fff", borderRadius: 12,
            border: "0.5px solid #e5e7eb", overflow: "hidden" }}>
            <div style={{ padding: "14px 20px",
              borderBottom: "0.5px solid #f3f4f6" }}>
              <span style={{ fontSize: 14, fontWeight: 500,
                color: "#374151" }}>Incident log</span>
              <span style={{ marginLeft: 8, fontSize: 12,
                color: "#9ca3af" }}>({incidents.length} events)</span>
            </div>
            <table style={{ width: "100%", borderCollapse: "collapse" }}>
              <thead>
                <tr style={{ background: "#f9fafb" }}>
                  {["Time", "Tier", "UHPS", "Hazards"].map((h) => (
                    <th key={h} style={{ padding: "10px 12px", fontSize: 11,
                      fontWeight: 500, color: "#9ca3af",
                      textAlign: "left", textTransform: "uppercase",
                      letterSpacing: "0.05em" }}>{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {incidents.slice(0, 50).map((inc, i) => (
                  <IncidentRow key={i} incident={inc} />
                ))}
              </tbody>
            </table>
          </div>
        )}

        {/* ── Analytics Tab ── */}
        {activeTab === "analytics" && analytics && (
          <div style={{ display: "grid",
            gridTemplateColumns: "1fr 1fr", gap: 16 }}>
            <div style={{ background: "#fff", borderRadius: 12,
              border: "0.5px solid #e5e7eb", padding: 20 }}>
              <div style={{ fontSize: 13, fontWeight: 500,
                color: "#374151", marginBottom: 14 }}>
                Hazard frequency
              </div>
              {Object.entries(analytics.hazard_frequency)
                .sort(([,a],[,b]) => b - a)
                .map(([cls, count]) => {
                  const max = Math.max(
                    ...Object.values(analytics.hazard_frequency), 1
                  );
                  return (
                    <div key={cls} style={{ marginBottom: 10 }}>
                      <div style={{ display: "flex",
                        justifyContent: "space-between",
                        marginBottom: 3 }}>
                        <span style={{ fontSize: 12,
                          color: "#374151" }}>
                          {CLASS_LABELS[cls] || cls}
                        </span>
                        <span style={{ fontSize: 12,
                          color: "#9ca3af" }}>{count}</span>
                      </div>
                      <div style={{ background: "#f3f4f6",
                        borderRadius: 4, height: 6 }}>
                        <div style={{
                          width: `${(count / max) * 100}%`,
                          height: "100%", background: "#2563eb",
                          borderRadius: 4 }} />
                      </div>
                    </div>
                  );
                })}
            </div>

            <div style={{ background: "#fff", borderRadius: 12,
              border: "0.5px solid #e5e7eb", padding: 20 }}>
              <div style={{ fontSize: 13, fontWeight: 500,
                color: "#374151", marginBottom: 14 }}>
                Alert tier distribution
              </div>
              {Object.entries(analytics.tier_counts).map(([tier, count]) => {
                const s = TIER_STYLES[tier] || TIER_STYLES.LOW;
                const total = Object.values(analytics.tier_counts)
                  .reduce((a, b) => a + b, 0) || 1;
                return (
                  <div key={tier}
                    style={{ display: "flex", alignItems: "center",
                      gap: 10, marginBottom: 10 }}>
                    <span style={{ fontSize: 11, fontWeight: 500,
                      padding: "2px 8px", borderRadius: 20,
                      background: s.badge, color: "#fff",
                      minWidth: 70, textAlign: "center" }}>
                      {tier}
                    </span>
                    <div style={{ flex: 1, background: "#f3f4f6",
                      borderRadius: 4, height: 8 }}>
                      <div style={{
                        width: `${(count / total) * 100}%`,
                        height: "100%", background: s.border,
                        borderRadius: 4 }} />
                    </div>
                    <span style={{ fontSize: 12, color: "#9ca3af",
                      minWidth: 24 }}>{count}</span>
                  </div>
                );
              })}
              <div style={{ marginTop: 16, paddingTop: 12,
                borderTop: "0.5px solid #f3f4f6",
                fontSize: 12, color: "#9ca3af" }}>
                Total incidents: {analytics.total_incidents}
              </div>
            </div>
          </div>
        )}

        {/* ── Config Tab ── */}
        {activeTab === "config" && (
          <div style={{ maxWidth: 600 }}>
            <SeverityConfig weights={weights}
              onUpdate={(w) => setWeights(w)} />
            <div style={{ marginTop: 16, background: "#f0fdf4",
              border: "0.5px solid #86efac", borderRadius: 10,
              padding: 14, fontSize: 12, color: "#166534" }}>
              Adjusting severity weights changes the UHPS formula in real time.
              Higher weight = higher priority for that hazard class.
              Changes are logged for your IEEE paper ablation study.
            </div>
          </div>
        )}

      </div>
    </div>
  );
}
