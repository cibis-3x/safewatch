import { useState, useEffect, useRef } from "react";

const API = "http://localhost:8000";
const WS  = "ws://localhost:8000/ws";

const TIER_COLOR = {
  CRITICAL: "#ef4444",
  HIGH:     "#f97316",
  MEDIUM:   "#eab308",
  LOW:      "#22c55e",
  SAFE:     "#22c55e",
};

export default function App() {
  const [tab, setTab]               = useState("live");
  const [monitoring, setMonitoring] = useState(false);
  const [source, setSource]         = useState("0");
  const [frame, setFrame]           = useState(null);
  const [uhps, setUhps]             = useState(0);
  const [tier, setTier]             = useState("SAFE");
  const [fps, setFps]               = useState(0);
  const [detections, setDetections] = useState([]);
  const [incidents, setIncidents]   = useState([]);
  const [analytics, setAnalytics]   = useState(null);
  const [weights, setWeights]       = useState({
    fire:3.0, smoke:2.5, zone_intrusion:2.0, person_fall:3.0,
    no_helmet:2.0, no_vest:1.5, no_gloves:1.0, no_goggles:1.0
  });
  const wsRef = useRef(null);

  // Fetch incidents & analytics whenever tab changes
  useEffect(() => {
    if (tab === "incidents") fetchIncidents();
    if (tab === "analytics") fetchAnalytics();
    if (tab === "config")    fetchWeights();
  }, [tab]);

  async function fetchIncidents() {
    try {
      const r = await fetch(`${API}/incidents`);
      const d = await r.json();
      setIncidents(d.reverse());
    } catch(e) { console.error("incidents error", e); }
  }

  async function fetchAnalytics() {
    try {
      const r = await fetch(`${API}/analytics`);
      const d = await r.json();
      setAnalytics(d);
    } catch(e) { console.error("analytics error", e); }
  }

  async function fetchWeights() {
    try {
      const r = await fetch(`${API}/config/severity`);
      const d = await r.json();
      setWeights(d);
    } catch(e) { console.error("weights error", e); }
  }

  async function saveWeights() {
    try {
      await fetch(`${API}/config/severity`, {
        method: "POST",
        headers: {"Content-Type":"application/json"},
        body: JSON.stringify(weights),
      });
      alert("Weights saved!");
    } catch(e) { alert("Failed to save"); }
  }

  function startMonitoring() {
    if (wsRef.current) wsRef.current.close();
    const ws = new WebSocket(WS);
    wsRef.current = ws;

    ws.onopen = () => {
      ws.send(JSON.stringify({ source }));
      setMonitoring(true);
    };

    ws.onmessage = (e) => {
      const data = JSON.parse(e.data);
      if (data.error) { alert(data.error); stopMonitoring(); return; }
      if (data.frame)      setFrame(`data:image/jpeg;base64,${data.frame}`);
      if (data.uhps !== undefined) setUhps(data.uhps);
      if (data.tier)       setTier(data.tier);
      if (data.fps)        setFps(data.fps);
      if (data.detections) setDetections(data.detections);
      if (data.incident)   setIncidents(prev => [data.incident, ...prev.slice(0,99)]);
    };

    ws.onerror = (e) => { console.error("WS error", e); };
    ws.onclose = () => { setMonitoring(false); };
  }

  function stopMonitoring() {
    if (wsRef.current) wsRef.current.close();
    setMonitoring(false);
    setFrame(null);
    setUhps(0); setTier("SAFE"); setFps(0); setDetections([]);
  }

  // ── Styles ──────────────────────────────────────────────────────────────────
  const s = {
    app:    { fontFamily:"Inter,sans-serif", background:"#f8fafc", minHeight:"100vh" },
    nav:    { display:"flex", alignItems:"center", padding:"12px 24px",
              background:"#fff", borderBottom:"1px solid #e2e8f0", gap:16 },
    title:  { fontWeight:700, fontSize:20, color:"#1e293b", marginRight:"auto" },
    sub:    { color:"#94a3b8", fontSize:13 },
    tab:    (active) => ({
              padding:"6px 16px", borderRadius:6, border:"1px solid #e2e8f0",
              background: active?"#3b82f6":"#fff",
              color: active?"#fff":"#64748b",
              cursor:"pointer", fontSize:14, fontWeight: active?600:400,
            }),
    body:   { display:"flex", gap:20, padding:20, maxWidth:1400, margin:"0 auto" },
    feed:   { flex:1, background:"#0f172a", borderRadius:12, overflow:"hidden",
              minHeight:480, display:"flex", alignItems:"center", justifyContent:"center",
              position:"relative" },
    img:    { width:"100%", height:"100%", objectFit:"contain" },
    noFeed: { color:"#475569", fontSize:15 },
    panel:  { width:300, display:"flex", flexDirection:"column", gap:16 },
    card:   { background:"#fff", borderRadius:10, padding:16,
              boxShadow:"0 1px 3px rgba(0,0,0,0.08)" },
    uhpsNum:{ fontSize:48, fontWeight:800, lineHeight:1 },
    badge:  (t) => ({
              padding:"4px 10px", borderRadius:20, fontSize:13, fontWeight:700,
              background: TIER_COLOR[t]||"#22c55e", color:"#fff",
            }),
    bar:    (pct, t) => ({
              height:8, borderRadius:4, background:"#e2e8f0",
              overflow:"hidden", marginTop:8,
            }),
    barFill:(pct,t)=>({
              height:"100%", width:`${Math.min(pct*10,100)}%`,
              background: TIER_COLOR[t]||"#22c55e",
              transition:"width 0.3s",
            }),
    row2:   { display:"grid", gridTemplateColumns:"1fr 1fr", gap:12 },
    stat:   { background:"#fff", borderRadius:10, padding:14, textAlign:"center",
              boxShadow:"0 1px 3px rgba(0,0,0,0.08)" },
    statN:  { fontSize:28, fontWeight:700, color:"#1e293b" },
    statL:  { fontSize:11, color:"#94a3b8", textTransform:"uppercase", letterSpacing:1 },
    input:  { width:"100%", padding:"8px 12px", borderRadius:6,
              border:"1px solid #e2e8f0", fontSize:14, boxSizing:"border-box" },
    btn:    (color) => ({
              width:"100%", padding:"10px", borderRadius:8, border:"none",
              background:color, color:"#fff", fontWeight:600, cursor:"pointer", fontSize:15,
            }),
    table:  { width:"100%", borderCollapse:"collapse", fontSize:13 },
    th:     { textAlign:"left", padding:"8px 12px", borderBottom:"2px solid #e2e8f0",
              color:"#94a3b8", fontSize:11, textTransform:"uppercase", letterSpacing:1 },
    td:     { padding:"10px 12px", borderBottom:"1px solid #f1f5f9", color:"#334155" },
    full:   { padding:24 },
    h2:     { fontSize:18, fontWeight:700, color:"#1e293b", marginBottom:16 },
    grid2:  { display:"grid", gridTemplateColumns:"1fr 1fr", gap:20 },
    cbar:   (pct,color)=>({
              height:28, width:`${pct}%`, background:color,
              borderRadius:4, display:"flex", alignItems:"center",
              paddingLeft:8, color:"#fff", fontSize:12, fontWeight:600,
              minWidth:30, transition:"width 0.5s",
            }),
    range:  { width:"100%", accentColor:"#3b82f6" },
  };

  // ── Render tabs ──────────────────────────────────────────────────────────────
  function renderLive() {
    return (
      <div style={s.body}>
        {/* Video feed */}
        <div style={s.feed}>
          {frame
            ? <img src={frame} style={s.img} alt="live feed" />
            : <span style={s.noFeed}>No feed — click Start to begin</span>
          }
        </div>

        {/* Right panel */}
        <div style={s.panel}>
          <div style={s.card}>
            <div style={{fontSize:12,color:"#94a3b8",marginBottom:6}}>Camera source</div>
            <input style={s.input} value={source}
              onChange={e=>setSource(e.target.value)} placeholder="0 = webcam" />
            <div style={{marginTop:10}}>
              {!monitoring
                ? <button style={s.btn("#3b82f6")} onClick={startMonitoring}>Start monitoring</button>
                : <button style={s.btn("#ef4444")} onClick={stopMonitoring}>Stop monitoring</button>
              }
            </div>
          </div>

          <div style={{...s.card, borderLeft:`4px solid ${TIER_COLOR[tier]||"#22c55e"}`}}>
            <div style={{display:"flex",justifyContent:"space-between",alignItems:"center",marginBottom:8}}>
              <span style={{fontSize:13,fontWeight:600,color:"#64748b"}}>Unified Hazard Priority Score</span>
              <span style={s.badge(tier)}>{tier}</span>
            </div>
            <div style={{...s.uhpsNum, color: TIER_COLOR[tier]||"#22c55e"}}>{uhps.toFixed(1)}</div>
            <div style={{fontSize:12,color:"#94a3b8"}}>/ 10</div>
            <div style={s.bar(uhps,tier)}>
              <div style={s.barFill(uhps,tier)} />
            </div>
          </div>

          <div style={s.row2}>
            <div style={s.stat}>
              <div style={s.statN}>{fps.toFixed(1)}</div>
              <div style={s.statL}>FPS</div>
            </div>
            <div style={s.stat}>
              <div style={s.statN}>{incidents.length}</div>
              <div style={s.statL}>Incidents Today</div>
            </div>
          </div>

          {detections.length > 0 && (
            <div style={s.card}>
              <div style={{fontSize:12,color:"#94a3b8",marginBottom:8}}>Active detections</div>
              {detections.map((d,i)=>(
                <div key={i} style={{display:"flex",justifyContent:"space-between",
                  padding:"4px 0",borderBottom:"1px solid #f1f5f9",fontSize:13}}>
                  <span style={{color:"#1e293b"}}>{d.class}</span>
                  <span style={{color:"#3b82f6",fontWeight:600}}>{(d.conf*100).toFixed(0)}%</span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    );
  }

  function renderIncidents() {
    return (
      <div style={s.full}>
        <div style={{display:"flex",justifyContent:"space-between",alignItems:"center",marginBottom:16}}>
          <h2 style={{...s.h2,marginBottom:0}}>Incident log ({incidents.length} events)</h2>
          <button style={{...s.btn("#3b82f6"),width:"auto",padding:"8px 16px"}}
            onClick={fetchIncidents}>Refresh</button>
        </div>
        <div style={{background:"#fff",borderRadius:10,boxShadow:"0 1px 3px rgba(0,0,0,0.08)"}}>
          <table style={s.table}>
            <thead>
              <tr>
                <th style={s.th}>Time</th>
                <th style={s.th}>Tier</th>
                <th style={s.th}>UHPS</th>
                <th style={s.th}>Hazards</th>
              </tr>
            </thead>
            <tbody>
              {incidents.length === 0
                ? <tr><td colSpan={4} style={{...s.td,textAlign:"center",color:"#94a3b8",padding:32}}>
                    No incidents logged yet. Run monitoring to generate data.
                  </td></tr>
                : incidents.map((inc,i)=>(
                  <tr key={i}>
                    <td style={s.td}>{new Date(inc.timestamp).toLocaleString()}</td>
                    <td style={s.td}><span style={s.badge(inc.tier)}>{inc.tier}</span></td>
                    <td style={s.td}><b>{inc.uhps}</b></td>
                    <td style={s.td}>{inc.hazards?.join(", ")||"—"}</td>
                  </tr>
                ))
              }
            </tbody>
          </table>
        </div>
      </div>
    );
  }

  function renderAnalytics() {
    if (!analytics) return (
      <div style={{...s.full,textAlign:"center",paddingTop:60}}>
        <div style={{color:"#94a3b8"}}>Loading analytics...</div>
        <button style={{...s.btn("#3b82f6"),width:"auto",marginTop:16,padding:"8px 20px"}}
          onClick={fetchAnalytics}>Load</button>
      </div>
    );
    const hc = analytics.hazard_counts || {};
    const tc = analytics.tiers || {};
    const maxH = Math.max(...Object.values(hc), 1);
    const maxT = Math.max(...Object.values(tc), 1);
    const hColors = {fire:"#ef4444",smoke:"#94a3b8",no_helmet:"#eab308",
      no_vest:"#a855f7",no_gloves:"#f97316",no_goggles:"#22c55e",
      zone_intrusion:"#3b82f6",person_fall:"#ec4899"};
    return (
      <div style={s.full}>
        <h2 style={s.h2}>Analytics — {analytics.total} total incidents</h2>
        <div style={s.grid2}>
          <div style={s.card}>
            <div style={{fontWeight:600,marginBottom:16,color:"#1e293b"}}>Hazard frequency</div>
            {Object.entries(hc).map(([cls,count])=>(
              <div key={cls} style={{marginBottom:10}}>
                <div style={{display:"flex",justifyContent:"space-between",fontSize:13,marginBottom:4}}>
                  <span style={{color:"#334155"}}>{cls}</span>
                  <span style={{fontWeight:600}}>{count}</span>
                </div>
                <div style={{background:"#f1f5f9",borderRadius:4,overflow:"hidden",height:24}}>
                  <div style={s.cbar(count/maxH*100, hColors[cls]||"#3b82f6")}>{count>0?count:""}</div>
                </div>
              </div>
            ))}
          </div>
          <div style={s.card}>
            <div style={{fontWeight:600,marginBottom:16,color:"#1e293b"}}>Alert tier distribution</div>
            {Object.entries(tc).map(([t,count])=>(
              <div key={t} style={{marginBottom:10}}>
                <div style={{display:"flex",justifyContent:"space-between",fontSize:13,marginBottom:4}}>
                  <span style={{color:"#334155"}}>{t}</span>
                  <span style={{fontWeight:600}}>{count}</span>
                </div>
                <div style={{background:"#f1f5f9",borderRadius:4,overflow:"hidden",height:24}}>
                  <div style={s.cbar(count/maxT*100, TIER_COLOR[t]||"#94a3b8")}>{count>0?count:""}</div>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    );
  }

  function renderConfig() {
    return (
      <div style={s.full}>
        <h2 style={s.h2}>Severity weight configuration</h2>
        <div style={s.card}>
          <p style={{color:"#64748b",fontSize:14,marginBottom:20}}>
            Adjusting severity weights changes the UHPS formula in real time.
            Higher weight = higher priority for that hazard class.
          </p>
          {Object.entries(weights).map(([cls,val])=>(
            <div key={cls} style={{marginBottom:20}}>
              <div style={{display:"flex",justifyContent:"space-between",marginBottom:6}}>
                <span style={{fontWeight:600,fontSize:14,color:"#1e293b"}}>{cls}</span>
                <span style={{color:"#3b82f6",fontWeight:700,fontSize:16}}>{Number(val).toFixed(1)}</span>
              </div>
              <input type="range" min="0" max="5" step="0.1"
                style={s.range}
                value={val}
                onChange={e=>setWeights(w=>({...w,[cls]:parseFloat(e.target.value)}))}
              />
            </div>
          ))}
          <button style={s.btn("#3b82f6")} onClick={saveWeights}>Save weights</button>
        </div>
      </div>
    );
  }

  return (
    <div style={s.app}>
      <nav style={s.nav}>
        <span style={s.title}>SafeWatch</span>
        <span style={s.sub}>Multi-Hazard Safety Monitor</span>
        {["live","incidents","analytics","config"].map(t=>(
          <button key={t} style={s.tab(tab===t)} onClick={()=>setTab(t)}>
            {t.charAt(0).toUpperCase()+t.slice(1)}
          </button>
        ))}
      </nav>
      {tab==="live"       && renderLive()}
      {tab==="incidents"  && renderIncidents()}
      {tab==="analytics"  && renderAnalytics()}
      {tab==="config"     && renderConfig()}
    </div>
  );
}