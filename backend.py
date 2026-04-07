"""
SafeWatch — FastAPI Backend (fully compatible with App.jsx)
Run: uvicorn backend:app --host 0.0.0.0 --port 8000 --reload
"""

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import asyncio, cv2, base64, json, time, math
from datetime import datetime
from pathlib import Path
from ultralytics import YOLO

app = FastAPI(title="SafeWatch API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

# ── Config ─────────────────────────────────────────────────────────────────────
MODEL_PATH   = "runs/safewatch/train/weights/best.pt"
CONF_THRESH  = 0.35
INCIDENT_LOG = Path("incidents.jsonl")

CLASSES = ['fire','smoke','zone_intrusion','person_fall',
           'no_helmet','no_vest','no_gloves','no_goggles']

SEVERITY = {
    'fire':3.0,'smoke':2.5,'zone_intrusion':2.0,'person_fall':3.0,
    'no_helmet':2.0,'no_vest':1.5,'no_gloves':1.0,'no_goggles':1.0,
}

COLORS = {
    'fire':(0,0,255),'smoke':(128,128,128),'zone_intrusion':(0,165,255),
    'person_fall':(0,0,200),'no_helmet':(0,255,255),'no_vest':(255,0,255),
    'no_gloves':(255,128,0),'no_goggles':(0,255,0),
}

# Severity weights (configurable via /config/severity)
severity_weights = dict(SEVERITY)

print(f"[SafeWatch] Loading model: {MODEL_PATH}")
model = YOLO(MODEL_PATH)
print("[SafeWatch] Model ready.")

# ── UHPS ───────────────────────────────────────────────────────────────────────
def prox_factor(hbox, pboxes, fw, fh):
    if not pboxes: return 1.0
    hx=(hbox[0]+hbox[2])/2/fw; hy=(hbox[1]+hbox[3])/2/fh
    d=min(math.hypot(hx-(p[0]+p[2])/2/fw, hy-(p[1]+p[3])/2/fh) for p in pboxes)
    return 1.0+max(0.0,1.0-d)

def compute_uhps(detections, fw, fh):
    pboxes=[d["box"] for d in detections if d["class"]=="person"]
    uhps=0.0
    for d in detections:
        cls=d["class"]
        if cls=="person": continue
        uhps += severity_weights.get(cls,1.0)*d["conf"]*prox_factor(d["box"],pboxes,fw,fh)
    if uhps>=8.0: return uhps,"CRITICAL"
    elif uhps>=5.0: return uhps,"HIGH"
    elif uhps>=2.0: return uhps,"MEDIUM"
    else: return uhps,"LOW"

def draw_box(frame, cls, conf, box):
    x1,y1,x2,y2=map(int,box)
    c=COLORS.get(cls,(255,255,255))
    cv2.rectangle(frame,(x1,y1),(x2,y2),c,2)
    lbl=f"{cls} {conf:.2f}"
    (tw,th),_=cv2.getTextSize(lbl,cv2.FONT_HERSHEY_SIMPLEX,0.55,1)
    cv2.rectangle(frame,(x1,y1-th-6),(x1+tw+4,y1),c,-1)
    cv2.putText(frame,lbl,(x1+2,y1-4),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,0,0),1)

def log_incident(detections, uhps, tier):
    entry={"timestamp":datetime.now().isoformat(),"uhps":round(uhps,2),
           "tier":tier,"hazards":[d["class"] for d in detections if d["class"]!="person"]}
    with open(INCIDENT_LOG,"a") as f: f.write(json.dumps(entry)+"\n")
    return entry

def read_incidents():
    if not INCIDENT_LOG.exists(): return []
    out=[]
    for line in INCIDENT_LOG.read_text().strip().split("\n"):
        if line:
            try: out.append(json.loads(line))
            except: pass
    return out

# ── REST ───────────────────────────────────────────────────────────────────────
@app.get("/")
def root(): return {"status":"SafeWatch running"}

@app.get("/incidents")
def get_incidents(): return read_incidents()[-100:]

@app.get("/analytics")
def get_analytics():
    incidents = read_incidents()
    counts={"fire":0,"smoke":0,"no_helmet":0,"no_vest":0,
            "no_gloves":0,"no_goggles":0,"zone_intrusion":0,"person_fall":0}
    tiers={"CRITICAL":0,"HIGH":0,"MEDIUM":0,"LOW":0}
    for inc in incidents:
        tiers[inc.get("tier","LOW")] = tiers.get(inc.get("tier","LOW"),0)+1
        for h in inc.get("hazards",[]):
            if h in counts: counts[h]+=1
    return {"total":len(incidents),"tiers":tiers,"hazard_counts":counts}

@app.get("/config/severity")
def get_severity(): return severity_weights

@app.post("/config/severity")
async def set_severity(request_body: dict):
    global severity_weights
    severity_weights.update(request_body)
    return {"status":"updated","weights":severity_weights}

@app.get("/stats")
def get_stats():
    incidents=read_incidents()
    tiers={"CRITICAL":0,"HIGH":0,"MEDIUM":0,"LOW":0}
    for inc in incidents: tiers[inc.get("tier","LOW")]=tiers.get(inc.get("tier","LOW"),0)+1
    return {"total":len(incidents),**tiers}

# ── WebSocket /ws (main stream) ────────────────────────────────────────────────
@app.websocket("/ws")
async def ws_main(websocket: WebSocket):
    await websocket.accept()
    print("[WS /ws] Client connected")
    await _stream(websocket)

@app.websocket("/ws/stream")
async def ws_stream(websocket: WebSocket):
    await websocket.accept()
    print("[WS /ws/stream] Client connected")
    await _stream(websocket)

@app.websocket("/ws/alerts")
async def ws_alerts(websocket: WebSocket):
    await websocket.accept()
    print("[WS /ws/alerts] Client connected")
    # Just keep alive and forward alerts
    try:
        while True:
            await asyncio.sleep(1)
    except WebSocketDisconnect:
        pass

async def _stream(websocket: WebSocket):
    source = "0"
    cap = None
    prev_time = time.time()
    try:
        try:
            msg = await asyncio.wait_for(websocket.receive_text(), timeout=3.0)
            data = json.loads(msg)
            source = str(data.get("source","0"))
        except: source = "0"

        src = int(source) if source.isdigit() else source
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            await websocket.send_text(json.dumps({"error":f"Cannot open: {source}"}))
            return

        fw=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        fh=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        while True:
            ret, frame = cap.read()
            if not ret: break

            results = model(frame, conf=CONF_THRESH, verbose=False)[0]
            detections=[]
            for box in results.boxes:
                cls_id=int(box.cls[0]); cls_name=model.names[cls_id]
                conf=float(box.conf[0]); coords=box.xyxy[0].tolist()
                detections.append({"class":cls_name,"conf":round(conf,2),"box":coords})
                draw_box(frame, cls_name, conf, coords)

            uhps, tier = compute_uhps(detections, fw, fh)

            now=time.time(); fps=1.0/max(now-prev_time,1e-6); prev_time=now

            incident=None
            if uhps>=5.0: incident=log_incident(detections,uhps,tier)

            _,buf=cv2.imencode(".jpg",frame,[cv2.IMWRITE_JPEG_QUALITY,70])
            frame_b64=base64.b64encode(buf).decode()

            await websocket.send_text(json.dumps({
                "frame":frame_b64,
                "detections":detections,
                "uhps":round(uhps,2),
                "tier":tier,
                "fps":round(fps,1),
                "incident":incident,
            }))
            await asyncio.sleep(0.03)

    except WebSocketDisconnect: print("[WS] Disconnected")
    except Exception as e: print(f"[WS] Error: {e}")
    finally:
        if cap: cap.release()