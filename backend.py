"""
SafeWatch — FastAPI Backend
============================
Streams annotated frames via WebSocket to the React dashboard.
Fires REST endpoints for alerts, incidents, and config.

Install:
    pip install fastapi uvicorn websockets python-multipart

Run:
    uvicorn backend:app --host 0.0.0.0 --port 8000 --reload
"""

import cv2
import json
import time
import base64
import asyncio
import threading
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import List, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# Import our custom modules
import sys
sys.path.insert(0, str(Path(__file__).parent))
from inference import (
    CLASSES, SEVERITY_WEIGHTS, ALERT_TIERS,
    UHPSEngine, AlertHandler, FrameAnnotator,
    Detection, HazardAlert, UHPSResult,
)


# ─── APP SETUP ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="SafeWatch API",
    description="Real-time multi-hazard construction site safety monitoring",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # restrict in production
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── GLOBAL STATE ──────────────────────────────────────────────────────────────

class AppState:
    def __init__(self):
        self.model          = None
        self.uhps_engine    = UHPSEngine()
        self.alert_handler  = AlertHandler()
        self.is_running     = False
        self.current_frame  = None       # latest annotated frame bytes (JPEG)
        self.current_uhps   = None       # latest UHPSResult
        self.current_dets   = []         # latest detections
        self.frame_id       = 0
        self.fps            = 0.0
        self.incidents: List[dict] = []
        self.severity_weights = dict(SEVERITY_WEIGHTS)

    def load_model(self, model_path: str):
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        print(f"Model loaded: {model_path}")

state = AppState()


# ─── PYDANTIC SCHEMAS ──────────────────────────────────────────────────────────

class SeverityConfig(BaseModel):
    fire:           float = 10.0
    smoke:          float = 9.0
    zone_intrusion: float = 8.0
    person_fall:    float = 8.0
    no_helmet:      float = 7.0
    no_vest:        float = 6.0
    no_gloves:      float = 5.0
    no_goggles:     float = 4.0


class StartRequest(BaseModel):
    source:     str   = "0"         # 0=webcam, path, or RTSP URL
    model_path: str   = "runs/safewatch/train/weights/best.pt"
    conf:       float = 0.4
    iou:        float = 0.45


# ─── INFERENCE THREAD ──────────────────────────────────────────────────────────

def inference_loop(source, conf, iou):
    """
    Runs in a background thread — reads camera, infers, updates state.
    """
    from ultralytics import YOLO
    import collections

    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
    if not cap.isOpened():
        print(f"ERROR: Cannot open source {source}")
        state.is_running = False
        return

    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    annotator = FrameAnnotator(fw, fh)
    fps_buf   = collections.deque(maxlen=30)
    t_prev    = time.time()

    while state.is_running:
        ret, frame = cap.read()
        if not ret:
            # Loop video files
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        t_now = time.time()
        fps_buf.append(1.0 / max(t_now - t_prev, 1e-6))
        t_prev = t_now
        state.fps = float(np.mean(fps_buf))

        # Inference
        results = state.model.predict(
            frame, conf=conf, iou=iou, verbose=False
        )

        # Parse detections
        detections = []
        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                cls_id = int(box.cls.item())
                conf_  = float(box.conf.item())
                x1n, y1n, x2n, y2n = box.xyxyn[0].tolist()
                cls_name = CLASSES[cls_id] if cls_id < len(CLASSES) else "unknown"
                detections.append(Detection(
                    class_id   = cls_id,
                    class_name = cls_name,
                    confidence = conf_,
                    bbox       = (x1n, y1n, x2n, y2n),
                    bbox_px    = (
                        int(x1n*fw), int(y1n*fh),
                        int(x2n*fw), int(y2n*fh)
                    ),
                ))

        # Update severity weights from config
        state.uhps_engine.severity_weights = state.severity_weights

        # Compute UHPS
        uhps_result = state.uhps_engine.compute(detections, fw, fh)

        # Log incidents
        hazard_dets = [d for d in detections if d.class_name != "person"]
        if hazard_dets and uhps_result.tier not in ("SAFE", "LOW"):
            incident = {
                "timestamp":  datetime.now().isoformat(),
                "frame_id":   state.frame_id,
                "tier":       uhps_result.tier,
                "uhps_score": uhps_result.score,
                "hazards": [
                    {"class": d.class_name, "confidence": round(d.confidence, 3)}
                    for d in hazard_dets
                ],
            }
            state.incidents.append(incident)
            if len(state.incidents) > 1000:
                state.incidents = state.incidents[-1000:]

            # Fire alert (SMS/log)
            alert = HazardAlert(
                timestamp  = incident["timestamp"],
                frame_id   = state.frame_id,
                tier       = uhps_result.tier,
                uhps_score = uhps_result.score,
                detections = hazard_dets,
            )
            state.alert_handler.fire(alert)

        # Annotate + encode to JPEG for WebSocket
        annotated = annotator.annotate(
            frame, detections, uhps_result, state.fps, state.frame_id
        )
        _, buf     = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])
        state.current_frame = buf.tobytes()
        state.current_uhps  = uhps_result
        state.current_dets  = detections
        state.frame_id     += 1

    cap.release()
    print("Inference thread stopped.")


# ─── REST ENDPOINTS ────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"service": "SafeWatch API", "status": "running"}


@app.post("/start")
def start_inference(req: StartRequest):
    """Start the inference loop in a background thread."""
    if state.is_running:
        return {"status": "already_running"}

    model_path = req.model_path
    if not Path(model_path).exists():
        raise HTTPException(404, f"Model not found: {model_path}")

    state.load_model(model_path)
    state.is_running = True

    t = threading.Thread(
        target=inference_loop,
        args=(req.source, req.conf, req.iou),
        daemon=True,
    )
    t.start()
    return {"status": "started", "source": req.source}


@app.post("/stop")
def stop_inference():
    state.is_running = False
    return {"status": "stopped"}


@app.get("/status")
def get_status():
    return {
        "is_running": state.is_running,
        "fps":        round(state.fps, 1),
        "frame_id":   state.frame_id,
        "tier":       state.current_uhps.tier if state.current_uhps else "SAFE",
        "uhps_score": state.current_uhps.score if state.current_uhps else 0.0,
        "active_hazards": list(state.current_uhps.contributions.keys())
            if state.current_uhps else [],
    }


@app.get("/incidents")
def get_incidents(limit: int = 100, tier: Optional[str] = None):
    """Returns recent incident log — shown on the dashboard table."""
    incidents = state.incidents[-limit:]
    if tier:
        incidents = [i for i in incidents if i["tier"] == tier]
    return {"incidents": incidents, "total": len(state.incidents)}


@app.get("/analytics")
def get_analytics():
    """Hazard frequency breakdown — feeds the dashboard charts."""
    freq: dict = {c: 0 for c in CLASSES}
    tier_counts = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0}

    for incident in state.incidents:
        tier_counts[incident["tier"]] = tier_counts.get(incident["tier"], 0) + 1
        for h in incident.get("hazards", []):
            cls = h["class"]
            freq[cls] = freq.get(cls, 0) + 1

    return {
        "hazard_frequency": freq,
        "tier_counts":      tier_counts,
        "total_incidents":  len(state.incidents),
    }


@app.post("/config/severity")
def update_severity(config: SeverityConfig):
    """Allow site manager to adjust severity weights via dashboard."""
    state.severity_weights = config.dict()
    state.uhps_engine.severity_weights = state.severity_weights
    return {"status": "updated", "weights": state.severity_weights}


@app.get("/config/severity")
def get_severity():
    return {"weights": state.severity_weights}


# ─── WEBSOCKET — LIVE FRAME STREAM ─────────────────────────────────────────────

@app.websocket("/ws/stream")
async def websocket_stream(ws: WebSocket):
    """
    Streams annotated frames to the React dashboard.
    React connects via:
        const ws = new WebSocket("ws://localhost:8000/ws/stream")
        ws.onmessage = (e) => { img.src = "data:image/jpeg;base64," + e.data }
    """
    await ws.accept()
    try:
        while True:
            if state.current_frame:
                frame_b64 = base64.b64encode(state.current_frame).decode()
                payload = {
                    "frame":    frame_b64,
                    "uhps":     state.current_uhps.score if state.current_uhps else 0.0,
                    "tier":     state.current_uhps.tier  if state.current_uhps else "SAFE",
                    "fps":      round(state.fps, 1),
                    "frame_id": state.frame_id,
                    "hazards":  list(state.current_uhps.contributions.items())
                                if state.current_uhps else [],
                }
                await ws.send_text(json.dumps(payload))
            await asyncio.sleep(0.04)   # ~25 FPS cap to dashboard
    except WebSocketDisconnect:
        print("WebSocket client disconnected.")


@app.websocket("/ws/alerts")
async def websocket_alerts(ws: WebSocket):
    """
    Pushes real-time alert events to the dashboard notification panel.
    """
    await ws.accept()
    last_incident_count = 0
    try:
        while True:
            current_count = len(state.incidents)
            if current_count > last_incident_count:
                new_incidents = state.incidents[last_incident_count:]
                for incident in new_incidents:
                    await ws.send_text(json.dumps(incident))
                last_incident_count = current_count
            await asyncio.sleep(0.5)
    except WebSocketDisconnect:
        pass


# ─── STARTUP / SHUTDOWN ────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup():
    print("\nSafeWatch API started.")
    print("Dashboard: http://localhost:3000")
    print("API docs:  http://localhost:8000/docs\n")


@app.on_event("shutdown")
async def shutdown():
    state.is_running = False
    print("SafeWatch API stopped.")


# ─── ENTRY POINT ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
