"""
SafeWatch — Multi-Hazard Real-Time Inference Engine
Run: python inference.py --source 0                        (webcam)
     python inference.py --source video.mp4               (video file)
     python inference.py --source image.jpg               (single image)
     python inference.py --source 0 --save                (save output)
"""

import cv2
import argparse
import time
import math
from pathlib import Path
from ultralytics import YOLO

# ── Class config ──────────────────────────────────────────────────────────────
CLASSES = ['fire', 'smoke', 'zone_intrusion', 'person_fall',
           'no_helmet', 'no_vest', 'no_gloves', 'no_goggles']

SEVERITY = {
    'fire':           3.0,
    'smoke':          2.5,
    'zone_intrusion': 2.0,
    'person_fall':    3.0,
    'no_helmet':      2.0,
    'no_vest':        1.5,
    'no_gloves':      1.0,
    'no_goggles':     1.0,
}

COLORS = {
    'fire':           (0,   0,   255),
    'smoke':          (128, 128, 128),
    'zone_intrusion': (0,   165, 255),
    'person_fall':    (0,   0,   200),
    'no_helmet':      (0,   255, 255),
    'no_vest':        (255, 0,   255),
    'no_gloves':      (255, 128, 0  ),
    'no_goggles':     (0,   255, 0  ),
}

DEFAULT_MODEL = "runs/safewatch/train/weights/best.pt"


# ── UHPS Engine ───────────────────────────────────────────────────────────────
class UHPSEngine:
    """Unified Hazard Priority Score — novel IEEE contribution."""

    @staticmethod
    def proximity_factor(hazard_box, person_boxes, frame_w, frame_h):
        if not person_boxes:
            return 1.0
        hx = (hazard_box[0] + hazard_box[2]) / 2 / frame_w
        hy = (hazard_box[1] + hazard_box[3]) / 2 / frame_h
        min_dist = min(
            math.hypot(
                hx - (pb[0] + pb[2]) / 2 / frame_w,
                hy - (pb[1] + pb[3]) / 2 / frame_h,
            )
            for pb in person_boxes
        )
        return 1.0 + max(0.0, 1.0 - min_dist)

    @staticmethod
    def compute(detections, frame_w, frame_h):
        person_boxes = [d[2] for d in detections if d[0] == 'person']
        uhps = 0.0
        for cls, conf, box in detections:
            if cls == 'person':
                continue
            sw  = SEVERITY.get(cls, 1.0)
            pf  = UHPSEngine.proximity_factor(box, person_boxes, frame_w, frame_h)
            uhps += sw * conf * pf

        if uhps >= 8.0:
            return uhps, 4, "CRITICAL"
        elif uhps >= 5.0:
            return uhps, 3, "HIGH"
        elif uhps >= 2.0:
            return uhps, 2, "MEDIUM"
        else:
            return uhps, 1, "LOW"


# ── Drawing helpers ───────────────────────────────────────────────────────────
TIER_COLORS = {
    "CRITICAL": (0,   0,   255),
    "HIGH":     (0,   128, 255),
    "MEDIUM":   (0,   255, 255),
    "LOW":      (0,   255, 0  ),
}

def draw_box(frame, cls, conf, box):
    x1, y1, x2, y2 = map(int, box)
    color = COLORS.get(cls, (255, 255, 255))
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    label = f"{cls} {conf:.2f}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
    cv2.putText(frame, label, (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)

def draw_hud(frame, uhps, tier_label, fps, det_count):
    h, w = frame.shape[:2]
    color = TIER_COLORS.get(tier_label, (255, 255, 255))
    cv2.rectangle(frame, (0, 0), (w, 40), color, -1)
    cv2.putText(frame,
        f"  SafeWatch  |  Alert: {tier_label}  |  UHPS: {uhps:.2f}  |  FPS: {fps:.1f}  |  Det: {det_count}",
        (6, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)
    y0 = h - 10 - len(CLASSES) * 20
    for i, cls in enumerate(CLASSES):
        c = COLORS[cls]
        cv2.rectangle(frame, (8, y0 + i*20), (22, y0 + i*20 + 14), c, -1)
        cv2.putText(frame, cls, (28, y0 + i*20 + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)


# ── Main inference loop ───────────────────────────────────────────────────────
def run(source, model_path, conf_thresh, save, show):
    print(f"\n[SafeWatch] Loading model: {model_path}")
    model = YOLO(model_path)
    print(f"[SafeWatch] Source: {source}  |  Conf: {conf_thresh}\n")

    src = int(source) if str(source).isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open source: {source}")
        return

    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30

    writer = None
    if save:
        out_path = "safewatch_output.mp4"
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps_src, (fw, fh))
        print(f"[SafeWatch] Saving to: {out_path}")

    engine = UHPSEngine()
    prev_time = time.time()
    print("[SafeWatch] Running — press Q to quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, conf=conf_thresh, verbose=False)[0]

        detections = []
        for box in results.boxes:
            cls_id   = int(box.cls[0])
            cls_name = model.names[cls_id]
            conf     = float(box.conf[0])
            coords   = box.xyxy[0].tolist()
            detections.append((cls_name, conf, coords))
            draw_box(frame, cls_name, conf, coords)

        uhps, tier, tier_label = engine.compute(detections, fw, fh)

        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        draw_hud(frame, uhps, tier_label, fps, len(detections))

        if tier >= 3:
            hazards = [d[0] for d in detections if d[0] != 'person']
            print(f"[ALERT {tier_label}] UHPS={uhps:.2f}  Hazards={hazards}")

        if show:
            cv2.imshow("SafeWatch — Multi-Hazard Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n[SafeWatch] Quit by user.")
                break

        if writer:
            writer.write(frame)

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print("[SafeWatch] Done.")


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SafeWatch Inference")
    parser.add_argument("--source", type=str, default="0",
                        help="0=webcam, or path to video/image file")
    parser.add_argument("--model",  type=str, default=DEFAULT_MODEL,
                        help="Path to trained best.pt")
    parser.add_argument("--conf",   type=float, default=0.35,
                        help="Confidence threshold (default 0.35)")
    parser.add_argument("--save",   action="store_true",
                        help="Save output to safewatch_output.mp4")
    parser.add_argument("--no-show", dest="no_show", action="store_true",
                        help="Headless mode (no display window)")
    args = parser.parse_args()

    run(
        source      = args.source,
        model_path  = args.model,
        conf_thresh = args.conf,
        save        = args.save,
        show        = not args.no_show,
    )