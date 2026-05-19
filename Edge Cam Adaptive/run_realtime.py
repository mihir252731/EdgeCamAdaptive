# run_realtime.py — LA-NAA realtime demo + logging + video recording
# Modes: Frozen baseline, Adaptive-Rule, Adaptive-Learned (Tiny MLP),
#        Adaptive-RL, Adaptive-Selector (Supervised ML)
# Adds: Feature extraction + Latency Predictor (Regression ML),
#       SHAP Explainability, Offloading simulation,
#       robust 9-column logging, and graceful window close.

import cv2
import yaml
import csv, os, time
from pathlib import Path
from datetime import datetime
import argparse

from utils.latency_monitor import LatencyMonitor
from utils.feature_extractor import FeatureExtractor
from models.yolo_wrapper import YoloTier

# Optional ML helpers
from control.latency_predictor import LatencyRegressor
from control.explain_hud_shap import ExplainHUDSHAP
from control.offload_policy import OffloadPolicy, NetProfile, ComputeProfile
import joblib

# =====================================================================
# CLI ARGUMENTS
# =====================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="EdgeCamAdaptive++ LA-NAA realtime demo"
    )

    parser.add_argument(
        "--mode",
        type=str,
        choices=["selector", "rl", "learned", "frozen", "rule"],
        default="rl",
        help="Controller mode: selector, rl, learned, frozen, or rule (adaptive rule-based).",
    )

    # Offloading / network
    parser.add_argument("--jpeg-ratio", type=float, default=0.08)
    parser.add_argument("--fog-uplink", type=float, default=30.0)
    parser.add_argument("--fog-downlink", type=float, default=100.0)
    parser.add_argument("--fog-rtt", type=float, default=12.0)
    parser.add_argument("--fog-proc", type=float, default=18.0)

    parser.add_argument("--cloud-uplink", type=float, default=20.0)
    parser.add_argument("--cloud-downlink", type=float, default=150.0)
    parser.add_argument("--cloud-rtt", type=float, default=45.0)
    parser.add_argument("--cloud-proc", type=float, default=12.0)

    # Frozen model configuration
    parser.add_argument("--frozen-tier", type=str, default="n")
    parser.add_argument("--frozen-size", type=int, default=640)

    # Logging prefix override
    parser.add_argument("--log-prefix", type=str, default=None)

    return parser.parse_args()


args = parse_args()

# =====================================================================
# MODE FLAGS (now driven by args.mode)
# =====================================================================

FREEZE = args.mode == "frozen"
USE_SELECTOR = args.mode == "selector"
USE_RL = args.mode == "rl"
USE_LEARNED = args.mode == "learned"
USE_RULE = args.mode == "rule"  # for clarity, though we mostly use ELSE branch

# For frozen baseline, must be one of CONFIGS (we'll sanity-check after loading cfg)
FROZEN_CFG = (args.frozen-tier if hasattr(args, "frozen-tier") else args.frozen_tier,
              args.frozen_size)

# Model artifacts
SELECTOR_PATH = "logs/adaptive_selector_rf.joblib"
RL_PATH = "logs/rl_policy.pt"
LEARNED_PATH = "logs/tiny_mlp_controller.pt"
PREDICTOR_PATH = Path("logs/latency_predictor_rf.joblib")
SCENE_KM_PATH = Path("logs/scene_kmeans.joblib")
scene_km = joblib.load(SCENE_KM_PATH) if SCENE_KM_PATH.exists() else None

# --- Offloading simulation parameters (from CLI) ---
JPEG_RATIO = args.jpeg_ratio
FOG_NET = NetProfile(
    uplink_mbps=args.fog_uplink,
    downlink_mbps=args.fog_downlink,
    rtt_ms=args.fog_rtt,
)
CLOUD_NET = NetProfile(
    uplink_mbps=args.cloud_uplink,
    downlink_mbps=args.cloud_downlink,
    rtt_ms=args.cloud_rtt,
)
FOG_CPU = ComputeProfile(proc_ms=args.fog_proc)
CLOUD_CPU = ComputeProfile(proc_ms=args.cloud_proc)

# =====================================================================
# Load config
# =====================================================================

with open("configs/default.yaml", "r") as f:
    cfg = yaml.safe_load(f)

CONFIGS = [(t, int(s)) for t, s in cfg["configs"]]

# If frozen config is not legal, snap to first config to avoid crashes
if FROZEN_CFG not in CONFIGS:
    FROZEN_CFG = CONFIGS[0]

# =====================================================================
# Controller wiring (now driven purely by mode flags)
# =====================================================================

controller = None
selector = None

if USE_SELECTOR:
    from control.adaptive_selector import AdaptiveSelector

    selector = AdaptiveSelector(CONFIGS, SELECTOR_PATH)

elif USE_RL:
    from control.rl_controller import RLController

    controller = RLController(CONFIGS, RL_PATH, epsilon=0.0)

elif USE_LEARNED:
    from control.learned_controller import LearnedController

    controller = LearnedController(CONFIGS, LEARNED_PATH)

else:
    # Adaptive rule-based controller (baseline)
    from control.controller import LAController, ControllerParams

    params = ControllerParams(
        target_ms=cfg["target_ms"],
        delta_up=cfg["delta_up"],
        delta_down=cfg["delta_down"],
        min_hold_frames=cfg["min_hold_frames"],
    )
    controller = LAController(CONFIGS, params)

# =====================================================================
# Models & utilities
# =====================================================================

models = {t: YoloTier(t) for t in set(t for t, _ in CONFIGS)}
lm = LatencyMonitor(alpha=0.3)
featx = FeatureExtractor()

# Optional latency predictor
predictor = None
if PREDICTOR_PATH.exists():
    try:
        predictor = LatencyRegressor(PREDICTOR_PATH)
        predictor.load()
        print("Loaded latency predictor model.")
    except Exception as e:
        print(f"Latency predictor not loaded: {e}")

# SHAP explainability (selector model)
explain_hud = ExplainHUDSHAP(
    Path(SELECTOR_PATH if USE_SELECTOR else "logs/adaptive_selector_rf.joblib")
)

# Offload policy (Local vs Fog vs Cloud)
offload = OffloadPolicy(FOG_NET, CLOUD_NET, FOG_CPU, CLOUD_CPU, min_hold_frames=25)

# Cache last features for selector bootstrap
last_feats_cache = None

# =====================================================================
# Logging setup (9 fixed columns)
# =====================================================================

os.makedirs("logs", exist_ok=True)

mode_label = (
    "frozen"
    if FREEZE
    else "adaptive_selector"
    if USE_SELECTOR
    else "adaptive_rl"
    if USE_RL
    else ("adaptive_learned" if USE_LEARNED else "adaptive_rule")
)

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
log_prefix = args.log_prefix if args.log_prefix is not None else mode_label
train_csv_path = Path(f"logs/controller_train_{log_prefix}_{stamp}.csv")

# Create/open once; keep handle for whole run
log_file = open(train_csv_path, "a", newline="", encoding="utf-8")
log_writer = csv.writer(log_file)
if train_csv_path.stat().st_size == 0:
    log_writer.writerow(
        [
            "brightness_mean",
            "motion_mag",
            "edge_density",
            "n_boxes",
            "ewma_ms",
            "dt_ms",
            "cur_idx",
            "dt_pred_next",
            "off_place",
        ]
    )

# =====================================================================
# Video Capture
# =====================================================================

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print(
        'Camera not available. Try a video file instead: cv2.VideoCapture("your_video.mp4")'
    )
    log_file.close()
    raise SystemExit

ok, frame = cap.read()
if not ok or frame is None:
    print("Failed to read from camera at startup.")
    cap.release()
    log_file.close()
    raise SystemExit

H, W = frame.shape[:2]

# =====================================================================
# Video Writer
# =====================================================================

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
video_path = "logs/demo.mp4"
out = cv2.VideoWriter(video_path, fourcc, 20.0, (W, H))
if not out.isOpened():
    print("MP4 writer not available, switching to AVI.")
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    video_path = "logs/demo.avi"
    out = cv2.VideoWriter(video_path, fourcc, 20.0, (W, H))

# =====================================================================
# HUD helper
# =====================================================================

def draw_hud(img, lines, start_y=26, color=(0, 255, 255)):
    y = start_y
    for text in lines:
        cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        y += 28


# =====================================================================
# Main loop
# =====================================================================

try:
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            time.sleep(0.005)
            continue

        lm.tick()

        # ----------- Decide config (pre-inference) -----------
        if FREEZE:
            tier, imgsz = FROZEN_CFG

        elif USE_SELECTOR and selector is not None:
            dt_prev_sel = lm.hist[-1] if lm.hist else (cfg["target_ms"] + 10.0)
            feats_input = last_feats_cache or {
                "brightness_mean": 0.0,
                "motion_mag": 0.0,
                "edge_density": 0.0,
                "n_boxes": 0,
            }
            tier, imgsz = selector.choose(
                feats_input,
                lm.ewma if lm.ewma is not None else cfg["target_ms"],
                dt_prev_sel,
            )

        elif USE_RL:
            tier, imgsz = controller.step(
                lm.ewma if lm.ewma is not None else cfg["target_ms"]
            )

        elif USE_LEARNED:
            prev_dt = lm.hist[-1] if lm.hist else (cfg["target_ms"] + 10.0)
            prev_boxes = 0
            tier, imgsz = controller.step(
                lm.ewma if lm.ewma is not None else 1e9, prev_dt, prev_boxes
            )

        else:
            # Adaptive rule-based controller
            tier, imgsz = controller.step(lm.ewma if lm.ewma is not None else 1e9)

        # ----------- Inference -----------
        results = models[tier].infer(frame, imgsz=imgsz, conf=cfg["confidence"])
        n_boxes = 0
        if results:
            for r in results:
                if getattr(r, "boxes", None) is None:
                    continue
                for b in r.boxes:
                    x1, y1, x2, y2 = map(int, b.xyxy[0])
                    cls = int(b.cls[0])
                    score = float(b.conf[0])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        frame,
                        f"{cls}:{score:.2f}",
                        (x1, max(0, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        1,
                    )
                    n_boxes += 1

        # Latency measurements
        dt, ewma = lm.tock()

        # Tiny MLP internal update (if in that mode)
        if (not FREEZE) and (controller is not None) and USE_LEARNED:
            controller.step(ewma, dt, n_boxes)

        # ----------- Feature computation -----------
        feats = featx.compute(
            frame, n_boxes
        )  # dict: brightness_mean, motion_mag, edge_density, n_boxes
        last_feats_cache = feats

        cluster_id = None
        if scene_km is not None:
            try:
                Xs = [
                    [
                        feats["brightness_mean"],
                        feats["motion_mag"],
                        feats["edge_density"],
                        feats["n_boxes"],
                    ]
                ]
                cluster_id = int(scene_km.predict(Xs)[0])
            except Exception:
                cluster_id = None

        # ----------- Optional next-latency prediction -----------
        dt_prev = lm.hist[-1] if lm.hist else dt
        try:
            if predictor is not None:
                cur_idx_val = CONFIGS.index((tier, imgsz))
                dt_pred_next = float(
                    predictor.predict(feats, ewma, dt_prev, cur_idx_val)
                )
            else:
                dt_pred_next = None
        except Exception:
            dt_pred_next = None

        # Always guarantee a prediction fallback
        if not dt_pred_next or dt_pred_next != dt_pred_next:  # None or NaN
            dt_pred_next = ewma * (1.05 + 0.0005 * (imgsz - 480))

        # ----------- Offloading decision (needs prediction) -----------
        off_place = "local"
        off_str = ""
        if dt_pred_next is not None:
            decision = offload.estimate(W, H, JPEG_RATIO, dt_pred_next)
            off_place = decision.place
            off_str = (
                f" offload→{off_place} "
                f"(L={decision.est_local_ms:.0f}/"
                f"F={decision.est_fog_ms:.0f}/"
                f"C={decision.est_cloud_ms:.0f} ms)"
            )

        # ----------- Logging (always 9 columns) -----------
        cur_idx = CONFIGS.index((tier, imgsz))
        log_writer.writerow(
            [
                float(feats["brightness_mean"]),
                float(feats["motion_mag"]),
                float(feats["edge_density"]),
                int(feats["n_boxes"]),
                float(ewma),
                float(dt),
                int(cur_idx),
                float(dt_pred_next) if dt_pred_next is not None else "",
                off_place,
            ]
        )

        # Selector / RL memory
        if USE_RL and not FREEZE and controller is not None:
            controller.update_last(feats, dt, cur_idx)
        if USE_SELECTOR and selector is not None:
            selector.update_last_idx(cur_idx)

        # ----------- SHAP explainability -----------
        explain_line = ""
        if USE_SELECTOR:
            feature_vec = [
                float(feats["brightness_mean"]),
                float(feats["motion_mag"]),
                float(feats["edge_density"]),
                float(feats["n_boxes"]),
                float(ewma),
                float(dt),
                float(cur_idx),
            ]
            explain_line = explain_hud.describe_frame(feature_vec)

        # ----------- HUD + Display -----------
        mode_str = (
            "FROZEN"
            if FREEZE
            else (
                "SELECTOR"
                if USE_SELECTOR
                else ("RL" if USE_RL else ("LEARNED" if USE_LEARNED else "ADAPTIVE"))
            )
        )

        extra = f"  next~{dt_pred_next:.1f}ms{off_str}" if dt_pred_next is not None else ""
        lines = [
            f"Mode: {mode_str}    Config: {tier}/{imgsz}",
            f"dt={dt:.1f} ms   ewma={ewma:.1f} ms{extra}   "
            f"p99={lm.p99() or 0:.1f} ms   boxes={n_boxes}",
        ]
        if explain_line:
            lines.append(f"Explain: {explain_line}")
        if cluster_id is not None:
            lines.append(f"scene#{cluster_id}")

        draw_hud(frame, lines)
        out.write(frame)
        cv2.imshow("LA-NAA", frame)

        key = cv2.waitKey(1)
        if key == 27:  # ESC
            break
        if cv2.getWindowProperty("LA-NAA", cv2.WND_PROP_VISIBLE) < 1:
            break

finally:
    # =================================================================
    # Cleanup
    # =================================================================
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    try:
        log_file.close()
    except Exception:
        pass

print(f"Saved demo video to: {video_path}")
print(f"Per-frame logs at: {train_csv_path}")
