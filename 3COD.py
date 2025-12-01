import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple
from collections import Counter
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np
from ultralytics import YOLO
try:
    import pyautogui
    SCREEN_W, SCREEN_H = pyautogui.size()
except Exception:
    SCREEN_W, SCREEN_H = 1280, 720


from save_to_db import save_detected_product

def _clear_scan_db_safely():
    """Clear current scan results in the DB (idempotent)."""
    try:
        save_detected_product("[]")
    except Exception:
        # Avoid breaking the UI loop if DB is unavailable
        pass
from fetch_product import fetch_barcode_with_product_name
from faiss_index import find_topk_labels, find_topk_labels_with_color, get_embedding, get_index_status, get_clip_embedding, strict_classify, strict_classify_with_color, best_guess_with_color, best_guess_with_color_from_embs, classify_faiss_then_color, get_known_labels, strict_classify_clip_with_color
from save_embedding_to_local_db import fetch_embedding_from_db
# Allow running without embeddings: redefine the probe to never hard-fail.
try:
    _ORIG_FETCH_EMB = fetch_embedding_from_db
    def fetch_embedding_from_db():  # type: ignore[no-redef]
        try:
            # Return True if call succeeds or if DB is empty; downstream will show Unknowns.
            return bool(_ORIG_FETCH_EMB()) or True
        except Exception:
            # Treat DB issues as "no embeddings", but do not crash the app.
            return True
except Exception:
    # If import failed, still allow app to run in Unknown mode.
    def fetch_embedding_from_db():  # type: ignore[no-redef]
        return True
import yaml

APP_NAME = "3CODH"
def resource_path(rel_path: str) -> str:
    """Read-only files packaged with PyInstaller."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return os.path.join(sys._MEIPASS, rel_path)
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), rel_path)

def get_data_dir() -> str:
    """
    Returns a writable directory for user data (ROI, debug images).
    For packaged apps, this is a standard user data location. For development, it's the script's directory.
    """
    if getattr(sys, "frozen", False):
        if sys.platform == "win32":
            return os.path.join(os.environ["APPDATA"], APP_NAME)
        else:
            return os.path.join(os.path.expanduser("~"), f".{APP_NAME.lower()}")
    else:
        return os.path.dirname(os.path.abspath(__file__))



CALIB_DIR = resource_path("calibiration")
INTRINSIC_FILE = os.path.join(CALIB_DIR, "Intrinsic_parameters", "calibration_results.npz")
EXTRINSIC_FILE = os.path.join(CALIB_DIR, "extrinsic_parameters", "extrinsic_parameters_cameras_1_2_3.npz")
MODEL_PATH = resource_path("best.pt")
BANNER_FILE = resource_path("Banner_image.jpg")
DATA_DIR = get_data_dir()
ROI_FILE = os.path.join(DATA_DIR, "roi_points.json")
DEBUG_SAVE_PATH = os.path.join(DATA_DIR, "debug_views")

CAMERA_IDS = (0, 1, 2)
CAM_KEYS = ("cam1", "cam2", "cam3")
# Cameras to use for fast overlap pre-check (configurable)
OVERLAP_CHECK_CAM_KEYS = (CAM_KEYS[0], CAM_KEYS[1])
# Default camera to show in non-locked states and for empty-scene fallback
DEFAULT_VIEW_CAM_KEY = OVERLAP_CHECK_CAM_KEYS[0] if OVERLAP_CHECK_CAM_KEYS else CAM_KEYS[1]
CAP_WIDTH, CAP_HEIGHT = 640, 480

YOLO_CONF_THRESH = 0.10
MIN_AREA_PIX = 16
FAISS_SIMILARITY_THRESHOLD = 0.85
NMS_IOU_THRESHOLD = 0.4

CLUSTER_DIST = 60.0 # Distance threshold for 3D clustering (millimeters). Tune 40–80mm.
MAX_REPROJ_PX = 12.0 # Max pixel reprojection error to accept a stereo pair
REQUIRE_LABEL_AGREEMENT_FOR_TRIANG = True # Only triangulate pairs if labels match and are non-Unknown

MOTION_DOWNSCALE_FACTOR = 4  # Higher value means faster but less precise motion detection
MOTION_MIN_PIXELS = 60  # Adjusted for downscaling: 1000 / (4*4)
MOTION_THRESH_VAL = 35  # Pixel change sensitivity (higher = less sensitive to light changes)
STABLE_SCENE_WAIT_FRAMES = 8
MOTION_COOLDOWN_SEC = 0.5 # NEW: Wait this long after motion stops before analyzing
MOTION_RESET_THRESHOLD = 3 # Frames of motion needed to reset from LOCKED state

WINDOW_NAME = "VBR Real Time Scanner"
VIDEO_W = 500
BANNER_H = 180
FONT_SCALE = 0.7
FONT_THICKNESS = 2

ROTATE_DISPLAY_90_DEGREES = False


VOICE_COOLDOWN_SEC = 4.0 # Cooldown between voice warnings

def resolve_config_path() -> Optional[str]:
    """
    Determine which config.yaml to use.

    - When running as a packaged executable (frozen), prefer a user-provided
      config.yaml next to the executable. If a bundled config.yaml is present
      inside the package, raise an error to force manual configuration.
    - When running from source, use resource_path("config.yaml") if it exists.
    """
    try:
        if getattr(sys, "frozen", False):
            exe_dir = os.path.dirname(sys.executable)
            external_cfg = os.path.join(exe_dir, "config.yaml")
            if os.path.exists(external_cfg):
                return external_cfg
            bundled_cfg = resource_path("config.yaml")
            if os.path.exists(bundled_cfg):
                raise RuntimeError(
                    "Bundled config.yaml detected in the executable. "
                    "Please remove the packaged config and place your own "
                    "config.yaml next to the .exe, then run again."
                )
            return None
        else:
            cfg = resource_path("config.yaml")
            return cfg if os.path.exists(cfg) else None
    except Exception:
        return None


DEBUG_SAVE_EVERY_N = 0
MAX_EMBEDS_PER_PASS = 6
MAX_BOXES_PER_CAM = 5
FAST_MODE = "clip"  # combo | clip

# Detector runtime config (populated from config.yaml)
DETECTOR_IMGSZ = 640
DETECTOR_DEVICE = None  # 'cuda' | 'cpu' | index | None (auto)
DETECTOR_HALF = False
DETECTOR_IOU = 0.5
DETECTOR_DETECT_IN_ROI = False
DETECTOR_ROI_PAD = 0.10  # fraction of max(roi_w, roi_h)

# Fusion/confirmation knobs (configurable)
FUSION_MIN_CAMS_FOR_ACCEPT = 2
FUSION_ALLOW_HINT_AGREEMENT = True
FUSION_HINT_MIN_SIMILARITY = 0.65

# UI knobs
UI_SHOW_SINGLE_VIEW_LABELS = True
UI_SINGLE_VIEW_MIN_SIMILARITY = 0.65
PROPAGATION_MAX_DIST_PX = 70  # Max distance from projected 3D point to 2D detection center

# Save/export knobs
SAVE_MODE = "confirmed_only"  # confirmed_only | visible
SAVE_INCLUDE_UNKNOWN = False

# Internal caches/counters
_BANNER_CACHE = None  # Cached, resized banner image used in compose_panel
_DEBUG_SAVE_COUNTER = 0  # Increments each time 2D detection runs
CLASSIFY_WORKERS = max(2, min(4, (os.cpu_count() or 4)))

# Overlap pre-check tuning (helps avoid false positives for tall items)
OVERLAP_IOU_THR = 0.12       # Stricter than old 0.05
OVERLAP_IOMA_THR = 0.30      # Require more area agreement
OVERLAP_USE_BASE_STRIP = True # Compare only lower portion of boxes
OVERLAP_BASE_ALPHA = 0.6      # Keep bottom 40% (alpha = start at 60% height)

# ROI gating strictness: require minimum area overlap of box with ROI
ROI_MIN_OVERLAP_FRAC = 0.12   # fraction of box area intersecting ROI to accept

class AsyncAnalyzer:
    def __init__(self):
        self._busy = False
        self._result = None
        self._lock = threading.Lock()

    def is_busy(self):
        with self._lock:
            return self._busy

    def maybe_start(self, frames, model, calib_data, rois):
        with self._lock:
            if self._busy:
                return False
            snap = {k: v.copy() for k, v in frames.items()}
            self._busy = True
            self._result = None
        def _run():
            try:
                res = analyze_scene_hybrid(snap, model, None, None, calib_data, rois)
            except Exception:
                res = (None, None, None, False)
            with self._lock:
                self._result = res
                self._busy = False
        threading.Thread(target=_run, daemon=True).start()
        return True

    def pop_result(self):
        with self._lock:
            res = self._result
            self._result = None
            return res

def _tts_say(text: str) -> bool:
    """Platform-agnostic text-to-speech function with robust Windows handling."""
    try:
        if sys.platform == "darwin":
            os.system(f'say "{text}" &'); return True
        elif sys.platform.startswith("linux"):
            if os.system("command -v espeak >/dev/null 2>&1") == 0:
                os.system(f'espeak "{text}" >/dev/null 2>&1 &')
                return True
            elif os.system("command -v festival >/dev/null 2>&1") == 0:
                os.system(f'echo "{text}" | festival --tts &')
                return True
        elif sys.platform.startswith("win"):
            import subprocess, shutil
            safe_text = text.replace("'", "''")
            ps = shutil.which("powershell.exe") or shutil.which("pwsh.exe") or "powershell.exe"
            cmd = [ps, "-NoProfile", "-Command", f"Add-Type -AssemblyName System.Speech; $s=New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.Rate=0; $s.Speak('{safe_text}')"]
            try:
                subprocess.Popen(cmd, creationflags=subprocess.CREATE_NO_WINDOW)
                return True
            except Exception:
                # Fall back to pyttsx3 if PowerShell is unavailable
                pass
        # Fall back to pyttsx3 but run it asynchronously to avoid UI blocking
        import pyttsx3
        def _speak_async(msg: str):
            try:
                eng = pyttsx3.init()
                eng.setProperty("rate", 175)
                eng.say(msg)
                eng.runAndWait()
            except Exception:
                pass
        threading.Thread(target=_speak_async, args=(text,), daemon=True).start()
        return True
    except Exception:
        pass
    return False

def _load_perf_config():
    global DEBUG_SAVE_EVERY_N, MAX_EMBEDS_PER_PASS, MAX_BOXES_PER_CAM, FAST_MODE
    global MOTION_DOWNSCALE_FACTOR, MOTION_MIN_PIXELS, MOTION_THRESH_VAL
    global STABLE_SCENE_WAIT_FRAMES, MOTION_COOLDOWN_SEC, MOTION_RESET_THRESHOLD
    global DETECTOR_IMGSZ, DETECTOR_DEVICE, DETECTOR_HALF
    global YOLO_CONF_THRESH, DETECTOR_IOU, DETECTOR_DETECT_IN_ROI, DETECTOR_ROI_PAD
    global FUSION_MIN_CAMS_FOR_ACCEPT, FUSION_ALLOW_HINT_AGREEMENT, FUSION_HINT_MIN_SIMILARITY
    global CLUSTER_DIST, MAX_REPROJ_PX, REQUIRE_LABEL_AGREEMENT_FOR_TRIANG
    global UI_SHOW_SINGLE_VIEW_LABELS, UI_SINGLE_VIEW_MIN_SIMILARITY, PROPAGATION_MAX_DIST_PX
    global SAVE_MODE, SAVE_INCLUDE_UNKNOWN
    global OVERLAP_CHECK_CAM_KEYS, DEFAULT_VIEW_CAM_KEY
    global OVERLAP_IOU_THR, OVERLAP_IOMA_THR, OVERLAP_USE_BASE_STRIP, OVERLAP_BASE_ALPHA
    global ROI_MIN_OVERLAP_FRAC
    global CLASSIFY_WORKERS
    try:
        cfg_path = resolve_config_path()
        y = {}
        if cfg_path:
            with open(cfg_path, "r") as f:
                y = yaml.safe_load(f) or {}
        perf = (y.get("performance") or {}) if isinstance(y, dict) else {}
        de = perf.get("debug_save_every_n")
        if isinstance(de, int) and de >= 0:
            DEBUG_SAVE_EVERY_N = de
        me = perf.get("max_embeds_per_pass")
        if isinstance(me, int) and me > 0:
            MAX_EMBEDS_PER_PASS = me
        mb = perf.get("max_boxes_per_cam")
        if isinstance(mb, int) and mb > 0:
            MAX_BOXES_PER_CAM = mb
        fm = perf.get("fast_mode")
        if isinstance(fm, str) and fm.lower() in ("combo", "clip"):
            FAST_MODE = fm.lower()
        cw = perf.get("classify_workers")
        try:
            if cw is not None:
                v = int(cw)
                if v >= 1:
                    CLASSIFY_WORKERS = v
        except Exception:
            pass
        # Motion config
        motion = (y.get("motion") or {}) if isinstance(y, dict) else {}
        try:
            v = int(motion.get("downscale_factor"))
            if v >= 1:
                MOTION_DOWNSCALE_FACTOR = v
        except Exception:
            pass
        try:
            v = int(motion.get("min_pixels"))
            if v >= 0:
                MOTION_MIN_PIXELS = v
        except Exception:
            pass
        try:
            v = int(motion.get("thresh_val"))
            if 0 <= v <= 255:
                MOTION_THRESH_VAL = v
        except Exception:
            pass
        try:
            v = int(motion.get("stable_wait_frames"))
            if v >= 1:
                STABLE_SCENE_WAIT_FRAMES = v
        except Exception:
            pass
        try:
            v = float(motion.get("cooldown_sec"))
            if v >= 0.0:
                MOTION_COOLDOWN_SEC = v
        except Exception:
            pass
        try:
            v = int(motion.get("reset_threshold"))
            if v >= 1:
                MOTION_RESET_THRESHOLD = v
        except Exception:
            pass
        # Fusion config
        try:
            f = (y.get("fusion") or {}) if isinstance(y, dict) else {}
            try:
                v = int(f.get("min_cams_for_accept", FUSION_MIN_CAMS_FOR_ACCEPT))
                if v >= 1:
                    FUSION_MIN_CAMS_FOR_ACCEPT = v
            except Exception:
                pass
            try:
                FUSION_ALLOW_HINT_AGREEMENT = bool(f.get("allow_hint_agreement", FUSION_ALLOW_HINT_AGREEMENT))
            except Exception:
                pass
            try:
                FUSION_HINT_MIN_SIMILARITY = float(f.get("hint_min_similarity", FUSION_HINT_MIN_SIMILARITY))
            except Exception:
                pass
            try:
                cd = float(f.get("cluster_dist_mm", CLUSTER_DIST))
                if cd > 0:
                    CLUSTER_DIST = cd
            except Exception:
                pass
            try:
                mr = float(f.get("max_reproj_px", MAX_REPROJ_PX))
                if mr > 0:
                    MAX_REPROJ_PX = mr
            except Exception:
                pass
            try:
                rlat = f.get("require_label_agreement_for_triang", REQUIRE_LABEL_AGREEMENT_FOR_TRIANG)
                REQUIRE_LABEL_AGREEMENT_FOR_TRIANG = bool(rlat)
            except Exception:
                pass
        except Exception:
            pass
        # UI config
        try:
            ui = (y.get("ui") or {}) if isinstance(y, dict) else {}
            try:
                UI_SHOW_SINGLE_VIEW_LABELS = bool(ui.get("show_single_view_labels", UI_SHOW_SINGLE_VIEW_LABELS))
            except Exception:
                pass
            try:
                UI_SINGLE_VIEW_MIN_SIMILARITY = float(ui.get("single_view_min_similarity", UI_SINGLE_VIEW_MIN_SIMILARITY))
            except Exception:
                pass
            try:
                v = ui.get("propagation_max_dist_px")
                if v is not None:
                    vv = int(v)
                    if vv > 0:
                        PROPAGATION_MAX_DIST_PX = vv
            except Exception:
                pass
        except Exception:
            pass
        # Overlap pre-check config
        try:
            ov = (y.get("overlap") or {}) if isinstance(y, dict) else {}
            cams = ov.get("camera_keys")
            idx = ov.get("camera_index")
            if isinstance(cams, list) and cams:
                # Only accept known camera keys
                valid = [c for c in cams if isinstance(c, str) and c in CAM_KEYS]
                if valid:
                    OVERLAP_CHECK_CAM_KEYS = tuple(valid)
                    DEFAULT_VIEW_CAM_KEY = OVERLAP_CHECK_CAM_KEYS[0]
            elif isinstance(idx, int) and 0 <= idx < len(CAM_KEYS):
                DEFAULT_VIEW_CAM_KEY = CAM_KEYS[idx]
                OVERLAP_CHECK_CAM_KEYS = (DEFAULT_VIEW_CAM_KEY,)
            # Thresholds and base-strip logic
            try:
                v = ov.get("iou_thr")
                if v is not None:
                    OVERLAP_IOU_THR = float(v)
            except Exception:
                pass
            try:
                v = ov.get("ioma_thr")
                if v is not None:
                    OVERLAP_IOMA_THR = float(v)
            except Exception:
                pass
            try:
                v = ov.get("use_base_strip")
                if v is not None:
                    OVERLAP_USE_BASE_STRIP = bool(v)
            except Exception:
                pass
            try:
                v = ov.get("base_alpha")
                if v is not None:
                    OVERLAP_BASE_ALPHA = float(v)
            except Exception:
                pass
        except Exception:
            pass
        # Save/export config
        try:
            sv = (y.get("save") or {}) if isinstance(y, dict) else {}
            try:
                mode = sv.get("mode", SAVE_MODE)
                if isinstance(mode, str) and mode in ("confirmed_only", "visible"):
                    SAVE_MODE = mode
            except Exception:
                pass
            try:
                SAVE_INCLUDE_UNKNOWN = bool(sv.get("include_unknown", SAVE_INCLUDE_UNKNOWN))
            except Exception:
                pass
        except Exception:
            pass
        # Detector/ROI strictness
        try:
            det = (y.get("detector") or {}) if isinstance(y, dict) else {}
            v = det.get("roi_min_overlap_frac")
            if v is not None:
                ROI_MIN_OVERLAP_FRAC = float(v)
        except Exception:
            pass
    except Exception:
        pass

def _load_detector_config():
    cfg = {
        "backend": "ultralytics",
        "model": MODEL_PATH,
        "imgsz": 640,
        "provider": "auto",
    }
    try:
        cfg_path = resolve_config_path()
        y = {}
        if cfg_path:
            with open(cfg_path, "r") as f:
                y = yaml.safe_load(f) or {}
        det = (y.get("detector") or {}) if isinstance(y, dict) else {}
        if isinstance(det, dict):
            b = str(det.get("backend", cfg["backend"]))
            cfg["backend"] = b.lower()
            cfg["model"] = det.get("model", cfg["model"]) or cfg["model"]
            try:
                cfg["imgsz"] = int(det.get("imgsz", cfg["imgsz"]))
            except Exception:
                pass
            cfg["provider"] = det.get("provider", cfg["provider"]) or cfg["provider"]
    except Exception:
        pass
    return cfg

def _async_warmup_models_and_index():
    def _run():
        try:
            dummy = np.zeros((64, 64, 3), dtype=np.uint8)
            if FAST_MODE == "clip":
                emb = get_clip_embedding(dummy)
                _ = find_topk_labels_with_color(emb, dummy, model_type="clip")
            else:
                emb = get_embedding(dummy)
                _ = find_topk_labels_with_color(emb, dummy)
        except Exception:
            pass
    threading.Thread(target=_run, daemon=True).start()

def _async_save_detected_counts(counts: Dict[str, int]):
    def _run():
        try:
            if counts:
                payload = [{"Name": name, "Barcode": fetch_barcode_with_product_name(name) or "N/A", "Count": cnt} for name, cnt in counts.items()]
                save_detected_product(json.dumps(sorted(payload, key=lambda p: p["Name"]), indent=2))
            else:
                save_detected_product("[]")
        except Exception:
            try:
                save_detected_product("[]")
            except Exception:
                pass
    threading.Thread(target=_run, daemon=True).start()

def voice_warn_separation(last_voice_ts: float, text: str = "Please separate the products so I can scan them correctly.") -> float:
    """Triggers a voice warning if the cooldown has passed."""
    now = time.time()
    if (now - last_voice_ts) >= VOICE_COOLDOWN_SEC:
        if _tts_say(text):
            return now
    return last_voice_ts

_ROI_TMP_POINTS, _ROI_DONE = [], False

def _roi_mouse_cb(event, x, y, flags, param):
    global _ROI_DONE, _ROI_TMP_POINTS
    if event == cv2.EVENT_LBUTTONDOWN: _ROI_TMP_POINTS.append((x, y))
    elif event == cv2.EVENT_RBUTTONDOWN and _ROI_TMP_POINTS: _ROI_TMP_POINTS.pop()

def collect_rois_interactively(caps: Dict[str, cv2.VideoCapture]) -> Dict[str, np.ndarray]:
    global _ROI_DONE, _ROI_TMP_POINTS
    rois = {}
    for cam_key in CAM_KEYS:
        _ROI_TMP_POINTS, _ROI_DONE = [], False
        cap = caps[cam_key]
        for _ in range(5): cap.grab()
        ok, frame = cap.read()
        if not ok: continue
        
        should_rotate = ROTATE_DISPLAY_90_DEGREES
        
        win_name = f"Draw ROI for {cam_key}"; cv2.namedWindow(win_name, cv2.WINDOW_NORMAL); cv2.setMouseCallback(win_name, _roi_mouse_cb)
        print(f"\n--- Drawing ROI for {cam_key} ---")
        print("L-Click to add points, R-Click to undo. Press 'ENTER' to finish.")

        while not _ROI_DONE:
            display_frame = frame.copy()
            if should_rotate:
                display_frame = cv2.rotate(display_frame, cv2.ROTATE_90_CLOCKWISE)
            
            preview = display_frame.copy()
            if len(_ROI_TMP_POINTS) > 1: cv2.polylines(preview, [np.array(_ROI_TMP_POINTS)], isClosed=True, color=(0, 255, 0), thickness=2)
            for pt in _ROI_TMP_POINTS: cv2.circle(preview, pt, 5, (0, 0, 255), -1)
            cv2.imshow(win_name, preview)
            if cv2.waitKey(20) & 0xFF == 13: _ROI_DONE = True

        final_roi_points = []
        if should_rotate:
            h_orig, w_orig = frame.shape[:2]
            for x_rot, y_rot in _ROI_TMP_POINTS:
                # FIX: Correctly un-rotate the points.
                # The new x is the old y. The new y is the original height minus the old x.
                final_roi_points.append((y_rot, h_orig - x_rot))
        else:
            final_roi_points = _ROI_TMP_POINTS

        rois[cam_key] = np.array(final_roi_points, dtype=np.int32) if len(final_roi_points) >= 3 else None
        cv2.destroyWindow(win_name)
    rois_to_save = {k: v.tolist() if v is not None else None for k, v in rois.items()}
    with open(ROI_FILE, "w") as f: json.dump(rois_to_save, f, indent=2)
    print(f"\n✅ ROIs saved to {ROI_FILE}")
    return rois

def load_rois(caps: Dict[str, cv2.VideoCapture]) -> Dict[str, np.ndarray]:
    if os.path.exists(ROI_FILE):
        with open(ROI_FILE, "r") as f: loaded_rois = json.load(f)
        return {k: np.array(v, dtype=np.int32) if v is not None else None for k, v in loaded_rois.items()}
    else:
        return collect_rois_interactively(caps)

def _seg_intersect(a1, a2, b1, b2) -> bool:
    def _orient(p, q, r):
        return (q[0]-p[0])*(r[1]-p[1]) - (q[1]-p[1])*(r[0]-p[0])
    def _on_seg(p, q, r):
        return min(p[0], r[0]) <= q[0] <= max(p[0], r[0]) and min(p[1], r[1]) <= q[1] <= max(p[1], r[1])
    o1 = _orient(a1, a2, b1)
    o2 = _orient(a1, a2, b2)
    o3 = _orient(b1, b2, a1)
    o4 = _orient(b1, b2, a2)
    if (o1 == 0 and _on_seg(a1, b1, a2)) or (o2 == 0 and _on_seg(a1, b2, a2)) or (o3 == 0 and _on_seg(b1, a1, b2)) or (o4 == 0 and _on_seg(b1, a2, b2)):
        return True
    return (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0)

def is_box_overlapping_roi(box: Tuple[int, int, int, int], roi_poly: Optional[np.ndarray]) -> bool:
    """
    Checks if a detection should be processed based on the ROI, handling large objects.
    First, it performs a fast check on the detection's center point.
    If that fails, it performs a more detailed overlap check to correctly handle
    large items that are partially inside the ROI but whose center is outside.
    """
    if roi_poly is None or len(roi_poly) < 3:
        return True
    
    box_x1, box_y1, box_x2, box_y2 = box
    
    center_x = (box_x1 + box_x2) / 2
    center_y = (box_y1 + box_y2) / 2
    if cv2.pointPolygonTest(roi_poly, (float(center_x), float(center_y)), False) >= 0:
        return True
        
    roi_x, roi_y, roi_w, roi_h = cv2.boundingRect(roi_poly)
    roi_x2, roi_y2 = roi_x + roi_w, roi_y + roi_h
    if box_x1 > roi_x2 or roi_x > box_x2 or box_y1 > roi_y2 or roi_y > box_y2:
        return False
    corners = [(box_x1, box_y1), (box_x2, box_y1), (box_x1, box_y2), (box_x2, box_y2)]
    for corner in corners:
        if cv2.pointPolygonTest(roi_poly, corner, False) >= 0:
            return True
    for point in roi_poly:
        px, py = point[0], point[1]
        if box_x1 <= px <= box_x2 and box_y1 <= py <= box_y2:
            return True
    # Edge intersection test (handles cases where edges cross with no vertices inside)
    try:
        poly_pts = roi_poly.reshape(-1, 2).tolist()
        poly_edges = list(zip(poly_pts, poly_pts[1:] + [poly_pts[0]]))
        bx1, by1, bx2, by2 = box
        box_pts = [(bx1, by1), (bx2, by1), (bx2, by2), (bx1, by2)]
        box_edges = list(zip(box_pts, box_pts[1:] + [box_pts[0]]))
        for e1 in box_edges:
            for e2 in poly_edges:
                if _seg_intersect(e1[0], e1[1], e2[0], e2[1]):
                    return True
    except Exception:
        pass

    # Area-overlap fraction (strict gate): require minimum ROI coverage of the box
    try:
        ix1 = int(max(roi_x, box_x1)); iy1 = int(max(roi_y, box_y1))
        ix2 = int(min(roi_x2, box_x2)); iy2 = int(min(roi_y2, box_y2))
        if ix1 >= ix2 or iy1 >= iy2:
            return False
        w, h = ix2 - ix1, iy2 - iy1
        # Sanity check
        if w <= 0 or h <= 0:
            return False
        roi_mask = np.zeros((h, w), dtype=np.uint8)
        box_mask = np.ones((h, w), dtype=np.uint8) * 255  # window is already inside the box
        # Shift polygon into local coords and draw; fillPoly clips outside bounds
        shifted = (roi_poly - np.array([[ix1, iy1]])).astype(np.int32)
        cv2.fillPoly(roi_mask, [shifted], 255)
        overlap = cv2.countNonZero(cv2.bitwise_and(roi_mask, box_mask))
        box_area = max(1, (box_x2 - box_x1) * (box_y2 - box_y1))
        frac = float(overlap) / float(box_area)
        if frac >= float(ROI_MIN_OVERLAP_FRAC):
            return True
    except Exception:
        pass
    return False

def load_calibration():
    intr = np.load(INTRINSIC_FILE); extr = np.load(EXTRINSIC_FILE)
    Ks = {f"cam{i+1}": intr[f"mtx{i+1}"] for i in range(len(CAMERA_IDS))}
    Dists = {f"cam{i+1}": intr[f"dist{i+1}"] for i in range(len(CAMERA_IDS))}
    Rs = {f"cam{i+1}": extr[f"R{i+1}"] for i in range(len(CAMERA_IDS))}
    Ts = {f"cam{i+1}": extr[f"T{i+1}"] for i in range(len(CAMERA_IDS))}
    return Ks, Dists, Rs, Ts

_NMS_METHOD = None
try:
    from torchvision.ops import nms
    import torch
    def _torch_nms(boxes, scores, iou_threshold):
        box_tensor = torch.tensor(boxes, dtype=torch.float32)
        score_tensor = torch.tensor(scores, dtype=torch.float32)
        return nms(box_tensor, score_tensor, iou_threshold).numpy()
    _NMS_METHOD = _torch_nms
    print("✅ Using optimized 'torchvision' for NMS.")
except ImportError:
    def _numpy_nms(boxes, scores, iou_threshold):
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = scores.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1, yy1 = np.maximum(x1[i], x1[order[1:]]), np.maximum(y1[i], y1[order[1:]])
            xx2, yy2 = np.minimum(x2[i], x2[order[1:]]), np.minimum(y2[i], y2[order[1:]])
            w, h = np.maximum(0.0, xx2 - xx1 + 1), np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            ovr = inter / (areas[i] + areas[order[1:]] - inter)
            inds = np.where(ovr <= iou_threshold)[0]
            order = order[inds + 1]
        return np.array(keep)
    _NMS_METHOD = _numpy_nms
    print("[WARNING] torchvision not found. Using a basic NMS implementation. For best results, 'pip install torchvision'")

def apply_nms(boxes, scores, iou_threshold=0.5):
    """Applies the selected Non-Maximum Suppression method to filter overlapping boxes."""
    if len(boxes) == 0:
        return []
    return _NMS_METHOD(boxes, scores, iou_threshold)

def open_cameras():
    caps = {}
    for cam_key, idx in zip(CAM_KEYS, CAMERA_IDS):
        cap = cv2.VideoCapture(idx)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAP_WIDTH); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAP_HEIGHT)
        if not cap.isOpened(): raise RuntimeError(f"FATAL: Failed to open {cam_key} (index {idx})")
        caps[cam_key] = cap
    return caps
    
def read_frames(caps):
    frames = {}
    for cam_key, cap in caps.items():
        cap.grab()
        ok, frame = cap.read()
        if not ok or frame is None: raise RuntimeError(f"FATAL: Failed to read from {cam_key}")
        frames[cam_key] = frame
    return frames

def motion_mask(prev_gray, gray):
    if prev_gray is None: return 0
    
    new_w = int(prev_gray.shape[1] / MOTION_DOWNSCALE_FACTOR)
    new_h = int(prev_gray.shape[0] / MOTION_DOWNSCALE_FACTOR)
    
    prev_gray_small = cv2.resize(prev_gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
    gray_small = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    blur_ksize = (11, 11)
    prev_blur = cv2.GaussianBlur(prev_gray_small, blur_ksize, 0)
    gray_blur = cv2.GaussianBlur(gray_small, blur_ksize, 0)

    diff = cv2.absdiff(prev_blur, gray_blur)
    _, th = cv2.threshold(diff, MOTION_THRESH_VAL, 255, cv2.THRESH_BINARY)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((5,5),np.uint8), iterations=1)
    return np.count_nonzero(th)

def draw_view(frame, state, detections: List = None, roi_poly=None, show_overlap_warning=False, unknown_in_view=False, show_rearrange_warning=False):
    detections = detections if detections is not None else []

    if ROTATE_DISPLAY_90_DEGREES:
        h, w = frame.shape[:2]
        for det in detections:
            if 'center' in det:
                cx, cy = det['center']
                det['center'] = (h - cy, cx)
        # Rotate the ROI polygon
        if roi_poly is not None:
            rotated_roi = []
            for x_roi, y_roi in roi_poly:
                rotated_roi.append((h - y_roi, x_roi))
            roi_poly = np.array(rotated_roi, dtype=np.int32)

    if roi_poly is not None: cv2.polylines(frame, [roi_poly], isClosed=True, color=(255, 255, 0), thickness=2)
    
    if state == "LOCKED":
        # When requesting rearrangement, do not draw any product labels/markers
        if not show_rearrange_warning:
            for det in detections:
                label, center, is_confirmed = det.get("label", "Unknown"), det.get("center", (0, 0)), det.get("confirmed", False)
                # Draw only if inside ROI by box-overlap; fall back to center check
                if roi_poly is not None:
                    try:
                        if 'box' in det and isinstance(det['box'], (list, tuple)) and len(det['box']) == 4:
                            if not is_box_overlapping_roi(tuple(det['box']), roi_poly):
                                continue
                        elif isinstance(center, (list, tuple)) and len(center) == 2:
                            if cv2.pointPolygonTest(roi_poly, (float(center[0]), float(center[1])), False) < 0:
                                continue
                    except Exception:
                        pass
                if label == "Unknown": color = (0, 0, 255)
                elif is_confirmed: color = (0, 255, 0)
                else: color = (0, 255, 255)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, FONT_THICKNESS)
                cx, cy = int(center[0]), int(center[1]); x, y = cx - tw // 2, cy + th // 2
                cv2.rectangle(frame, (x-5, y-th-5), (x+tw+5, y+5), (255, 255, 255), -1)
                cv2.putText(frame, label, (x,y), cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, (0, 0, 0), FONT_THICKNESS, cv2.LINE_AA)
                cv2.circle(frame, (cx, cy), 5, color, -1, lineType=cv2.LINE_AA)

        msg = "Please rearrange the products" if show_rearrange_warning else "Proceed payment now..."
        font_scale = 1.0
        font_thickness = 2
        (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
        h, w = frame.shape[:2]
        x = w // 2 - tw // 2
        y = 40 # Position near the top
        
        # Use orange banner when asking to rearrange, otherwise green
        if show_rearrange_warning:
            cv2.putText(frame, msg, (x+2, y+2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0,0,0), font_thickness+1, cv2.LINE_AA)
            cv2.putText(frame, msg, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 140, 255), font_thickness, cv2.LINE_AA)
        else:
            cv2.putText(frame, msg, (x+2, y+2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0,0,0), font_thickness+1, cv2.LINE_AA)
            cv2.putText(frame, msg, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), font_thickness, cv2.LINE_AA)
    else:
        if state == "WAITING_FOR_ITEMS":
            msg = "Waiting for items..."
        elif state == "ANALYZING":
            msg = "Identifying products..."
        else:
            msg = "SCANNING..."
        (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
        h, w = frame.shape[:2]; x, y = w // 2 - tw // 2, h // 2 + th // 2
        cv2.putText(frame, msg, (x+2, y+2), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 3, cv2.LINE_AA)
        cv2.putText(frame, msg, (x,y), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 3, cv2.LINE_AA)

    if show_overlap_warning:
        text = "Please separate items"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        x, y = 15, frame.shape[0] - 20
        cv2.rectangle(frame, (x-5, y-th-5), (x+tw+5, y+5), (0, 0, 220), -1)
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

    if show_rearrange_warning:
        text = "Please rearrange the product"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        x, y = 15, frame.shape[0] - 50
        cv2.rectangle(frame, (x-5, y-th-5), (x+tw+5, y+5), (0, 100, 255), -1)
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)

    if unknown_in_view and not show_rearrange_warning:
        text = "Unknown item detected"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        h, w = frame.shape[:2]
        x, y = w - tw - 15, h - 20
        cv2.rectangle(frame, (x-5, y-th-5), (x+tw+5, y+5), (0, 190, 255), -1)
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)

    return frame

def beep_unknown():
    """Plays a short beep sound, typically for unknown items."""
    def _beep():
        try:
            if sys.platform.startswith("win"):
                import winsound
                winsound.Beep(800, 150)  # Frequency 800Hz, duration 150ms
            else:
                print('\a', end='', flush=True) # Standard terminal bell
        except Exception:
            pass
    threading.Thread(target=_beep, daemon=True).start()

def compose_panel(video_img):
    vid_h = max(1, SCREEN_H - BANNER_H)
    video_resized = cv2.resize(video_img, (VIDEO_W, vid_h))

    # Use cached banner (resized once). Fallback to a solid background if missing/unreadable.
    global _BANNER_CACHE
    if _BANNER_CACHE is None:
        banner = None
        if os.path.exists(BANNER_FILE):
            banner = cv2.imread(BANNER_FILE)
        if banner is None:
            banner = np.ones((BANNER_H, VIDEO_W, 3), dtype=np.uint8) * 220
        _BANNER_CACHE = cv2.resize(banner, (VIDEO_W, BANNER_H))

    return np.vstack([video_resized, _BANNER_CACHE])

def _areas_and_inter(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter_w = max(0, xB - xA)
    inter_h = max(0, yB - yA)
    inter = inter_w * inter_h
    areaA = max(0, (boxA[2] - boxA[0])) * max(0, (boxA[3] - boxA[1]))
    areaB = max(0, (boxB[2] - boxB[0])) * max(0, (boxB[3] - boxB[1]))
    return areaA, areaB, inter

def _base_strip(box, alpha: float):
    x1, y1, x2, y2 = box
    alpha = float(max(0.0, min(1.0, alpha)))
    h = max(0.0, y2 - y1)
    y_base = y1 + alpha * h
    return (x1, y_base, x2, y2)

def _true_overlap(boxA, boxB, iou_thr=None, ioma_thr=None, use_base=False, base_alpha=0.6):
    if use_base:
        boxA = _base_strip(boxA, base_alpha)
        boxB = _base_strip(boxB, base_alpha)
    areaA, areaB, inter = _areas_and_inter(boxA, boxB)
    if areaA == 0 or areaB == 0:
        return False
    iou_thr = float(OVERLAP_IOU_THR if iou_thr is None else iou_thr)
    ioma_thr = float(OVERLAP_IOMA_THR if ioma_thr is None else ioma_thr)
    iou = inter / (areaA + areaB - inter + 1e-6)
    ioma = inter / min(areaA, areaB) if min(areaA, areaB) > 0 else 0.0
    return iou >= iou_thr or ioma >= ioma_thr

def _get_overlapping_pairs(all_boxes):
    """Helper to find pairs of truly overlapping boxes using the robust check."""
    pairs = []
    n = len(all_boxes)
    for i in range(n):
        for j in range(i + 1, n):
            if _true_overlap(all_boxes[i], all_boxes[j], use_base=OVERLAP_USE_BASE_STRIP, base_alpha=OVERLAP_BASE_ALPHA):
                pairs.append((i, j))
    return pairs

def triangulate_and_cluster(per_cam_meta, calib_data):
    """Triangulate only geometrically and semantically consistent pairs, then cluster in 3D.

    - Builds projection matrices P = K [R|T] per camera
    - Pairs detections across camera pairs with optional label-agreement gating
    - Triangulates and filters pairs by reprojection error (<= MAX_REPROJ_PX)
    - Clusters accepted 3D points using CLUSTER_DIST (mm)
    Returns clusters (list of lists of indices), contribs (pair map per 3D point), points_3d (Nx3)
    """
    Ks, Dists, Rs, Ts = calib_data
    # Build projection matrices
    Ps = {cam: (Ks[cam] @ np.hstack([Rs[cam], Ts[cam]])).astype(np.float64) for cam in CAM_KEYS}

    # Prepare per-camera detections
    per_cam_dets = {c: per_cam_meta.get(c, []) for c in CAM_KEYS}

    def _triangulate_pair(c1, d1, c2, d2):
        x1, y1 = map(float, d1.get('center', (0.0, 0.0)))
        x2, y2 = map(float, d2.get('center', (0.0, 0.0)))
        p1 = np.array([[x1], [y1]], dtype=np.float64)
        p2 = np.array([[x2], [y2]], dtype=np.float64)
        Xh = cv2.triangulatePoints(Ps[c1], Ps[c2], p1, p2)
        X = (Xh[:3] / (Xh[3] + 1e-9)).reshape(3, 1)
        # Reproject
        x1h = Ps[c1] @ np.vstack([X, [[1.0]]])
        u1 = float((x1h[0] / (x1h[2] + 1e-9)).item())
        v1 = float((x1h[1] / (x1h[2] + 1e-9)).item())
        x2h = Ps[c2] @ np.vstack([X, [[1.0]]])
        u2 = float((x2h[0] / (x2h[2] + 1e-9)).item())
        v2 = float((x2h[1] / (x2h[2] + 1e-9)).item())
        err1 = float(np.hypot(u1 - float(x1), v1 - float(y1)))
        err2 = float(np.hypot(u2 - float(x2), v2 - float(y2)))
        return X.reshape(-1), max(err1, err2)

    p3d, contribs = [], []
    for i, c1 in enumerate(CAM_KEYS):
        for c2 in CAM_KEYS[i+1:]:
            dets1 = per_cam_dets.get(c1, [])
            dets2 = per_cam_dets.get(c2, [])
            if not dets1 or not dets2:
                continue
            for i1, d1 in enumerate(dets1):
                for i2, d2 in enumerate(dets2):
                    # Optional label agreement gating to avoid cross-object pairing
                    if REQUIRE_LABEL_AGREEMENT_FOR_TRIANG:
                        l1 = str(d1.get('label') or 'Unknown')
                        l2 = str(d2.get('label') or 'Unknown')
                        if l1 == 'Unknown' or l2 == 'Unknown' or l1 != l2:
                            continue
                    try:
                        X, reproj_err = _triangulate_pair(c1, d1, c2, d2)
                    except Exception:
                        continue
                    if reproj_err <= float(MAX_REPROJ_PX):
                        p3d.append(X)
                        contribs.append({c1: i1, c2: i2})

    if not p3d:
        return [], [], None

    points_3d = np.array(p3d, dtype=np.float64)
    clusters, unassigned = [], list(range(len(points_3d)))
    while unassigned:
        idx = unassigned.pop(0)
        current_cluster, remaining = [idx], []
        for j in unassigned:
            if np.linalg.norm(points_3d[idx] - points_3d[j]) < CLUSTER_DIST:
                current_cluster.append(j)
            else:
                remaining.append(j)
        unassigned = remaining
        clusters.append(current_cluster)
    return clusters, contribs, points_3d

def _estimate_cluster_height_mm(centroid_3d, comp_dets_set, per_cam_meta, calib_data):
    """Estimate real height (mm) of an object cluster using multi-view boxes and depth.

    Uses pinhole model: H_mm ≈ (box_px_height * Z_mm) / fy_px per contributing camera,
    then returns the median across cameras.
    """
    try:
        Ks, Dists, Rs, Ts = calib_data
        heights = []
        # Compute per-camera estimate based only on detections contributing to this component
        if comp_dets_set is None:
            return None
        for cam_key, det_idx in comp_dets_set:
            dets = per_cam_meta.get(cam_key, [])
            if det_idx < 0 or det_idx >= len(dets):
                continue
            det = dets[det_idx]
            if 'box' not in det:
                continue
            Xc = Rs[cam_key] @ centroid_3d + Ts[cam_key]
            z_mm = float(Xc[2])
            if z_mm <= 1e-3:
                continue
            fy = float(Ks[cam_key][1, 1])
            x1, y1, x2, y2 = det['box']
            h_px = float(max(1, (y2 - y1)))
            h_mm = (h_px * z_mm) / max(1e-3, fy)
            heights.append(h_mm)
        if heights:
            return float(np.median(np.array(heights, dtype=np.float32)))
        # Detector runtime overrides
        det = (y.get("detector") or {}) if isinstance(y, dict) else {}
        try:
            DETECTOR_IMGSZ = int(det.get("imgsz", DETECTOR_IMGSZ))
        except Exception:
            pass
        # Device/half/conf/iou toggles
        try:
            want_device = det.get("device")
            if isinstance(want_device, str) and want_device:
                DETECTOR_DEVICE = want_device
        except Exception:
            pass
        try:
            DETECTOR_HALF = bool(det.get("half", DETECTOR_HALF))
        except Exception:
            pass
        try:
            confv = det.get("conf")
            if confv is not None:
                conf_f = float(confv)
                if 0.0 <= conf_f <= 1.0:
                    YOLO_CONF_THRESH = conf_f
        except Exception:
            pass
        try:
            iouv = det.get("iou")
            if iouv is not None:
                iou_f = float(iouv)
                if 0.0 <= iou_f <= 1.0:
                    DETECTOR_IOU = iou_f
        except Exception:
            pass
        try:
            dva = det.get("detect_in_roi")
            if dva is not None:
                DETECTOR_DETECT_IN_ROI = bool(dva)
        except Exception:
            pass
        try:
            padv = det.get("roi_pad")
            if padv is not None:
                DETECTOR_ROI_PAD = float(padv)
        except Exception:
            pass
    except Exception:
        pass

def _classify_crop(crop):
    """Strict classification using the selected fast mode.

    - clip: CLIP-only FAISS + optional color gate (fastest)
    - combo: DINO+CLIP agreement + optional color gate (slower, more robust)
    """
    try:
        if FAST_MODE == "clip":
            return strict_classify_clip_with_color(crop)
        # default to combo
        return strict_classify_with_color(crop)
    except Exception:
        try:
            # Basic fallback
            return strict_classify(crop)
        except Exception:
            return {"label": "Unknown", "score": 0.0, "combo": 0.0, "clip": 0.0}

def _label_form(label: str) -> str:
    l = (label or "").lower()
    for kw in SIZE_PRIOR_CAN_KEYWORDS:
        if kw and kw in l:
            return "can"
    for kw in SIZE_PRIOR_BOTTLE_KEYWORDS:
        if kw and kw in l:
            return "bottle"
    return "other"

def _size_prior_decide(measured_h_mm: float, labels: list[str]) -> tuple[str | None, dict]:
    """Given measured height and candidate labels, prefer the label whose form matches size.
    Returns (preferred_label_or_None, diagnostics)
    """
    diag = {"measured_mm": measured_h_mm}
    if measured_h_mm is None:
        return None, diag
    can_lo, can_hi = SIZE_PRIOR_CAN_RANGE
    bot_lo, bot_hi = SIZE_PRIOR_BOTTLE_RANGE
    m = SIZE_PRIOR_SOFT_MARGIN
    def score(label: str) -> float:
        form = _label_form(label)
        if form == "can":
            if measured_h_mm < can_lo - m: return -2.0
            if measured_h_mm > can_hi + m: return -1.0
            # The closer to center of range, the better
            center = 0.5 * (can_lo + can_hi)
            return 1.0 - abs(measured_h_mm - center) / (0.5 * (can_hi - can_lo) + 1e-3)
        if form == "bottle":
            if measured_h_mm < bot_lo - m: return -2.0
            if measured_h_mm > bot_hi + m: return -1.0
            center = 0.5 * (bot_lo + bot_hi)
            return 1.0 - abs(measured_h_mm - center) / (0.5 * (bot_hi - bot_lo) + 1e-3)
        # other: neutral
        return 0.0
    scored = [(lbl, score(lbl)) for lbl in labels]
    scored.sort(key=lambda x: x[1], reverse=True)
    diag["scored"] = scored
    if scored and scored[0][1] > max(-0.5, scored[1][1] if len(scored) > 1 else -999):
        return scored[0][0], diag
    return None, diag

def _check_for_overlap(frames, model, faiss_index, labels_list, rois) -> bool:
    """
    Performs a quick detection on selected cameras to check for overlapping items.
    Uses the top and second cameras for higher reliability while remaining fast.
    Returns True if overlaps are found on any checked camera, False otherwise.
    """
    # Use smaller imgsz and fewer boxes in quick checks to retain UI responsiveness
    for cam_key in OVERLAP_CHECK_CAM_KEYS:
        if cam_key not in frames:
            continue
        per_cam_meta = _perform_2d_detection_and_recognition(
            {cam_key: frames[cam_key]},
            model,
            faiss_index,
            labels_list,
            rois,
            is_quick_check=True,
            det_conf=max(0.05, float(YOLO_CONF_THRESH) - 0.05)
        )
        detections_on_cam = per_cam_meta.get(cam_key, [])
        all_boxes = [d['box'] for d in detections_on_cam if 'box' in d]
        if _get_overlapping_pairs(all_boxes):
            return True
    return False

def _perform_2d_detection_and_recognition(frames, model, faiss_index, labels_list, rois, is_quick_check=False, det_conf: float | None = None):
    """
    Performs 2D object detection and recognition on frames from all cameras.
    Returns a dictionary with detection metadata for each camera.
    """
    global _DEBUG_SAVE_COUNTER
    per_cam_meta = {}
    total_embeds_done = 0
    # Thread pool for classification to overlap with subsequent YOLO calls
    executor = None if is_quick_check else ThreadPoolExecutor(max_workers=int(CLASSIFY_WORKERS))
    # Keep references to futures so we can fill results later without blocking the main loop
    pending = []  # list of tuples: (future, cam_key, index_in_cam_dets)
    try:
        for cam, frame in frames.items():
            current_roi = rois.get(cam)
            if current_roi is None:
                print(f"    [WARNING] ROI for '{cam}' is not defined. All detections from this camera will be processed.")

            cam_dets = []
            all_boxes = None
            all_scores = None
            # Ultralytics YOLO inference
            thr_conf = float(det_conf) if det_conf is not None else float(YOLO_CONF_THRESH)
            # Use configured runtime knobs for imgsz/device/half when available
            yolo_kwargs = {"conf": thr_conf, "verbose": False}
            try:
                # Smaller imgsz for quick checks to keep UI responsive
                if DETECTOR_IMGSZ:
                    yolo_kwargs["imgsz"] = int(min(int(DETECTOR_IMGSZ), 416 if is_quick_check else int(DETECTOR_IMGSZ)))
                else:
                    if is_quick_check:
                        yolo_kwargs["imgsz"] = 416
                if DETECTOR_DEVICE is not None: yolo_kwargs["device"] = DETECTOR_DEVICE
                if DETECTOR_HALF: yolo_kwargs["half"] = True
                if DETECTOR_IOU is not None: yolo_kwargs["iou"] = float(DETECTOR_IOU)
            except Exception:
                pass
            input_frame = frame
            # Optional ROI crop-and-resize detection to boost small items
            if DETECTOR_DETECT_IN_ROI and current_roi is not None and len(current_roi) >= 3:
                x, y, w, h = cv2.boundingRect(current_roi)
                pad = int(max(1, DETECTOR_ROI_PAD * max(w, h)))
                x1 = max(0, x - pad)
                y1 = max(0, y - pad)
                x2 = min(frame.shape[1], x + w + pad)
                y2 = min(frame.shape[0], y + h + pad)
                rx, ry = x1, y1
                roi_crop = frame[y1:y2, x1:x2]
                yolo_res = model(roi_crop, **yolo_kwargs)
                if yolo_res and yolo_res[0].boxes and len(yolo_res[0].boxes) > 0:
                    all_boxes = yolo_res[0].boxes.xyxy.cpu().numpy()
                    all_scores = yolo_res[0].boxes.conf.cpu().numpy()
                    # Map back to full-frame coords
                    all_boxes[:, [0,2]] += rx
                    all_boxes[:, [1,3]] += ry
            else:
                yolo_res = model(input_frame, **yolo_kwargs)
                if yolo_res and yolo_res[0].boxes and len(yolo_res[0].boxes) > 0:
                    all_boxes = yolo_res[0].boxes.xyxy.cpu().numpy()
                    all_scores = yolo_res[0].boxes.conf.cpu().numpy()

            if all_boxes is not None and all_scores is not None and len(all_boxes) > 0:
                # Process top-K boxes by confidence within ROI to cap expensive embeddings
                order = np.argsort(all_scores)[::-1]
                # Cap boxes more aggressively during quick checks
                max_boxes = MAX_BOXES_PER_CAM
                if is_quick_check:
                    # In quick overlap checks we must consider at least two boxes
                    # so that overlapping pairs can be detected. Treat non-positive
                    # values ("0 = all") as a small, safe cap instead of 1.
                    try:
                        cfg_val = int(MAX_BOXES_PER_CAM)
                    except Exception:
                        cfg_val = 0
                    if cfg_val <= 0:
                        max_boxes = 6  # light cap when "all" is requested
                    else:
                        max_boxes = max(2, min(6, cfg_val))
                if isinstance(max_boxes, int) and max_boxes > 0:
                    order = order[:max_boxes]
                for i in order:
                    x1, y1, x2, y2 = map(int, all_boxes[i])
                    box_coords = (x1, y1, x2, y2)
                    if (x2 - x1) * (y2 - y1) >= MIN_AREA_PIX and is_box_overlapping_roi(box_coords, current_roi):
                        crop = frame[y1:y2, x1:x2]
                        center = ((x1 + x2) / 2, (y1 + y2) / 2)
                        # No hint computation; rely on strict classification only
                        if is_quick_check or crop.size == 0 or executor is None:
                            det_entry = {"center": center, "label": "Unknown", "similarity": 0.0, "box": box_coords}
                            cam_dets.append(det_entry)
                        else:
                            if total_embeds_done >= MAX_EMBEDS_PER_PASS:
                                det_entry = {"center": center, "label": "Unknown", "similarity": 0.0, "box": box_coords}
                                cam_dets.append(det_entry)
                            else:
                                # Schedule classification in background and continue to next camera
                                fut = executor.submit(_classify_crop, crop)
                                idx_in_cam = len(cam_dets)
                                pending.append((fut, cam, idx_in_cam))
                                cam_dets.append({"center": center, "label": "Unknown", "similarity": 0.0, "box": box_coords, "pending": True})
                                total_embeds_done += 1
            per_cam_meta[cam] = cam_dets

            # Debug overlay and disk writes are skipped during quick checks for speed
            if not is_quick_check:
                debug_frame = frame.copy()
                for det in cam_dets:
                    label, center = det.get("label", "Unknown"), det.get("center", (0, 0))
                    sim = det.get("similarity", 0.0)
                    shown = f"{label} ({sim:.2f})" if label != "Unknown" else label
                    color = (0, 255, 255)  # Yellow for pre-confirmed detections
                    (tw, th), _ = cv2.getTextSize(shown, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, FONT_THICKNESS)
                    cx, cy = int(center[0]), int(center[1]); x, y = cx - tw // 2, cy + th // 2
                    cv2.rectangle(debug_frame, (x - 6, y - th - 6), (x + tw + 6, y + 6), (0, 0, 0), -1)
                    cv2.putText(debug_frame, shown, (x, y), cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, (255, 255, 255), FONT_THICKNESS, cv2.LINE_AA)
                    cv2.circle(debug_frame, (cx, cy), 5, color, -1, lineType=cv2.LINE_AA)

                # Throttle debug writes to reduce disk I/O
                if isinstance(DEBUG_SAVE_EVERY_N, int) and DEBUG_SAVE_EVERY_N > 0:
                    save_path = os.path.join(DEBUG_SAVE_PATH, f"{cam}.jpg")
                    if _DEBUG_SAVE_COUNTER % DEBUG_SAVE_EVERY_N == 0:
                        cv2.imwrite(save_path, debug_frame)
        # Resolve any pending classifications
        if pending:
            for fut, cam_key, idx in pending:
                try:
                    res = fut.result(timeout=None)
                except Exception:
                    res = {"label": "Unknown", "score": 0.0}
                lbl = str(res.get('label', 'Unknown'))
                sim = float(res.get('score', 0.0))
                try:
                    per_cam_meta[cam_key][idx]["label"] = lbl
                    per_cam_meta[cam_key][idx]["similarity"] = sim
                    if "pending" in per_cam_meta[cam_key][idx]:
                        per_cam_meta[cam_key][idx]["pending"] = False
                except Exception:
                    pass
    finally:
        if executor is not None:
            executor.shutdown(wait=False)

    # Increment once per full detection pass (across cams)
    _DEBUG_SAVE_COUNTER += 1
    return per_cam_meta

def analyze_scene_hybrid(frames, model, faiss_index, labels_list, calib_data, rois):
    per_cam_meta = _perform_2d_detection_and_recognition(frames, model, None, None, rois, is_quick_check=False)
    clusters, contribs, points_3d = triangulate_and_cluster(per_cam_meta, calib_data)

    final_confirmed_objects = []
    confirmed_detections_map = {}
    rearrange_needed = False

    if clusters and points_3d is not None:
        cluster_info = [{'id': i, 'centroid': np.mean(points_3d[cl_indices], axis=0)} for i, cl_indices in enumerate(clusters)]
        
        adj = {i: [] for i in range(len(clusters))}
        for i in range(len(cluster_info)):
            for j in range(i + 1, len(cluster_info)):
                ci = cluster_info[i]
                cj = cluster_info[j]
                if np.linalg.norm(ci['centroid'] - cj['centroid']) < CLUSTER_DIST: # type: ignore
                    adj[ci['id']].append(cj['id'])
                    adj[cj['id']].append(ci['id'])

        visited = set()
        for i in range(len(clusters)):
            if i in visited:
                continue
            
            component_ids = set()
            q = [i]
            visited.add(i)
            
            head = 0
            while head < len(q):
                cluster_id = q[head]; head += 1
                component_ids.add(cluster_id)
                for neighbor_id in adj[cluster_id]:
                    if neighbor_id not in visited:
                        visited.add(neighbor_id)
                        q.append(neighbor_id)
            
            all_2d_detections_in_component = {
                (cam, det_idx)
                for cid in component_ids
                for p3d_idx in clusters[cid]
                for cam, det_idx in contribs[p3d_idx].items()
            }
            
            votes = Counter()
            all_labels_in_component = {per_cam_meta[c][d_idx].get('label', 'Unknown') for c, d_idx in all_2d_detections_in_component}
            cams_per_label = {label: set() for label in all_labels_in_component}

            for cam, det_idx in all_2d_detections_in_component:
                det = per_cam_meta[cam][det_idx]
                label = det.get('label', 'Unknown')
                if label != "Unknown":
                    votes[label] += 1
                    cams_per_label[label].add(cam)

            final_label = "Unknown"
            if votes:
                # A label is strong if seen by >= FUSION_MIN_CAMS_FOR_ACCEPT distinct cameras
                strong_candidates = {label for label, cam_set in cams_per_label.items() if len(cam_set) >= int(FUSION_MIN_CAMS_FOR_ACCEPT)}

                if len(strong_candidates) == 1:
                    final_label = list(strong_candidates)[0]
                elif len(strong_candidates) > 1:
                    # Break ties by vote count only (size prior removed)
                    final_label = max(strong_candidates, key=lambda label: votes[label])

            # Per-component single-camera fallback: if only one camera within
            # this component has a confident non-Unknown label and others are
            # Unknown (no conflicts), accept that label for this object.
            if final_label == "Unknown":
                try:
                    threshold = float(FAISS_SIMILARITY_THRESHOLD)
                    candidates = []  # (label, cam, det_idx, sim)
                    labels_present = set()
                    for cam, det_idx in all_2d_detections_in_component:
                        det = per_cam_meta[cam][det_idx]
                        lbl = str(det.get('label') or 'Unknown')
                        sim = float(det.get('similarity', 0.0))
                        if lbl != 'Unknown' and sim >= threshold:
                            candidates.append((lbl, cam, det_idx, sim))
                            labels_present.add(lbl)
                    if len(labels_present) == 1 and len(candidates) >= 1:
                        # Choose the highest-sim entry for this object
                        chosen_lbl, chosen_cam, chosen_idx, _ = max(candidates, key=lambda t: t[3])
                        final_label = chosen_lbl
                        component_points = np.array([points_3d[p3d_idx] for cid in component_ids for p3d_idx in clusters[cid]])  # type: ignore
                        representative_3d_pos = np.mean(component_points, axis=0)
                        final_confirmed_objects.append({
                            "label": final_label,
                            "position_3d": representative_3d_pos,
                            "contributing_2d": {(chosen_cam, chosen_idx)},
                        })
                        confirmed_detections_map[(chosen_cam, chosen_idx)] = final_label
                        # Skip the generic append below since we already appended
                        continue
                except Exception:
                    pass

            # Hint-based agreement disabled per request

            if final_label != "Unknown":
                component_points = np.array([points_3d[p3d_idx] for cid in component_ids for p3d_idx in clusters[cid]]) # type: ignore
                representative_3d_pos = np.mean(component_points, axis=0)
                # Size prior removed: do not gate by estimated height

                final_confirmed_objects.append({
                    "label": final_label,
                    "position_3d": representative_3d_pos,
                    "contributing_2d": all_2d_detections_in_component
                })
                for cam, det_idx in all_2d_detections_in_component:
                    confirmed_detections_map[(cam, det_idx)] = final_label

    if not final_confirmed_objects:
        # Fallback: if triangulation produced no confirmed objects but at least two cameras
        # agree on the same label anywhere in the scene, treat that label as confirmed
        # for display/DB purposes. This satisfies the requirement "at least two cameras
        # identify the product" even when geometry pairing fails.
        try:
            threshold = float(FAISS_SIMILARITY_THRESHOLD)
            def _norm_label(s: str) -> str:
                return (s or "").strip().lower()
            by_cam_labels = {}
            for cam, dets in per_cam_meta.items():
                # Only count non-Unknown labels that meet similarity threshold
                seen = {
                    _norm_label(d.get('label') or '')
                    for d in dets
                    if d.get('label') and d.get('label') != 'Unknown' and float(d.get('similarity', 0.0)) >= threshold
                }
                by_cam_labels[cam] = seen
            # Count cameras per label
            cam_count = {}
            for cam, labels in by_cam_labels.items():
                for lbl in labels:
                    cam_count[lbl] = cam_count.get(lbl, 0) + 1
            consensus = {lbl for lbl, cnt in cam_count.items() if cnt >= int(FUSION_MIN_CAMS_FOR_ACCEPT)}
            if consensus:
                # Map normalized label back to a representative original label string
                def _orig(lbl_norm: str) -> str:
                    for cam, dets in per_cam_meta.items():
                        for d in dets:
                            if _norm_label(d.get('label') or '') == lbl_norm:
                                return str(d.get('label'))
                    return lbl_norm
                for lbl_norm in consensus:
                    final_confirmed_objects.append({
                        "label": _orig(lbl_norm),
                        "position_3d": None,
                        "contributing_2d": set(),
                    })
        except Exception:
            pass

    # Single-camera high-accuracy augmentation (label-unique acceptance):
    # Accept any ≥ threshold detection whose label appears on exactly one camera.
    # This lets a unique label like Sprite(0.88) be accepted even if another camera
    # also has a different high-confidence product (e.g., Pepsi).
    try:
        threshold = float(FAISS_SIMILARITY_THRESHOLD)
        # Collect candidates across cameras keyed by label
        by_label = {}
        for cam, dets in per_cam_meta.items():
            for i, d in enumerate(dets):
                lbl = str(d.get('label') or 'Unknown')
                sim = float(d.get('similarity', 0.0))
                if lbl != 'Unknown' and sim >= threshold:
                    by_label.setdefault(lbl, []).append((cam, i, sim))
        # Accept unique labels (seen on exactly one camera)
        for lbl, entries in by_label.items():
            if len(entries) == 1:
                cam, idx, sim = entries[0]
                if (cam, idx) not in confirmed_detections_map:
                    final_confirmed_objects.append({
                        'label': lbl,
                        'position_3d': None,
                        'contributing_2d': {(cam, idx)},
                        'similarity': sim
                    })
                    confirmed_detections_map[(cam, idx)] = lbl
                    print(f"    [INFO] Accepting unique high-accuracy single-camera label '{lbl}' from {cam} (sim={sim:.2f}).")
    except Exception:
        pass

    if not final_confirmed_objects:
        raw_counts = {cam: len(dets) for cam, dets in per_cam_meta.items()}
        if not any(raw_counts.values()):
            return DEFAULT_VIEW_CAM_KEY, [], [], False # No detections anywhere, return default empty view
        best_cam = max(raw_counts, key=raw_counts.get)
        print(f"    [INFO] No 3D-confirmed objects. Defaulting to best raw view: '{best_cam}'")
    else:
        # Priority A: If any single-camera accepted objects exist, prefer the camera
        # that owns the most of them (ties broken by total detections).
        single_cam_counts = Counter()
        single_cam_max_sim = {}
        for obj in final_confirmed_objects:
            contrib = obj.get("contributing_2d", set())
            if isinstance(contrib, set) and len(contrib) == 1:
                only_cam = next(iter(contrib))[0]
                # Heuristic: treat objects without 3D position as single-cam accepts
                if obj.get("position_3d") is None:
                    single_cam_counts[only_cam] += 1
                    simv = float(obj.get('similarity', 0.0))
                    prev = single_cam_max_sim.get(only_cam, 0.0)
                    if simv > prev:
                        single_cam_max_sim[only_cam] = simv

        best_cam = None
        if single_cam_counts:
            max_sc = max(single_cam_counts.values())
            sc_top = [cam for cam, cnt in single_cam_counts.items() if cnt == max_sc]
            if len(sc_top) == 1:
                best_cam = sc_top[0]
            else:
                # Tie-breaker: pick camera with highest max accepted similarity
                best_cam = max(sc_top, key=lambda cam: (single_cam_max_sim.get(cam, 0.0), len(per_cam_meta.get(cam, []))))

        # Priority B: General confirmed-views count (covers triangulated/consensus cases)
        if best_cam is None:
            confirmed_views_count = Counter()
            for obj in final_confirmed_objects:
                cams_seeing_object = {cam for cam, _ in obj["contributing_2d"]}
                confirmed_views_count.update(cams_seeing_object)

            if not confirmed_views_count:
                best_cam = max({cam: len(dets) for cam, dets in per_cam_meta.items()}, key=lambda c: len(per_cam_meta[c])) # type: ignore
            else:
                max_confirmed_count = confirmed_views_count.most_common(1)[0][1]
                top_cams = [cam for cam, count in confirmed_views_count.items() if count == max_confirmed_count]
                if len(top_cams) == 1:
                    best_cam = top_cams[0]
                else:
                    best_cam = max(top_cams, key=lambda cam: len(per_cam_meta.get(cam, [])))

            print(f"    [INFO] Confirmed objects found. Best view is '{best_cam}' with {confirmed_views_count.get(best_cam, 0)} confirmed items.")

    # After deciding best_cam, compute if rearrangement is advisable
    try:
        raw_counts_all = {cam: len(dets) for cam, dets in per_cam_meta.items()}
        best_raw = int(raw_counts_all.get(best_cam, 0))
        others = [cnt for cam, cnt in raw_counts_all.items() if cam != best_cam]
        other_max = max(others) if others else best_raw
        rearrange_needed = best_raw < other_max
    except Exception:
        rearrange_needed = False

    final_detections_for_best_view = []
    # Track confirmed labels still not visible in the chosen view
    from collections import Counter as _Ctr
    pending_confirmed = _Ctr([obj['label'] for obj in final_confirmed_objects])

    roi_for_best = rois.get(best_cam)
    for i, det in enumerate(per_cam_meta.get(best_cam, [])):
        # Final ROI gate: skip anything outside the ROI for the chosen view
        try:
            if roi_for_best is not None and 'box' in det and not is_box_overlapping_roi(tuple(det['box']), roi_for_best):
                continue
        except Exception:
            pass
        lookup_key = (best_cam, i)
        if lookup_key in confirmed_detections_map:
            det['label'] = confirmed_detections_map[lookup_key]
            det['confirmed'] = True
            if pending_confirmed.get(det['label']):
                pending_confirmed[det['label']] -= 1
        else:
            # If detector already predicted a confirmed label, keep it and mark confirmed
            lbl_now = str(det.get('label') or '')
            if lbl_now and lbl_now != 'Unknown' and any(lbl_now == obj.get('label') for obj in final_confirmed_objects):
                det['confirmed'] = True
                if pending_confirmed.get(lbl_now):
                    pending_confirmed[lbl_now] -= 1
            else:
                # Temporarily Unknown; may be filled from other cameras' confirmed labels below
                det['label'] = "Unknown"
                det['confirmed'] = False
        final_detections_for_best_view.append(det)

    # Cross-camera propagation (geometry-aware):
    # For each confirmed object with a known 3D position, project into the
    # best view and assign its label to the nearest Unknown detection.
    try:
        Ks, Dists, Rs, Ts = calib_data
        def _proj(cam_key: str, X: np.ndarray) -> Tuple[int, int]:
            Xh = np.hstack([X.reshape(3), [1.0]])
            P = (Ks[cam_key] @ np.hstack([Rs[cam_key], Ts[cam_key]])).astype(np.float64)
            xh = P @ Xh.reshape(4, 1)
            u = float(xh[0] / (xh[2] + 1e-9))
            v = float(xh[1] / (xh[2] + 1e-9))
            return int(round(u)), int(round(v))

        # Track which indices we already filled
        filled_idx = set()
        for obj in final_confirmed_objects:
            lbl = obj.get('label')
            if not lbl:
                continue
            if pending_confirmed.get(lbl, 0) <= 0:
                continue
            pos3d = obj.get('position_3d')
            if pos3d is None or not isinstance(pos3d, (list, tuple, np.ndarray)):
                continue
            try:
                ux, vy = _proj(best_cam, np.array(pos3d, dtype=np.float64).reshape(3))
            except Exception:
                continue
            # Find candidate Unknown detections containing projection
            candidates = []  # (i, d2)
            for i, d in enumerate(final_detections_for_best_view):
                if i in filled_idx:
                    continue
                if d.get('confirmed') or d.get('label') != 'Unknown':
                    continue
                cx, cy = d.get('center', (None, None))
                if cx is None or cy is None:
                    continue
                if 'box' in d and isinstance(d['box'], (list, tuple)) and len(d['box']) == 4:
                    x1, y1, x2, y2 = d['box']
                    if x1 <= ux <= x2 and y1 <= vy <= y2:
                        dx, dy = float(cx) - ux, float(cy) - vy
                        d2 = dx*dx + dy*dy
                        candidates.append((i, d2))
            # Assign only if exactly one eligible candidate
            if len(candidates) == 1:
                best_i = candidates[0][0]
                final_detections_for_best_view[best_i]['label'] = lbl
                final_detections_for_best_view[best_i]['confirmed'] = True
                filled_idx.add(best_i)
                pending_confirmed[lbl] -= 1
    except Exception:
        pass

    confirmed_object_labels = [obj['label'] for obj in final_confirmed_objects]
    return best_cam, final_detections_for_best_view, confirmed_object_labels, rearrange_needed

def main():
    try:
        print("🚀 Initializing Stable Scanner..."); os.makedirs(DEBUG_SAVE_PATH, exist_ok=True)
        
        # Use Ultralytics YOLO detector exclusively (best.pt)
        print(f"[INFO] Using Ultralytics YOLO detector: {MODEL_PATH}")
        model = YOLO(MODEL_PATH)
        # Prefer CUDA if available unless explicitly overridden
        try:
            import torch
            use_cuda = torch.cuda.is_available()
            if DETECTOR_DEVICE is None and use_cuda:
                DETECTOR_DEVICE = 'cuda'
            # Enable cudnn autotune for fixed-size inference
            if use_cuda:
                torch.backends.cudnn.benchmark = True
            # Move model and enable half if requested
            try:
                if DETECTOR_DEVICE:
                    model.to(DETECTOR_DEVICE)
            except Exception:
                pass
        except Exception:
            pass
        if not fetch_embedding_from_db():
            print("❌ FATAL: No embeddings found in the database or DB connection failed. Please add items first.")
            sys.exit(1)

        print(f"ℹ️ Detected Screen Resolution: {SCREEN_W}x{SCREEN_H}")
        Ks, Dists, Rs, Ts = load_calibration(); calib_data = (Ks, Dists, Rs, Ts)
        caps = open_cameras()
        rois = load_rois(caps)
        # Log FAISS index status for diagnostics
        try:
            idx_status = get_index_status()
            print(f"[INFO] Index status -> combo: {idx_status.get('combo')}, clip: {idx_status.get('clip')}")
        except Exception:
            pass

        # ONNX approach removed; no probing/fallback necessary
    except Exception as e:
        print(f"❌ FATAL: An error occurred during initialization: {e}")
        sys.exit(1)

    print("✅ Initialization Complete.")
    
    state = "SEARCHING"
    prev_gray_map = {k: None for k in CAM_KEYS}
    motion_hot_frames, motion_calm_frames = 0, 0
    locked_cam, locked_frame, locked_detections = DEFAULT_VIEW_CAM_KEY, None, []
    last_motion_time = time.time()
    overlap_warning = False
    last_voice_warning_ts = 0.0
    last_beep_time = 0.0
    BEEP_COOLDOWN_SEC = 1.5
    detections = None
    rearrange_needed = False
    locked_rearrange_warning = False
    print(f"▶️ System started. Initial State: {state}")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, VIDEO_W, SCREEN_H)
    cv2.moveWindow(WINDOW_NAME, 0, 0)
    analyzer = AsyncAnalyzer()
    # Clear DB once at the start of scanning session and mark cleared
    _clear_scan_db_safely()
    cleared_in_this_scan = True
    
    try:
        while True:
            frames = read_frames(caps)
            # Compute motion per camera; trigger if any camera sees motion
            pixel_change_count = 0
            for cam in CAM_KEYS:
                gray = cv2.cvtColor(frames[cam], cv2.COLOR_BGR2GRAY)
                cnt = motion_mask(prev_gray_map.get(cam), gray)
                prev_gray_map[cam] = gray
                if cnt > pixel_change_count:
                    pixel_change_count = cnt

            # Clear DB exactly once when entering scanning states
            try:
                if state in ("SEARCHING", "OVERLAP_DETECTED"):
                    if not 'cleared_in_this_scan' in locals() or not cleared_in_this_scan:
                        _clear_scan_db_safely()
                        cleared_in_this_scan = True
                else:
                    # Reset flag when leaving scanning-like states
                    if 'cleared_in_this_scan' in locals() and cleared_in_this_scan:
                        cleared_in_this_scan = False
            except Exception:
                pass
            
            if pixel_change_count > MOTION_MIN_PIXELS:
                motion_hot_frames = min(motion_hot_frames + 1, MOTION_RESET_THRESHOLD)
                motion_calm_frames = 0
                last_motion_time = time.time()
                # Clear any staged detections while motion is active (avoid stale scans)
                # Do not clear an active locked frame until we officially reset state.
                try:
                    detections = None
                    if state != "LOCKED":
                        locked_detections = []
                        locked_frame = None
                        if state == "ANALYZING":
                            state = "SEARCHING"
                            analyzer = AsyncAnalyzer()  # reset any in-flight analysis
                except Exception:
                    pass
            else:
                motion_calm_frames = min(motion_calm_frames + 1, STABLE_SCENE_WAIT_FRAMES)
                motion_hot_frames = 0

            if state == "LOCKED" and motion_hot_frames >= MOTION_RESET_THRESHOLD:
                print("🔄 Motion detected! Resetting to SEARCHING.")
                state = "SEARCHING"
                save_detected_product("[]")
                overlap_warning = False

            elif state in ("WAITING_FOR_ITEMS", "OVERLAP_DETECTED") and motion_hot_frames >= MOTION_RESET_THRESHOLD:
                print("🔄 Motion detected! Resuming scan."); state = "SEARCHING"; overlap_warning = False; motion_calm_frames = 0

            elif state == "SEARCHING" and motion_calm_frames >= STABLE_SCENE_WAIT_FRAMES and (time.time() - last_motion_time) > MOTION_COOLDOWN_SEC:
                is_overlapping_found = _check_for_overlap(frames, model, None, None, rois)
                if is_overlapping_found:
                    print("⚠️ Overlapping items detected. Please separate them.")
                    state = "OVERLAP_DETECTED"
                    overlap_warning = True
                    last_voice_warning_ts = voice_warn_separation(last_voice_warning_ts)
                    motion_calm_frames = 0
                    detections = None
                    continue
                else:
                    # Only announce and transition if we actually start a new analysis run
                    if analyzer.maybe_start(frames, model, calib_data, rois):
                        print("Scene is stable. Starting async analysis...")
                        overlap_warning = False
                        state = "ANALYZING"
                        motion_calm_frames = 0
            elif state == "OVERLAP_DETECTED" and motion_calm_frames >= STABLE_SCENE_WAIT_FRAMES:
                print("... re-checking for overlap resolution")
                if not _check_for_overlap(frames, model, None, None, rois):
                    print("✅ Overlap resolved. Resuming scan.")
                    state = "SEARCHING"; overlap_warning = False
                else:
                    last_voice_warning_ts = voice_warn_separation(last_voice_warning_ts)
                motion_calm_frames = 0

            # Poll async analysis result (non-blocking)
            if state == "ANALYZING":
                res_now = analyzer.pop_result()
                if res_now is not None:
                    try:
                        best_cam, detections, confirmed_labels_for_db, rearrange_needed = res_now
                    except Exception:
                        best_cam, detections, confirmed_labels_for_db = res_now
                        rearrange_needed = False
                    # Move back to SEARCHING so the normal locking logic can run
                    state = "SEARCHING"
                else:
                    pass
            elif state == "SEARCHING":
                res_now = analyzer.pop_result()
                if res_now is not None:
                    try:
                        best_cam, detections, confirmed_labels_for_db, rearrange_needed = res_now
                    except Exception:
                        best_cam, detections, confirmed_labels_for_db = res_now
                        rearrange_needed = False
            if state == "SEARCHING" and 'detections' in locals() and detections is not None:
                if detections:
                    locked_cam, locked_frame, locked_detections = best_cam, frames[best_cam].copy(), detections
                    state = "LOCKED"
                    print(f"✨ Best view is '{locked_cam}'. Locking state.")
                    
                    locked_rearrange_warning = bool(rearrange_needed)
                    if locked_rearrange_warning:
                        last_voice_warning_ts = voice_warn_separation(last_voice_warning_ts, "Please rearrange the product.")
                    
                    # Decide what to send to DB based on save mode
                    try:
                        if SAVE_MODE == 'visible':
                            visible_labels = []
                            for d in locked_detections:
                                lbl = str(d.get('label') or 'Unknown')
                                if not SAVE_INCLUDE_UNKNOWN and lbl == 'Unknown':
                                    continue
                                visible_labels.append(lbl)
                            _async_save_detected_counts(Counter(visible_labels))
                        else:
                            if confirmed_labels_for_db:
                                confirmed_labels_in_view = [d['label'] for d in locked_detections if d.get('confirmed', False) and d.get('label') != 'Unknown']
                                _async_save_detected_counts(Counter(confirmed_labels_in_view))
                            else:
                                _async_save_detected_counts({})
                    except Exception:
                        _async_save_detected_counts({})
                else:
                    print("⚠️ No objects detected in any view. Waiting for items.")
                    state = "WAITING_FOR_ITEMS"
                    motion_calm_frames = 0
                detections = None

            unknown_present_in_locked_view = False
            if state == "LOCKED" and locked_frame is not None:
                unknown_present_in_locked_view = any(d.get('label') == 'Unknown' for d in locked_detections)
                if unknown_present_in_locked_view:
                    if (time.time() - last_beep_time) > BEEP_COOLDOWN_SEC:
                        beep_unknown()
                        last_beep_time = time.time()
                
                display_image = locked_frame.copy()
                if ROTATE_DISPLAY_90_DEGREES:
                    display_image = cv2.rotate(display_image, cv2.ROTATE_90_CLOCKWISE)
                
                # Pass a copy of detections to avoid modifying the original locked state
                display_detections = [d.copy() for d in locked_detections]
                draw_view(display_image, state, detections=display_detections, roi_poly=rois.get(locked_cam), unknown_in_view=unknown_present_in_locked_view, show_rearrange_warning=locked_rearrange_warning)
            else:
                # If we thought we were locked but frame was cleared, recover gracefully.
                if state == "LOCKED" and locked_frame is None:
                    state = "SEARCHING"
                is_overlapping_found = (state == "OVERLAP_DETECTED")
                
                display_image = frames.get(DEFAULT_VIEW_CAM_KEY, frames[CAM_KEYS[1]]).copy()
                if ROTATE_DISPLAY_90_DEGREES:
                    display_image = cv2.rotate(display_image, cv2.ROTATE_90_CLOCKWISE)

                # In non-locked states, we don't draw detection boxes, only status text.
                # The rotation of the ROI is handled inside draw_view.
                draw_view(display_image, state, detections=None, roi_poly=rois.get(DEFAULT_VIEW_CAM_KEY), show_overlap_warning=is_overlapping_found)
            
            panel = compose_panel(display_image); cv2.imshow(WINDOW_NAME, panel)
            
            if cv2.waitKey(1) & 0xFF in (27, ord('q')): break
                
    finally:
        print("🛑 Shutting down..."); [cap.release() for cap in caps.values()]; cv2.destroyAllWindows()

if __name__ == "__main__":
    # Enforce config policy for packaged executable
    try:
        _ = resolve_config_path()
    except RuntimeError as e:
        print(f"FATAL: {e}")
        sys.exit(1)

    _load_perf_config()
    _async_warmup_models_and_index()
    try:
        stats = get_index_status()
        print(f"[INFO] FAISS index status: combo={stats.get('combo')} clip={stats.get('clip')}")
    except Exception:
        pass
    main()



 
