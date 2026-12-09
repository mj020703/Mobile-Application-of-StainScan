import sys
import functools
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
# Ensure immediate flush for real-time terminal and log monitoring
print = functools.partial(print, flush=True)
import base64
from io import BytesIO
import json
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["TF_NUM_INTRAOP_THREADS"] = "1"
os.environ["TF_NUM_INTEROP_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
from datetime import datetime
import traceback
from PIL import Image, ImageOps, UnidentifiedImageError
from flask import Flask, request, jsonify
from flask_cors import CORS
from pymongo import MongoClient
from pymongo.errors import (
    PyMongoError,
    AutoReconnect,
    ServerSelectionTimeoutError,
    NetworkTimeout,
    ConnectionFailure
)
import certifi
import numpy as np
import threading
import gc

INFERENCE_LOCK = threading.Lock()

CV2_AVAILABLE = False
try:
    import cv2
    CV2_AVAILABLE = True
except Exception as cv_err:
    print(f"Warning: OpenCV (cv2) could not be loaded: {cv_err}")
    cv2 = None

IMAGE_SIZE           = (224, 224)                 # Exact match with MobileNetV2 input shape
MODEL_PATH           = "stainscan_model_v4_2_improved.keras"  # Primary retrained model file
CONFIDENCE_THRESHOLD = 0.70                       # 70% confidence threshold for Out-of-Distribution guardrail (accommodates mobile angles/lighting)
LOADED_MODEL_FILE    = None
LAST_MODEL_ERROR     = None

# Initialize face detectors (YuNet ONNX and Haar Cascade fallback)
FACE_DETECTOR_YN = None
try:
    yunet_candidates = [
        "face_detection_yunet.onnx",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_detection_yunet.onnx")
    ]
    if cv2 is not None and hasattr(cv2, "FaceDetectorYN_create"):
        for y_path in yunet_candidates:
            if os.path.exists(y_path):
                FACE_DETECTOR_YN = cv2.FaceDetectorYN_create(
                    model=y_path,
                    config="",
                    input_size=(320, 320),
                    score_threshold=0.78,
                    nms_threshold=0.3,
                    top_k=5000
                )
                print(f"YuNet deep neural face detector loaded successfully from '{y_path}'.")
                break
except Exception as yunet_init_err:
    print(f"Warning: YuNet face detector initialization: {yunet_init_err}")
    FACE_DETECTOR_YN = None

FACE_CASCADE = None
try:
    cascade_filename = "haarcascade_frontalface_default.xml"
    search_dirs = [
        os.path.dirname(os.path.abspath(__file__)),
        getattr(getattr(cv2, "data", None), "haarcascades", "") if cv2 is not None else "",
        "."
    ]
    if cv2 is not None and hasattr(cv2, "CascadeClassifier"):
        for s_dir in search_dirs:
            if s_dir:
                candidate = os.path.join(s_dir, cascade_filename)
                if os.path.exists(candidate):
                    clf = cv2.CascadeClassifier(candidate)
                    if not clf.empty():
                        FACE_CASCADE = clf
                        print(f"Haar cascade face detector loaded successfully from '{candidate}'.")
                        break
        if FACE_CASCADE is None:
            clf = cv2.CascadeClassifier(cascade_filename)
            if not clf.empty():
                FACE_CASCADE = clf
except Exception as face_init_err:
    print(f"Warning: Haar cascade face detector initialization: {face_init_err}")
    FACE_CASCADE = None

CLASS_MAPPING_RAW = {
    0: "ballpen ink_cotton",
    1: "Cooking Oil_cotton",
    2: "Mud_cotton"
}

CLASS_MAPPING_DISPLAY = {
    0: "Black Ballpen Ink",
    1: "Used Cooking Oil",
    2: "Mud"
}

# TensorFlow & Keras are lazy-loaded on-demand during /predict to guarantee instant boot (<1s)
# and keep idle server memory under 45MB on Render's 512MB RAM free tier.
HAS_TF = True
tf = None
keras = None
preprocess_input = None
CUSTOM_MODEL_OBJECTS = {}



# Initialize Flask App
app = Flask(__name__, static_folder='.', static_url_path='')

# Configure CORS to allow cross-origin requests from any origin (*) across all API routes (/*)
CORS(
    app,
    resources={
        r"/*": {
            "origins": "*",
            "methods": ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
            "allow_headers": ["Content-Type", "Authorization", "X-Requested-With", "Accept"],
            "expose_headers": ["Content-Type", "Authorization"],
            "max_age": 86400
        }
    }
)

@app.before_request
def handle_preflight_and_log():
    # Handle CORS preflight requests
    if request.method == "OPTIONS":
        response = app.make_default_options_response()
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, PATCH, DELETE, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, X-Requested-With, Accept"
        return response

    path = request.path
    # Ignore noisy static asset requests (css, js, images, favicon)
    if any(path.endswith(ext) for ext in [".css", ".js", ".png", ".jpg", ".ico", ".svg", ".woff", ".woff2"]) and not path.startswith("/api/"):
        return

    # Extract client IP and device information
    client_ip = request.headers.get("X-Forwarded-For", request.remote_addr or "127.0.0.1")
    if "," in client_ip:
        client_ip = client_ip.split(",")[0].strip()

    user_agent = request.headers.get("User-Agent", "Unknown Device")
    origin = request.headers.get("Origin") or request.headers.get("Referer") or "Direct Request"

    # Log incoming mobile API endpoints with high visibility
    if path.startswith("/api/") or path == "/predict" or path == "/health":
        payload_summary = ""
        if request.is_json:
            try:
                data = request.get_json(silent=True) or {}
                sanitized = {}
                for k, v in data.items():
                    if k in ["image", "photo", "file"] and isinstance(v, str) and len(v) > 80:
                        sanitized[k] = f"<Base64 Image Data: {len(v):,} characters>"
                    elif k in ["password"]:
                        sanitized[k] = "••••••••"
                    else:
                        sanitized[k] = v
                payload_summary = json.dumps(sanitized)
            except Exception:
                payload_summary = "<unparseable json payload>"
        elif request.args:
            payload_summary = f"Query: {dict(request.args)}"

        print(f"\n{'='*75}")
        print(f"[INCOMING MOBILE / API REQUEST] {request.method} {path}")
        print(f"   * Client IP : {client_ip}")
        print(f"   * Origin    : {origin}")
        print(f"   * User-Agent: {user_agent[:90]}")
        if payload_summary:
            print(f"   * Payload   : {payload_summary}")
        print(f"{'='*75}\n")

@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, PATCH, DELETE, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, X-Requested-With, Accept"
    return response

@app.route("/")
def index():
    return app.send_static_file('index.html')

@app.route("/admin")
@app.route("/admin.html")
def admin_page():
    return app.send_static_file('admin.html')

# --- Dynamic Fabric-Specific Stain Recommendations Database ---
RECOMMENDATION_DATABASE = {
    "ballpen ink": {
        "white": {
            "stain": "Black Ballpen Ink",
            "fabric_color": "White Cotton",
            "materials": ["Paper Towels / Clean Cloth", "70% Isopropyl Alcohol", "Cotton Swab", "Liquid Laundry Detergent", "Oxygen Bleach"],
            "steps": [
                "Place a paper towel or clean cloth underneath the stained area.",
                "Dab 70% Isopropyl Alcohol onto a cotton swab and blot gently from the outer edges inward.",
                "Apply liquid laundry detergent directly to the stain and let sit for 5-10 minutes.",
                "Rinse thoroughly with cold water, then machine wash in warm water with oxygen bleach."
            ],
            "caution": "Do not use chlorine bleach directly on ink spots, as it can fix the pigment into cotton fibers."
        },
        "grey": {
            "stain": "Black Ballpen Ink",
            "fabric_color": "Grey Cotton",
            "materials": ["Paper Towels", "70% Isopropyl Alcohol", "Clean Cloth", "Color-Safe Liquid Detergent"],
            "steps": [
                "Turn garment inside out and place paper towel under the front.",
                "Dab 70% Isopropyl Alcohol on a cloth and gently blot the reverse side to push ink out.",
                "Apply color-safe liquid detergent directly to the spot.",
                "Rinse with cool water and wash on a cool cycle with color-safe detergent."
            ],
            "caution": "Do not use acetone or chlorine bleach on grey fabric, as it will strip the dye."
        }
    },
    "cooking oil": {
        "white": {
            "stain": "Used Cooking Oil",
            "fabric_color": "White Cotton",
            "materials": ["Baking Soda / Cornstarch", "Concentrated Liquid Dish Soap", "Hot Water", "Clean Brush / Cloth"],
            "steps": [
                "Sprinkle baking soda or cornstarch on fresh oil for 10-15 minutes to absorb surface lipid, then brush away.",
                "Apply concentrated liquid dish soap directly onto the stain.",
                "Gently work soap into fibers and let sit for 15 minutes.",
                "Rinse with hot water, then wash in warm water."
            ],
            "caution": "Ensure stain is fully removed before machine drying; heat permanently sets oil."
        },
        "grey": {
            "stain": "Used Cooking Oil",
            "fabric_color": "Grey Cotton",
            "materials": ["Mild Liquid Dish Soap", "Soft-Bristled Brush / Clean Cloth", "Lukewarm Water", "Color-Safe Detergent"],
            "steps": [
                "Dab mild liquid dish soap directly onto the grease spot.",
                "Softly work soap into the fabric using a soft-bristled brush or clean cloth.",
                "Let sit for 10-15 minutes to break down grease.",
                "Rinse with lukewarm water and wash in a standard warm cycle with color-safe detergent."
            ],
            "caution": "Avoid aggressive scrubbing to prevent color fading or fuzzing on grey cotton."
        }
    },
    "mud": {
        "white": {
            "stain": "Mud",
            "fabric_color": "White Cotton",
            "materials": ["Dull Knife or Brush", "Oxygen Bleach", "Warm Water", "Liquid Laundry Detergent"],
            "steps": [
                "Allow mud to dry completely (never clean wet mud).",
                "Gently scrape off hardened top crust with a dull knife or brush.",
                "Pre-soak in warm water with oxygen bleach for 30 minutes.",
                "Apply liquid detergent directly to remaining marks and machine wash warm."
            ],
            "caution": "Washing wet mud forces fine clay deep into fabric weave."
        },
        "grey": {
            "stain": "Mud",
            "fabric_color": "Grey Cotton",
            "materials": ["Soft-Bristle Brush", "Color-Safe Liquid Detergent", "Cool Water"],
            "steps": [
                "Allow mud to dry completely.",
                "Gently brush off dry surface crust using a soft-bristle brush.",
                "Pre-soak in cool water mixed with color-safe liquid detergent for 20-30 minutes.",
                "Lightly rub remaining marks with liquid detergent and wash on a cool cycle."
            ],
            "caution": "Use cool water pre-soaks to prevent fine soil particles from setting into colored fabric."
        }
    }
}

def normalize_fabric_illumination(img_rgb: np.ndarray, fabric_color: str = "White Cotton") -> np.ndarray:
    """
    White-Patch Retinex / Fabric-Referenced Color Normalization:
    Corrects color cast caused by warm indoor lighting (e.g. 2700K-3000K incandescent/warm LEDs)
    or cool blue daylight using the unsoiled cotton fabric highlights as an achromatic reference.
    Also provides illumination intensity normalization for dim/shadow environments.
    Prevents chromatic bias from artificially triggering or suppressing stain signatures.
    """
    try:
        arr_f = img_rgb.astype(np.float32)
        h, w = arr_f.shape[:2]
        ch, cw = max(5, h // 5), max(5, w // 5)
        center_crop = arr_f[ch:h-ch, cw:w-cw]

        r_p92 = float(np.percentile(center_crop[:, :, 0], 92))
        g_p92 = float(np.percentile(center_crop[:, :, 1], 92))
        b_p92 = float(np.percentile(center_crop[:, :, 2], 92))

        max_chan = max(r_p92, g_p92, b_p92)
        if max_chan < 30.0:
            return img_rgb  # Image is extremely dark, skip adjustment

        # Check for chromatic bias (warm indoor lighting or cool daylight)
        is_warm_bias = (r_p92 > (b_p92 + 12.0)) or (g_p92 > (b_p92 + 10.0))
        is_cool_bias = (b_p92 > (r_p92 + 15.0))

        norm = arr_f.copy()
        if is_warm_bias or is_cool_bias:
            target_val = min(245.0, max_chan)
            scale_r = float(np.clip(target_val / max(1.0, r_p92), 0.50, 2.20))
            scale_g = float(np.clip(target_val / max(1.0, g_p92), 0.50, 2.20))
            scale_b = float(np.clip(target_val / max(1.0, b_p92), 0.50, 2.20))

            norm[:, :, 0] = np.clip(arr_f[:, :, 0] * scale_r, 0, 255)
            norm[:, :, 1] = np.clip(arr_f[:, :, 1] * scale_g, 0, 255)
            norm[:, :, 2] = np.clip(arr_f[:, :, 2] * scale_b, 0, 255)

        # Illumination Intensity Normalization:
        # For underexposed / dim lighting / heavy shadow images (P90 < 170),
        # gently boost dynamic range so physical opacity & contrast thresholds function reliably.
        gray = 0.299 * norm[:, :, 0] + 0.587 * norm[:, :, 1] + 0.114 * norm[:, :, 2]
        p90_norm = float(np.percentile(gray, 90))
        if 25.0 < p90_norm < 170.0:
            lum_scale = min(2.5, 195.0 / p90_norm)
            norm = norm * lum_scale

        return np.clip(norm, 0, 255).astype(np.uint8)
    except Exception:
        return img_rgb

def detect_fabric_color_from_image(pil_image: Image.Image, cnn_fab_idx: int = None, cnn_fab_conf: float = 0.0) -> str:
    """
    Table-Invariant Garment Substrate Fabric Detection (White Cotton vs Heather Grey Cotton):
    Segments out external background/table surfaces (gray < 115) and evaluates unstained
    garment substrate luminance (g_p80, crop_fab_p50) and heather weave texture.
    Prevents external surfaces (dark desks, table grain) and large dark stains from biasing fabric detection.
    """
    try:
        im = ImageOps.exif_transpose(pil_image).convert("RGB")
        arr = np.array(im)
        h, w, _ = arr.shape
        
        if CV2_AVAILABLE and cv2 is not None:
            gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            lap_full = cv2.Laplacian(gray, cv2.CV_64F)
        else:
            gray = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]).astype(np.uint8)
            lap_full = np.zeros_like(gray, dtype=float)

        # 1. Garment segmentation: isolate fabric substrate from dark table (< 115)
        garment_mask = (gray >= 115)
        if np.sum(garment_mask) < 200:
            garment_mask = np.ones_like(gray, dtype=bool)

        garment_gray = gray[garment_mask]
        g_p80 = float(np.percentile(garment_gray, 80))
        g_p50 = float(np.percentile(garment_gray, 50))

        # 2. Viewfinder center crop
        c_size = min(h, w)
        cy, cx = h // 2, w // 2
        hs = c_size // 2
        crop_gray = gray[cy - hs : cy + hs, cx - hs : cx + hs]
        crop_p60 = float(np.percentile(crop_gray, 60))
        crop_p98 = float(np.percentile(crop_gray, 98))
        fab_mask = (crop_gray >= crop_p60) & (crop_gray <= crop_p98)
        if np.sum(fab_mask) < 50:
            fab_mask = (crop_gray >= crop_p60)
        crop_fab_p50 = float(np.median(crop_gray[fab_mask])) if np.sum(fab_mask) > 0 else 180.0

        # 3. Substrate Decision:
        # Neutral grey cotton under bright overhead light can reach g_p80=189-190 while keeping g_p50 <= 175
        # and low achromatic channel spread (excludes warm/cool-tinted White Cotton like live_user_scan_7)
        garment_rgb = arr[garment_mask].astype(float)
        garment_rgb_diff = float(np.mean(np.max(garment_rgb, axis=1) - np.min(garment_rgb, axis=1)))
        if cnn_fab_idx == 1 and cnn_fab_conf >= 70.0 and g_p50 <= 175.0 and g_p80 <= 190.0 and crop_fab_p50 <= 187.0 and garment_rgb_diff < 18.0:
            return "Grey Cotton"

        # Solid white cotton highlight luminance is >= 189.0 (191.0 - 255.0 across all physical user garments)
        # Heather grey cotton has highlight luminance <= 186.0 (143.0 - 186.0)
        if g_p80 >= 189.0 or crop_fab_p50 >= 189.0:
            return "White Cotton"

        # If CNN fabric head is confident Grey Cotton on mid-tone fabric
        if cnn_fab_idx == 1 and cnn_fab_conf >= 70.0 and g_p80 <= 187.0:
            return "Grey Cotton"

        # CNN White Cotton head agreement
        if cnn_fab_idx == 0 and cnn_fab_conf >= 70.0:
            return "White Cotton"

        return "Grey Cotton" if g_p80 <= 187.0 else "White Cotton"
    except Exception as e:
        print(f"[Fabric Detection] Warning in substrate check: {e}")
        return "White Cotton"

def evaluate_fabric_and_stain_plausibility(pil_image: Image.Image) -> dict:
    """
    Out-of-Distribution (OOD) Scene & Clean-Fabric Stain-Presence Guardrail:
    1. Non-Fabric / Random Scene Check:
       Rejects non-cotton scenes (laptops, desks, rooms, cluttered backgrounds, digital graphics/screenshots)
       using darkness coverage, neutral cotton coverage, multi-hue diversity, Lab chromatic spread,
       extreme localized chromatic spikes, and flat digital-graphic ratios.
    2. Clean / Unstained Fabric Check:
       Fits a 2D linear illumination plane across the center 80% square crop to remove room lighting
       gradients, then verifies whether a genuine localized stain spot (luminance drop or Lab color shift)
       stands out above the clean cotton weave. Prevents clean white/grey shirts from being misclassified.
    """
    default_result = {
        "is_non_fabric_scene": False,
        "non_fabric_reasons": [],
        "is_clean_fabric": False,
        "clean_reason": None,
        "dark60": 0.0,
        "dark85": 0.0,
        "bright_cotton": 1.0,
        "active_hue_bins": 0,
        "lab_cstd": 0.0,
        "depth_p01": 50.0,
        "fine_depth_p01": 50.0,
        "chroma99": 5.0,
        "flat_pixel_ratio": 0.0,
        "mean_sat": 0.0,
        "vivid_ratio": 0.0,
    }
    if not CV2_AVAILABLE or cv2 is None:
        return default_result

    try:
        im = ImageOps.exif_transpose(pil_image).convert("RGB")
        im_small = im.copy()
        im_small.thumbnail((400, 400), Image.BILINEAR)
        arr = np.array(im_small)
        h, w = arr.shape[:2]
        if h < 16 or w < 16:
            return default_result

        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
        h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

        # 1. Non-Fabric / Random Scene Metrics (full frame)
        dark60 = float(np.mean(gray < 60))
        dark85 = float(np.mean(gray < 85))
        bright_cotton = float(np.mean((gray >= 100) & (s_ch <= 75)))

        bright_pixels = (v_ch >= 60)
        if np.sum(bright_pixels) > 100:
            mean_sat = float(np.mean(s_ch[bright_pixels]))
            vivid_ratio = float(np.mean((s_ch > 110) & bright_pixels))
        else:
            mean_sat = 0.0
            vivid_ratio = 0.0

        sat_mask = (s_ch >= 55) & (v_ch >= 50)
        if np.sum(sat_mask) > 50:
            hist_h = np.histogram(h_ch[sat_mask], bins=12, range=(0, 180))[0]
            active_hue_bins = int(np.sum(hist_h >= max(30, 0.015 * h * w)))
        else:
            active_hue_bins = 0

        lab_full = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab_cstd = float(np.sqrt(np.std(lab_full[:, :, 1]) ** 2 + np.std(lab_full[:, :, 2]) ** 2))

        # Flat digital / screenshot graphic detector: fraction of pixels with zero local gradient
        gx = np.abs(np.diff(gray.astype(np.int16), axis=1))
        gy = np.abs(np.diff(gray.astype(np.int16), axis=0))
        flat_pixel_ratio = float(np.mean((gx[:-1, :] == 0) & (gy[:, :-1] == 0)))

        # 2. Clean / Unstained Fabric Metrics on center 80% square crop
        cs = min(h, w)
        cy, cx = h // 2, w // 2
        hs = max(8, int(cs * 0.40))
        crop = arr[max(0, cy - hs) : min(h, cy + hs), max(0, cx - hs) : min(w, cx + hs)]
        c_gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        c_lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).astype(np.float32)

        sm = cv2.resize(c_gray, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
        yy, xx = np.mgrid[0:128, 0:128]
        xn = (xx - 64.0) / 64.0
        yn = (yy - 64.0) / 64.0
        A = np.column_stack([xn.ravel(), yn.ravel(), np.ones(128 * 128)])
        coef, _, _, _ = np.linalg.lstsq(A, sm.ravel(), rcond=None)
        plane = (coef[0] * xn + coef[1] * yn + coef[2]).astype(np.float32)
        resid = sm - plane
        resid_smooth = cv2.GaussianBlur(resid, (9, 9), 0)
        resid_fine = cv2.GaussianBlur(resid, (3, 3), 0)
        depth_p01 = float(-np.percentile(resid_smooth, 1))
        fine_depth_p01 = float(-np.percentile(resid_fine, 1))

        sm_a = cv2.resize(c_lab[:, :, 1], (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
        sm_b = cv2.resize(c_lab[:, :, 2], (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
        coef_a, _, _, _ = np.linalg.lstsq(A, sm_a.ravel(), rcond=None)
        coef_b, _, _, _ = np.linalg.lstsq(A, sm_b.ravel(), rcond=None)
        res_a = cv2.GaussianBlur(sm_a - (coef_a[0] * xn + coef_a[1] * yn + coef_a[2]), (9, 9), 0)
        res_b = cv2.GaussianBlur(sm_b - (coef_b[0] * xn + coef_b[1] * yn + coef_b[2]), (9, 9), 0)
        chroma99 = float(np.percentile(np.sqrt(res_a ** 2 + res_b ** 2), 99))

        # Evaluate Non-Fabric / Scene OOD rules
        non_fabric_reasons = []
        if mean_sat > 130.0 or vivid_ratio > 0.50:
            non_fabric_reasons.append(f"vivid_non_fabric(mean_sat={mean_sat:.1f}, vivid={vivid_ratio:.2f})")
        if dark85 > 0.48 or (dark60 > 0.32 and bright_cotton < 0.45):
            non_fabric_reasons.append(f"dark_non_cotton_scene(dark85={dark85:.2f}, dark60={dark60:.2f}, cotton={bright_cotton:.2f})")
        if active_hue_bins >= 4 or lab_cstd > 17.5:
            non_fabric_reasons.append(f"multicolor_scene(hue_bins={active_hue_bins}, lab_cstd={lab_cstd:.1f})")
        if chroma99 > 28.0:
            non_fabric_reasons.append(f"extreme_chroma_spike(chroma99={chroma99:.1f})")
        if bright_cotton < 0.35 and (dark85 > 0.40 or mean_sat > 110.0):
            non_fabric_reasons.append(f"low_cotton_substrate(cotton={bright_cotton:.2f}, dark85={dark85:.2f}, mean_sat={mean_sat:.1f})")
        if flat_pixel_ratio > 0.45:
            non_fabric_reasons.append(f"digital_flat_graphic(flat_ratio={flat_pixel_ratio:.2f})")

        # Evaluate Clean / Unstained Fabric rule
        has_visible_stain_blob = (
            (depth_p01 >= 23.0)
            or (depth_p01 >= 14.0 and chroma99 >= 3.5)
            or (fine_depth_p01 >= 30.0)
        )
        is_clean_fabric = (not has_visible_stain_blob)
        clean_reason = (
            None
            if has_visible_stain_blob
            else f"no_visible_stain(depth={depth_p01:.1f}, fine_depth={fine_depth_p01:.1f}, chroma99={chroma99:.1f})"
        )

        return {
            "is_non_fabric_scene": len(non_fabric_reasons) > 0,
            "non_fabric_reasons": non_fabric_reasons,
            "is_clean_fabric": is_clean_fabric,
            "clean_reason": clean_reason,
            "dark60": round(dark60, 3),
            "dark85": round(dark85, 3),
            "bright_cotton": round(bright_cotton, 3),
            "active_hue_bins": int(active_hue_bins),
            "lab_cstd": round(lab_cstd, 2),
            "depth_p01": round(depth_p01, 2),
            "fine_depth_p01": round(fine_depth_p01, 2),
            "chroma99": round(chroma99, 2),
            "flat_pixel_ratio": round(flat_pixel_ratio, 3),
            "mean_sat": round(mean_sat, 2),
            "vivid_ratio": round(vivid_ratio, 3),
        }
    except Exception as e:
        print(f"[Plausibility Check] Warning: {e}")
        return default_result

def analyze_stain_colorimetry(pil_image: Image.Image, fabric_color: str = "White Cotton") -> dict:
    """
    Analyzes optical, textural, and chrominance ground truth across the stain's cropped pixel region:
      - Grayscale luminance, P90 highlights, P10 deep shadow, and minimum luminance
      - Black Ballpen Ink signatures: deep blue/black hue clustering (Hue <= 15 or 140 <= Hue <= 180 in OpenCV [0, 180] scale),
        very low saturation (S <= 110), and high dark-pixel density (V <= 65, gray <= 55)
      - Used Cooking Oil signatures: amber/gold hue (15 <= Hue <= 45, moderate-to-high value, translucent),
        surrounded by smooth translucent lipid diffusion rings / grease halos
      - Mud soil signatures: earthy brown/grey soil with high particle opacity, irregular crust boundaries,
        and absence of blue ink tones or amber lipid halos
    """
    img = pil_image.convert("RGB")
    w, h = img.size
    if max(w, h) > 800:
        scale = 800.0 / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.BILINEAR)

    arr = np.array(img)
    # Neutralize warm ambient room lighting to evaluate genuine stain spectral ground truth
    arr = normalize_fabric_illumination(arr, fabric_color)
    h_img, w_img = arr.shape[:2]

    # Central garment region matching CNN aspect ratio (square crop) to exclude external tables/surfaces
    crop_size = min(w_img, h_img)
    c_x, c_y = w_img // 2, h_img // 2
    half_size = int(crop_size * 0.45)  # 90% of square, leaving 5% margin to prevent border contamination
    y1 = max(0, c_y - half_size)
    y2 = min(h_img, c_y + half_size)
    x1 = max(0, c_x - half_size)
    x2 = min(w_img, c_x + half_size)
    crop_rgb = arr[y1:y2, x1:x2]
    crop_gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    crop_hsv = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2HSV)
    crop_bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)

    h_chan = crop_hsv[:, :, 0]
    s_chan = crop_hsv[:, :, 1]
    v_chan = crop_hsv[:, :, 2]
    total_crop_pixels = crop_gray.size

    p90 = float(np.percentile(crop_gray, 90))
    p10 = float(np.percentile(crop_gray, 10))

    # Segment stain pixels contrasting with unsoiled fabric
    stain_mask = (crop_gray < (p90 - 15)) | ((s_chan > 25) & (crop_gray < (p90 - 5)))
    num_stain_pixels = int(np.sum(stain_mask))
    if num_stain_pixels < 25:
        stain_mask = (crop_gray < (p90 - 8))
        num_stain_pixels = int(np.sum(stain_mask))

    min_gray = float(np.min(crop_gray))
    p5_gray = float(np.percentile(crop_gray[stain_mask > 0], 5)) if num_stain_pixels > 0 else min_gray

    # 1. Black Ballpen Ink: deep blue/black hue clustering (Hue <= 15 or 140 <= Hue <= 180), low sat, dark density
    ink_hue_clustering = ((h_chan <= 15) | (h_chan >= 140))
    dark_pixels = (crop_gray < 55) & (v_chan < 65)
    ink_pixels_mask = ink_hue_clustering & dark_pixels & (s_chan < 110)

    ink_pixel_count = int(np.sum(ink_pixels_mask & (stain_mask > 0)))
    dark_pixel_count = int(np.sum(dark_pixels & (stain_mask > 0)))
    ink_density = ink_pixel_count / max(1, num_stain_pixels)
    dark_density = dark_pixel_count / max(1, num_stain_pixels)

    blue_ink_pixels = ((h_chan >= 110) & (h_chan <= 180) & (s_chan > 20) & (v_chan < 100))
    blue_ink_count = int(np.sum(blue_ink_pixels & (stain_mask > 0)))
    blue_ink_ratio = blue_ink_count / max(1, num_stain_pixels)

    # 2. Used Cooking Oil: amber/gold hue signatures (12 <= Hue <= 48, Sat >= 28, Val >= 50)
    # Saturation threshold >= 28 strictly prevents neutral/warm white cotton fabric from being counted as amber oil
    amber_gold_mask = (h_chan >= 12) & (h_chan <= 48) & (s_chan >= 28) & (v_chan >= 50)
    amber_pixels_count = int(np.sum(amber_gold_mask & (stain_mask > 0)))
    amber_ratio = amber_pixels_count / max(1, num_stain_pixels)

    # Opacity & Luminance Drop
    val_drop = p90 - crop_gray[stain_mask > 0] if num_stain_pixels > 0 else np.array([0.0])
    mean_val_drop = float(np.mean(val_drop))
    opaque_ratio = float(np.mean(val_drop > 40))
    deep_opaque_ratio = float(np.mean(val_drop > 70))

    # Lipid Diffusion Halo & Boundary Morphology:
    contours, _ = cv2.findContours(stain_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    crust_irregularity = 0.0
    has_translucent_lipid_halo = False
    boundary_grad = 0.0

    if contours:
        main_contour = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(main_contour))
        perimeter = float(cv2.arcLength(main_contour, True))
        if perimeter > 0:
            compactness = (4.0 * np.pi * area) / (perimeter * perimeter)
            crust_irregularity = float(1.0 - min(1.0, compactness))

        # Dilate mask to extract outer diffusion ring (halo region)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        dilated = cv2.dilate(stain_mask.astype(np.uint8), kernel, iterations=2)
        halo_ring = (dilated > 0) & (~stain_mask)
        if np.sum(halo_ring) > 20:
            halo_amber = (h_chan[halo_ring] >= 12) & (h_chan[halo_ring] <= 48) & (s_chan[halo_ring] >= 18)
            halo_amber_ratio = float(np.mean(halo_amber))
            sobelx = cv2.Sobel(crop_gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(crop_gray, cv2.CV_64F, 0, 1, ksize=3)
            edge_grad = np.sqrt(sobelx**2 + sobely**2)
            boundary_grad = float(np.mean(edge_grad[halo_ring]))
            halo_drop = float(np.mean(p90 - crop_gray[halo_ring]))

            # Halo is translucent lipid diffusion if outer ring has amber/warmth, smooth edge, and gentle luminance drop
            if (halo_amber_ratio > 0.15) and (boundary_grad < 35.0) and (halo_drop < 20.0):
                has_translucent_lipid_halo = True

    # Warmth (Red - Blue) & Olive-Yellow Lipid vs Red-Brown Earthy Chrominance
    r_mean = float(np.mean(crop_bgr[:, :, 2][stain_mask > 0])) if num_stain_pixels > 0 else 0.0
    b_mean = float(np.mean(crop_bgr[:, :, 0][stain_mask > 0])) if num_stain_pixels > 0 else 0.0
    warmth_diff = r_mean - b_mean

    if num_stain_pixels > 0:
        crop_lab = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab_a_mean = float(np.mean(crop_lab[:, :, 1][stain_mask > 0]) - 128.0)
        lab_b_mean = float(np.mean(crop_lab[:, :, 2][stain_mask > 0]) - 128.0)
        sat_p90 = float(np.percentile(s_chan[stain_mask > 0], 90))
        low_red_brown_ratio = float(np.mean((h_chan[stain_mask > 0] <= 17) & (s_chan[stain_mask > 0] >= 20)))
        olive_hue_ratio = float(np.mean((h_chan[stain_mask > 0] >= 18) & (h_chan[stain_mask > 0] <= 48) & (s_chan[stain_mask > 0] >= 15)))
    else:
        lab_a_mean = 0.0
        lab_b_mean = 0.0
        sat_p90 = 0.0
        low_red_brown_ratio = 0.0
        olive_hue_ratio = 0.0

    return {
        "p90": round(float(p90), 2),
        "p10": round(float(p10), 2),
        "min_gray": round(float(min_gray), 2),
        "p5_gray": round(float(p5_gray), 2),
        "num_stain_pixels": int(num_stain_pixels),
        "ink_pixel_count": int(ink_pixel_count),
        "dark_pixel_count": int(dark_pixel_count),
        "ink_density": round(float(ink_density), 4),
        "dark_density": round(float(dark_density), 4),
        "blue_ink_ratio": round(float(blue_ink_ratio), 4),
        "amber_ratio": round(float(amber_ratio), 4),
        "mean_val_drop": round(float(mean_val_drop), 2),
        "opaque_ratio": round(float(opaque_ratio), 4),
        "deep_opaque_ratio": round(float(deep_opaque_ratio), 4),
        "has_translucent_lipid_halo": bool(has_translucent_lipid_halo),
        "crust_irregularity": round(float(crust_irregularity), 4),
        "warmth_diff": round(float(warmth_diff), 2),
        "boundary_grad": round(float(boundary_grad), 2),
        "lab_a_mean": round(float(lab_a_mean), 2),
        "lab_b_mean": round(float(lab_b_mean), 2),
        "sat_p90": round(float(sat_p90), 1),
        "low_red_brown_ratio": round(float(low_red_brown_ratio), 4),
        "olive_hue_ratio": round(float(olive_hue_ratio), 4),
        "fabric_color": str(fabric_color)
    }

def verify_and_disambiguate_stain_physics(pil_image: Image.Image, cnn_label: str, cnn_probs: np.ndarray, fabric_color: str):
    """
    Comprehensive Multi-Class HSV Colorimetric Guardrail:
    Executes deterministic rules right after CNN inference:
      1. Black Ballpen Ink Guardrail:
         Condition: If stain's cropped pixel region contains deep blue/black hue clustering
         (Hue <= 15 or 140 <= Hue <= 180, very low saturation, high dark-pixel density),
         force-override prediction to Black Ballpen Ink. Prevents sharp ink lines from being misclassified as mud.
      2. Used Cooking Oil Guardrail:
         Condition: If stain exhibits amber/gold hue signatures (15 <= Hue <= 45, moderate-to-high value)
         surrounded by smooth translucent lipid diffusion rings/grease halos, force-override to Used Cooking Oil.
         Ensures used/dark cooking oil with burnt sediment is never mistaken for mud.
      3. Mud Guardrail:
         Condition: Retain Mud only if color profile matches earthy brown/grey soil signatures with
         high particle opacity, irregular crust boundaries, and an absence of blue ink tones or amber lipid halos.
    """
    try:
        metrics = analyze_stain_colorimetry(pil_image, fabric_color)

        min_gray = metrics["min_gray"]
        p5_gray = metrics["p5_gray"]
        ink_count = metrics["ink_pixel_count"]
        dark_count = metrics["dark_pixel_count"]
        ink_density = metrics["ink_density"]
        dark_density = metrics["dark_density"]
        blue_ink_ratio = metrics["blue_ink_ratio"]
        amber_ratio = metrics["amber_ratio"]
        mean_drop = metrics["mean_val_drop"]
        opaque_ratio = metrics["opaque_ratio"]
        deep_opaque_ratio = metrics.get("deep_opaque_ratio", 0.0)
        has_lipid_halo = metrics["has_translucent_lipid_halo"]
        crust_irregularity = metrics["crust_irregularity"]
        warmth_diff = metrics["warmth_diff"]

        is_white = "White" in fabric_color
        is_grey = "Grey" in fabric_color

        # ─────────────────────────────────────────────────────────────────
        # Physical Signatures Identification:
        # ─────────────────────────────────────────────────────────────────
        # 1. Genuine Black Ballpen Ink:
        #    Requires genuine blue/indigo dye tones OR deep neutral carbon black lines
        #    with dark density, low luminance (min_gray <= 35, p5_gray <= 55),
        #    and complete absence of lipid halo. Tolerates ambient room lighting warmth (amber_ratio < 0.18).
        has_ink_clustering = (
            (blue_ink_ratio >= 0.005 and ink_count >= 50) or
            (ink_count >= 80 and min_gray <= 35 and p5_gray <= 55 and amber_ratio < 0.18 and ink_density >= 0.002) or
            (ink_count >= 150 and dark_density >= 0.03 and min_gray <= 35 and amber_ratio < 0.18)
        ) and (not has_lipid_halo)

        # 2. Genuine Used Cooking Oil:
        #    Translucent lipid absorption without deep 3D opaque crusting
        oil_amber_thresh = 0.12 if is_grey else 0.20
        is_cooking_oil = (
            (has_lipid_halo or (amber_ratio >= oil_amber_thresh and mean_drop < 55.0)) and
            (not has_ink_clustering) and
            (deep_opaque_ratio < 0.40)
        )

        # 3. Genuine Mud Crust:
        #    High 3D particle opacity, substantial luminance drop, irregular crust boundary,
        #    and absence of genuine ink strokes or lipid diffusion halo.
        is_soil_crust = (
            (crust_irregularity >= 0.82) and
            (deep_opaque_ratio >= 0.18 or mean_drop >= 45.0) and
            (amber_ratio >= 0.03 or opaque_ratio >= 0.30) and
            (not has_ink_clustering) and
            (not has_lipid_halo)
        )

        # ─────────────────────────────────────────────────────────────────
        # Deterministic Guardrail Execution:
        # Preserve authentic CNN probabilities when no override occurs so
        # Layer 2 confidence & margin OOD checks remain active and honest.
        # Only override Black Ballpen Ink (Case A) or Used Cooking Oil (Case C)
        # when the CNN itself is uncertain (< 0.85), preventing false overrides
        # on high-confidence v4.2 predictions (e.g. dark oil shadows or thin ink lines).
        # ─────────────────────────────────────────────────────────────────
        cnn_max_prob = float(np.max(cnn_probs))

        # Case A: CNN predicted Black Ballpen Ink
        if cnn_label == "Black Ballpen Ink":
            if cnn_max_prob < 0.85 and not has_ink_clustering and blue_ink_ratio < 0.005:
                if is_soil_crust or (mean_drop >= 45.0 and crust_irregularity >= 0.82 and (amber_ratio >= 0.03 or opaque_ratio >= 0.30)):
                    reason = f"Mud Guardrail override: High opacity earthy soil crust detected ({amber_ratio:.2%}) with absence of genuine ink strokes overriding Black Ballpen Ink on {fabric_color}."
                    metrics["physics_verified"] = bool(is_soil_crust)
                    p_mud = max(0.88, float(np.max(cnn_probs)))
                    p_ink = float(cnn_probs[0]) * 0.08
                    p_oil = float(cnn_probs[1]) * 0.08
                    new_probs = np.array([p_ink, p_oil, p_mud]) / (p_ink + p_oil + p_mud)
                    return "Mud", new_probs, 2, True, reason, metrics
                elif is_cooking_oil or (deep_opaque_ratio < 0.20 and mean_drop < 48.0):
                    reason = f"Used Cooking Oil Guardrail: Translucent lipid absorption with absence of ink strokes overriding Black Ballpen Ink on {fabric_color}."
                    metrics["physics_verified"] = bool(is_cooking_oil)
                    p_oil = max(0.88, float(np.max(cnn_probs)))
                    p_ink = float(cnn_probs[0]) * 0.08
                    p_mud = float(cnn_probs[2]) * 0.08
                    new_probs = np.array([p_ink, p_oil, p_mud]) / (p_ink + p_oil + p_mud)
                    return "Used Cooking Oil", new_probs, 1, True, reason, metrics
            # Genuine ink retained (keep authentic CNN probabilities)
            metrics["physics_verified"] = bool(has_ink_clustering or blue_ink_ratio >= 0.005)
            reason = f"Black Ballpen Ink Guardrail: Deep blue/black ink clustering verified (ink_density={ink_density:.4f}, ink_count={ink_count}, blue_ink={blue_ink_ratio:.4f})."
            return "Black Ballpen Ink", cnn_probs, 0, False, reason, metrics

        # Case B: CNN predicted Mud
        if cnn_label == "Mud":
            # On Grey Cotton, translucent liquid absorption with amber/olive lipid tone (without
            # reddish-brown soil hue or dense earthy particle shadows) is cooking oil, not mud crust.
            olive_hue_ratio = metrics.get("olive_hue_ratio", 0.0)
            low_red_brown_ratio = metrics.get("low_red_brown_ratio", 1.0)
            lab_a_mean = metrics.get("lab_a_mean", 0.0)
            lab_b_mean = metrics.get("lab_b_mean", 0.0)
            sat_p90 = metrics.get("sat_p90", 99.0)
            is_grey_olive_lipid = (
                (olive_hue_ratio >= 0.30) and
                (low_red_brown_ratio <= 0.05) and
                (lab_a_mean <= -0.35) and
                (lab_b_mean >= 1.5) and
                (sat_p90 <= 58.0) and
                (ink_density < 0.010) and
                (blue_ink_ratio < 0.005)
            )
            if is_grey and (is_grey_olive_lipid or ((is_cooking_oil or (amber_ratio >= 0.50 and deep_opaque_ratio < 0.40)) and not has_ink_clustering)):
                if is_grey_olive_lipid and not is_cooking_oil:
                    reason = (
                        f"Used Cooking Oil Guardrail: Olive-amber lipid soak detected on {fabric_color} "
                        f"(olive={olive_hue_ratio:.2%}, red_brown={low_red_brown_ratio:.2%}, Lab_a={lab_a_mean:.2f}) overriding Mud."
                    )
                else:
                    reason = f"Used Cooking Oil Guardrail: Translucent amber lipid diffusion detected on {fabric_color} (amber={amber_ratio:.2%}) overriding Mud."
                metrics["physics_verified"] = bool(is_cooking_oil or is_grey_olive_lipid)
                p_oil = max(0.88, float(np.max(cnn_probs)))
                p_ink = float(cnn_probs[0]) * 0.08
                p_mud = float(cnn_probs[2]) * 0.08
                new_probs = np.array([p_ink, p_oil, p_mud]) / (p_ink + p_oil + p_mud)
                return "Used Cooking Oil", new_probs, 1, True, reason, metrics
            # Retain Mud with authentic CNN probabilities
            metrics["physics_verified"] = bool(is_soil_crust)
            reason = f"Mud Guardrail verified: Earthy soil signatures retained (particle opacity={opaque_ratio:.2f}, mean_drop={mean_drop:.1f}, crust irregularity={crust_irregularity:.2f})."
            return "Mud", cnn_probs, 2, False, reason, metrics

        # Case C: CNN predicted Used Cooking Oil
        if cnn_label == "Used Cooking Oil":
            if cnn_max_prob < 0.85:
                # Override to ink only when CNN is uncertain AND genuine ink strokes are present without lipid halo
                if has_ink_clustering and not has_lipid_halo and (ink_count >= 80 or blue_ink_ratio >= 0.005):
                    reason = f"Black Ballpen Ink Guardrail: Ink strokes detected ({ink_count} px) overriding Cooking Oil."
                    metrics["physics_verified"] = True
                    p_ink = max(0.88, float(np.max(cnn_probs)))
                    p_oil = float(cnn_probs[1]) * 0.08
                    p_mud = float(cnn_probs[2]) * 0.08
                    new_probs = np.array([p_ink, p_oil, p_mud]) / (p_ink + p_oil + p_mud)
                    return "Black Ballpen Ink", new_probs, 0, True, reason, metrics
                if is_soil_crust and (deep_opaque_ratio >= 0.40 or opaque_ratio >= 0.75) and (not has_lipid_halo):
                    reason = f"Mud Guardrail override: High opacity earthy soil crust detected ({amber_ratio:.2%}) overriding Cooking Oil."
                    metrics["physics_verified"] = True
                    p_mud = max(0.88, float(np.max(cnn_probs)))
                    p_ink = float(cnn_probs[0]) * 0.08
                    p_oil = float(cnn_probs[1]) * 0.08
                    new_probs = np.array([p_ink, p_oil, p_mud]) / (p_ink + p_oil + p_mud)
                    return "Mud", new_probs, 2, True, reason, metrics
            metrics["physics_verified"] = bool(is_cooking_oil)
            if amber_ratio > 0.0 or has_lipid_halo:
                reason = f"Used Cooking Oil verified: Amber/gold lipid signature confirmed ({amber_ratio:.2%})."
            else:
                reason = "Used Cooking Oil retained: Neutral/subtle lipid profile matched CNN signature."
            return "Used Cooking Oil", cnn_probs, 1, False, reason, metrics

        top1 = int(np.argmax(cnn_probs))
        metrics["physics_verified"] = False
        return cnn_label, cnn_probs, top1, False, "CNN prediction confirmed by colorimetric analysis", metrics
    except Exception as e:
        print(f"[PREDICT] Warning in physical disambiguation: {e}")
        top1 = int(np.argmax(cnn_probs))
        return cnn_label, cnn_probs, top1, False, str(e), {}

def check_used_cooking_oil_lipid_signature(pil_image: Image.Image, fabric_color: str) -> tuple:
    """Legacy helper maintained for backward compatibility."""
    res = verify_and_disambiguate_stain_physics(
        pil_image, "Mud", np.array([0.0, 0.0, 1.0]), fabric_color
    )
    lbl = res[0]
    is_oil = (lbl == "Used Cooking Oil")
    return is_oil, 0.0, 0.0

def get_recommendation(stain_name: str, fabric_color_or_type: str = None, image: Image.Image = None) -> dict:
    """
    Looks up fabric-specific cleaning steps and safety caution based on stain class
    and fabric color/type.
    """
    stain_str = str(stain_name or "").lower()
    if "ballpen" in stain_str or "ink" in stain_str:
        stain_key = "ballpen ink"
    elif "oil" in stain_str or "cooking" in stain_str:
        stain_key = "cooking oil"
    elif "mud" in stain_str:
        stain_key = "mud"
    else:
        stain_key = "cooking oil"

    color_str = str(fabric_color_or_type or "").lower().strip()
    if "grey" in color_str or "gray" in color_str:
        color_key = "grey"
    elif "white" in color_str:
        color_key = "white"
    elif image is not None:
        detected = detect_fabric_color_from_image(image)
        color_key = "grey" if "grey" in detected.lower() else "white"
    else:
        color_key = "white"

    rec = RECOMMENDATION_DATABASE[stain_key][color_key]
    return rec

DEFAULT_KB = {
    "Black Ballpen Ink (White Cotton)": RECOMMENDATION_DATABASE["ballpen ink"]["white"],
    "Black Ballpen Ink (Grey Cotton)": RECOMMENDATION_DATABASE["ballpen ink"]["grey"],
    "Used Cooking Oil (White Cotton)": RECOMMENDATION_DATABASE["cooking oil"]["white"],
    "Used Cooking Oil (Grey Cotton)": RECOMMENDATION_DATABASE["cooking oil"]["grey"],
    "Mud (White Cotton)": RECOMMENDATION_DATABASE["mud"]["white"],
    "Mud (Grey Cotton)": RECOMMENDATION_DATABASE["mud"]["grey"],
    "Black Ballpen Ink": RECOMMENDATION_DATABASE["ballpen ink"]["white"],
    "Used Cooking Oil": RECOMMENDATION_DATABASE["cooking oil"]["white"],
    "Mud": RECOMMENDATION_DATABASE["mud"]["white"]
}

# Configure dnspython DNS resolver fallback for Windows local environments
try:
    import dns.resolver
    _default_resolver = dns.resolver.get_default_resolver()
    if _default_resolver:
        for _ns in ["8.8.8.8", "1.1.1.1"]:
            if _ns not in _default_resolver.nameservers:
                _default_resolver.nameservers.append(_ns)
except Exception:
    pass

# Load .env file automatically if present in workspace
def load_env_file():
    # 1. Attempt standard python-dotenv first if installed
    try:
        from dotenv import load_dotenv
        for candidate in [".env", ".env.local"]:
            p1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), candidate)
            if os.path.exists(p1):
                load_dotenv(p1, override=True)
            p2 = os.path.join(os.getcwd(), candidate)
            if os.path.exists(p2):
                load_dotenv(p2, override=True)
    except Exception:
        pass

    # 2. Resilient manual parser fallback in case dotenv is unavailable
    env_paths = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"),
        os.path.join(os.getcwd(), ".env"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env.local"),
        os.path.join(os.getcwd(), ".env.local")
    ]
    loaded = False
    for env_path in env_paths:
        if os.path.exists(env_path):
            try:
                with open(env_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line.startswith("export "):
                            line = line[7:].strip()
                        if line and not line.startswith("#") and "=" in line:
                            k, v = line.split("=", 1)
                            k = k.strip()
                            v = v.strip().strip("'\"")
                            if k and (k not in os.environ or not os.environ[k]):
                                os.environ[k] = v
                print(f"Loaded environment variables from '{env_path}'.")
                loaded = True
                break
            except Exception as e:
                print(f"Notice: Failed to load .env file '{env_path}': {e}")
    if not loaded:
        print("Notice: No local .env file found. Checking system environment variables.")

load_env_file()

# Initialize MongoDB Connection & Resilient Database Handling
MONGO_URI = (
    os.environ.get("MONGO_URI") or 
    os.environ.get("MONGODB_URI") or 
    os.environ.get("DATABASE_URL") or 
    "mongodb+srv://stainscan_admin:arnold123@cluster0.eanl2yy.mongodb.net/?retryWrites=true&w=majority"
).strip()
MONGO_DB_NAME = os.environ.get("MONGO_DB_NAME", "stainscan_db").strip()

client = None
db = None
is_demo_mode = True
_last_connect_attempt = 0
LAST_MONGO_ERROR = None

SCANS_FILE = "scans.json"
METRICS_FILE = "metrics.json"
USERS_FILE = "users.json"

def _load_initial_users():
    if os.path.exists(USERS_FILE):
        try:
            with open(USERS_FILE, "r", encoding="utf-8") as f:
                content = json.load(f)
                if isinstance(content, list) and len(content) > 0:
                    return content
        except Exception as e:
            print(f"Error loading initial users from file: {e}")
    return [
        { "name": "John Michael Dohinog", "email": "admin@stainscan.com", "password": "admin123", "role": "admin", "avatar": "System Root" }
    ]

def _save_users_file():
    try:
        with open(USERS_FILE, "w", encoding="utf-8") as f:
            json.dump(mock_db["users"], f, indent=2, default=str)
    except Exception as e:
        print(f"Error saving users file: {e}")

def _load_initial_scans():
    if os.path.exists(SCANS_FILE):
        try:
            with open(SCANS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading initial scans from file: {e}")
    return []

# Persistent in-memory and local file store (strictly initialized without mock offsets)
mock_db = {
    "users": _load_initial_users(),
    "scans": _load_initial_scans(),
    "logs": [
        { "time": datetime.utcnow().isoformat(), "type": "info", "text": "Database initialized successfully." }
    ],
    "kb": DEFAULT_KB,
    "metrics": {
        "total_scans": 0,
        "successful_treatments": 0,
        "stain_counts": {"Used Cooking Oil": 0, "Black Ballpen Ink": 0, "Mud": 0}
    }
}

def _save_scans_file():
    try:
        tmp_file = SCANS_FILE + ".tmp"
        with open(tmp_file, "w", encoding="utf-8") as f:
            json.dump(mock_db["scans"], f, indent=2, default=str)
        if os.path.exists(tmp_file):
            os.replace(tmp_file, SCANS_FILE)
    except Exception as e:
        print(f"Error saving scans file: {e}")

def create_mongo_client(uri):
    """
    Creates a robust PyMongo MongoClient instance optimized for Atlas cloud clusters
    and graceful network reconnection (socket timeouts, idle connection closing, TLS).
    """
    formatted_uri = uri.strip()
    # Check if TLS certificate bypass is needed
    if "tlsallowinvalidcertificates" not in formatted_uri.lower():
        separator = "&" if "?" in formatted_uri else "?"
        formatted_uri = f"{formatted_uri}{separator}tlsAllowInvalidCertificates=true"

    try:
        ca_cert = certifi.where()
    except Exception:
        ca_cert = None

    client_options = {
        "serverSelectionTimeoutMS": 3500,
        "connectTimeoutMS": 5000,
        "socketTimeoutMS": 10000,
        "maxIdleTimeMS": 45000,          # Close idle sockets before Atlas drops them
        "retryWrites": True,             # Retry writes on transient network glitches
        "retryReads": True,              # Retry reads on transient network drops
        "tls": True,
        "tlsAllowInvalidCertificates": True
    }
    if ca_cert and os.path.exists(ca_cert):
        client_options["tlsCAFile"] = ca_cert

    return MongoClient(formatted_uri, **client_options)

def init_mongodb():
    """
    Establishes connection to MongoDB Atlas, verifies ping, and initializes
    default knowledge base and admin collections.
    """
    global client, db, is_demo_mode, _last_connect_attempt, LAST_MONGO_ERROR
    global MONGO_URI, MONGO_DB_NAME
    import time
    _last_connect_attempt = time.time()

    # Re-evaluate MONGO_URI from environment variables in case .env was modified
    current_uri = (
        os.environ.get("MONGO_URI") or 
        os.environ.get("MONGODB_URI") or 
        os.environ.get("DATABASE_URL") or 
        MONGO_URI or 
        ""
    ).strip()

    if not current_uri:
        LAST_MONGO_ERROR = "MONGO_URI is not set. Add your MongoDB Atlas connection string to .env (see .env.example)."
        print("Notice: MONGO_URI not configured. Running in local resilient fallback mode (Local JSON).")
        is_demo_mode = True
        db = None
        return None

    MONGO_URI = current_uri
    if not MONGO_DB_NAME:
        MONGO_DB_NAME = os.environ.get("MONGO_DB_NAME", "stainscan_db").strip() or "stainscan_db"

    try:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass

        new_client = create_mongo_client(MONGO_URI)
        # Verify cluster accessibility via ping
        new_client.admin.command('ping')
        client = new_client
        db = client[MONGO_DB_NAME]
        is_demo_mode = False
        LAST_MONGO_ERROR = None
        print(f"Connected to MongoDB Atlas successfully (DB: {MONGO_DB_NAME}).")

        # Populate Default Knowledge Base if collection is empty
        try:
            if db["kb"].count_documents({}) == 0:
                db["kb"].insert_one({"_id": "current_kb", "data": DEFAULT_KB})
                print("Populated default knowledge base in MongoDB.")
        except Exception as e:
            print(f"Notice: Initial KB seeding skipped: {e}")

        # Seed initial admin user if collection is completely empty
        try:
            if db["users"].count_documents({}) == 0:
                default_users = [
                    { "name": "John Michael Dohinog", "email": "admin@stainscan.com", "password": "admin123", "role": "admin", "avatar": "System Root" }
                ]
                db["users"].insert_many(default_users)
                print("Populated root admin user in MongoDB.")
        except Exception as e:
            print(f"Notice: Initial users seeding skipped: {e}")

        return db
    except Exception as e:
        LAST_MONGO_ERROR = str(e)
        print(f"Notice: MongoDB Atlas connection error ({e}). Running in resilient fallback mode.")
        db = None
        is_demo_mode = True
        return None

def get_db():
    """
    Returns the active database instance. If a temporary network disconnect
    occurred, attempts a graceful reconnect if cooldown has elapsed.
    """
    global client, db, is_demo_mode, _last_connect_attempt
    import time

    if db is not None:
        return db

    current_uri = os.environ.get("MONGO_URI") or os.environ.get("MONGODB_URI") or os.environ.get("DATABASE_URL") or MONGO_URI or ""
    if not current_uri.strip():
        return None

    # Throttle reconnect attempts to once every 10 seconds to avoid blocking requests
    if time.time() - _last_connect_attempt > 10:
        return init_mongodb()

    return None

def execute_db_operation(op, fallback_fn=None):
    """
    Executes a database operation with automatic single retry on transient
    network drops (AutoReconnect, ConnectionFailure, ServerSelectionTimeoutError).
    If connection is unavailable or fails, invokes fallback_fn gracefully.
    """
    active_db = get_db()
    if active_db is not None:
        try:
            return op(active_db)
        except (AutoReconnect, ConnectionFailure, ServerSelectionTimeoutError, NetworkTimeout) as net_err:
            print(f"Transient MongoDB network drop detected ({net_err}). Attempting reconnect & retry...")
            reconnected_db = init_mongodb()
            if reconnected_db is not None:
                try:
                    return op(reconnected_db)
                except Exception as retry_err:
                    print(f"MongoDB retry failed after network drop: {retry_err}. Falling back gracefully.")
            else:
                print("MongoDB reconnection failed. Falling back gracefully.")
        except Exception as general_err:
            print(f"MongoDB operation error: {general_err}. Falling back gracefully.")

    if fallback_fn is not None:
        return fallback_fn()
    return None

# Initial connection attempt on boot
init_mongodb()

def get_metrics():
    """
    Fetches live statistics and counters directly from MongoDB Atlas collections:
    1. Checks the 'metrics' collection for a persisted 'app_metrics' document.
    2. If absent or newly initialized, dynamically counts live documents across the
       'scans' and 'users' collections without loading full Base64 images into memory.
    3. Falls back to mock_db / metrics.json only when running in offline/local demo mode.
    """
    def _op(d):
        # 1. Check if metrics document exists in MongoDB Atlas 'metrics' collection
        doc = d["metrics"].find_one({"_id": "app_metrics"})
        if not doc:
            doc = d["metrics"].find_one({})

        # Count live mobile users from 'users' collection
        mobile_users = d["users"].count_documents({"$or": [{"role": "user"}, {"role": {"$ne": "admin"}}]})

        # Count live scans and treated scans directly from 'scans' collection
        total_scans = d["scans"].count_documents({})
        treated_count = d["scans"].count_documents({"status": "Treated"})
        oil_count = d["scans"].count_documents({"stain": "Used Cooking Oil"})
        ink_count = d["scans"].count_documents({"stain": "Black Ballpen Ink"})
        mud_count = d["scans"].count_documents({"stain": "Mud"})

        if doc:
            doc["_id"] = str(doc["_id"])
            doc["total_users"] = mobile_users
            doc["registered_mobile_users"] = mobile_users
            doc["totalUsersCount"] = mobile_users

            # Sync total scans (respecting any higher historical counter)
            max_scans = max(int(doc.get("total_scans", 0)), total_scans)
            doc["total_scans"] = max_scans
            doc["total_cnn_scans_run"] = max_scans
            doc["totalScansCount"] = max_scans

            # Sync treated scans directly with live database collection
            max_treated = max(int(doc.get("successful_treatments", 0)), treated_count)
            doc["successful_treatments"] = max_treated
            doc["totalTreatedCount"] = max_treated

            # Sync stain distribution
            stain_counts = doc.setdefault("stain_counts", {})
            stain_counts["Used Cooking Oil"] = max(stain_counts.get("Used Cooking Oil", 0), oil_count)
            stain_counts["Black Ballpen Ink"] = max(stain_counts.get("Black Ballpen Ink", 0), ink_count)
            stain_counts["Mud"] = max(stain_counts.get("Mud", 0), mud_count)

            doc["database_source"] = "mongodb_atlas"
            doc["is_live"] = True
            doc["status"] = "ok"

            # Persist updated synchronized numbers back to MongoDB Atlas 'metrics' collection
            d["metrics"].update_one(
                {"_id": "app_metrics"},
                {"$set": {
                    "total_users": mobile_users,
                    "registered_mobile_users": mobile_users,
                    "totalUsersCount": mobile_users,
                    "total_scans": max_scans,
                    "total_cnn_scans_run": max_scans,
                    "totalScansCount": max_scans,
                    "successful_treatments": max_treated,
                    "totalTreatedCount": max_treated,
                    "stain_counts": stain_counts,
                    "database_source": "mongodb_atlas",
                    "is_live": True,
                    "status": "ok"
                }},
                upsert=True
            )
            return doc

        # 2. If no metrics document exists yet, aggregate live counts directly from MongoDB collections
        computed = {
            "_id": "app_metrics",
            "total_scans": total_scans,
            "total_cnn_scans_run": total_scans,
            "totalScansCount": total_scans,
            "successful_treatments": treated_count,
            "totalTreatedCount": treated_count,
            "total_users": mobile_users,
            "registered_mobile_users": mobile_users,
            "totalUsersCount": mobile_users,
            "stain_counts": {
                "Used Cooking Oil": oil_count,
                "Black Ballpen Ink": ink_count,
                "Mud": mud_count
            },
            "database_source": "mongodb_atlas",
            "is_live": True,
            "status": "ok"
        }
        d["metrics"].replace_one({"_id": "app_metrics"}, computed, upsert=True)
        return computed

    def _fb():
        all_scans = mock_db["scans"]
        mobile_users = len([u for u in mock_db["users"] if u.get("role") != "admin"])
        treated = len([s for s in all_scans if s.get("status") == "Treated"])
        counts = {"Used Cooking Oil": 0, "Black Ballpen Ink": 0, "Mud": 0}
        for s in all_scans:
            st = s.get("stain")
            if st in counts:
                counts[st] += 1
        return {
            "total_scans": len(all_scans),
            "total_cnn_scans_run": len(all_scans),
            "totalScansCount": len(all_scans),
            "successful_treatments": treated,
            "totalTreatedCount": treated,
            "total_users": mobile_users,
            "registered_mobile_users": mobile_users,
            "totalUsersCount": mobile_users,
            "stain_counts": counts,
            "database_source": "local_fallback",
            "is_live": False,
            "status": "ok (fallback)"
        }

    return execute_db_operation(_op, fallback_fn=_fb)

def save_metrics(metrics):
    def _op(d):
        d["metrics"].replace_one({"_id": "app_metrics"}, {"_id": "app_metrics", **metrics}, upsert=True)
        return True
    execute_db_operation(_op, fallback_fn=lambda: None)

    try:
        with open(METRICS_FILE, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
    except Exception as e:
        print(f"Error saving metrics to file: {e}")

    if "metrics" in mock_db:
        mock_db["metrics"] = metrics

def increment_scan_count(stain_name=None, fabric_name=None, confidence=None, email=None, image=None):
    metrics = get_metrics()
    metrics["total_scans"] = metrics.get("total_scans", 0) + 1

    conf_num = int(confidence or 0)
    # Strictly enforce 85% confidence threshold: override stain to Unidentified Object and fabric to Unidentified / N/A if below 85%
    if conf_num < 85 or stain_name in ["Unidentified", "Unidentified Object", "Unidentified Stain"]:
        stain_name = "Unidentified Object"
        fabric_name = "Unidentified / N/A"

    if stain_name and stain_name not in ["Unidentified", "Unidentified Object", "Unidentified Stain"]:
        stain_counts = metrics.setdefault("stain_counts", {})
        stain_counts[stain_name] = stain_counts.get(stain_name, 0) + 1

    save_metrics(metrics)

    # Also log a persistent scan record in the scans table
    scan_id = "h_" + datetime.utcnow().strftime("%Y%m%d%H%M%S") + "_" + str(metrics["total_scans"])
    new_scan = {
        "id": scan_id,
        "email": email or "mobile_user@stainscan.com",
        "stain": stain_name or "Unidentified Object",
        "stain_type": stain_name or "Unidentified Object",
        "is_valid_fabric": conf_num >= 85 and stain_name not in ["Unidentified", "Unidentified Object", "Unidentified Stain"],
        "fabric": fabric_name or ("Unidentified / N/A" if conf_num < 85 else "Cotton Fabric (100%)"),
        "confidence": conf_num,
        "timestamp": datetime.utcnow().isoformat(),
        "status": "Pending",
        "image": image or ""
    }
    try:
        add_scan(new_scan)
        if conf_num < 85:
            add_log("warning", f"CNN Scan #{metrics['total_scans']} below 85% threshold: Unidentified Object ({conf_num}%)")
        else:
            add_log("info", f"CNN Scan #{metrics['total_scans']} classified: {stain_name} ({conf_num}%)")
    except Exception as e:
        print(f"Error logging scan record: {e}")

    return metrics, scan_id

def increment_treatment_count(scan_id=None):
    # Guard against double counting: check if scan is already marked Treated
    if scan_id:
        def _op(d):
            from bson.objectid import ObjectId
            query = {"$or": [{"_id": ObjectId(scan_id)}, {"id": scan_id}]} if ObjectId.is_valid(scan_id) else {"id": scan_id}
            existing_scan = d["scans"].find_one(query)
            if existing_scan:
                if existing_scan.get("status") == "Treated":
                    return "already_treated"
                d["scans"].update_one(query, {"$set": {"status": "Treated"}})
                return "updated"
            return None
        def _fb():
            s = next((x for x in mock_db["scans"] if x.get("id") == scan_id or x.get("_id") == scan_id), None)
            if s:
                if s.get("status") == "Treated":
                    return "already_treated"
                s["status"] = "Treated"
                _save_scans_file()
                return "updated"
            return None

        status = execute_db_operation(_op, fallback_fn=_fb)
        if status == "already_treated":
            print(f"Scan {scan_id} is already marked Treated. Skipping duplicate increment.")
            return get_metrics()

    metrics = get_metrics()
    metrics["successful_treatments"] = metrics.get("successful_treatments", 0) + 1
    save_metrics(metrics)
    add_log("info", f"Treatment #{metrics['successful_treatments']} completed successfully (Scan ID: {scan_id or 'N/A'})")
    return metrics

def get_users():
    def _op(d):
        users = list(d["users"].find({}))
        for u in users:
            u["_id"] = str(u["_id"])
        return users
    return execute_db_operation(_op, fallback_fn=lambda: mock_db["users"])

def get_user_count():
    """
    Counts total user documents in MongoDB 'users' collection.
    """
    def _op(d):
        return d["users"].count_documents({})
    return execute_db_operation(_op, fallback_fn=lambda: len(get_users()))

def get_mobile_user_count():
    """
    Strictly counts actual mobile user accounts where role == 'user' (or role != 'admin')
    in MongoDB without adding any hardcoded offsets or mock users.
    """
    def _op(d):
        return d["users"].count_documents({"$or": [{"role": "user"}, {"role": {"$ne": "admin"}}]})
    def _fb():
        return len([u for u in get_users() if u.get("role") != "admin"])
    return execute_db_operation(_op, fallback_fn=_fb)

def add_user(user):
    def _op(d):
        result = d["users"].insert_one(user)
        user["_id"] = str(result.inserted_id)
        return user
    def _fb():
        mock_db["users"].append(user)
        _save_users_file()
        return user
    res = execute_db_operation(_op, fallback_fn=_fb)
    if user not in mock_db["users"]:
        mock_db["users"].append(user)
        _save_users_file()
    return res

def find_user_by_email(email):
    clean_email = str(email or "").strip().lower()
    if not clean_email:
        return None

    def _op(d):
        import re
        user = d["users"].find_one({"email": clean_email})
        if not user:
            # Case-insensitive fallback query against MongoDB Atlas
            user = d["users"].find_one({"email": {"$regex": f"^{re.escape(clean_email)}$", "$options": "i"}})
        if user:
            user["_id"] = str(user["_id"])
        return user

    def _fb():
        return next((u for u in mock_db["users"] if str(u.get("email", "")).strip().lower() == clean_email), None)

    return execute_db_operation(_op, fallback_fn=_fb)

def get_kb():
    def _op(d):
        doc = d["kb"].find_one({"_id": "current_kb"})
        return doc["data"] if doc else DEFAULT_KB
    return execute_db_operation(_op, fallback_fn=lambda: mock_db.get("kb", DEFAULT_KB))

def save_kb(kb_data):
    def _op(d):
        d["kb"].replace_one({"_id": "current_kb"}, {"_id": "current_kb", "data": kb_data}, upsert=True)
        return True
    execute_db_operation(_op, fallback_fn=lambda: None)
    mock_db["kb"] = kb_data

def get_scans(email=None, limit=None, include_images=True):
    def _op(d):
        query = {"email": email} if email else {}
        projection = None if include_images else {"image": 0}
        cursor = d["scans"].find(query, projection).sort("timestamp", -1)
        if limit:
            cursor = cursor.limit(limit)
        scans = list(cursor)
        # Ensure completed scans from 'history' collection are also merged if present
        try:
            colls = d.list_collection_names()
            if "history" in colls:
                hist_cursor = d["history"].find(query, projection).sort("timestamp", -1)
                if limit:
                    hist_cursor = hist_cursor.limit(limit)
                history_scans = list(hist_cursor)
                existing_ids = {str(s.get("id") or s.get("_id")) for s in scans}
                for hs in history_scans:
                    hs_id = str(hs.get("id") or hs.get("_id"))
                    if hs_id not in existing_ids:
                        scans.append(hs)
                        existing_ids.add(hs_id)
        except Exception as e:
            print(f"Notice: checking history collection: {e}")
        for s in scans:
            s["_id"] = str(s["_id"])
        return scans
    def _fb():
        if email:
            items = [s for s in mock_db["scans"] if s["email"] == email]
        else:
            items = sorted(mock_db["scans"], key=lambda s: s.get("timestamp", ""), reverse=True)
        if not include_images:
            items = [{k: v for k, v in s.items() if k != "image"} for s in items]
        if limit:
            items = items[:limit]
        return items
    return execute_db_operation(_op, fallback_fn=_fb)

def add_scan(scan):
    # Enforce 85% confidence persistence check
    conf_val = scan.get("confidence")
    if conf_val is not None:
        try:
            if int(conf_val) < 85 or scan.get("stain") in ["Unidentified", "Unidentified Object", "Unidentified Stain", "Unknown"]:
                if scan.get("stain") not in ["Unidentified", "Unidentified Object", "Unidentified Stain"]:
                    scan["stain"] = "Unidentified Object"
                scan["stain_type"] = scan.get("stain_type") or "Unidentified Object"
                scan["is_valid_fabric"] = False
                scan["fabric"] = "Unidentified / N/A"
        except (ValueError, TypeError):
            pass

    def _op(d):
        result = d["scans"].insert_one(scan)
        scan["_id"] = str(result.inserted_id)
        return scan
    def _fb():
        if not scan.get("id"):
            scan["id"] = "h_" + str(len(mock_db["scans"]) + 1)
        mock_db["scans"].insert(0, scan)
        _save_scans_file()
        return scan
    res = execute_db_operation(_op, fallback_fn=_fb)
    # Ensure local in-memory fallback list stays synced
    if scan not in mock_db["scans"]:
        mock_db["scans"].insert(0, scan)
        _save_scans_file()
    return res

def get_logs():
    def _op(d):
        logs = list(d["logs"].find({}).sort("time", -1).limit(100))
        for l in logs:
            l["_id"] = str(l["_id"])
        return logs
    return execute_db_operation(_op, fallback_fn=lambda: mock_db["logs"][:100])

def add_log(log_type, text):
    log_entry = {
        "time": datetime.utcnow().isoformat(),
        "type": log_type,
        "text": text
    }
    def _op(d):
        d["logs"].insert_one(log_entry)
        return True
    execute_db_operation(_op, fallback_fn=lambda: None)
    mock_db["logs"].insert(0, log_entry)

def clear_logs():
    def _op(d):
        d["logs"].delete_many({})
        return True
    execute_db_operation(_op, fallback_fn=lambda: None)
    mock_db["logs"] = []

# --- DATABASE API ROUTES ---

@app.route("/api/kb", methods=["GET", "POST", "OPTIONS"])
def api_kb():
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"})
    if request.method == "POST":
        data = request.get_json()
        if not data:
            return jsonify({"error": "No recipe data provided"}), 400
        save_kb(data)
        add_log("info", "Knowledge base recipes updated by admin")
        return jsonify({"success": True, "message": "Knowledge base updated successfully"})
    return jsonify(get_kb())

@app.route("/api/recommendation", methods=["GET", "POST", "OPTIONS"])
def api_recommendation():
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"})
    if request.method == "POST":
        data = request.get_json() or {}
        stain = data.get("stain") or data.get("stain_class") or "Used Cooking Oil"
        fabric = data.get("fabric_color") or data.get("fabric_type") or data.get("fabric") or "White Cotton"
    else:
        stain = request.args.get("stain") or request.args.get("stain_class") or "Used Cooking Oil"
        fabric = request.args.get("fabric_color") or request.args.get("fabric_type") or request.args.get("fabric") or "White Cotton"
    return jsonify(get_recommendation(stain, fabric))


@app.route("/api/register", methods=["POST", "OPTIONS"])
@app.route("/api/signup", methods=["POST", "OPTIONS"])
@app.route("/api/auth/register", methods=["POST", "OPTIONS"])
def api_register():
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"})
    
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "Invalid request format. JSON object expected."}), 400
        
        raw_name = data.get("name")
        raw_email = data.get("email")
        raw_password = data.get("password")
        
        if raw_name is None or raw_email is None or raw_password is None:
            return jsonify({"error": "Required registration parameters missing. Name, email, and password are required."}), 400
        
        name = str(raw_name).strip()
        email = str(raw_email).strip().lower()
        password = str(raw_password)
        avatar = str(data.get("avatar") or name)
        
        if not name:
            return jsonify({"error": "Full name cannot be blank."}), 400
        if not email:
            return jsonify({"error": "Email address cannot be blank."}), 400
        if "@" not in email or "." not in email:
            return jsonify({"error": "Please enter a valid email address."}), 400
        if len(password) < 6:
            return jsonify({"error": "Password must be at least 6 characters."}), 400
            
        existing = find_user_by_email(email)
        if existing:
            return jsonify({"error": "Email address already registered"}), 409
            
        new_user = {
            "name": name,
            "email": email,
            "password": password,
            "role": "user",
            "avatar": avatar
        }
        
        saved_user = add_user(new_user)
        add_log("info", f"New user registered: {email}")
        client_ip = request.headers.get("X-Forwarded-For", request.remote_addr or "127.0.0.1").split(",")[0].strip()
        print(f"[OK] [API REGISTER] Successfully saved user to database: '{email}' | Name: '{name}' | IP: {client_ip}")
        
        user_name = saved_user.get("name", name) if isinstance(saved_user, dict) else name
        user_email = saved_user.get("email", email) if isinstance(saved_user, dict) else email
        user_role = saved_user.get("role", "user") if isinstance(saved_user, dict) else "user"
        user_avatar = saved_user.get("avatar", avatar) if isinstance(saved_user, dict) else avatar
        
        return jsonify({
            "name": user_name,
            "email": user_email,
            "role": user_role,
            "avatar": user_avatar
        }), 201

    except Exception as e:
        print(f"[ERROR] [API REGISTER] Error during registration: {e}")
        return jsonify({"error": "A server error occurred during registration. Please try again."}), 500

@app.route("/api/login", methods=["POST", "OPTIONS"])
@app.route("/api/signin", methods=["POST", "OPTIONS"])
@app.route("/api/auth/login", methods=["POST", "OPTIONS"])
def api_login():
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"})
    
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "Invalid request format. JSON object expected."}), 400
        
        raw_email = data.get("email")
        raw_password = data.get("password")
        
        if raw_email is None or raw_password is None:
            return jsonify({"error": "Missing login credentials. Both email and password are required."}), 400
        
        email = str(raw_email).strip().lower()
        password = str(raw_password)
        client_ip = request.headers.get("X-Forwarded-For", request.remote_addr or "127.0.0.1").split(",")[0].strip()
        
        if not email or not password:
            return jsonify({"error": "Email address and password cannot be blank."}), 400
            
        user = find_user_by_email(email)
        if user and str(user.get("password", "")) == password:
            add_log("info", f"User login successful: {email}")
            print(f"[OK] [API LOGIN SUCCESS] User authenticated: '{email}' | Role: {user.get('role', 'user')} | IP: {client_ip}")
            return jsonify({
                "name": user.get("name", "User"),
                "email": user.get("email", email),
                "role": user.get("role", "user"),
                "avatar": user.get("avatar") or user.get("name", "User")
            }), 200
        
        add_log("warning", f"Failed login attempt for: {email}")
        print(f"[WARN] [API LOGIN FAILED] Invalid credentials for: '{email}' | IP: {client_ip}")
        return jsonify({"error": "Invalid email credentials or password"}), 401

    except Exception as e:
        print(f"Error during login: {e}")
        return jsonify({"error": "A server error occurred during login. Please try again."}), 500

@app.route("/api/users", methods=["GET", "OPTIONS"])
def api_users():
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"})
    users = get_users()
    public_users = []
    for u in users:
        public_users.append({
            "name": u["name"],
            "email": u["email"],
            "role": u["role"],
            "avatar": u.get("avatar", u["name"])
        })
    return jsonify(public_users)

@app.route("/api/scans", methods=["GET", "POST", "OPTIONS"])
def api_scans():
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"})
    
    if request.method == "POST":
        data = request.get_json()
        if not data or "email" not in data or "stain" not in data or "fabric" not in data or "confidence" not in data:
            return jsonify({"error": "Missing scan properties"}), 400
            
        conf_num = int(data["confidence"])
        stain_name = "Unidentified" if conf_num < 70 else data["stain"]
        fabric_name = "Unidentified / N/A" if conf_num < 70 else data["fabric"]
        new_scan = {
            "id": data.get("id", ""),
            "email": data["email"].strip().lower(),
            "stain": stain_name,
            "fabric": fabric_name,
            "confidence": conf_num,
            "timestamp": data.get("timestamp", datetime.utcnow().isoformat()),
            "status": data.get("status", "Pending"),
            "checked_steps": data.get("checked_steps", []),
            "completed_steps": data.get("completed_steps", data.get("checked_steps", [])),
            "progress_percent": int(data.get("progress_percent", 0)),
            "total_steps": int(data.get("total_steps", 0)),
            "image": data.get("image", "")
        }
        
        # Check if scan with this id already exists to prevent duplicate insertion
        scan_id = data.get("id", "")
        if scan_id:
            def _mongo_check(d):
                from bson.objectid import ObjectId
                query = {"$or": [{"id": scan_id}, {"_id": ObjectId(scan_id)}]} if ObjectId.is_valid(scan_id) else {"id": scan_id}
                ex = d["scans"].find_one(query)
                if ex:
                    ex["_id"] = str(ex["_id"])
                    return ex
                return None
            def _fb_check():
                return next((s for s in mock_db["scans"] if s.get("id") == scan_id), None)

            existing = execute_db_operation(_mongo_check, fallback_fn=_fb_check)
            if existing:
                return jsonify(existing), 200

        saved_scan = add_scan(new_scan)
        add_log("info", f"New stain scan logged for: {new_scan['email']} ({new_scan['stain']})")
        client_ip = request.headers.get("X-Forwarded-For", request.remote_addr or "127.0.0.1").split(",")[0].strip()
        print(f"[SCAN] [API SCANS POST] Mobile scan recorded in database: User='{new_scan['email']}' | Stain='{new_scan['stain']}' | Conf={new_scan['confidence']}% | Fabric='{new_scan['fabric']}' | IP={client_ip}")
        return jsonify(saved_scan), 201
        
    email = request.args.get("email")
    limit = request.args.get("limit", type=int)
    # Default include_images to True only when querying by specific user email; false for dashboard tables
    include_images = request.args.get("include_images", "true" if email else "false").lower() in ["1", "true", "yes"]
    client_ip = request.headers.get("X-Forwarded-For", request.remote_addr or "127.0.0.1").split(",")[0].strip()
    results = get_scans(email=email, limit=limit, include_images=include_images)
    print(f"[LIST] [API SCANS GET] Returning {len(results)} scans for User='{email or 'all'}' | IP={client_ip}")
    return jsonify(results)

@app.route("/api/scans/<scan_id>", methods=["PUT", "PATCH", "OPTIONS"])
def api_update_scan(scan_id):
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"})
        
    data = request.get_json(silent=True) or {}
    if not data:
        return jsonify({"error": "Missing data payload"}), 400
        
    update_fields = {}
    if "status" in data:
        update_fields["status"] = data["status"]
        if "treatment_status" not in data:
            update_fields["treatment_status"] = data["status"]
    if "treatment_status" in data:
        update_fields["treatment_status"] = data["treatment_status"]
        if "status" not in update_fields:
            update_fields["status"] = data["treatment_status"]

    if "checked_steps" in data:
        update_fields["checked_steps"] = data["checked_steps"]
        update_fields["completed_steps"] = data["checked_steps"]
    elif "completed_steps" in data:
        update_fields["checked_steps"] = data["completed_steps"]
        update_fields["completed_steps"] = data["completed_steps"]

    if "progress_percent" in data:
        try:
            update_fields["progress_percent"] = int(data["progress_percent"])
        except (ValueError, TypeError):
            update_fields["progress_percent"] = 0

    if "total_steps" in data:
        try:
            update_fields["total_steps"] = int(data["total_steps"])
        except (ValueError, TypeError):
            update_fields["total_steps"] = 0

    if not update_fields:
        return jsonify({"error": "No valid fields to update"}), 400

    new_status = update_fields.get("status")
    
    def _op(d):
        from bson.objectid import ObjectId
        query = {"$or": [{"_id": ObjectId(scan_id)}, {"id": scan_id}]} if ObjectId.is_valid(scan_id) else {"$or": [{"id": scan_id}, {"_id": scan_id}]}
        res = d["scans"].update_one(query, {"$set": update_fields})
        try:
            if "history" in d.list_collection_names():
                d["history"].update_one(query, {"$set": update_fields})
        except Exception:
            pass
        return res.matched_count > 0

    def _fb():
        scan = next((s for s in mock_db["scans"] if s.get("id") == scan_id or str(s.get("_id")) == str(scan_id)), None)
        if scan:
            scan.update(update_fields)
            _save_scans_file()
            return True
        return False

    updated = execute_db_operation(_op, fallback_fn=_fb)
    if updated:
        scan = next((s for s in mock_db["scans"] if s.get("id") == scan_id or str(s.get("_id")) == str(scan_id)), None)
        if scan:
            scan.update(update_fields)
            _save_scans_file()

        if new_status == "Treated":
            increment_treatment_count(scan_id=scan_id)
        add_log("info", f"Scan {scan_id} progress updated: {update_fields}")
        return jsonify({"success": True, "message": f"Scan updated", "updated": update_fields})
            
    return jsonify({"error": "Scan not found"}), 404

@app.route("/api/scans/save", methods=["POST", "OPTIONS"])
@app.route("/api/treatment-complete", methods=["POST", "OPTIONS"])
@app.route("/api/treatment/complete", methods=["POST", "OPTIONS"])
def api_save_treatment_scan():
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"})
    data = request.get_json(silent=True) or {}
    scan_id = data.get("scan_id") or data.get("id") or ("h_" + datetime.utcnow().strftime("%Y%m%d%H%M%S"))
    confidence = int(data.get("confidence") or 90)
    stain = "Unidentified" if confidence < 70 else (data.get("stain") or "Used Cooking Oil")
    fabric = "Unidentified / N/A" if confidence < 70 else (data.get("fabric") or data.get("fabric_color") or "Cotton Fabric (100%)")
    status = data.get("status") or data.get("treatment_status") or "Treated"
    timestamp = data.get("timestamp") or datetime.utcnow().isoformat()
    image = data.get("image") or ""
    email = (data.get("user_email") or data.get("email") or "mobile_user@stainscan.com").strip().lower()

    checked_steps = data.get("checked_steps")
    if checked_steps is None:
        checked_steps = data.get("completed_steps", [])
    progress_percent = data.get("progress_percent")
    if progress_percent is None:
        progress_percent = 100 if status == "Treated" else 0
    total_steps = data.get("total_steps") or (len(checked_steps) if checked_steps else 0)

    scan_doc = {
        "id": scan_id,
        "email": email,
        "stain": stain,
        "fabric": fabric,
        "confidence": confidence,
        "status": status,
        "timestamp": timestamp,
        "image": image,
        "checked_steps": checked_steps,
        "completed_steps": checked_steps,
        "progress_percent": progress_percent,
        "total_steps": total_steps
    }

    def _op(d):
        from bson.objectid import ObjectId
        query = {"$or": [{"_id": ObjectId(scan_id)}, {"id": scan_id}]} if ObjectId.is_valid(scan_id) else {"id": scan_id}
        existing = d["scans"].find_one(query)
        if existing:
            update_data = {
                "status": status,
                "stain": stain,
                "fabric": fabric,
                "confidence": confidence,
                "timestamp": timestamp,
                "image": image or existing.get("image", ""),
                "checked_steps": checked_steps,
                "completed_steps": checked_steps,
                "progress_percent": progress_percent,
                "total_steps": total_steps
            }
            d["scans"].update_one(query, {"$set": update_data})
            scan_doc["_id"] = str(existing["_id"])
        else:
            res = d["scans"].insert_one(scan_doc)
            scan_doc["_id"] = str(res.inserted_id)

        # Also sync to 'history' collection if present
        try:
            if "history" in d.list_collection_names():
                d["history"].update_one(query, {"$set": scan_doc}, upsert=True)
        except Exception as e:
            print(f"Notice: history collection sync: {e}")

        return scan_doc

    def _fb():
        existing = next((s for s in mock_db["scans"] if s.get("id") == scan_id or str(s.get("_id")) == str(scan_id)), None)
        if existing:
            existing["status"] = status
            existing["stain"] = stain
            existing["fabric"] = fabric
            existing["confidence"] = confidence
            existing["timestamp"] = timestamp
            existing["checked_steps"] = checked_steps
            existing["completed_steps"] = checked_steps
            existing["progress_percent"] = progress_percent
            existing["total_steps"] = total_steps
            if image:
                existing["image"] = image
        else:
            mock_db["scans"].insert(0, scan_doc)
        _save_scans_file()
        return scan_doc

    saved = execute_db_operation(_op, fallback_fn=_fb)

    # Keep mock_db list in sync
    existing_mock = next((s for s in mock_db["scans"] if s.get("id") == scan_id or str(s.get("_id")) == str(scan_id)), None)
    if existing_mock:
        existing_mock["status"] = status
        existing_mock["stain"] = stain
        existing_mock["fabric"] = fabric
        existing_mock["confidence"] = confidence
        existing_mock["timestamp"] = timestamp
        existing_mock["checked_steps"] = checked_steps
        existing_mock["completed_steps"] = checked_steps
        existing_mock["progress_percent"] = progress_percent
        existing_mock["total_steps"] = total_steps
        if image:
            existing_mock["image"] = image
    else:
        mock_db["scans"].insert(0, scan_doc)
    _save_scans_file()

    if status == "Treated":
        increment_treatment_count(scan_id=scan_id)

    add_log("info", f"Scan {scan_id} saved and treatment completed: {email} ({stain})")
    client_ip = request.headers.get("X-Forwarded-For", request.remote_addr or "127.0.0.1").split(",")[0].strip()
    print(f"[TREATMENT] [API TREATMENT COMPLETE] Treatment saved to database: scan_id='{scan_id}' | User='{email}' | Stain='{stain}' | IP={client_ip}")
    current_metrics = get_metrics()

    return jsonify({
        "success": True,
        "message": f"Scan {scan_id} saved and treatment marked complete",
        "scan": saved or scan_doc,
        "successful_treatments": current_metrics.get("successful_treatments", 0),
        "metrics": current_metrics
    }), 200

@app.route("/api/stats", methods=["GET", "OPTIONS"])
@app.route("/api/admin/overview", methods=["GET", "OPTIONS"])
@app.route("/api/metrics", methods=["GET", "OPTIONS"])
def api_admin_stats():
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"})
    metrics = get_metrics()
    return jsonify(metrics), 200

@app.route("/api/users/count", methods=["GET", "OPTIONS"])
def api_users_count():
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"})
    mobile_count = get_mobile_user_count()
    total_count = execute_db_operation(lambda d: d["users"].count_documents({}), fallback_fn=lambda: len(get_users()))
    return jsonify({
        "count": mobile_count,
        "total_users": mobile_count,
        "registered_mobile_users": mobile_count,
        "totalUsersCount": mobile_count,
        "total_accounts": total_count
    }), 200

@app.route("/api/metrics/reset", methods=["POST", "OPTIONS"])
def api_metrics_reset():
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"})
    clean_zero_metrics = {
        "total_scans": 0,
        "successful_treatments": 0,
        "stain_counts": {"Used Cooking Oil": 0, "Black Ballpen Ink": 0, "Mud": 0}
    }
    save_metrics(clean_zero_metrics)
    add_log("info", "Metrics counters reset to 0 by Administrator.")
    return jsonify({"success": True, "message": "Metrics reset to 0", "metrics": clean_zero_metrics}), 200

@app.route("/api/logs", methods=["GET", "POST", "DELETE", "OPTIONS"])
def api_logs():
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"})
    if request.method == "DELETE":
        clear_logs()
        add_log("info", "System Audit logs cleared by Administrator.")
        return jsonify({"success": True, "message": "Logs cleared successfully"}), 200
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        if data.get("action") == "clear":
            clear_logs()
            add_log("info", "System Audit logs cleared by Administrator.")
            return jsonify({"success": True, "message": "Logs cleared successfully"}), 200
        if not data or "type" not in data or "text" not in data:
            return jsonify({"error": "Missing log parameters"}), 400
        add_log(data["type"], data["text"])
        return jsonify({"success": True})
    return jsonify(get_logs())

@app.route("/api/db-status", methods=["GET", "OPTIONS"])
def api_db_status():
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"})

    global client, db, is_demo_mode, LAST_MONGO_ERROR, MONGO_URI, MONGO_DB_NAME
    active_db = get_db()
    is_connected = False
    details = {
        "status": "connected" if (active_db is not None and not is_demo_mode) else "fallback_mode",
        "is_demo_mode": is_demo_mode or (active_db is None),
        "database_name": MONGO_DB_NAME if (active_db is not None and not is_demo_mode) else "local_json_mock",
        "mongo_configured": bool(MONGO_URI or os.environ.get("MONGO_URI")),
        "last_error": LAST_MONGO_ERROR
    }

    if active_db is not None and client is not None:
        try:
            client.admin.command('ping')
            is_connected = True
            details["collections"] = {
                "users": active_db["users"].count_documents({}),
                "scans": active_db["scans"].count_documents({}),
                "metrics": active_db["metrics"].count_documents({})
            }
        except Exception as e:
            is_connected = False
            details["ping_error"] = str(e)
            details["last_error"] = str(e)

    details["is_connected"] = is_connected
    return jsonify(details), 200

# ── Global model handle ───────────────────────────────────────────────────────
model = None

def apply_clahe(img_rgb: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """
    Applies Contrast Limited Adaptive Histogram Equalization (CLAHE) on the L channel
    in CIELAB color space, matching the dynamic contrast training pipeline.
    """
    try:
        import cv2
        lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        return cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2RGB)
    except Exception:
        return img_rgb


def preprocess_image(pil_image: Image.Image) -> np.ndarray:
    """
    Preprocess a PIL image to match the MobileNetV2 transfer learning pipeline:
      1. Correct EXIF orientation (for mobile camera/gallery photos)
      2. Convert to RGB color space
      3. Center square-crop to preserve aspect ratio (prevents stretching fabric weave)
      4. Resize to target input shape (224x224) using high-quality Bilinear resampling
      5. Fabric-referenced illumination normalization (neutralize warm indoor lighting)
      6. Apply CIELAB CLAHE dynamic contrast equalization
      7. Apply MobileNetV2 preprocess_input to scale pixel values to [-1.0, 1.0]
      8. Expand batch dimension -> shape (1, 224, 224, 3)
    """
    if pil_image is None:
        raise ValueError("Cannot preprocess a None image object.")

    # 1. Correct EXIF orientation
    try:
        pil_image = ImageOps.exif_transpose(pil_image)
    except Exception as exif_err:
        print(f"[Preprocessing] EXIF orientation warning: {exif_err}")

    # 2. Determine target input shape
    target_size = IMAGE_SIZE
    if model is not None and hasattr(model, "input_shape") and model.input_shape:
        try:
            shape = model.input_shape
            if len(shape) == 4 and shape[1] is not None and shape[2] is not None:
                target_size = (int(shape[1]), int(shape[2]))
        except Exception as shape_err:
            print(f"[Preprocessing] Model input_shape lookup warning: {shape_err}")
            target_size = IMAGE_SIZE

    # 3. Convert to RGB, center square-crop to preserve aspect ratio, and resize
    try:
        rgb_img = pil_image.convert("RGB")
        w, h = rgb_img.size
        crop_size = min(w, h)
        left = (w - crop_size) // 2
        top = (h - crop_size) // 2
        square_crop = rgb_img.crop((left, top, left + crop_size, top + crop_size))
        resample_filter = getattr(getattr(Image, "Resampling", None), "BILINEAR", Image.BILINEAR)
        img = square_crop.resize(target_size, resample_filter)
        arr = np.array(img, dtype=np.uint8)
    except Exception as img_err:
        raise ValueError(f"Failed converting, cropping, or resizing image: {img_err}")

    # 4. Fabric-referenced illumination normalization (auto white-balance for warm indoor lights)
    try:
        arr = normalize_fabric_illumination(arr)
    except Exception as norm_illum_err:
        print(f"[Preprocessing] Illumination normalization warning: {norm_illum_err}")

    # 5. Apply CIELAB CLAHE contrast enhancement
    try:
        enhanced = apply_clahe(arr)
    except Exception as clahe_err:
        print(f"[Preprocessing] CLAHE failed ({clahe_err}), proceeding with raw array.")
        enhanced = arr

    # 5. MobileNetV2 normalization [-1.0, 1.0] via fast vector scaling
    arr_norm = (enhanced.astype(np.float32) / 127.5) - 1.0
    return np.expand_dims(arr_norm, axis=0)   # (1, 224, 224, 3)


def ensure_tf_loaded():
    global tf, keras, preprocess_input, HAS_TF, CUSTOM_MODEL_OBJECTS
    if tf is not None and keras is not None:
        return True
    try:
        import tensorflow as _tf
        from tensorflow import keras as _keras
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as _preprocess

        try:
            _tf.config.threading.set_inter_op_parallelism_threads(1)
            _tf.config.threading.set_intra_op_parallelism_threads(1)
        except Exception:
            pass

        class SafeGlorotUniform(_keras.initializers.GlorotUniform):
            def __init__(self, seed=None, **kwargs):
                super().__init__(seed=seed)

        CUSTOM_MODEL_OBJECTS = {
            "GlorotUniform": SafeGlorotUniform,
            "GlorotNormal": _keras.initializers.GlorotNormal
        }
        try:
            _keras.saving.get_custom_objects()["GlorotUniform"] = SafeGlorotUniform
            _keras.saving.get_custom_objects()["GlorotNormal"] = _keras.initializers.GlorotNormal
        except Exception:
            pass

        try:
            def _patch_init(cls):
                orig_init = cls.__init__
                def patched_init(self, *args, **kwargs):
                    kwargs.pop("input_axes", None)
                    kwargs.pop("output_axes", None)
                    orig_init(self, *args, **kwargs)
                cls.__init__ = patched_init

            _patch_init(_keras.initializers.GlorotUniform)
            _patch_init(_keras.initializers.GlorotNormal)
            try:
                import keras.src.initializers.random_initializers as kri
                _patch_init(kri.GlorotUniform)
                _patch_init(kri.GlorotNormal)
            except Exception:
                pass

            def _patch_bn(cls):
                orig_init = cls.__init__
                def patched_bn_init(self, *args, **kwargs):
                    kwargs.pop("renorm", None)
                    kwargs.pop("renorm_clipping", None)
                    kwargs.pop("renorm_momentum", None)
                    orig_init(self, *args, **kwargs)
                cls.__init__ = patched_bn_init

            _patch_bn(_keras.layers.BatchNormalization)
            try:
                import keras.src.layers.normalization.batch_normalization as kbn
                _patch_bn(kbn.BatchNormalization)
            except Exception:
                pass

            def _patch_input(cls):
                orig_init = cls.__init__
                def patched_input_init(self, *args, **kwargs):
                    kwargs.pop("optional", None)
                    orig_init(self, *args, **kwargs)
                cls.__init__ = patched_input_init

            _patch_input(_keras.layers.InputLayer)
            try:
                import keras.src.layers.core.input_layer as kil
                _patch_input(kil.InputLayer)
            except Exception:
                pass

            def _patch_dense(cls):
                orig_init = cls.__init__
                def patched_dense_init(self, *args, **kwargs):
                    kwargs.pop("quantization_config", None)
                    orig_init(self, *args, **kwargs)
                cls.__init__ = patched_dense_init

            _patch_dense(_keras.layers.Dense)
            try:
                import keras.src.layers.core.dense as kd
                _patch_dense(kd.Dense)
            except Exception:
                pass
        except Exception as patch_err:
            print(f"Warning setting compatibility patches: {patch_err}")

        tf = _tf
        keras = _keras
        preprocess_input = _preprocess
        HAS_TF = True
        print("[TF] TensorFlow & Keras lazy-loaded on-demand successfully.")
        return True
    except Exception as tf_err:
        print(f"[TF] Lazy loading TensorFlow notice ({tf_err}). Server running in fallback mode.")
        HAS_TF = False
        return False


CANDIDATE_ERRORS = {}

MODEL_LOAD_LOCK = threading.Lock()

def load_model(force_reload=False):
    global model, LOADED_MODEL_FILE, LAST_MODEL_ERROR, CANDIDATE_ERRORS
    if model is not None and not force_reload:
        return model

    with MODEL_LOAD_LOCK:
        if model is not None and not force_reload:
            return model

        if not ensure_tf_loaded():
            print("Warning: TensorFlow not available. Running in fallback mode.")
            return None

        candidate_paths = [
            MODEL_PATH,
            "stainscan_model_v4_2_improved.keras",
            "stainscan_model_v4_2_improved.h5",
            "stainscan_model_v4_1_improved.keras",
            "stainscan_model_v4_1_improved.h5",
            "stainscan_model_v3_balanced.keras",
            "stainscan_model_v3_balanced.h5",
            "stain_model.keras",
            "stain_model.h5",
            "stainscan_model.h5"
        ]

        loaded_any = False
        for p in candidate_paths:
            if not os.path.exists(p):
                CANDIDATE_ERRORS[p] = "File does not exist"
                continue
            print(f"Attempting model load from '{p}'...")
            try:
                loaded = keras.models.load_model(p, compile=False, custom_objects=CUSTOM_MODEL_OBJECTS)
                model = loaded
                LOADED_MODEL_FILE = p
                LAST_MODEL_ERROR = None
                CANDIDATE_ERRORS[p] = "SUCCESS"
                loaded_any = True
                print(f"Model loaded successfully from '{p}'. Input shape: {model.input_shape}")
                break
            except Exception as e:
                print(f"Error loading model from '{p}': {e}")
                err_msg = f"{type(e).__name__}: {str(e)}"
                CANDIDATE_ERRORS[p] = err_msg
                LAST_MODEL_ERROR = f"Failed '{p}': {err_msg}"

        if not loaded_any:
            print(f"Warning: No valid model could be loaded. Running in demo/fallback mode.")
            model = None
            LOADED_MODEL_FILE = None

        return model

# CORS headers handled dynamically by Flask-CORS middleware

@app.route("/health", methods=["GET"])
def health_check():
    global model, LOADED_MODEL_FILE
    return jsonify({
        "status": "healthy" if model is not None else "ready",
        "version": "v3.24-robust-lighting-fabric-invariance-20261112",
        "model_loaded": model is not None,
        "model_file": LOADED_MODEL_FILE or MODEL_PATH,
        "configured_model_path": MODEL_PATH,
        "input_shape": list(model.input_shape) if (model is not None and hasattr(model, "input_shape")) else [None, 224, 224, 3],
        "backend": "TensorFlow/Keras" if HAS_TF else "demo",
        "load_error": LAST_MODEL_ERROR,
        "db_status": "connected" if db is not None else "fallback_local",
        "is_demo_mode": is_demo_mode
    })

@app.route("/api/model-info", methods=["GET", "OPTIONS"])
def api_model_info():
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"})
    global model, LOADED_MODEL_FILE
    if model is None:
        load_model()
    
    file_to_check = LOADED_MODEL_FILE if (LOADED_MODEL_FILE and os.path.exists(LOADED_MODEL_FILE)) else (MODEL_PATH if os.path.exists(MODEL_PATH) else None)
    file_size = os.path.getsize(file_to_check) if (file_to_check and os.path.exists(file_to_check)) else None

    return jsonify({
        "status": "healthy" if model is not None else "degraded",
        "model_loaded": model is not None,
        "model_file": LOADED_MODEL_FILE or MODEL_PATH,
        "configured_model_path": MODEL_PATH,
        "input_shape": list(model.input_shape) if (model is not None and hasattr(model, "input_shape")) else [None, 224, 224, 3],
        "output_shape": list(model.output_shape) if (model is not None and hasattr(model, "output_shape")) else [None, 3],
        "classes": CLASS_MAPPING_DISPLAY,
        "backend": "TensorFlow/Keras" if HAS_TF else "demo",
        "model_size_bytes": file_size,
        "load_error": LAST_MODEL_ERROR,
        "candidate_errors": CANDIDATE_ERRORS,
        "tf_version": tf.__version__ if HAS_TF else None,
        "keras_version": keras.__version__ if HAS_TF else None
    }), 200

@app.route("/predict", methods=["POST", "OPTIONS"])
def predict():
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"})

    global model
    try:
        # 1. Parse and validate JSON request body
        try:
            data = request.get_json(silent=True)
        except Exception as json_err:
            print(f"[Predict] Malformed JSON error: {json_err}")
            return jsonify({
                "error": "Malformed JSON payload in request.",
                "status": "error",
                "details": str(json_err)
            }), 400

        if not isinstance(data, dict):
            return jsonify({
                "error": "Invalid request payload. Expected a JSON object.",
                "status": "error"
            }), 400

        raw_b64 = data.get("image")
        if not raw_b64 or not isinstance(raw_b64, str) or not raw_b64.strip():
            return jsonify({
                "error": "No image data provided. Please provide a valid base64 image string in the 'image' field.",
                "status": "error"
            }), 400

        base64_str = raw_b64.strip()
        if "," in base64_str:
            base64_str = base64_str.split(",", 1)[1].strip()

        if not base64_str:
            return jsonify({
                "error": "Empty base64 image payload.",
                "status": "error"
            }), 400

        # Check fabric color / type in request context
        fabric_context = str(data.get("fabric_color") or data.get("fabric_type") or data.get("fabric") or "").strip()
        user_email = data.get("email")

        # 2. Decode base64 image data
        try:
            padded_b64 = base64_str + '=' * (-len(base64_str) % 4)
            image_bytes = base64.b64decode(padded_b64)
        except Exception as b64_err:
            print(f"[Predict] Base64 decoding failed: {b64_err}")
            return jsonify({
                "error": "Invalid base64-encoded image string. Decoding failed.",
                "status": "error",
                "details": str(b64_err)
            }), 400

        if not image_bytes:
            return jsonify({
                "error": "Decoded image data is empty.",
                "status": "error"
            }), 400

        # 3. Open image with Pillow and handle EXIF orientation
        try:
            raw_image = Image.open(BytesIO(image_bytes))
            raw_image.load()  # Force load pixel data to detect truncation or corruption early
        except (UnidentifiedImageError, OSError, IOError, ValueError) as pil_open_err:
            print(f"[Predict] Image identification/decoding failed: {pil_open_err}")
            return jsonify({
                "error": "Unsupported or corrupted image file. Please upload a valid JPEG, PNG, or WEBP image.",
                "status": "error",
                "details": str(pil_open_err)
            }), 400
        except Exception as pil_err:
            print(f"[Predict] Unexpected image decoding error: {pil_err}")
            return jsonify({
                "error": "Failed to decode the provided image.",
                "status": "error",
                "details": str(pil_err)
            }), 400

        try:
            image = ImageOps.exif_transpose(raw_image)
        except Exception as exif_err:
            print(f"[Predict] EXIF orientation warning: {exif_err}")
            image = raw_image

        try:
            image = image.convert("RGB")
        except Exception as conv_err:
            print(f"[Predict] RGB conversion failed: {conv_err}")
            return jsonify({
                "error": "Failed to convert image to RGB color space.",
                "status": "error",
                "details": str(conv_err)
            }), 400

        # 4. Ensure model is ready; never return fake mock predictions
        if model is None:
            load_model()
            if model is None:
                err_detail = LAST_MODEL_ERROR or "CNN model weights file not loaded on server."
                print(f"[Predict] Prediction requested but model is unavailable: {err_detail}")
                return jsonify({
                    "error": "CNN model unavailable on server. Please ensure the model file is deployed.",
                    "status": "error",
                    "details": err_detail
                }), 503

        # Convert uploaded PIL image to OpenCV BGR format (if OpenCV is available)
        cv_bgr = None
        if CV2_AVAILABLE and cv2 is not None:
            try:
                cv_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            except Exception as cv_conv_err:
                print(f"[Predict] Warning converting PIL to OpenCV BGR: {cv_conv_err}")
                cv_bgr = None

        # =========================================================
        # LAYER 1: OOD PRE-CHECK (OpenCV Skin & Face Filter)
        # =========================================================
        # a) YCrCb Human Skin Filter
        # Check human skin pixel ratios using bounds: lower [0, 133, 77], upper [255, 173, 127]
        skin_ratio = 0.0
        if cv_bgr is not None and cv2 is not None:
            try:
                cv_ycrcb = cv2.cvtColor(cv_bgr, cv2.COLOR_BGR2YCrCb)
                lower_skin = np.array([0, 133, 77], dtype=np.uint8)
                upper_skin = np.array([255, 173, 127], dtype=np.uint8)
                raw_skin_mask = cv2.inRange(cv_ycrcb, lower_skin, upper_skin)

                # Exclude near-white / neutral fabric highlights (Y > 215, S < 35)
                # and require physiological skin saturation (S >= 70) and living skin luminance (Y >= 75, V >= 70)
                # to prevent dark brown wooden tables, dried mud crusts, and warm-lit fabrics from falsely flagging as human skin
                hsv_img = cv2.cvtColor(cv_bgr, cv2.COLOR_BGR2HSV)
                y_chan = cv_ycrcb[:, :, 0]
                s_chan = hsv_img[:, :, 1]
                v_chan = hsv_img[:, :, 2]
                is_fabric_highlight = (y_chan > 215) & (s_chan < 35)
                skin_mask = (raw_skin_mask > 0) & (s_chan >= 70) & (y_chan >= 75) & (v_chan >= 70) & (~is_fabric_highlight)
                skin_ratio = float(np.mean(skin_mask))
            except Exception as skin_err:
                print(f"[Predict] Skin filter warning: {skin_err}")
                skin_ratio = 0.0

        if skin_ratio > 0.40:
            rejection_msg = "Scan rejected: Human skin detected. Please scan a cotton fabric stain."
            scan_id = "h_" + datetime.utcnow().strftime("%Y%m%d%H%M%S")
            try:
                metrics, scan_id = increment_scan_count(
                    stain_name="Unidentified Object",
                    fabric_name="Unidentified / N/A",
                    confidence=0,
                    email=user_email,
                    image=data.get("image", "")
                )
            except Exception as scan_err:
                print(f"[Predict] Warning: Failed to record skin-rejected scan: {scan_err}")

            client_ip = request.headers.get("X-Forwarded-For", request.remote_addr or "127.0.0.1").split(",")[0].strip()
            print(f"[PREDICT] [OOD SKIN REJECTED] Intercepted by skin filter: skin_ratio={round(skin_ratio*100, 1)}% > 30% | User='{user_email or 'anonymous'}' | IP={client_ip}")

            return jsonify({
                "id":                   scan_id,
                "status":               "Unidentified",
                "stain_type":           "Unidentified Object",
                "is_valid_fabric":      False,
                "is_classified":        False,
                "confidence":           0,
                "confidence_score":     0.0,
                "skin_ratio":           round(skin_ratio, 4),
                "margin":               0.0,
                "message":              rejection_msg,
                "rejection_message":    rejection_msg,
                "caution":              rejection_msg,
                "stain":                "Unidentified Object",
                "stain_classification": "Unidentified Object",
                "fabric_material":      "Unidentified / N/A",
                "fabric_color":         "N/A",
                "fabric_type":          "Unidentified / N/A",
                "fabric":               "Unidentified / N/A",
                "steps":                [],
                "materials":            [],
                "probabilities": {
                    "Black Ballpen Ink": 0.0,
                    "Used Cooking Oil":  0.0,
                    "Mud":               0.0
                },
                "recommendation": {
                    "id":               scan_id,
                    "status":           "inconclusive",
                    "is_classified":    False,
                    "is_valid_fabric":  False,
                    "stain_type":       "Unidentified Object",
                    "steps":            [],
                    "caution":          rejection_msg,
                    "materials":        [],
                    "fabric_color":     "N/A",
                    "fabric_type":      "Unidentified / N/A"
                }
            }), 200

        # b) Face Filter (YuNet Deep Face Detector + Haar Cascade Fallback)
        face_detected = False
        face_score = 0.0
        if cv_bgr is not None and FACE_DETECTOR_YN is not None:
            try:
                h_img, w_img = cv_bgr.shape[:2]
                FACE_DETECTOR_YN.setInputSize((w_img, h_img))
                _, faces_yn = FACE_DETECTOR_YN.detect(cv_bgr)
                if faces_yn is not None and len(faces_yn) > 0:
                    for fc in faces_yn:
                        sc = float(fc[-1])
                        if sc >= 0.78:
                            face_detected = True
                            face_score = sc
                            break
            except Exception as yn_err:
                print(f"[Predict] YuNet face detection warning: {yn_err}")

        if not face_detected and cv_bgr is not None and FACE_CASCADE is not None and cv2 is not None:
            try:
                cv_gray = cv2.cvtColor(cv_bgr, cv2.COLOR_BGR2GRAY)
                h, w = cv_gray.shape[:2]
                if max(h, w) > 800:
                    scale = 800.0 / max(h, w)
                    gray_small = cv2.resize(cv_gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
                else:
                    scale = 1.0
                    gray_small = cv_gray
                
                # Strict parameters to prevent fabric weave/ink flecks from triggering false face detections
                faces = FACE_CASCADE.detectMultiScale(gray_small, scaleFactor=1.15, minNeighbors=7, minSize=(100, 100))
                
                # Cross-validate candidate face bounding boxes against physiological skin presence
                valid_faces = []
                for (fx, fy, fw, fh) in faces:
                    orig_x = int(fx / scale)
                    orig_y = int(fy / scale)
                    orig_w = int(fw / scale)
                    orig_h = int(fh / scale)
                    if skin_mask is not None and hasattr(skin_mask, "shape"):
                        box_skin = skin_mask[orig_y : orig_y + orig_h, orig_x : orig_x + orig_w]
                        box_skin_ratio = float(np.mean(box_skin)) if box_skin.size > 0 else 0.0
                        # Real human face close-up has at least 15% skin coverage; fabric has near 0%
                        if box_skin_ratio >= 0.15:
                            valid_faces.append((fx, fy, fw, fh))
                    else:
                        valid_faces.append((fx, fy, fw, fh))

                if len(valid_faces) > 0:
                    face_detected = True
                    face_score = 1.0
            except Exception as face_err:
                print(f"[Predict] Haar face detection warning: {face_err}")

        if face_detected:
            rejection_msg = "Scan rejected: Face detected. Please scan a cotton fabric stain."
            scan_id = "h_" + datetime.utcnow().strftime("%Y%m%d%H%M%S")
            try:
                metrics, scan_id = increment_scan_count(
                    stain_name="Unidentified Object",
                    fabric_name="Unidentified / N/A",
                    confidence=0,
                    email=user_email,
                    image=data.get("image", "")
                )
            except Exception as scan_err:
                print(f"[Predict] Warning: Failed to record face-rejected scan: {scan_err}")

            client_ip = request.headers.get("X-Forwarded-For", request.remote_addr or "127.0.0.1").split(",")[0].strip()
            print(f"[PREDICT] [OOD FACE REJECTED] Intercepted by face detector (confidence={round(face_score*100, 1)}%) | User='{user_email or 'anonymous'}' | IP={client_ip}")

            return jsonify({
                "id":                   scan_id,
                "status":               "Unidentified",
                "stain_type":           "Unidentified Object",
                "is_valid_fabric":      False,
                "is_classified":        False,
                "confidence":           0,
                "confidence_score":     0.0,
                "margin":               0.0,
                "message":              rejection_msg,
                "rejection_message":    rejection_msg,
                "caution":              rejection_msg,
                "stain":                "Unidentified Object",
                "stain_classification": "Unidentified Object",
                "fabric_material":      "Unidentified / N/A",
                "fabric_color":         "N/A",
                "fabric_type":          "Unidentified / N/A",
                "fabric":               "Unidentified / N/A",
                "steps":                [],
                "materials":            [],
                "probabilities": {
                    "Black Ballpen Ink": 0.0,
                    "Used Cooking Oil":  0.0,
                    "Mud":               0.0
                },
                "recommendation": {
                    "id":               scan_id,
                    "status":           "inconclusive",
                    "is_classified":    False,
                    "is_valid_fabric":  False,
                    "stain_type":       "Unidentified Object",
                    "steps":            [],
                    "caution":          rejection_msg,
                    "materials":        [],
                    "fabric_color":     "N/A",
                    "fabric_type":      "Unidentified / N/A"
                }
            }), 200

        # c) Out-of-Distribution Pre-Check: Laplacian Texture Variance
        # Decode into grayscale to evaluate surface texture weave (threads vs smooth surfaces)
        TEXTURE_THRESHOLD = 15.0
        try:
            cv_gray = cv2.cvtColor(cv_bgr, cv2.COLOR_BGR2GRAY)
            gray_std = cv2.resize(cv_gray, (224, 224), interpolation=cv2.INTER_AREA)
            laplacian_std = float(cv2.Laplacian(gray_std, cv2.CV_64F).var())
            laplacian_raw = float(cv2.Laplacian(cv_gray, cv2.CV_64F).var())
            texture_variance = max(laplacian_std, laplacian_raw)
        except Exception as cv_err:
            print(f"[Predict] Texture variance check warning: {cv_err}")
            texture_variance = 0.0

        # If texture variance is below threshold, immediately intercept smooth non-fabric objects, walls, or blanks
        if texture_variance < TEXTURE_THRESHOLD:
            rejection_message = "Image lacks textile texture or detail. Please scan a clear cotton fabric."
            scan_id = "h_" + datetime.utcnow().strftime("%Y%m%d%H%M%S")
            try:
                metrics, scan_id = increment_scan_count(
                    stain_name="Unidentified Object",
                    fabric_name="Unidentified / N/A",
                    confidence=0,
                    email=user_email,
                    image=data.get("image", "")
                )
            except Exception as scan_err:
                print(f"[Predict] Warning: Failed to record smooth/texture-less scan: {scan_err}")

            client_ip = request.headers.get("X-Forwarded-For", request.remote_addr or "127.0.0.1").split(",")[0].strip()
            print(f"[PREDICT] [OOD TEXTURE REJECTED] Intercepted by Laplacian texture guardrail: variance={round(texture_variance, 2)} < {TEXTURE_THRESHOLD} | User='{user_email or 'anonymous'}' | IP={client_ip}")

            return jsonify({
                "id":                   scan_id,
                "status":               "Unidentified",
                "is_classified":        False,
                "is_valid_fabric":      False,
                "stain_type":           "Unidentified Object",
                "stain":                "Unidentified Object",
                "stain_classification": "Unidentified Object",
                "fabric_material":      "Unidentified / N/A",
                "fabric_color":         "N/A",
                "fabric_type":          "Unidentified / N/A",
                "confidence":           0,
                "confidence_score":     0.0,
                "texture_variance":     round(texture_variance, 2),
                "margin":               0.0,
                "probabilities": {
                    "Black Ballpen Ink": 0.0,
                    "Used Cooking Oil":  0.0,
                    "Mud":               0.0
                },
                "fabric":               "Unidentified / N/A",
                "message":              rejection_message,
                "rejection_message":    rejection_message,
                "caution":              rejection_message,
                "steps":                [],
                "materials":            [],
                "recommendation": {
                    "id":               scan_id,
                    "status":           "inconclusive",
                    "is_classified":    False,
                    "is_valid_fabric":  False,
                    "stain_type":       "Unidentified Object",
                    "steps":            [],
                    "caution":          rejection_message,
                    "materials":        [],
                    "fabric_color":     "N/A",
                    "fabric_type":      "Unidentified / N/A"
                }
            }), 200

        # d) Image Quality & Out-of-Distribution Plausibility Checks
        # Prevent CLAHE contrast equalization from inflating flat/uniform sensor noise into artificial "Mud"
        is_flat_surface = False
        is_vivid_non_fabric = False
        contrast_std = 0.0
        mean_sat = 0.0

        try:
            arr_raw = np.array(image.resize((224, 224), Image.BILINEAR), dtype=np.uint8)
            gray_raw = arr_raw.mean(axis=2)
            contrast_std = float(np.std(gray_raw))
            is_flat_surface = (contrast_std < 4.0)
        except Exception as ood_contrast_err:
            print(f"[Predict] Contrast check warning: {ood_contrast_err}")
            arr_raw = np.zeros((224, 224, 3), dtype=np.uint8)

        # Check HSV color saturation to reject vivid non-fabric objects (e.g., Persian rugs, neon objects)
        # Exclude deep shadows / underexposed pixels (V < 60) where low luminance mathematically inflates saturation
        try:
            hsv = cv2.cvtColor(arr_raw, cv2.COLOR_RGB2HSV)
            s_chan = hsv[:, :, 1]
            v_chan = hsv[:, :, 2]
            bright_pixels = (v_chan >= 60)
            if np.sum(bright_pixels) > 100:
                mean_sat = float(np.mean(s_chan[bright_pixels]))
                vivid_ratio = float(np.mean((s_chan > 110) & bright_pixels))
                is_vivid_non_fabric = (mean_sat > 130.0) or (vivid_ratio > 0.50)
            else:
                mean_sat = 0.0
                is_vivid_non_fabric = False
        except Exception as ood_sat_err:
            print(f"[Predict] Saturation check warning: {ood_sat_err}")

        # Enhanced Non-Fabric Scene & Clean/Unstained Fabric Plausibility Guardrail
        plausibility = evaluate_fabric_and_stain_plausibility(image)
        is_non_fabric_scene = bool(plausibility.get("is_non_fabric_scene", False))
        is_clean_fabric     = bool(plausibility.get("is_clean_fabric", False))
        non_fabric_reasons  = plausibility.get("non_fabric_reasons", [])
        clean_reason        = plausibility.get("clean_reason")

        # Preprocess uploaded camera/gallery image for CNN inference
        try:
            input_arr = preprocess_image(image)  # (1, 224, 224, 3)
        except Exception as prep_err:
            print(f"[Predict] Image preprocessing failed: {prep_err}")
            return jsonify({
                "error": "Image preprocessing failed.",
                "status": "error",
                "details": str(prep_err)
            }), 500

        # Run real TensorFlow CNN inference (serialized with lock to prevent memory spikes on free tier)
        try:
            with INFERENCE_LOCK:
                predictions = model.predict(input_arr, verbose=0)
                # Multi-head CNN output: [stain_head, fabric_head] or single-head [stain_head]
                if isinstance(predictions, (list, tuple)):
                    stain_preds = predictions[0]
                    fabric_preds = predictions[1] if len(predictions) > 1 else None
                else:
                    stain_preds = predictions
                    fabric_preds = None
                probs = stain_preds[0]  # (3,)
        except Exception as inf_err:
            print(f"[Predict] Model inference error: {inf_err}\n{traceback.format_exc()}")
            return jsonify({
                "error": "CNN model inference failed during prediction.",
                "status": "error",
                "details": str(inf_err)
            }), 500
        
        # Capture raw model outputs before deterministic guardrail intervention
        raw_probs              = probs.copy()
        raw_max_confidence     = float(np.max(stain_preds))
        raw_order              = np.argsort(raw_probs)[::-1]
        raw_top1_idx           = int(raw_order[0])
        raw_top2_idx           = int(raw_order[1])
        raw_margin             = raw_max_confidence - float(raw_probs[raw_top2_idx])
        raw_confidence_percent = int(round(raw_max_confidence * 100))
        raw_margin_percent     = round(raw_margin * 100, 2)
        raw_predicted_raw      = CLASS_MAPPING_RAW.get(raw_top1_idx, "Unknown")
        raw_predicted_label    = CLASS_MAPPING_DISPLAY.get(raw_top1_idx, raw_predicted_raw)
        raw_probabilities      = {
            "Black Ballpen Ink": round(float(raw_probs[0]) * 100, 2),
            "Used Cooking Oil":  round(float(raw_probs[1]) * 100, 2),
            "Mud":               round(float(raw_probs[2]) * 100, 2)
        }

        # Fabric Substrate Detection:
        # Analyzes the unsoiled garment perimeter to avoid stain darkening bias of CNN global average pooling
        cnn_fab_idx = None
        cnn_fab_conf = 0.0
        if fabric_preds is not None:
            cnn_fab_probs = fabric_preds[0]
            cnn_fab_idx = int(np.argmax(cnn_fab_probs))
            cnn_fab_conf = float(cnn_fab_probs[cnn_fab_idx]) * 100
        detected_fabric = detect_fabric_color_from_image(image, cnn_fab_idx=cnn_fab_idx, cnn_fab_conf=cnn_fab_conf)
        if cnn_fab_idx is not None:
            print(f"[PREDICT] Substrate Perimeter Analysis: '{detected_fabric}' | CNN Head: {'Grey Cotton' if cnn_fab_idx == 1 else 'White Cotton'} ({cnn_fab_conf:.1f}%)")

        if fabric_context and ("grey" in fabric_context.lower() or "gray" in fabric_context.lower()):
            actual_fabric_color = "Grey Cotton"
        elif fabric_context and ("white" in fabric_context.lower()):
            actual_fabric_color = "White Cotton"
        else:
            actual_fabric_color = detected_fabric

        # Multi-Class HSV Colorimetric Guardrails executed deterministically right after CNN inference:
        # 1. Black Ballpen Ink Guardrail (deep blue/black hue clustering, low sat, high dark density)
        # 2. Used Cooking Oil Guardrail (amber/gold hue, moderate-high value, smooth translucent lipid diffusion halo)
        # 3. Mud Guardrail (retain Mud only for earthy soil, high particle opacity, irregular crust, no ink/lipid halo)
        predicted_label, probs, top1_idx, was_disambiguated, disambiguation_reason, colorimetry_metrics = verify_and_disambiguate_stain_physics(
            image, raw_predicted_label, probs, actual_fabric_color
        )
        predicted_raw      = CLASS_MAPPING_RAW.get(top1_idx, "Unknown")
        max_confidence     = float(probs[top1_idx])
        order              = np.argsort(probs)[::-1]
        top2_idx           = int(order[1])
        top2_confidence    = float(probs[top2_idx])
        margin             = max_confidence - top2_confidence
        confidence_percent = int(round(max_confidence * 100))
        margin_percent     = round(margin * 100, 2)

        # Build final guarded probability distribution across all 3 trained classes
        probabilities = {
            "Black Ballpen Ink": round(float(probs[0]) * 100, 2),
            "Used Cooking Oil":  round(float(probs[1]) * 100, 2),
            "Mud":               round(float(probs[2]) * 100, 2)
        }

        # Thesis Audit Logging: Log raw model outputs, extracted HSV colorimetric metrics, and guarded decisions
        client_ip = request.headers.get("X-Forwarded-For", request.remote_addr or "127.0.0.1").split(",")[0].strip()
        print(f"[THESIS AUDIT] ==========================================================================")
        print(f"[THESIS AUDIT] [RAW CNN] Output: Label='{raw_predicted_label}' ({raw_confidence_percent}%) | Probs={raw_probabilities} | RawClass='{raw_predicted_raw}'")
        print(f"[THESIS AUDIT] [FABRIC CONTEXT] Detected='{detected_fabric}' | Context='{fabric_context}' | Effective='{actual_fabric_color}'")
        print(f"[THESIS AUDIT] [COLORIMETRIC METRICS] P90={colorimetry_metrics.get('p90')} | ink_density={colorimetry_metrics.get('ink_density')} | amber_ratio={colorimetry_metrics.get('amber_ratio')} | opaque_ratio={colorimetry_metrics.get('opaque_ratio')} | min_gray={colorimetry_metrics.get('min_gray')} | ink_count={colorimetry_metrics.get('ink_pixel_count')} | blue_ink_ratio={colorimetry_metrics.get('blue_ink_ratio')} | lipid_halo={colorimetry_metrics.get('has_translucent_lipid_halo')}")
        print(f"[THESIS AUDIT] [COLORIMETRIC FULL] {colorimetry_metrics}")
        print(f"[THESIS AUDIT] [FINAL GUARDED] Output: Label='{predicted_label}' ({confidence_percent}%) | Margin={margin_percent}% | Overridden={was_disambiguated}")
        print(f"[THESIS AUDIT] [GUARDRAIL DECISION] Rule: {disambiguation_reason}")
        print(f"[THESIS AUDIT] [PLAUSIBILITY] non_fabric={is_non_fabric_scene} ({non_fabric_reasons}) | clean_fabric={is_clean_fabric} ({clean_reason}) | depth={plausibility.get('depth_p01')} | chroma99={plausibility.get('chroma99')} | dark85={plausibility.get('dark85')} | cotton={plausibility.get('bright_cotton')} | hbins={plausibility.get('active_hue_bins')} | lab_cstd={plausibility.get('lab_cstd')}")
        print(f"[THESIS AUDIT] [AUDIT CONTEXT] User='{user_email or 'anonymous'}' | IP={client_ip}")
        print(f"[THESIS AUDIT] ==========================================================================")

        # Retrieve dynamic recommendation based on stain and fabric context
        try:
            rec = get_recommendation(predicted_label, actual_fabric_color, image=image)
            fabric_color = rec.get("fabric_color", actual_fabric_color)
        except Exception as rec_err:
            print(f"[Predict] Recommendation retrieval warning: {rec_err}")
            rec = {
                "fabric_color": actual_fabric_color,
                "steps": ["Apply mild detergent and rinse thoroughly with clean water."],
                "caution": "Test cleaning agent on an inconspicuous area first.",
                "materials": ["Clean Cloth", "Mild Liquid Detergent", "Water"]
            }
            fabric_color = actual_fabric_color

        # =========================================================
        # LAYER 2: RAW SOFTMAX CONFIDENCE, CLEAN FABRIC & OOD GUARDRAILS
        # =========================================================
        MARGIN_THRESHOLD = 0.20  # Minimum separation between top-1 and top-2 classes
        physics_verified = bool(colorimetry_metrics.get("physics_verified", False))
        # Evaluate confidence & margin against authentic RAW CNN output (before any guardrail boost)
        # Allow a borderline prediction (raw_conf >= 0.55) only when strict physical stain evidence confirms it.
        raw_is_low_conf = (raw_max_confidence < CONFIDENCE_THRESHOLD)
        raw_is_narrow   = (raw_margin < MARGIN_THRESHOLD)
        physics_rescue  = physics_verified and (raw_max_confidence >= 0.55) and (not is_non_fabric_scene) and (not is_clean_fabric)

        is_low_confidence = raw_is_low_conf and (not physics_rescue)
        is_narrow_margin  = raw_is_narrow and (not physics_rescue)
        is_unidentified   = (
            is_non_fabric_scene
            or is_vivid_non_fabric
            or is_clean_fabric
            or is_flat_surface
            or is_low_confidence
            or is_narrow_margin
        )

        fallback_scan_id = "h_" + datetime.utcnow().strftime("%Y%m%d%H%M%S")

        if is_unidentified:
            unidentified_title = "Unidentified Object"
            if is_non_fabric_scene or is_vivid_non_fabric:
                rejection_message = "Unidentified object. Please scan a clear close-up of a stained white or grey cotton fabric."
                reject_tag = f"NON-FABRIC SCENE ({', '.join(non_fabric_reasons) if non_fabric_reasons else 'vivid_non_fabric'})"
            elif is_clean_fabric or is_flat_surface:
                rejection_message = "No visible stain detected. Garment surface appears clean or unstained."
                reject_tag = f"CLEAN / UNSTAINED FABRIC ({clean_reason or f'flat_std={contrast_std:.2f}'})"
            elif is_low_confidence:
                rejection_message = "Scan rejected: Unrecognized surface pattern or low model certainty."
                reject_tag = f"LOW RAW CONFIDENCE ({raw_max_confidence:.2%} < {CONFIDENCE_THRESHOLD:.0%})"
            elif is_narrow_margin:
                rejection_message = f"Ambiguous scan. Model uncertainty between stain types (narrow separation of {round(raw_margin*100, 1)}%). Please capture a clearer, centered photo of a stained cotton garment."
                reject_tag = f"NARROW RAW MARGIN ({raw_margin:.2%} < {MARGIN_THRESHOLD:.0%})"
            else:
                rejection_message = "Scan rejected: Unrecognized surface pattern or low model certainty."
                reject_tag = "OOD GUARDRAIL"

            scan_id = fallback_scan_id
            try:
                metrics, scan_id = increment_scan_count(
                    stain_name="Unidentified Object",
                    fabric_name="Unidentified / N/A",
                    confidence=0,
                    email=user_email,
                    image=data.get("image", "")
                )
            except Exception as scan_err:
                print(f"[Predict] Warning: Failed to record unidentified scan: {scan_err}")

            client_ip = request.headers.get("X-Forwarded-For", request.remote_addr or "127.0.0.1").split(",")[0].strip()
            print(f"[PREDICT] [OOD REJECTED] {reject_tag} | raw_conf={round(raw_max_confidence, 4)}, raw_margin={raw_margin_percent}% | User='{user_email or 'anonymous'}' | IP={client_ip}")

            return jsonify({
                "id":                   scan_id,
                "status":               "Unidentified",
                "is_classified":        False,
                "is_valid_fabric":      False,
                "confidence":           0,
                "confidence_score":     0.0,
                "stain_type":           "Unidentified Object",
                "stain":                unidentified_title,
                "stain_classification": "Unidentified Object",
                "fabric_material":      "Unidentified / N/A",
                "fabric_color":         "N/A",
                "fabric_type":          "Unidentified / N/A",
                "texture_variance":     round(texture_variance, 2),
                "margin":               raw_margin_percent,
                "probabilities": {
                    "Black Ballpen Ink": 0.0,
                    "Used Cooking Oil":  0.0,
                    "Mud":               0.0
                },
                "raw_model_output": {
                    "stain_type":       raw_predicted_label,
                    "confidence":       raw_confidence_percent,
                    "confidence_score": round(raw_max_confidence, 4),
                    "probabilities":    raw_probabilities
                },
                "guardrail": {
                    "is_overridden":       was_disambiguated,
                    "reason":              reject_tag,
                    "final_stain":         "Unidentified Object",
                    "is_clean_fabric":     is_clean_fabric,
                    "is_non_fabric_scene": is_non_fabric_scene
                },
                "fabric":               "Unidentified / N/A",
                "message":              rejection_message,
                "rejection_message":    rejection_message,
                "caution":              rejection_message,
                "steps":                [],
                "materials":            [],
                "recommendation": {
                    "id":            scan_id,
                    "status":        "inconclusive",
                    "is_classified": False,
                    "is_valid_fabric": False,
                    "stain_type":    "Unidentified Object",
                    "steps":         [],
                    "caution":       rejection_message,
                    "materials":     [],
                    "fabric_color":  "N/A",
                    "fabric_type":   "Unidentified / N/A"
                }
            }), 200

        # =========================================================
        # VALID PREDICTIONS (Both Layer 1 & Layer 2 checks passed)
        # =========================================================
        scan_id = fallback_scan_id
        try:
            metrics, scan_id = increment_scan_count(
                stain_name=predicted_label,
                fabric_name=f"{fabric_color} (100%)",
                confidence=confidence_percent,
                email=user_email,
                image=data.get("image", "")
            )
        except Exception as scan_err:
            print(f"[Predict] Warning: Failed to record confident scan: {scan_err}")

        client_ip = request.headers.get("X-Forwarded-For", request.remote_addr or "127.0.0.1").split(",")[0].strip()
        print(f"[PREDICT] [SUCCESS] CNN Inference completed: Stain='{predicted_label}' ({confidence_percent}%) | Fabric='{fabric_color}' | User='{user_email or 'anonymous'}' | IP={client_ip}")

        # Return authentic CNN model prediction with probability distribution, fabric-specific steps and caution
        return jsonify({
            "id":                   scan_id,
            "status":               "success",
            "is_classified":        True,
            "is_valid_fabric":      True,
            "stain_type":           predicted_label,
            "stain_classification": predicted_raw,
            "fabric_material":      "Cotton",
            "fabric_color":         fabric_color,
            "confidence":           confidence_percent,
            "confidence_score":     round(max_confidence, 4),
            "texture_variance":     round(texture_variance, 2),
            "margin":               margin_percent,
            "probabilities":        probabilities,
            "raw_model_output": {
                "stain_type":       raw_predicted_label,
                "confidence":       raw_confidence_percent,
                "confidence_score": round(raw_max_confidence, 4),
                "probabilities":    raw_probabilities
            },
            "guardrail": {
                "is_overridden":    was_disambiguated,
                "reason":           disambiguation_reason,
                "final_stain":      predicted_label,
                "metrics":          colorimetry_metrics
            },
            "stain":                predicted_label,
            "fabric":               f"{fabric_color} (100%)",
            "message":              f"Successfully recognized {predicted_label} on {fabric_color}.",
            "steps":                rec.get("steps", []),
            "caution":              rec.get("caution", ""),
            "materials":            rec.get("materials", []),
            "recommendation": {
                "id":           scan_id,
                "status":       "success",
                "is_classified": True,
                "is_valid_fabric": True,
                "stain_type":   predicted_label,
                "steps":        rec.get("steps", []),
                "caution":      rec.get("caution", ""),
                "materials":    rec.get("materials", []),
                "fabric_color": fabric_color
            }
        }), 200

    except Exception as unhandled_err:
        print(f"[Predict] Unhandled exception in /predict: {unhandled_err}\n{traceback.format_exc()}")
        return jsonify({
            "error": f"An unexpected error occurred during prediction: {str(unhandled_err)}",
            "status": "error"
        }), 500

if __name__ == "__main__":
    load_model(force_reload=True)
    # Run server dynamically binding to port from environment variable
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
