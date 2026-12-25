#!/usr/bin/env python3
"""
Web UI Studio for Bulk Watermark Removal with Seamless Texture Synthesis.
Run:
    python app.py
"""
import contextlib
import gc
import io
import json
import os
import re
import shutil
import sys
import threading
import time
import uuid
import zipfile
import webbrowser
from pathlib import Path

# Thread limits to prevent OpenBLAS issues on Windows and reduce RAM on cloud hosts
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import cv2
cv2.setNumThreads(1)
import numpy as np
from PIL import Image
from flask import Flask, jsonify, render_template, request, send_file, send_from_directory
from werkzeug.utils import secure_filename

# Import the core watermark removal engine
from lama_inpaint import (
    apply_lama_patches_b64,
    extract_lama_patches_b64,
    extract_mask_clusters_for_client,
)
from remover import full_watermark_and_logo_mask, inpaint

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
CLEANED_DIR = BASE_DIR / "cleaned"
THUMBS_DIR = BASE_DIR / "thumbs"
UPLOAD_DIR.mkdir(exist_ok=True)
CLEANED_DIR.mkdir(exist_ok=True)
THUMBS_DIR.mkdir(exist_ok=True)

app = Flask(__name__, template_folder=str(BASE_DIR / "templates"))
app.config["MAX_CONTENT_LENGTH"] = None  # Unlimited local upload size
app.config["MAX_FORM_PARTS"] = 10000
app.config["TEMPLATES_AUTO_RELOAD"] = True


@app.errorhandler(413)
def handle_too_large(e):
    return jsonify({"error": "Upload batch too large"}), 413

# On 512MB cloud tiers (Render/LOW_MEM=1), use low-memory textured inpainting to avoid 502 OOM kills.
# Set USE_LAMA=1 if hosting on >=1GB RAM.
LOW_MEM_MODE = bool(os.environ.get("RENDER") or os.environ.get("LOW_MEM") == "1")
INPAINT_METHOD = "lama" if (os.environ.get("USE_LAMA") == "1" or not LOW_MEM_MODE) else "ns"

# In-memory cache of uploaded items (backed by session-scoped disk storage)
ITEMS = {}
PROCESS_LOCK = threading.Lock()
THUMB_LOCK = threading.Lock()
LAST_PRUNE_TIME = 0.0
DETECT_CALL_COUNT = 0


def _get_session_id():
    raw = request.headers.get("X-Session-ID") or request.args.get("sid") or "local"
    sid = re.sub(r"[^a-zA-Z0-9_-]", "", str(raw))[:48]
    return sid or "local"


def _clean_path_for(orig_path: Path) -> Path:
    """Map an uploaded file path to its corresponding cleaned file path."""
    if orig_path.parent == UPLOAD_DIR:
        return CLEANED_DIR / f"clean_{orig_path.name}"
    sid = orig_path.parent.name
    return CLEANED_DIR / sid / f"clean_{orig_path.name}"


def _thumb_name(folder: str, rel_path: str, prefix: str = "") -> str:
    safe_rel = rel_path.replace("\\", "/").replace("/", "_")
    return f"{prefix}{folder}_{safe_rel}.jpg"


def _mask_cache_path(sid: str, item_id: str, retry: bool) -> Path:
    return THUMBS_DIR / f"mask_{sid}_{item_id}_{int(retry)}.png"


def _build_item_dict(orig_path: Path) -> dict | None:
    name = orig_path.name
    # Expect <36-char-uuid>_<filename>
    if len(name) > 37 and name[36] == "_":
        try:
            item_id = str(uuid.UUID(name[:36]))
            filename = name[37:] or name
        except ValueError:
            return None
    else:
        return None

    clean_path = _clean_path_for(orig_path)
    has_clean = clean_path.exists()

    try:
        with Image.open(orig_path) as im:
            w, h = im.size
    except Exception:
        return None

    rel_orig = orig_path.relative_to(UPLOAD_DIR).as_posix()
    rel_clean = clean_path.relative_to(CLEANED_DIR).as_posix() if has_clean else None

    return {
        "id": item_id,
        "filename": filename,
        "orig_path": orig_path,
        "clean_path": clean_path if has_clean else None,
        "originalUrl": f"/api/image/uploads/{rel_orig}",
        "previewUrl": f"/api/preview/uploads/{rel_orig}",
        "thumbUrl": f"/api/thumb/uploads/{rel_orig}",
        "cleanedUrl": f"/api/image/cleaned/{rel_clean}" if rel_clean else None,
        "cleanedPreviewUrl": f"/api/preview/cleaned/{rel_clean}" if rel_clean else None,
        "cleanedThumbUrl": f"/api/thumb/cleaned/{rel_clean}" if rel_clean else None,
        "status": "done" if has_clean else "pending",
        "width": w,
        "height": h,
        "size": orig_path.stat().st_size,
    }


def _to_client_item(item: dict) -> dict:
    return {
        "id": item["id"],
        "filename": item["filename"],
        "originalUrl": item["originalUrl"],
        "previewUrl": item["previewUrl"],
        "thumbUrl": item["thumbUrl"],
        "cleanedUrl": item["cleanedUrl"],
        "cleanedPreviewUrl": item["cleanedPreviewUrl"],
        "cleanedThumbUrl": item["cleanedThumbUrl"],
        "status": item["status"],
        "width": item["width"],
        "height": item["height"],
        "size": item["size"],
    }


def _find_orig_file(safe_id: str, sid: str) -> Path | None:
    search_dirs = [UPLOAD_DIR / sid]
    if sid == "local":
        search_dirs.append(UPLOAD_DIR)
    for d in search_dirs:
        if d.exists():
            matches = list(d.glob(f"{safe_id}_*"))
            if matches:
                return matches[0]
    return None


def _resolve_item(item_id, sid: str):
    if not item_id or not isinstance(item_id, str):
        return None
    try:
        safe_id = str(uuid.UUID(item_id))
    except ValueError:
        return None

    cache_key = f"{sid}:{safe_id}"
    cached = ITEMS.get(cache_key)
    if cached and cached["orig_path"].exists():
        return cached

    orig_path = _find_orig_file(safe_id, sid)
    if not orig_path:
        return None

    item = _build_item_dict(orig_path)
    if item:
        ITEMS[cache_key] = item
    return item


def _prune_stale_files(max_age_sec: int = 6 * 3600):
    """Remove old temporary files on cloud deployments so ephemeral disk stays bounded."""
    cutoff = time.time() - max_age_sec
    for root_dir in (UPLOAD_DIR, CLEANED_DIR, THUMBS_DIR):
        for p in root_dir.rglob("*"):
            if p.is_file():
                try:
                    if p.stat().st_mtime < cutoff:
                        p.unlink(missing_ok=True)
                except OSError:
                    pass
        for d in root_dir.iterdir():
            if d.is_dir():
                try:
                    if not any(d.iterdir()):
                        d.rmdir()
                except OSError:
                    pass


@app.route("/healthz")
def healthz():
    return jsonify({"status": "ok"})


@app.route("/")
def index():
    return render_template("index.html", use_client_lama=(INPAINT_METHOD != "lama"), initial_tab="remover")


@app.route("/collab")
def collab_page():
    return render_template("index.html", use_client_lama=(INPAINT_METHOD != "lama"), initial_tab="collab")


@app.route("/api/model")
def get_model():
    model_path = BASE_DIR / "models" / "inpainting_lama_2025jan.onnx"
    if not model_path.exists():
        return jsonify({"error": "Model file not found"}), 404
    resp = send_file(str(model_path), mimetype="application/octet-stream", conditional=True)
    resp.headers["Cache-Control"] = "public, max-age=31536000, immutable"
    return resp


@app.route("/api/items", methods=["GET"])
def list_items():
    sid = _get_session_id()
    files = []
    sess_upload_dir = UPLOAD_DIR / sid
    if sess_upload_dir.exists():
        files.extend(p for p in sess_upload_dir.iterdir() if p.is_file())
    if sid == "local":
        files.extend(p for p in UPLOAD_DIR.iterdir() if p.is_file())

    files.sort(key=lambda p: p.stat().st_mtime)
    client_items = []
    for orig_path in files:
        item = _build_item_dict(orig_path)
        if item:
            ITEMS[f"{sid}:{item['id']}"] = item
            client_items.append(_to_client_item(item))

    return jsonify({"items": client_items})


@app.route("/api/upload", methods=["POST"])
def upload_files():
    global LAST_PRUNE_TIME
    if LOW_MEM_MODE and (time.time() - LAST_PRUNE_TIME > 600):
        LAST_PRUNE_TIME = time.time()
        _prune_stale_files()

    sid = _get_session_id()
    sess_upload_dir = UPLOAD_DIR / sid
    sess_upload_dir.mkdir(parents=True, exist_ok=True)

    uploaded_files = request.files.getlist("files")
    if not uploaded_files:
        return jsonify({"error": "No files provided"}), 400

    req_ids = request.form.getlist("ids")
    results = []
    for idx, file in enumerate(uploaded_files):
        if not file or not file.filename:
            continue
        filename = secure_filename(file.filename)
        if not filename:
            filename = f"image_{uuid.uuid4().hex[:6]}.png"

        try:
            item_id = str(uuid.UUID(req_ids[idx])) if idx < len(req_ids) and req_ids[idx] else str(uuid.uuid4())
        except ValueError:
            item_id = str(uuid.uuid4())

        save_name = f"{item_id}_{filename}"
        orig_path = sess_upload_dir / save_name
        file.save(str(orig_path))

        item = _build_item_dict(orig_path)
        if not item:
            orig_path.unlink(missing_ok=True)
            continue

        ITEMS[f"{sid}:{item_id}"] = item
        results.append(_to_client_item(item))

    return jsonify({"uploaded": results})


def _finalize_cleaned_item(item: dict, clean_path: Path, rel_clean: str, cleaned: np.ndarray) -> dict:
    suf = clean_path.suffix.lower()
    if suf == ".png":
        cv2.imwrite(str(clean_path), cleaned, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    elif suf in (".jpg", ".jpeg"):
        cv2.imwrite(str(clean_path), cleaned, [cv2.IMWRITE_JPEG_QUALITY, 98])
    else:
        cv2.imwrite(str(clean_path), cleaned)
    _safe_unlink(THUMBS_DIR / _thumb_name("cleaned", rel_clean))
    _safe_unlink(THUMBS_DIR / _thumb_name("cleaned", rel_clean, prefix="prev_"))
    ver = int(time.time() * 1000)
    item["clean_path"] = clean_path
    item["cleanedUrl"] = f"/api/image/cleaned/{rel_clean}?v={ver}"
    item["cleanedPreviewUrl"] = f"/api/preview/cleaned/{rel_clean}?v={ver}"
    item["cleanedThumbUrl"] = f"/api/thumb/cleaned/{rel_clean}?v={ver}"
    item["status"] = "done"
    return {
        "success": True,
        "id": item["id"],
        "cleanedUrl": item["cleanedUrl"],
        "cleanedPreviewUrl": item["cleanedPreviewUrl"],
        "cleanedThumbUrl": item["cleanedThumbUrl"],
    }


@app.route("/api/prepare-patches", methods=["POST"])
def prepare_patches():
    sid = _get_session_id()
    data = request.get_json() or {}
    item_id = data.get("id")
    retry = bool(data.get("retry"))
    item = _resolve_item(item_id, sid)
    if not item:
        return jsonify({"error": "Invalid image ID (session expired or file not found)"}), 404

    orig_path = item["orig_path"]
    clean_path = _clean_path_for(orig_path)
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    rel_clean = clean_path.relative_to(CLEANED_DIR).as_posix()

    with PROCESS_LOCK:
        img = cv2.imread(str(orig_path))
        if img is None:
            return jsonify({"error": "Could not read image file"}), 500

        mask = full_watermark_and_logo_mask(img, enhanced=retry)
        if not np.any(mask > 0):
            payload = _finalize_cleaned_item(item, clean_path, rel_clean, img)
            payload["done"] = True
            del img, mask
            gc.collect()
            return jsonify(payload)

        # Cache tiny 1-bit PNG mask so apply-patches skips re-running all 4 detectors
        mask_path = _mask_cache_path(sid, item["id"], retry)
        cv2.imwrite(str(mask_path), mask, [cv2.IMWRITE_PNG_COMPRESSION, 1])

        patches = extract_lama_patches_b64(img, mask, enhanced=retry)
        del img, mask
        gc.collect()

    return jsonify({"success": True, "done": False, "enhanced": retry, "patches": patches})


@app.route("/api/apply-patches", methods=["POST"])
def apply_patches():
    sid = _get_session_id()
    data = request.get_json() or {}
    item_id = data.get("id")
    retry = bool(data.get("retry"))
    outputs = data.get("outputs") or []
    item = _resolve_item(item_id, sid)
    if not item:
        return jsonify({"error": "Invalid image ID (session expired or file not found)"}), 404

    orig_path = item["orig_path"]
    clean_path = _clean_path_for(orig_path)
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    rel_clean = clean_path.relative_to(CLEANED_DIR).as_posix()

    with PROCESS_LOCK:
        img = cv2.imread(str(orig_path))
        if img is None:
            return jsonify({"error": "Could not read image file"}), 500

        mask_path = _mask_cache_path(sid, item["id"], retry)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) if mask_path.exists() else None
        if mask is None or mask.shape[:2] != img.shape[:2]:
            mask = full_watermark_and_logo_mask(img, enhanced=retry)
        _safe_unlink(mask_path)

        try:
            cleaned = apply_lama_patches_b64(img, mask, outputs, enhanced=retry)
        except Exception as exc:
            del img, mask
            gc.collect()
            return jsonify({"error": str(exc)}), 400

        payload = _finalize_cleaned_item(item, clean_path, rel_clean, cleaned)
        del img, mask, cleaned
        gc.collect()

    return jsonify(payload)


@app.route("/api/detect-mask", methods=["POST"])
def detect_mask_endpoint():
    """Fast in-memory watermark mask detection on a JPEG preview with automatic enhanced fallback."""
    global DETECT_CALL_COUNT
    file = request.files.get("file")
    if not file:
        return jsonify({"error": "No preview file provided"}), 400

    try:
        orig_w = int(request.form.get("origW", "0"))
        orig_h = int(request.form.get("origH", "0"))
    except ValueError:
        return jsonify({"error": "Invalid image dimensions"}), 400
    retry = request.form.get("retry") == "1"

    raw = np.frombuffer(file.read(), dtype=np.uint8)
    lock_ctx = PROCESS_LOCK if LOW_MEM_MODE else contextlib.nullcontext()
    auto_enhanced = False
    with lock_ctx:
        small = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if small is None:
            del raw
            return jsonify({"error": "Could not decode preview image"}), 400

        if orig_w <= 0 or orig_h <= 0:
            orig_h, orig_w = small.shape[:2]

        mask_small = full_watermark_and_logo_mask(small, enhanced=retry)
        # Auto-retry with enhanced sensitivity in the same request if nothing found on first pass
        if not retry and not np.any(mask_small > 0):
            mask_enh = full_watermark_and_logo_mask(small, enhanced=True)
            if np.any(mask_enh > 0):
                mask_small = mask_enh
                auto_enhanced = True
            else:
                del mask_enh

        clusters = extract_mask_clusters_for_client(mask_small, orig_w, orig_h, enhanced=(retry or auto_enhanced))
        del raw, small, mask_small
        if LOW_MEM_MODE:
            DETECT_CALL_COUNT += 1
            if DETECT_CALL_COUNT % 20 == 0:
                gc.collect()

    return jsonify({"success": True, "clusters": clusters, "autoEnhanced": auto_enhanced})


@app.route("/api/process", methods=["POST"])
def process_image():
    sid = _get_session_id()
    data = request.get_json() or {}
    item_id = data.get("id")
    retry = bool(data.get("retry"))
    item = _resolve_item(item_id, sid)
    if not item:
        return jsonify({"error": "Invalid image ID (session expired or file not found)"}), 404

    orig_path = item["orig_path"]
    clean_path = _clean_path_for(orig_path)
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    rel_clean = clean_path.relative_to(CLEANED_DIR).as_posix()

    # Serialize AI inference only on 512MB cloud tiers; run parallel locally
    lock_ctx = PROCESS_LOCK if LOW_MEM_MODE else contextlib.nullcontext()
    with lock_ctx:
        img = cv2.imread(str(orig_path))
        if img is None:
            return jsonify({"error": "Could not read image file"}), 500

        # 1. Generate mask (retry mode widens coverage & lowers detection thresholds)
        mask = full_watermark_and_logo_mask(img, enhanced=retry)

        # 2. Run Erase engine (2-pass refinement when retry=True)
        cleaned = inpaint(img, mask, method=INPAINT_METHOD, enhanced=retry)

        # 3. Save cleaned output, clear stale thumbnail, and release large 2K arrays
        payload = _finalize_cleaned_item(item, clean_path, rel_clean, cleaned)
        del img, mask, cleaned
        gc.collect()

    return jsonify(payload)


@app.route("/api/image/<folder>/<path:filename>")
def get_image(folder, filename):
    safe_folder = UPLOAD_DIR if folder == "uploads" else CLEANED_DIR
    return send_from_directory(str(safe_folder), filename)


def _serve_resized_jpeg(folder: str, filename: str, max_dim: int, quality: int, prefix: str = ""):
    safe_folder = (UPLOAD_DIR if folder == "uploads" else CLEANED_DIR).resolve()
    src_path = (safe_folder / filename).resolve()
    if not src_path.is_relative_to(safe_folder) or not src_path.is_file():
        return jsonify({"error": "Not found"}), 404

    out_name = _thumb_name(folder, filename, prefix=prefix)
    out_path = THUMBS_DIR / out_name
    if not out_path.exists():
        with THUMB_LOCK:
            if not out_path.exists():
                try:
                    with Image.open(src_path) as im:
                        im.draft("RGB", (max_dim, max_dim))
                        im = im.convert("RGB")
                        im.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
                        im.save(out_path, format="JPEG", quality=quality)
                    gc.collect()
                except Exception:
                    return send_from_directory(str(safe_folder), filename)

    return send_from_directory(str(THUMBS_DIR), out_name)


@app.route("/api/thumb/<folder>/<path:filename>")
def get_thumb(folder, filename):
    return _serve_resized_jpeg(folder, filename, max_dim=420, quality=82, prefix="")


@app.route("/api/preview/<folder>/<path:filename>")
def get_preview(folder, filename):
    return _serve_resized_jpeg(folder, filename, max_dim=1280, quality=90, prefix="prev_")


def _safe_unlink(path: Path):
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


@app.route("/api/item/<item_id>", methods=["DELETE"])
def delete_item(item_id):
    sid = _get_session_id()
    try:
        safe_id = str(uuid.UUID(item_id))
    except ValueError:
        return jsonify({"error": "Invalid image ID"}), 400

    ITEMS.pop(f"{sid}:{safe_id}", None)
    orig_path = _find_orig_file(safe_id, sid)
    if orig_path:
        rel_orig = orig_path.relative_to(UPLOAD_DIR).as_posix()
        _safe_unlink(THUMBS_DIR / _thumb_name("uploads", rel_orig))
        _safe_unlink(THUMBS_DIR / _thumb_name("uploads", rel_orig, prefix="prev_"))
        clean_path = _clean_path_for(orig_path)
        if clean_path.exists():
            rel_clean = clean_path.relative_to(CLEANED_DIR).as_posix()
            _safe_unlink(THUMBS_DIR / _thumb_name("cleaned", rel_clean))
            _safe_unlink(THUMBS_DIR / _thumb_name("cleaned", rel_clean, prefix="prev_"))
            _safe_unlink(clean_path)
        _safe_unlink(orig_path)
    for r_flag in (False, True):
        _safe_unlink(_mask_cache_path(sid, safe_id, r_flag))

    return jsonify({"success": True})


@app.route("/api/download-all")
def download_all():
    sid = _get_session_id()
    cleaned_files = []
    sess_clean_dir = CLEANED_DIR / sid
    if sess_clean_dir.exists():
        cleaned_files.extend(p for p in sess_clean_dir.iterdir() if p.is_file() and p.name.startswith("clean_"))
    if sid == "local":
        cleaned_files.extend(p for p in CLEANED_DIR.iterdir() if p.is_file() and p.name.startswith("clean_"))

    cleaned_files.sort(key=lambda p: p.stat().st_mtime)
    if not cleaned_files:
        return jsonify({"error": "No cleaned images to download"}), 400

    memory_file = io.BytesIO()
    seen_names = {}
    # Use ZIP_STORED because PNG/JPG are already compressed (~10x faster ZIP generation)
    with zipfile.ZipFile(memory_file, "w", zipfile.ZIP_STORED) as zf:
        for clean_file in cleaned_files:
            # Strip clean_<uuid>_ prefix when present
            raw_name = clean_file.name[len("clean_"):]
            parts = raw_name.split("_", 1)
            orig_name = parts[1] if len(parts) == 2 and len(parts[0]) == 36 else raw_name
            base_arc = f"clean_{orig_name}"
            if base_arc in seen_names:
                seen_names[base_arc] += 1
                stem = Path(base_arc).stem
                suf = Path(base_arc).suffix
                arcname = f"{stem}_{seen_names[base_arc]}{suf}"
            else:
                seen_names[base_arc] = 1
                arcname = base_arc
            zf.write(str(clean_file), arcname=arcname)

    memory_file.seek(0)
    return send_file(
        memory_file,
        mimetype="application/zip",
        as_attachment=True,
        download_name="cleaned_images.zip"
    )


@app.route("/api/clear", methods=["POST"])
def clear_all():
    sid = _get_session_id()

    for root_dir in (UPLOAD_DIR, CLEANED_DIR):
        sess_dir = root_dir / sid
        if sess_dir.exists():
            shutil.rmtree(sess_dir, ignore_errors=True)
        if sid == "local":
            for f in root_dir.iterdir():
                if f.is_file():
                    _safe_unlink(f)

    # Remove thumbnails, previews, and mask cache for this session (all if local)
    if sid == "local":
        for ext in ("*.jpg", "*.png"):
            for f in THUMBS_DIR.glob(ext):
                _safe_unlink(f)
    else:
        for prefix in (f"uploads_{sid}_", f"cleaned_{sid}_", f"prev_uploads_{sid}_", f"prev_cleaned_{sid}_"):
            for f in THUMBS_DIR.glob(f"{prefix}*.jpg"):
                _safe_unlink(f)
        for f in THUMBS_DIR.glob(f"mask_{sid}_*.png"):
            _safe_unlink(f)

    for k in [k for k in ITEMS if k.startswith(f"{sid}:")]:
        ITEMS.pop(k, None)
    gc.collect()
    return jsonify({"success": True})


def _match_lab_tone(src, ref, strength=0.65):
    """Match brightness and color warmth of src to ref using LAB statistics."""
    src_lab = cv2.cvtColor(src, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref, cv2.COLOR_BGR2LAB).astype(np.float32)
    out_lab = src_lab.copy()
    for ch in range(3):
        s_mean, s_std = src_lab[:, :, ch].mean(), max(1e-5, src_lab[:, :, ch].std())
        r_mean, r_std = ref_lab[:, :, ch].mean(), max(1e-5, ref_lab[:, :, ch].std())
        transferred = (src_lab[:, :, ch] - s_mean) * (r_std / s_std) + r_mean
        out_lab[:, :, ch] = src_lab[:, :, ch] * (1.0 - strength) + transferred * strength
    out_lab = np.clip(out_lab, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR)


def _fit_cover(img, tw, th, zoom=1.0, pan_x=0.0, pan_y=0.0):
    """Resize and center-crop img to exactly (tw, th) with zoom (>=1.0) and pan (-100..100)."""
    ih, iw = img.shape[:2]
    zoom = max(1.0, min(3.0, float(zoom)))
    scale = max(tw / iw, th / ih) * zoom
    nw, nh = max(tw, int(round(iw * scale))), max(th, int(round(ih * scale)))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LANCZOS4 if scale > 1 else cv2.INTER_AREA)
    max_x = max(0, nw - tw)
    max_y = max(0, nh - th)
    x0 = int(round(max_x * (0.5 + max(-1.0, min(1.0, float(pan_x) / 100.0)) * 0.5)))
    y0 = int(round(max_y * (0.5 + max(-1.0, min(1.0, float(pan_y) / 100.0)) * 0.5)))
    x0 = max(0, min(max_x, x0))
    y0 = max(0, min(max_y, y0))
    return resized[y0:y0 + th, x0:x0 + tw]


def _hex_to_bgr(hex_str, default=(245, 240, 232)):
    s = (hex_str or "").strip().lstrip("#")
    if len(s) == 6:
        try:
            r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
            return (b, g, r)
        except ValueError:
            pass
    return default


@app.route("/api/collab", methods=["POST"])
def api_collab():
    """AI 2-Image Collab Editor for jewellery photos."""
    f_a = request.files.get("image_a")
    f_b = request.files.get("image_b")
    f_c = request.files.get("image_c")
    f_d = request.files.get("image_d")
    if not f_a and not f_b and not f_c and not f_d:
        return jsonify({"error": "At least one image is required"}), 400

    def _decode(f):
        if not f:
            return None
        return cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)

    imgs = [_decode(f_a), _decode(f_b), _decode(f_c), _decode(f_d)]

    layout = request.form.get("layout", "side_by_side")
    aspect = request.form.get("aspect", "1:1")
    gap = max(0, min(60, int(request.form.get("gap", "16") or 16)))
    bg_bgr = _hex_to_bgr(request.form.get("bg_color", "#f5f0e8"))
    is_preview = request.form.get("preview", "false").lower() == "true"

    transforms = []
    for s in ("a", "b", "c", "d"):
        transforms.append((
            float(request.form.get(f"zoom_{s}", "1.0") or 1.0),
            float(request.form.get(f"pan_x_{s}", "0") or 0),
            float(request.form.get(f"pan_y_{s}", "0") or 0),
        ))

    img_a, img_b, img_c, img_d = imgs
    (zoom_a, pan_x_a, pan_y_a), (zoom_b, pan_x_b, pan_y_b), (zoom_c, pan_x_c, pan_y_c), (zoom_d, pan_x_d, pan_y_d) = transforms

    resolution = (request.form.get("resolution", "1080p") or "1080p").strip().lower()
    if resolution not in ("1080p", "2k", "4k"):
        resolution = "1080p"

    fmt = (request.form.get("format", "jpg") or "jpg").strip().lower()
    if fmt == "jpeg":
        fmt = "jpg"
    if fmt not in ("jpg", "png", "webp"):
        fmt = "jpg"

    try:
        quality = int(round(float(request.form.get("quality", "95") or 95)))
    except ValueError:
        quality = 95
    quality = max(50, min(100, quality))

    aspect_res_sizes = {
        "1:1": {"1080p": (1080, 1080), "2k": (2048, 2048), "4k": (3840, 3840)},
        "4:5": {"1080p": (1080, 1350), "2k": (1638, 2048), "4k": (3072, 3840)},
        "3:4": {"1080p": (1080, 1440), "2k": (1536, 2048), "4k": (2880, 3840)},
        "2:3": {"1080p": (1080, 1620), "2k": (1365, 2048), "4k": (2560, 3840)},
        "A4": {"1080p": (1240, 1754), "2k": (1754, 2480), "4k": (2480, 3508)},
        "16:9": {"1080p": (1920, 1080), "2k": (2560, 1440), "4k": (3840, 2160)},
        "9:16": {"1080p": (1080, 1920), "2k": (1440, 2560), "4k": (2160, 3840)},
    }
    if aspect == "custom":
        try:
            raw_w = int(round(float(request.form.get("custom_w", "1200") or 1200)))
            raw_h = int(round(float(request.form.get("custom_h", "1200") or 1200)))
        except ValueError:
            raw_w, raw_h = 1200, 1200
        cw = max(200, min(8000, raw_w))
        ch = max(200, min(8000, raw_h))
    else:
        cw, ch = aspect_res_sizes.get(aspect, aspect_res_sizes["1:1"])[resolution]
    gap = max(0, int(round(gap * (cw / 1200.0))))
    if is_preview:
        scale_p = 640.0 / max(cw, ch)
        cw, ch = max(100, int(round(cw * scale_p))), max(100, int(round(ch * scale_p)))
        gap = max(0, int(round(gap * scale_p)))
    canvas = np.full((ch, cw, 3), bg_bgr, dtype=np.uint8)

    def _place(im, x, y, w, h, z, px, py):
        if im is not None and w > 0 and h > 0:
            canvas[y:y + h, x:x + w] = _fit_cover(im, w, h, z, px, py)

    if layout == "side_by_side":
        half_w = (cw - gap * 3) // 2
        inner_h = ch - gap * 2
        _place(img_a, gap, gap, half_w, inner_h, zoom_a, pan_x_a, pan_y_a)
        _place(img_b, gap * 2 + half_w, gap, half_w, inner_h, zoom_b, pan_x_b, pan_y_b)
    elif layout == "top_bottom":
        inner_w = cw - gap * 2
        half_h = (ch - gap * 3) // 2
        _place(img_a, gap, gap, inner_w, half_h, zoom_a, pan_x_a, pan_y_a)
        _place(img_b, gap, gap * 2 + half_h, inner_w, half_h, zoom_b, pan_x_b, pan_y_b)
    elif layout == "grid_3":
        half_w = (cw - gap * 3) // 2
        inner_h = ch - gap * 2
        half_h = (ch - gap * 3) // 2
        _place(img_a, gap, gap, half_w, inner_h, zoom_a, pan_x_a, pan_y_a)
        _place(img_b, gap * 2 + half_w, gap, half_w, half_h, zoom_b, pan_x_b, pan_y_b)
        _place(img_c, gap * 2 + half_w, gap * 2 + half_h, half_w, half_h, zoom_c, pan_x_c, pan_y_c)
    elif layout == "grid_3_right":
        half_w = (cw - gap * 3) // 2
        inner_h = ch - gap * 2
        half_h = (ch - gap * 3) // 2
        _place(img_a, gap * 2 + half_w, gap, half_w, inner_h, zoom_a, pan_x_a, pan_y_a)
        _place(img_b, gap, gap, half_w, half_h, zoom_b, pan_x_b, pan_y_b)
        _place(img_c, gap, gap * 2 + half_h, half_w, half_h, zoom_c, pan_x_c, pan_y_c)
    elif layout == "grid_3_top":
        inner_w = cw - gap * 2
        half_w = (cw - gap * 3) // 2
        half_h = (ch - gap * 3) // 2
        _place(img_a, gap, gap, inner_w, half_h, zoom_a, pan_x_a, pan_y_a)
        _place(img_b, gap, gap * 2 + half_h, half_w, half_h, zoom_b, pan_x_b, pan_y_b)
        _place(img_c, gap * 2 + half_w, gap * 2 + half_h, half_w, half_h, zoom_c, pan_x_c, pan_y_c)
    elif layout == "grid_3_col":
        col_w = (cw - gap * 4) // 3
        inner_h = ch - gap * 2
        _place(img_a, gap, gap, col_w, inner_h, zoom_a, pan_x_a, pan_y_a)
        _place(img_b, gap * 2 + col_w, gap, col_w, inner_h, zoom_b, pan_x_b, pan_y_b)
        _place(img_c, gap * 3 + col_w * 2, gap, col_w, inner_h, zoom_c, pan_x_c, pan_y_c)
    elif layout == "grid_4":
        half_w = (cw - gap * 3) // 2
        half_h = (ch - gap * 3) // 2
        _place(img_a, gap, gap, half_w, half_h, zoom_a, pan_x_a, pan_y_a)
        _place(img_b, gap * 2 + half_w, gap, half_w, half_h, zoom_b, pan_x_b, pan_y_b)
        _place(img_c, gap, gap * 2 + half_h, half_w, half_h, zoom_c, pan_x_c, pan_y_c)
        _place(img_d, gap * 2 + half_w, gap * 2 + half_h, half_w, half_h, zoom_d, pan_x_d, pan_y_d)
    elif layout == "ai_blend":
        if img_a is not None and img_b is not None:
            left = _fit_cover(img_a, cw, ch, zoom_a, pan_x_a, pan_y_a).astype(np.float32)
            right = _fit_cover(img_b, cw, ch, zoom_b, pan_x_b, pan_y_b).astype(np.float32)
            blend_w = max(40, cw // 5)
            x_start = (cw - blend_w) // 2
            alpha = np.zeros((1, cw, 1), dtype=np.float32)
            alpha[:, x_start + blend_w:, :] = 1.0
            alpha[:, x_start:x_start + blend_w, :] = np.linspace(0.0, 1.0, blend_w, dtype=np.float32).reshape(1, blend_w, 1)
            canvas = np.clip(left * (1.0 - alpha) + right * alpha, 0, 255).astype(np.uint8)
        elif img_a is not None:
            canvas = _fit_cover(img_a, cw, ch, zoom_a, pan_x_a, pan_y_a)
    elif layout == "pip":
        if img_a is not None:
            canvas = _fit_cover(img_a, cw, ch, zoom_a, pan_x_a, pan_y_a)
        if img_b is not None:
            pw, ph = int(cw * 0.36), int(ch * 0.36)
            margin = max(12, gap + 8)
            px, py = cw - pw - margin, ch - ph - margin
            border = 4 if is_preview else 6
            cv2.rectangle(canvas, (px - border, py - border), (px + pw + border, py + ph + border), bg_bgr, -1)
            canvas[py:py + ph, px:px + pw] = _fit_cover(img_b, pw, ph, zoom_b, pan_x_b, pan_y_b)

    texts_raw = request.form.get("texts_json")
    texts_list = []
    if texts_raw:
        try:
            texts_list = json.loads(texts_raw)
        except Exception:
            texts_list = []

    if texts_list:
        from PIL import Image, ImageDraw, ImageFont
        pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        for t in texts_list:
            txt = str(t.get("text") or "").strip()
            if not txt:
                continue
            tx = int(cw * (float(t.get("x", 50)) / 100.0))
            ty = int(ch * (float(t.get("y", 88)) / 100.0))
            t_size = max(12, int(float(t.get("size", 36)) * (cw / 1200.0)))
            t_col = t.get("color") or "#ffffff"
            is_bold = bool(t.get("bold", True))
            is_italic = bool(t.get("italic", False))
            font_pref = str(t.get("font") or "sans-serif").lower()
            if "serif" in font_pref and "sans" not in font_pref:
                fname = "georgiab.ttf" if is_bold else "georgia.ttf"
            elif "mono" in font_pref:
                fname = "courbd.ttf" if is_bold else "cour.ttf"
            elif "impact" in font_pref:
                fname = "impact.ttf"
            else:
                fname = "arialbi.ttf" if (is_bold and is_italic) else ("arialbd.ttf" if is_bold else ("ariali.ttf" if is_italic else "arial.ttf"))
            try:
                font = ImageFont.truetype(fname, t_size)
            except Exception:
                font = ImageFont.load_default()
            bbox = draw.textbbox((tx, ty), txt, font=font, anchor="mm")
            if t.get("bgOn"):
                bg_col = t.get("bgColor") or "#000000"
                pad_x, pad_y = max(12, int(t_size * 0.45)), max(8, int(t_size * 0.25))
                draw.rounded_rectangle(
                    [bbox[0] - pad_x, bbox[1] - pad_y, bbox[2] + pad_x, bbox[3] + pad_y],
                    radius=max(8, int(t_size * 0.22)),
                    fill=bg_col,
                )
            else:
                off = max(2, t_size // 18)
                draw.text((tx + off, ty + off), txt, font=font, fill=(0, 0, 0), anchor="mm")
            draw.text((tx, ty), txt, font=font, fill=t_col, anchor="mm")
            if t.get("underline"):
                uy = bbox[3] + max(2, t_size // 16)
                draw.line([(bbox[0], uy), (bbox[2], uy)], fill=t_col, width=max(2, t_size // 16))
        canvas = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    if fmt == "png":
        ok, buf = cv2.imencode(".png", canvas, [cv2.IMWRITE_PNG_COMPRESSION, 6])
        mime, ext = "image/png", "png"
    elif fmt == "webp":
        ok, buf = cv2.imencode(".webp", canvas, [cv2.IMWRITE_WEBP_QUALITY, quality])
        mime, ext = "image/webp", "webp"
    else:
        ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, quality])
        mime, ext = "image/jpeg", "jpg"
    if not ok:
        return jsonify({"error": "Failed to encode composite"}), 500
    return send_file(io.BytesIO(buf.tobytes()), mimetype=mime, download_name=f"jewellery_collab.{ext}")


def main():
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    headless = os.environ.get("HEADLESS") == "1" or bool(os.environ.get("SPACE_ID"))
    url = f"http://{host}:{port}"
    print(f"\n" + "=" * 60)
    print(f"  Images Editor Studio (AI Generative Erase)")
    print(f"  Running at: {url}")
    print(f"=" * 60 + "\n")

    if INPAINT_METHOD == "lama":
        # Pre-load LaMa AI model so processing starts immediately
        from lama_inpaint import get_lama
        lama = get_lama()
        print(f"  AI Erase Engine Ready: {lama.is_ready()}")
    else:
        print("  Low-Memory Textured Inpaint Engine Ready (ns)")

    if not headless and host in ("127.0.0.1", "localhost"):
        webbrowser.open(url)
    app.run(host=host, port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
