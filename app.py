#!/usr/bin/env python3
"""
Web UI Studio for Bulk Watermark Removal with Seamless Texture Synthesis.
Run:
    python app.py
"""
import gc
import io
import os
import sys
import threading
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

# In-memory database of uploaded items (backed by disk lookup for multi-worker resilience)
# { id: { "filename": str, "orig_path": Path, "clean_path": Path, "w": int, "h": int, "size": int } }
ITEMS = {}
PROCESS_LOCK = threading.Lock()
THUMB_LOCK = threading.Lock()


def _resolve_item(item_id):
    if not item_id or not isinstance(item_id, str):
        return None
    if item_id in ITEMS:
        item = ITEMS[item_id]
        if item["orig_path"] and item["orig_path"].exists():
            return item

    # Validate UUID-like id to prevent glob injection
    try:
        safe_id = str(uuid.UUID(item_id))
    except ValueError:
        return None

    matches = list(UPLOAD_DIR.glob(f"{safe_id}_*"))
    if not matches:
        return None

    orig_path = matches[0]
    filename = orig_path.name[len(safe_id) + 1:] or orig_path.name
    clean_path = CLEANED_DIR / f"clean_{orig_path.name}"
    if not clean_path.exists():
        clean_path = None

    try:
        with Image.open(orig_path) as im:
            w, h = im.size
    except Exception:
        w, h = 0, 0

    item = {
        "id": safe_id,
        "filename": filename,
        "orig_path": orig_path,
        "clean_path": clean_path,
        "w": w,
        "h": h,
        "size": orig_path.stat().st_size,
    }
    ITEMS[safe_id] = item
    return item


@app.route("/healthz")
def healthz():
    return jsonify({"status": "ok"})


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/upload", methods=["POST"])
def upload_files():
    uploaded_files = request.files.getlist("files")
    if not uploaded_files:
        return jsonify({"error": "No files provided"}), 400

    results = []
    for file in uploaded_files:
        if not file or not file.filename:
            continue
        filename = secure_filename(file.filename)
        if not filename:
            filename = f"image_{uuid.uuid4().hex[:6]}.png"

        item_id = str(uuid.uuid4())
        save_name = f"{item_id}_{filename}"
        orig_path = UPLOAD_DIR / save_name
        file.save(str(orig_path))

        # Read image header dimensions instantaneously without decoding full 2K pixels
        try:
            with Image.open(orig_path) as im:
                w, h = im.size
        except Exception:
            orig_path.unlink(missing_ok=True)
            continue

        size = orig_path.stat().st_size

        ITEMS[item_id] = {
            "id": item_id,
            "filename": filename,
            "orig_path": orig_path,
            "clean_path": None,
            "w": w,
            "h": h,
            "size": size,
        }

        results.append({
            "id": item_id,
            "filename": filename,
            "originalUrl": f"/api/image/uploads/{orig_path.name}",
            "thumbUrl": f"/api/thumb/uploads/{orig_path.name}",
            "width": w,
            "height": h,
            "size": size,
        })

    return jsonify({"uploaded": results})


@app.route("/api/process", methods=["POST"])
def process_image():
    data = request.get_json() or {}
    item_id = data.get("id")
    item = _resolve_item(item_id)
    if not item:
        return jsonify({"error": "Invalid image ID (session expired or file not found)"}), 404

    orig_path = item["orig_path"]
    clean_name = f"clean_{orig_path.name}"
    clean_path = CLEANED_DIR / clean_name

    # Serialize AI inference so peak RAM stays minimal on 512MB cloud tiers
    with PROCESS_LOCK:
        img = cv2.imread(str(orig_path))
        if img is None:
            return jsonify({"error": "Could not read image file"}), 500

        # 1. Generate precision mask for both watermark star and brand logos
        mask = full_watermark_and_logo_mask(img)

        # 2. Run Erase engine (LaMa locally / >=1GB RAM, memory-light textured NS on 512MB cloud tiers)
        cleaned = inpaint(img, mask, method=INPAINT_METHOD)

        # 3. Save cleaned output and immediately release large 2K arrays
        cv2.imwrite(str(clean_path), cleaned)
        del img, mask, cleaned
        gc.collect()

    item["clean_path"] = clean_path

    return jsonify({
        "success": True,
        "id": item_id,
        "cleanedUrl": f"/api/image/cleaned/{clean_path.name}",
        "cleanedThumbUrl": f"/api/thumb/cleaned/{clean_path.name}",
    })


@app.route("/api/image/<folder>/<filename>")
def get_image(folder, filename):
    safe_folder = UPLOAD_DIR if folder == "uploads" else CLEANED_DIR
    return send_from_directory(str(safe_folder), filename)


@app.route("/api/thumb/<folder>/<filename>")
def get_thumb(folder, filename):
    safe_folder = UPLOAD_DIR if folder == "uploads" else CLEANED_DIR
    src_path = safe_folder / filename
    if not src_path.exists():
        return jsonify({"error": "Not found"}), 404

    thumb_name = f"{folder}_{filename}.jpg"
    thumb_path = THUMBS_DIR / thumb_name
    if not thumb_path.exists():
        with THUMB_LOCK:
            if not thumb_path.exists():
                try:
                    with Image.open(src_path) as im:
                        im.draft("RGB", (420, 420))
                        im = im.convert("RGB")
                        im.thumbnail((420, 420), Image.Resampling.BILINEAR)
                        im.save(thumb_path, format="JPEG", quality=82)
                    gc.collect()
                except Exception:
                    return send_from_directory(str(safe_folder), filename)

    return send_from_directory(str(THUMBS_DIR), thumb_name)


@app.route("/api/download-all")
def download_all():
    # Collect all cleaned images from disk so multi-worker setups work reliably
    cleaned_files = sorted(
        [p for p in CLEANED_DIR.iterdir() if p.is_file() and p.name.startswith("clean_")],
        key=lambda p: p.stat().st_mtime,
    )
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
    for folder in (UPLOAD_DIR, CLEANED_DIR, THUMBS_DIR):
        for f in folder.iterdir():
            if f.is_file():
                f.unlink(missing_ok=True)
    ITEMS.clear()
    gc.collect()
    return jsonify({"success": True})


def main():
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    headless = os.environ.get("HEADLESS") == "1" or bool(os.environ.get("SPACE_ID"))
    url = f"http://{host}:{port}"
    print(f"\n" + "=" * 60)
    print(f"  Gemini Watermark Remover Studio (AI Generative Erase)")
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
