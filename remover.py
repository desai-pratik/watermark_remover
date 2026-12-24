#!/usr/bin/env python3
"""Image Watermark & Logo Remover - AI Generative Erase (LaMa ONNX)
Uses neural texture inpainting (like Windows Photos Erase / Magic Eraser) to cleanly
remove brand logos, ✦ sparkle watermarks, and AI badges without smudging or altering
any unmasked background, shadows, or jewelry.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import base64
import sys
import zlib
from pathlib import Path

import cv2
cv2.setNumThreads(1)
import numpy as np

from lama_inpaint import get_lama

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
BASE_DIR = Path(__file__).resolve().parent

# Official 128x128 4-pointed sparkle watermark template
_B64_SPARKLE = (
    b"eNqFVb9PFEEU3rsVNpGYK6+gOBIrC3MlsToSGwv/A2KgMHTkKqUAHEpLegqIlR0kRs6EhKUkEoOJiZpccCw0SnLr"
    b"koC3B8PM55v7sTtvCpxr7tt5v9+b7wXB4DwN2Clde/jMw1scBzschj2OK57+nfeevuEw8vxXPPw85fih4LjmydcS"
    b"ju+bNW7/gt83cMDS3ZcMBy3MMDyn5hmG/O7C6rlgePITXjH7QrMChIhZASsJvjIcG7gJjEHBvW8aJM59yUiTOgmU"
    b"pnHMCtBQout0qIRlLDkBRG0B4eiXJTbNoRtugr2VAt/V2xk6jvmfcYbXhcOqMNBxYXACn1lAc115JbqPi2q2AHTz"
    b"FkUUDZrYKtxDaGA/N0/WG2Y2r6h8g+14T1yNWgboFDE2Ri0RFL5CBznWogtsY9jS8EVK8WkkwwpVNbo2nuMBLhup"
    b"M6TIsNF3EG7QpSoyLNcIN0nlGaYGxc1waUUal/0ShzpGG9P4YFKLI93sf2gbhfTM1gon+INMapnSUI5PUG/JHMjK"
    b"kvl2UK5gF1IklIINa6ZEoSuYplokoYZ6MElyApmQOBdKnKKGWAnAHJlZbCrSiDFrk0FXZOR1dxH2nEjdQqzxFxVI"
    b"ElGwDlIaikiSnyuourJNwOGtKokvU75tEtwzLwOLKYYMRmbxzqOgLEjbRmt/6/NBKGLylJBxIH1H5Qip8iexlcHK"
    b"2mD2KUNptS4GbyOWpGpLPuh4ncLPKKiWHg77F7qmE/cGE7QgCayS0OnaqN9Q1l8n73/fm/wxei2UEn2Ro/moGSsR"
    b"5y+K8qQGIKeQe6CBTLE4GtiKTUVA55h8NU27oBSyRcdhh028dR9oBN1SusAVlZC8g6kk0mG025IidN5rmapjztz3"
    b"aPDLwWMp9eSjSzeouwRWomvj8gO1I3NxiybBJTwaacZXkzBPXD4pwawyfsNRj2OXHvotWeA4ZXw5BjA8LrHO5Jc1"
    b"X0CC8zdhzvd1b980rnz+/88+8XD1+ub9VfP2i79vfPnI25+Rv397N+/bsOPh357+1PDfP2vweNM="
)
_RAW_SPARKLE = zlib.decompress(base64.b64decode(_B64_SPARKLE))
SPARKLE_TEMPLATE = np.unpackbits(np.frombuffer(_RAW_SPARKLE, dtype=np.uint8)).reshape((128, 128)) * 255
_SPARKLE_FLOAT = cv2.GaussianBlur(SPARKLE_TEMPLATE.astype(np.float32) / 255.0, (3, 3), 0.7)
_VERIFY_TMPL_CACHE = {}


def _load_ai_badge_template():
    p = BASE_DIR / "ai_badge_template.png"
    if p.exists():
        return cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    return None


AI_BADGE_TEMPLATE = _load_ai_badge_template()


def detect_ai_badge_mask(img, enhanced=False):
    """Detect the translucent 'AI' pill badge in the bottom-right corner if present."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    if AI_BADGE_TEMPLATE is None:
        return mask

    roi_y = int(h * 0.88)
    roi_x = int(w * 0.88)
    roi = cv2.cvtColor(img[roi_y:, roi_x:], cv2.COLOR_BGR2GRAY)
    base_scale = min(h, w) / 1024.0

    best_score = -1.0
    best_box = None
    for mult in (0.9, 1.0, 1.1):
        scale = base_scale * mult
        tw = max(12, int(round(AI_BADGE_TEMPLATE.shape[1] * scale)))
        th = max(8, int(round(AI_BADGE_TEMPLATE.shape[0] * scale)))
        if tw >= roi.shape[1] or th >= roi.shape[0]:
            continue
        ts = cv2.resize(AI_BADGE_TEMPLATE, (tw, th), interpolation=cv2.INTER_AREA)
        res = cv2.matchTemplate(roi, ts, cv2.TM_CCOEFF_NORMED)
        _, mv, _, ml = cv2.minMaxLoc(res)
        if mv > best_score:
            best_score = mv
            best_box = (roi_x + ml[0], roi_y + ml[1], tw, th)

    thresh = 0.45 if enhanced else 0.56
    if best_score >= thresh and best_box is not None:
        bx, by, bw, bh = best_box
        pad_px = 8 if enhanced else 4
        pad = max(pad_px, int(round(pad_px * base_scale)))
        x1 = max(0, bx - pad)
        y1 = max(0, by - pad)
        x2 = min(w, bx + bw + pad)
        y2 = min(h, by + bh + pad)
        # Draw a rounded pill mask matching the AI badge shape
        cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)

    return mask


def _get_verify_templates(s, k_hp):
    """Build (and cache) scale-matched sparkle and distractor templates for shape verification."""
    key = (s, k_hp)
    cached = _VERIFY_TMPL_CACHE.get(key)
    if cached is not None:
        return cached

    ts = cv2.resize(_SPARKLE_FLOAT, (s, s), interpolation=cv2.INTER_AREA).astype(np.float32)
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    c0 = (s - 1) * 0.5
    inv_r = 2.0 / max(s, 1)
    dx = (xx - c0) * inv_r
    dy = (yy - c0) * inv_r
    r = np.sqrt(dx * dx + dy * dy)
    area = float(ts.sum())
    r_eq = np.sqrt(area / np.pi) * inv_r

    # Competing non-sparkle shapes (pearls, bokeh circles, highlights, diamonds, plus crosses)
    circ = cv2.GaussianBlur((r <= r_eq).astype(np.float32), (3, 3), 0.7)
    circ_sm = cv2.GaussianBlur((r <= r_eq * 0.76).astype(np.float32), (3, 3), 0.7)
    gauss = np.exp(-(r * r) / (2.0 * (r_eq * 0.70) ** 2)).astype(np.float32)
    d_eq = np.sqrt(area * 0.5) * inv_r
    diam = cv2.GaussianBlur(((np.abs(dx) + np.abs(dy)) <= d_eq).astype(np.float32), (3, 3), 0.7)
    plus_mask = ((np.abs(dx) <= 0.16) & (np.abs(dy) <= 0.90)) | ((np.abs(dy) <= 0.16) & (np.abs(dx) <= 0.90))
    plus = cv2.GaussianBlur(plus_mask.astype(np.float32), (3, 3), 0.7)

    def _zm_unit_hp(arr):
        hp = arr - cv2.GaussianBlur(arr, (k_hp, k_hp), 0)
        z = hp - hp.mean()
        n = float(np.sqrt((z * z).sum()))
        return (z / n) if n > 1e-6 else z

    ts_u = _zm_unit_hp(ts)
    distractors = (
        _zm_unit_hp(circ),
        _zm_unit_hp(circ_sm),
        _zm_unit_hp(gauss),
        _zm_unit_hp(diam),
        _zm_unit_hp(plus),
    )

    gx_t = cv2.Sobel(ts, cv2.CV_32F, 1, 0, ksize=3)
    gy_t = cv2.Sobel(ts, cv2.CV_32F, 0, 1, ksize=3)
    gx_c = cv2.Sobel(circ, cv2.CV_32F, 1, 0, ksize=3)
    gy_c = cv2.Sobel(circ, cv2.CV_32F, 0, 1, ksize=3)
    g_norm_t = float(np.sqrt((gx_t * gx_t + gy_t * gy_t).sum())) + 1e-6
    g_norm_c = float(np.sqrt((gx_c * gx_c + gy_c * gy_c).sum())) + 1e-6

    star_bin = (ts > 0.5).astype(np.uint8)
    rk1 = max(3, int(round(s * 0.04)) | 1)
    rk2 = max(rk1 + 4, int(round(s * 0.13)) | 1)
    k1 = np.ones((rk1, rk1), np.uint8)
    k2 = np.ones((rk2, rk2), np.uint8)
    in_ring = (cv2.erode(star_bin, k1) > 0) & (cv2.erode(star_bin, k2) == 0)
    out_ring = (cv2.dilate(star_bin, k2) > 0) & (cv2.dilate(star_bin, k1) == 0)
    if not np.any(in_ring):
        in_ring = star_bin > 0
    if not np.any(out_ring):
        out_ring = (cv2.dilate(star_bin, k2) > 0) & (star_bin == 0)

    half = s * 0.5
    quads = (
        (yy < half) & (xx < half),
        (yy < half) & (xx >= half),
        (yy >= half) & (xx < half),
        (yy >= half) & (xx >= half),
    )

    mag_t = np.sqrt(gx_t * gx_t + gy_t * gy_t)
    edge_m = mag_t > 0.25 * float(mag_t.max())
    nx = gx_t / np.maximum(mag_t, 1e-6)
    ny = gy_t / np.maximum(mag_t, 1e-6)

    val = (
        ts_u,
        distractors,
        gx_t / g_norm_t,
        gy_t / g_norm_t,
        gx_c / g_norm_c,
        gy_c / g_norm_c,
        in_ring,
        out_ring,
        quads,
        edge_m,
        nx,
        ny,
    )
    if len(_VERIFY_TMPL_CACHE) > 64:
        _VERIFY_TMPL_CACHE.clear()
    _VERIFY_TMPL_CACHE[key] = val
    return val


def _verify_sparkle_candidate(img_bgr, gray, x, y, s, mode="full", enhanced=False):
    """
    Strictly verify that (x, y, s, s) is a true semi-transparent white 4-pointed
    Gemini/Imagen sparkle watermark — NOT a pearl, bokeh light, diamond, gem,
    reflection, or fabric fold.
    """
    h, w = img_bgr.shape[:2]
    min_dim = min(h, w)
    if s < max(16, int(round(min_dim * 0.032))) or x < 0 or y < 0 or x + s > w or y + s > h:
        return False, 0.0

    k_hp = max(9, int(round(s * 0.45)) | 1)
    ts_u, distractors, gxt, gyt, gxc, gyc, in_ring, out_ring, quads, edge_m, nx, ny = _get_verify_templates(s, k_hp)

    # 1. Scale-proportional light pre-smoothing suppresses fabric weave/grain (e.g. linen, velvet)
    #    while keeping the 4-pointed sparkle crisp and intact.
    pg_raw = gray[y:y + s, x:x + s]
    sig = max(0.8, s * 0.02)
    ks = max(3, int(round(sig * 4.0)) | 1)
    pg = cv2.GaussianBlur(pg_raw, (ks, ks), sig)
    php = pg - cv2.GaussianBlur(pg, (k_hp, k_hp), 0)
    php_z = php - php.mean()
    php_n = float(np.sqrt((php_z * php_z).sum()))
    if php_n < 1e-4:
        return False, 0.0
    php_u = php_z / php_n

    hp_star = float((php_u * ts_u).sum())
    hp_circ = float((php_u * distractors[0]).sum())
    hp_max_d = max(float((php_u * d).sum()) for d in distractors)
    margin = hp_star - hp_max_d

    # Precompute edge orientation & alpha consistency (reused by both main and anchor checks)
    gx_p = cv2.Sobel(pg, cv2.CV_32F, 1, 0, ksize=3)
    gy_p = cv2.Sobel(pg, cv2.CV_32F, 0, 1, ksize=3)
    gp_n = float(np.sqrt((gx_p * gx_p + gy_p * gy_p).sum())) + 1e-6
    e_star = float((gx_p * gxt + gy_p * gyt).sum()) / gp_n
    e_circ = float((gx_p * gxc + gy_p * gyc).sum()) / gp_n

    patch_bgr = img_bgr[y:y + s, x:x + s].astype(np.float32)
    m_in = patch_bgr[in_ring].mean(axis=0)
    m_out = patch_bgr[out_ring].mean(axis=0)
    a_bgr = (m_in - m_out) / np.maximum(255.0 - m_out, 15.0)
    a_med = float(np.median(a_bgr))
    a_spread = float(a_bgr.max() - a_bgr.min())

    q_alphas = []
    for qm in quads:
        mi = in_ring & qm
        mo = out_ring & qm
        if np.any(mi) and np.any(mo):
            vin = patch_bgr[mi].mean(axis=0)
            vout = patch_bgr[mo].mean(axis=0)
            q_alphas.append(float(np.median((vin - vout) / np.maximum(255.0 - vout, 15.0))))
    q_pos = sum(1 for a in q_alphas if a > 0.025)

    # Exact pure-white alpha-blend fallback at known Gemini/Imagen corner anchors (e.g. split white stand)
    if mode == "primary" and len(q_alphas) == 4 and np.any(edge_m):
        proj = (gx_p * nx + gy_p * ny)
        b_frac = float((proj[edge_m] > 0).mean())
        q_gpos = sum(1 for qm in quads if np.any(edge_m & qm) and float(proj[edge_m & qm].mean()) > 0.5)
        if (
            hp_star >= 0.20
            and hp_star > hp_circ + 0.10
            and e_star >= 0.12
            and e_star > e_circ + 0.06
            and b_frac >= 0.68
            and q_gpos == 4
            and 0.15 <= a_med <= 0.90
            and a_spread <= 0.09
            and min(q_alphas) >= 0.10
            and (max(q_alphas) - min(q_alphas)) <= 0.22
        ):
            return True, hp_star + max(margin, 0.0) + 0.25

    if mode == "primary":
        min_hp = 0.28 if enhanced else 0.34
        min_marg = 0.08 if enhanced else 0.10
        min_a = 0.09 if enhanced else 0.10
    elif mode == "quad":
        min_hp = 0.34 if enhanced else 0.38
        min_marg = 0.10 if enhanced else 0.11
        min_a = 0.12 if enhanced else 0.14
    else:
        min_hp = 0.42 if enhanced else 0.48
        min_marg = 0.11 if enhanced else 0.12
        min_a = 0.12 if enhanced else 0.14

    # Small sparkles (< 5% of min dimension) must be crisp and unmistakable to avoid jewellery filigree FPs
    if mode != "primary" and s < min_dim * 0.050:
        min_hp = max(min_hp, 0.46 if enhanced else 0.50)
        min_marg = max(min_marg, 0.10 if enhanced else 0.11)

    max_spread = 0.22 if enhanced else 0.18
    if (
        hp_star < min_hp
        or margin < min_marg
        or e_star < 0.14
        or e_star <= e_circ + 0.04
        or not (min_a <= a_med <= 0.92)
        or a_spread > max_spread
        or q_pos < 3
    ):
        return False, 0.0

    return True, hp_star + margin


def _refine_sparkle_box(gray, x, y, s):
    """Fine-tune (x, y, s) on lightly smoothed native grayscale for pixel-tight mask alignment."""
    h, w = gray.shape[:2]
    pad = max(8, int(round(s * 0.18)))
    rx0, ry0 = max(0, x - pad), max(0, y - pad)
    rx1, ry1 = min(w, x + s + pad), min(h, y + s + pad)
    roi_g = gray[ry0:ry1, rx0:rx1]
    sig = max(0.8, s * 0.02)
    ks = max(3, int(round(sig * 4.0)) | 1)
    roi_s = cv2.GaussianBlur(roi_g, (ks, ks), sig)
    kh_r = max(9, int(round(s * 0.45)) | 1)
    roi_hp = roi_s - cv2.GaussianBlur(roi_s, (kh_r, kh_r), 0)

    best = (-1.0, x, y, s)
    for s_mult in (0.88, 0.92, 0.96, 1.00, 1.04, 1.08, 1.12):
        es = max(14, int(round(s * s_mult)))
        if es >= roi_hp.shape[0] or es >= roi_hp.shape[1]:
            continue
        ts = cv2.resize(_SPARKLE_FLOAT, (es, es), interpolation=cv2.INTER_AREA).astype(np.float32)
        ts_hp = ts - cv2.GaussianBlur(ts, (kh_r, kh_r), 0)
        res = cv2.matchTemplate(roi_hp, ts_hp, cv2.TM_CCOEFF_NORMED)
        _, mv, _, ml = cv2.minMaxLoc(res)
        if mv > best[0]:
            best = (float(mv), rx0 + ml[0], ry0 + ml[1], es)
    return best[1], best[2], best[3]


def _find_sparkle_matches(roi_gray, scales, thresh, ds=1.0, ox=0, oy=0):
    """Propose non-overlapping high-pass 4-pointed sparkle candidates in roi_gray above thresh."""
    candidates = []
    rh, rw = roi_gray.shape[:2]
    for es in scales:
        if es < 14 or es >= rh or es >= rw:
            continue
        ts = cv2.resize(_SPARKLE_FLOAT, (es, es), interpolation=cv2.INTER_AREA).astype(np.float32)
        kh_t = max(9, int(round(es * 0.45)) | 1)
        ts_hp = ts - cv2.GaussianBlur(ts, (kh_t, kh_t), 0)
        res = cv2.matchTemplate(roi_gray, ts_hp, cv2.TM_CCOEFF_NORMED)
        nms_k = max(3, (es // 2) | 1)
        local_max = cv2.dilate(res, np.ones((nms_k, nms_k), np.uint8))
        peaks = np.argwhere((res >= thresh) & (res == local_max))
        for py, px in peaks:
            candidates.append((
                float(res[py, px]),
                int(round((ox + px) * ds)),
                int(round((oy + py) * ds)),
                int(round(es * ds)),
            ))

    candidates.sort(key=lambda c: c[0], reverse=True)
    kept = []
    for score, x, y, s in candidates:
        cx, cy = x + s * 0.5, y + s * 0.5
        if all(
            abs(cx - (kx + ks * 0.5)) >= max(s, ks) * 0.45
            or abs(cy - (ky + ks * 0.5)) >= max(s, ks) * 0.45
            for _, kx, ky, ks in kept
        ):
            kept.append((score, x, y, s))
    return kept


def gemini_mask(shape, img=None, has_ai_badge=False, enhanced=False):
    """
    Generate tight pixel-accurate mask for all 4-pointed Gemini/Imagen sparkle watermarks (✦).
    Uses high-pass multi-scale proposal followed by strict discriminative shape + edge +
    additive-white verification so pearls, bokeh lights, diamonds, gems, and jewelry are
    NEVER falsely masked.
    """
    h, w = shape[:2]
    base_dim = min(h, w)
    mask = np.zeros((h, w), dtype=np.uint8)

    if img is None:
        star_dim = max(20, int(base_dim * 0.068))
        star = cv2.resize(SPARKLE_TEMPLATE, (star_dim, star_dim), interpolation=cv2.INTER_AREA)
        _, star_bin = cv2.threshold(star, 127, 255, cv2.THRESH_BINARY)
        dil_sz = max(3, int(round(star_dim * 0.03)) | 1)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_sz, dil_sz))
        star_tight = cv2.dilate(star_bin, k)
        cx = w - int(w * 0.16724)
        cy = h - int(h * 0.16700)
        x1 = cx - star_tight.shape[1] // 2
        y1 = cy - star_tight.shape[0] // 2
        x2 = x1 + star_tight.shape[1]
        y2 = y1 + star_tight.shape[0]
        sx1, sy1 = max(0, -x1), max(0, -y1)
        sx2 = star_tight.shape[1] - max(0, x2 - w)
        sy2 = star_tight.shape[0] - max(0, y2 - h)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        mask[y1:y2, x1:x2] = star_tight[sy1:sy2, sx1:sx2]
        return mask

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Fast coarse high-pass map (downscaled 2x only for large images > 1280px)
    ds = 2.0 if base_dim > 1280 else 1.0
    if ds > 1.0:
        g_prop = cv2.resize(
            gray,
            (max(1, int(round(w / ds))), max(1, int(round(h / ds)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        g_prop = gray
    ph, pw = g_prop.shape[:2]
    p_base = min(ph, pw)
    # Light pre-smooth suppresses fine fabric weave (linen/silk/velvet) during coarse proposal
    sig_p = max(0.8, p_base * 0.0012)
    ks_p = max(3, int(round(sig_p * 4.0)) | 1)
    g_prop_s = cv2.GaussianBlur(g_prop, (ks_p, ks_p), sig_p)
    kp = max(11, int(round(p_base * 0.03)) | 1)
    g_prop_hp = g_prop_s - cv2.GaussianBlur(g_prop_s, (kp, kp), 0)

    verified = []

    def _verify_and_add(cands, mode):
        for _, cx, cy, cs in cands:
            rx, ry, rs = _refine_sparkle_box(gray, cx, cy, cs)
            ok, vscore = _verify_sparkle_candidate(img, gray, rx, ry, rs, mode=mode, enhanced=enhanced)
            if ok:
                verified.append((vscore, rx, ry, rs))

    # 1. Known Gemini/Imagen corner anchors checked independently at native resolution:
    #    - (0.833w, 0.833h): standard Imagen watermark (~0.062-0.068 * min_dim)
    #    - (0.945w, 0.945h): smaller Gemini corner watermark (~0.042-0.048 * min_dim)
    anchors = (
        (0.16724, 0.16700, 0.068, (0.056, 0.062, 0.068, 0.074)),
        (0.05450, 0.05450, 0.046, (0.038, 0.042, 0.046, 0.052)),
    )
    prim_thresh = 0.19 if enhanced else 0.21
    for off_x, off_y, ref_frac, anchor_fracs in anchors:
        star_dim = max(18, int(round(base_dim * ref_frac)))
        cx_a = w - int(round(w * off_x))
        cy_a = h - int(round(h * off_y))
        pad_a = max(18, int(round(base_dim * 0.025)))
        ax0, ay0 = max(0, cx_a - star_dim // 2 - pad_a), max(0, cy_a - star_dim // 2 - pad_a)
        ax1, ay1 = min(w, cx_a + star_dim // 2 + pad_a), min(h, cy_a + star_dim // 2 + pad_a)
        if ax1 - ax0 < 24 or ay1 - ay0 < 24:
            continue
        roi_a = gray[ay0:ay1, ax0:ax1]
        sig_a = max(0.8, star_dim * 0.02)
        ks_a = max(3, int(round(sig_a * 4.0)) | 1)
        ka_r = max(9, int(round(star_dim * 0.45)) | 1)
        roi_as = cv2.GaussianBlur(roi_a, (ks_a, ks_a), sig_a)
        roi_a_hp = roi_as - cv2.GaussianBlur(roi_as, (ka_r, ka_r), 0)
        a_cands = []
        for f in anchor_fracs:
            es = max(16, int(round(base_dim * f)))
            if es >= roi_a_hp.shape[0] or es >= roi_a_hp.shape[1]:
                continue
            ts = cv2.resize(_SPARKLE_FLOAT, (es, es), interpolation=cv2.INTER_AREA).astype(np.float32)
            ts_hp = ts - cv2.GaussianBlur(ts, (ka_r, ka_r), 0)
            res = cv2.matchTemplate(roi_a_hp, ts_hp, cv2.TM_CCOEFF_NORMED)
            _, mv, _, ml = cv2.minMaxLoc(res)
            if mv >= prim_thresh:
                a_cands.append((float(mv), ax0 + ml[0], ay0 + ml[1], es))
        if a_cands:
            a_cands.sort(key=lambda c: c[0], reverse=True)
            _verify_and_add(a_cands, "primary")

    # 2. Bottom-right quadrant (covers shifted, smaller, portrait/landscape & extra corner sparkles)
    fracs = (0.028, 0.036, 0.046, 0.056, 0.068, 0.082) if enhanced else (0.032, 0.042, 0.052, 0.066, 0.080)
    p_scales = sorted({max(14, int(round(p_base * f))) for f in fracs})
    qx, qy = int(pw * 0.70), int(ph * 0.70)
    quad_cands = _find_sparkle_matches(g_prop_hp[qy:, qx:], p_scales, 0.22 if enhanced else 0.24, ds=ds, ox=qx, oy=qy)
    _verify_and_add(quad_cands, "quad")

    # 3. Full-image scan (catches extra/cropped/repositioned watermarks anywhere)
    full_cands = _find_sparkle_matches(g_prop_hp, p_scales, 0.34 if enhanced else 0.38, ds=ds, ox=0, oy=0)
    _verify_and_add(full_cands, "full")

    # Final NMS across verified detections and paint tight masks covering anti-aliased fringes
    verified.sort(key=lambda c: c[0], reverse=True)
    kept = []
    for vscore, mx, my, es in verified:
        mcx, mcy = mx + es * 0.5, my + es * 0.5
        if any(
            abs(mcx - (kx + ks * 0.5)) < max(es, ks) * 0.55
            and abs(mcy - (ky + ks * 0.5)) < max(es, ks) * 0.55
            for _, kx, ky, ks in kept
        ):
            continue
        kept.append((vscore, mx, my, es))

        ts = cv2.resize(_SPARKLE_FLOAT, (es, es), interpolation=cv2.INTER_AREA)
        sb = (ts >= 0.28).astype(np.uint8) * 255
        dil_mult = 0.08 if enhanced else 0.06
        dil_sz = max(9 if enhanced else 7, int(round(es * dil_mult)) | 1)
        k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_sz, dil_sz))
        sb = cv2.dilate(sb, k_dil)
        pad_d = dil_sz // 2
        # Pad canvas slightly so dilated tips aren't clipped at the box edge
        sx1, sy1 = max(0, mx - pad_d), max(0, my - pad_d)
        sx2, sy2 = min(w, mx + es + pad_d), min(h, my + es + pad_d)
        sb_full = np.zeros((es + 2 * pad_d, es + 2 * pad_d), dtype=np.uint8)
        sb_full[pad_d:pad_d + es, pad_d:pad_d + es] = (ts >= 0.28).astype(np.uint8) * 255
        sb_full = cv2.dilate(sb_full, k_dil)
        ox0 = sx1 - (mx - pad_d)
        oy0 = sy1 - (my - pad_d)
        mask[sy1:sy2, sx1:sx2] = np.maximum(
            mask[sy1:sy2, sx1:sx2],
            sb_full[oy0:oy0 + (sy2 - sy1), ox0:ox0 + (sx2 - sx1)],
        )

    return mask


def detect_box_lid_logo_mask(img):
    """
    Detect printed/embossed brand logo + crest on top-left box lid (e.g., SURYAN HERITAGE).
    Strictly checks for sharp letter strokes on a uniform warm matte lid so it NEVER
    touches marble veins, silk folds, wooden stands, or gold jewelry cords.
    """
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    base_scale = min(h, w) / 1024.0
    area_scale = base_scale ** 2

    lid_y = int(h * 0.14)
    lid_x = int(w * 0.44)
    lid = img[:lid_y, :lid_x]

    hsv = cv2.cvtColor(lid, cv2.COLOR_BGR2HSV)
    S = hsv[:, :, 1].astype(np.float32)
    RB = lid[:, :, 2].astype(np.float32) - lid[:, :, 0].astype(np.float32)

    med_S = float(np.median(S))
    med_RB = float(np.median(RB))
    mad_S = float(np.median(np.abs(S - med_S)))
    mad_RB = float(np.median(np.abs(RB - med_RB)))

    # Box lid paper has uniform warm color (med_S >= 40) with very low background variance
    if med_S < 40.0 or mad_S > 5.5 or mad_RB > 5.5:
        return mask

    gray = cv2.cvtColor(lid, cv2.COLOR_BGR2GRAY)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))

    gold_seed = ((S > med_S + 16.0) & (RB > med_RB + 10.0)).astype(np.uint8) * 255
    n, labels, stats, _ = cv2.connectedComponentsWithStats(gold_seed)

    sharp_boxes = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        bx, by, bw, bh = stats[i, 0], stats[i, 1], stats[i, 2], stats[i, 3]
        if int(15 * area_scale) < area < int(15000 * area_scale):
            if bw < int(w * 0.08) and bh < int(h * 0.08):
                comp_mask = (labels == i)
                if float(lap[comp_mask].mean()) >= 8.0:
                    sharp_boxes.append((bx, by, bx + bw, by + bh))

    # Require at least 4 sharp letter strokes before triggering
    if len(sharp_boxes) < 4:
        return mask

    # Tight cluster around detected letters, extended upward to top edge for the crest
    min_x = max(0, min(b[0] for b in sharp_boxes) - int(35 * base_scale))
    max_x = min(lid_x, max(b[2] for b in sharp_boxes) + int(35 * base_scale))
    min_y = 0  # Include crest above the top text line
    max_y = min(lid_y, max(b[3] for b in sharp_boxes) + int(22 * base_scale))

    roi = lid[min_y:max_y, min_x:max_x]
    roi_S = S[min_y:max_y, min_x:max_x]
    roi_RB = RB[min_y:max_y, min_x:max_x]
    roi_L = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    med_L = float(np.median(roi_L))

    # Inside the confirmed logo cluster, capture gold ink, crest gray strokes, and bright bevels
    logo_raw = (
        ((roi_S > med_S + 10.0) & (roi_RB > med_RB + 6.0))
        | (roi_L > med_L + 13.0)
        | (roi_L < med_L - 14.0)
    ).astype(np.uint8) * 255

    # Remove tiny fabric weave speckles
    n_r, lab_r, st_r, _ = cv2.connectedComponentsWithStats(logo_raw)
    clean_roi = np.zeros_like(logo_raw)
    min_speck = max(5, int(8 * area_scale))
    for i in range(1, n_r):
        if st_r[i, cv2.CC_STAT_AREA] >= min_speck:
            clean_roi[lab_r == i] = 255

    dil_sz = max(5, int(round(11 * base_scale)) | 1)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_sz, dil_sz))
    clean_roi = cv2.dilate(clean_roi, k, iterations=1)

    mask[min_y:max_y, min_x:max_x] = clean_roi
    return mask


def detect_dark_header_text_mask(img):
    """
    Detect crisp bright editorial header text (e.g., LUXE BRIDE / CELESTIAL HERITAGE)
    placed on dark/dim header backgrounds (y < 0.16h). Never touches bright backgrounds or jewelry.
    """
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    base_scale = min(h, w) / 1024.0
    area_scale = base_scale ** 2

    top_h = int(h * 0.17)
    top = img[:top_h, :]
    hsv = cv2.cvtColor(top, cv2.COLOR_BGR2HSV)
    V = hsv[:, :, 2]
    S = hsv[:, :, 1]

    # Only run when the top strip is predominantly dark/moody (never bright marble/silk)
    if float(np.median(V)) > 125.0:
        return mask

    gray = cv2.cvtColor(top, cv2.COLOR_BGR2GRAY)
    open_sz = max(35, int(round(85 * base_scale)) | 1)
    bg_open = cv2.morphologyEx(gray, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (open_sz, open_sz)))
    diff = cv2.subtract(gray, bg_open)
    bright_text = ((V > 165) & (S < 155) & (diff > 28)).astype(np.uint8) * 255

    n, labels, stats, _ = cv2.connectedComponentsWithStats(bright_text)
    letter_comps = []
    min_x1, max_x2 = w, 0
    top_band_count = 0
    for i in range(1, n):
        area, bx, by, bw, bh = stats[i, 4], stats[i, 0], stats[i, 1], stats[i, 2], stats[i, 3]
        if int(15 * area_scale) < area < int(35000 * area_scale) and bw < int(w * 0.16) and bh < int(h * 0.15):
            letter_comps.append(i)
            min_x1 = min(min_x1, bx)
            max_x2 = max(max_x2, bx + bw)
            if by < int(h * 0.06):
                top_band_count += 1

    # Must span horizontally like a header banner (not a localized pearl cluster)
    if len(letter_comps) < 5 or (max_x2 - min_x1) < int(w * 0.35) or top_band_count < 3:
        return mask

    text_mask = np.zeros_like(bright_text)
    for i in letter_comps:
        text_mask[labels == i] = 255

    dil_sz = max(5, int(round(7 * base_scale)) | 1)
    text_mask = cv2.dilate(text_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_sz, dil_sz)))
    mask[:top_h, :] = text_mask
    return mask


def full_watermark_and_logo_mask(img, enhanced=False):
    """
    Detects:
      1. ✦ Sparkle watermark (and 'AI' corner badge if present)
      2. Box lid brand logos (e.g., SURYAN HERITAGE + crest)
      3. Editorial bright header text on dark headers (e.g., LUXE BRIDE)
    Leaves all jewelry, cords, pearls, and clean backgrounds completely untouched.
    """
    ai_mask = detect_ai_badge_mask(img, enhanced=enhanced)
    has_ai = bool(np.any(ai_mask > 0))

    star_mask = gemini_mask(img.shape, img=img, has_ai_badge=has_ai, enhanced=enhanced)
    lid_mask = detect_box_lid_logo_mask(img)
    header_mask = detect_dark_header_text_mask(img)

    mask = cv2.bitwise_or(star_mask, ai_mask)
    mask = cv2.bitwise_or(mask, lid_mask)
    mask = cv2.bitwise_or(mask, header_mask)

    if enhanced and np.any(mask > 0):
        # Expand mask slightly on retry to eliminate faint halos or anti-aliased fringes
        h, w = img.shape[:2]
        halo_sz = max(5, int(round(min(h, w) * 0.005)) | 1)
        k_halo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (halo_sz, halo_sz))
        mask = cv2.dilate(mask, k_halo)

    return mask


def _unblend_sparkle_regions(output, bin_mask, enhanced=False):
    """
    Recover original background/texture under semi-transparent Gemini ✦ sparkle watermarks
    via reverse alpha-unblending, preserving sharp edges (e.g., frames, jewelry) without
    smearing while keeping memory footprint minimal for 512MB cloud tiers.
    Returns the remaining mask pixels that still need standard inpainting.
    """
    h, w = output.shape[:2]
    base_dim = min(h, w)
    star_dim = max(20, int(base_dim * 0.070))
    remaining_mask = bin_mask.copy()

    pad = 16
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(bin_mask)
    regions = []
    for i in range(1, num_labels):
        bx, by, bw, bh, _ = stats[i]
        regions.append((
            max(0, bx - pad),
            max(0, by - pad),
            min(w, bx + bw + pad),
            min(h, by + bh + pad),
            (0.38, 1.15),
            0.30,
        ))

    for x0, y0, x1, y1, (smin, smax), min_mv in regions:
        if x1 - x0 < 24 or y1 - y0 < 24:
            continue
        if not np.any(remaining_mask[y0:y1, x0:x1] > 0):
            continue

        roi_g = cv2.cvtColor(output[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
        k_hp = max(15, (star_dim // 4) | 1)
        roi_hp = roi_g - cv2.GaussianBlur(roi_g, (k_hp, k_hp), 0)
        best = (-1.0, 0, 0, 0)
        for mult in np.linspace(smin, smax, 8):
            d = max(16, int(round(star_dim * mult)))
            if d >= roi_g.shape[0] or d >= roi_g.shape[1]:
                continue
            ts = cv2.resize(SPARKLE_TEMPLATE, (d, d), interpolation=cv2.INTER_AREA).astype(np.float32)
            ts_hp = ts - cv2.GaussianBlur(ts, (k_hp, k_hp), 0)
            res = cv2.matchTemplate(roi_hp, ts_hp, cv2.TM_CCOEFF_NORMED)
            _, mv, _, ml = cv2.minMaxLoc(res)
            if mv > best[0]:
                best = (mv, d, x0 + ml[0], y0 + ml[1])

        mv, d, px1, py1 = best
        thresh_mv = max(0.24, min_mv - 0.06) if enhanced else min_mv
        if mv < thresh_mv or d <= 0:
            continue
        if px1 < 0 or py1 < 0 or px1 + d > w or py1 + d > h:
            continue
        if not np.any(remaining_mask[py1:py1 + d, px1:px1 + d] > 0):
            continue

        ts = cv2.resize(_SPARKLE_FLOAT, (d, d), interpolation=cv2.INTER_AREA).astype(np.float32)
        patch = output[py1:py1 + d, px1:px1 + d].astype(np.float32)

        # Confirm the matched patch actually correlates better with a 4-pointed sparkle than a circle
        yy_u, xx_u = np.mgrid[0:d, 0:d].astype(np.float32)
        c_u = (d - 1) * 0.5
        r_u = np.sqrt((xx_u - c_u) ** 2 + (yy_u - c_u) ** 2)
        r_eq_u = np.sqrt(float(ts.sum()) / np.pi)
        circ_u = (r_u <= r_eq_u).astype(np.float32)
        pg_u = cv2.cvtColor(output[py1:py1 + d, px1:px1 + d], cv2.COLOR_BGR2GRAY).astype(np.float32)
        pg_hp_u = pg_u - cv2.GaussianBlur(pg_u, (k_hp, k_hp), 0)
        ts_hp_u = ts - cv2.GaussianBlur(ts, (k_hp, k_hp), 0)
        circ_hp_u = circ_u - cv2.GaussianBlur(circ_u, (k_hp, k_hp), 0)

        def _ncc_local(a, b):
            az, bz = a - a.mean(), b - b.mean()
            den = np.sqrt(float((az * az).sum() * (bz * bz).sum()))
            return float((az * bz).sum() / den) if den > 1e-6 else 0.0

        if _ncc_local(pg_hp_u, ts_hp_u) <= _ncc_local(pg_hp_u, circ_hp_u) + 0.05:
            continue

        in_m = ts > 0.85
        out_m = (cv2.dilate((ts > 0.05).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0) & (ts < 0.02)
        if not np.any(in_m) or not np.any(out_m):
            continue

        m_in = patch[in_m].mean(axis=0)
        m_out = patch[out_m].mean(axis=0)
        alphas = (m_in - m_out) / np.maximum(255.0 - m_out, 20.0)
        alpha_raw = float(np.median(alphas))
        if alpha_raw < 0.14 or alpha_raw > 0.72:
            continue

        alpha_est = float(np.clip(alpha_raw + (0.04 if enhanced else 0.0), 0.24, 0.48))

        # 1. Reverse alpha unblend: I_orig = (I_wm - a * 255) / (1 - a)
        ts_soft = cv2.GaussianBlur(ts, (3, 3), 0.5)
        a = np.clip(ts_soft * alpha_est, 0.0, 0.88)[:, :, None]
        unblended = np.clip((patch - a * 255.0) / np.maximum(1.0 - a, 0.12), 0, 255).astype(np.uint8)

        # 2. Clean 2px star perimeter anti-aliasing seam
        star_u8 = (ts > 0.40).astype(np.uint8) * 255
        seam = (cv2.dilate(star_u8, np.ones((5, 5), np.uint8)) - cv2.erode(star_u8, np.ones((3, 3), np.uint8))) > 0
        u_seam = cv2.inpaint(unblended, seam.astype(np.uint8) * 255, 2, cv2.INPAINT_TELEA)
        unblended[seam] = u_seam[seam]

        # 3. Blend flat low-detail regions (e.g. plain wall tips) toward smooth NS while keeping textured/edge regions 100% unblended
        pad_ctx = min(48, px1, py1, w - (px1 + d), h - (py1 + d))
        if pad_ctx >= 8:
            ctx = output[py1 - pad_ctx:py1 + d + pad_ctx, px1 - pad_ctx:px1 + d + pad_ctx].copy()
            ctx[pad_ctx:pad_ctx + d, pad_ctx:pad_ctx + d] = unblended
            ctx_mask = np.zeros(ctx.shape[:2], dtype=np.uint8)
            ctx_mask[pad_ctx:pad_ctx + d, pad_ctx:pad_ctx + d] = cv2.dilate(star_u8, np.ones((5, 5), np.uint8))
            ctx_ns = cv2.inpaint(ctx, ctx_mask, 4, cv2.INPAINT_NS)[pad_ctx:pad_ctx + d, pad_ctx:pad_ctx + d]

            ug = cv2.cvtColor(unblended, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(ug, 40, 120)
            edge_near = cv2.dilate(edges, np.ones((15, 15), np.uint8)) > 0
            flat_mask = (ts > 0.15) & (~edge_near)
            flat_blend = cv2.GaussianBlur(flat_mask.astype(np.float32), (9, 9), 2.5)[:, :, None]
            hybrid = np.clip(
                ctx_ns.astype(np.float32) * flat_blend + unblended.astype(np.float32) * (1.0 - flat_blend),
                0,
                255,
            ).astype(np.uint8)
        else:
            hybrid = unblended

        # Write back only inside both the star footprint and the original mask, then clear remaining_mask
        apply_m = ((ts > 0.08) | seam) & (bin_mask[py1:py1 + d, px1:px1 + d] > 0)
        patch_out = output[py1:py1 + d, px1:px1 + d]
        patch_out[apply_m] = hybrid[apply_m]
        clear_m = cv2.dilate(apply_m.astype(np.uint8) * 255, np.ones((15, 15), np.uint8)) > 0
        remaining_mask[py1:py1 + d, px1:px1 + d][clear_m] = 0

    return remaining_mask


def _inpaint_fast_textured(img, mask, radius=3, flag=cv2.INPAINT_NS, enhanced=False):
    """
    Memory-light local-crop inpainting with reverse alpha-unblending for Gemini sparkles
    and surrounding micro-texture matching for opaque logos.
    Runs in ~20-60ms with minimal RAM and preserves 100% of unmasked pixels.
    """
    h, w = img.shape[:2]
    output = img.copy()
    bin_mask = _unblend_sparkle_regions(output, (mask > 0).astype(np.uint8) * 255, enhanced=enhanced)
    if not np.any(bin_mask > 0):
        return output

    cluster_sz = max(21, int(min(h, w) * 0.025)) | 1
    k_cluster = cv2.getStructuringElement(cv2.MORPH_RECT, (cluster_sz, cluster_sz))
    clustered = cv2.dilate(bin_mask, k_cluster)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clustered, connectivity=8)

    rng = np.random.default_rng(42)

    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < 10:
            continue
        cluster_region = (labels == i)
        ys, xs = np.where((bin_mask > 0) & cluster_region)
        if len(xs) == 0:
            continue

        bx1, by1, bx2, by2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        pad_max = 128 if enhanced else 96
        pad_min = 48 if enhanced else 32
        pad = max(pad_min, min(pad_max, max(bx2 - bx1, by2 - by1)))
        x1, y1 = max(0, bx1 - pad), max(0, by1 - pad)
        x2, y2 = min(w, bx2 + pad), min(h, by2 + pad)

        patch = output[y1:y2, x1:x2]
        pmask = np.where(cluster_region[y1:y2, x1:x2], bin_mask[y1:y2, x1:x2], 0).astype(np.uint8)
        inpainted = cv2.inpaint(patch, pmask, max(radius, 5) if enhanced else radius, flag)
        if enhanced:
            # Second refinement pass blending Telea smoothing over the inner core
            pass2 = cv2.inpaint(inpainted, pmask, 3, cv2.INPAINT_TELEA)
            inpainted = cv2.addWeighted(inpainted, 0.5, pass2, 0.5, 0)

        # Match subtle local film/fabric grain from adjacent clean ring pixels
        ring_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23 if enhanced else 19, 23 if enhanced else 19))
        ring = (cv2.dilate(pmask, ring_k) > 0) & (pmask == 0)
        m_bool = pmask > 0
        if np.any(ring):
            pf = patch.astype(np.float32)
            hf = pf - cv2.GaussianBlur(pf, (7, 7), 1.5)
            grain_std = np.clip(np.std(hf[ring], axis=0), 0.0, 9.0)
            noise = rng.normal(0.0, 1.0, size=inpainted.shape).astype(np.float32) * grain_std
            noise = cv2.GaussianBlur(noise, (3, 3), 0.6)
            textured = np.clip(inpainted.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        else:
            textured = inpainted

        patch_out = patch.copy()
        patch_out[m_bool] = textured[m_bool]
        output[y1:y2, x1:x2] = patch_out

    return output


def inpaint(img, mask, radius=3, method="lama", enhanced=False):
    """
    Erase masked watermarks/logos using AI Generative Erase (LaMa ONNX).
    Falls back to fast local-crop OpenCV Navier-Stokes + micro-texture synthesis
    when method != 'lama' or LaMa is unavailable.
    Unmasked pixels remain 100.0% pixel-identical to the original image.
    """
    if not np.any(mask > 0):
        return img.copy()

    if method == "lama":
        lama = get_lama()
        if lama.is_ready():
            return lama.inpaint(img, mask, enhanced=enhanced)

    flag = cv2.INPAINT_NS if method == "ns" else cv2.INPAINT_TELEA
    return _inpaint_fast_textured(img, mask, radius=radius, flag=flag, enhanced=enhanced)


def process(path, out, args):
    img = cv2.imread(str(path))
    if img is None:
        print(f"[ERROR] Cannot read image: {path}", file=sys.stderr)
        return False

    mask = full_watermark_and_logo_mask(img)
    res = inpaint(img, mask, method="lama")

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), res)
    return True


def main():
    p = argparse.ArgumentParser(description="Image Watermark & Logo Remover (AI Erase)")
    p.add_argument("input", help="image file or folder")
    p.add_argument("-o", "--output", help="output file or folder")
    p.add_argument("-g", "--gemini", action="store_true", default=True, help="remove watermark (default)")
    p.add_argument("--radius", type=int, default=2, help="fallback inpaint radius")
    args = p.parse_args()

    inp = Path(args.input)
    if inp.is_file():
        out = Path(args.output) if args.output else inp.with_name(f"{inp.stem}_clean{inp.suffix}")
        process(inp, out, args)
    elif inp.is_dir():
        out_dir = Path(args.output) if args.output else inp.with_name(f"{inp.name}_clean")
        files = [f for f in inp.rglob("*") if f.suffix.lower() in EXTS]
        for f in files:
            rel = f.relative_to(inp)
            process(f, out_dir / rel, args)
    print("Done!")


if __name__ == "__main__":
    main()
