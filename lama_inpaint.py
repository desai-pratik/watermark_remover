import base64
import os
import cv2
import numpy as np


class LamaInpainter:
    def __init__(self, model_path=None):
        models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
        fast_path = os.path.join(models_dir, "inpainting_lama_2025jan.onnx")
        fallback_path = os.path.join(models_dir, "lama.onnx")
        if model_path is not None:
            self.model_path = model_path
        elif os.path.exists(fast_path) and os.path.getsize(fast_path) > 50 * 1024 * 1024:
            self.model_path = fast_path
        else:
            self.model_path = fallback_path
        self.session = None
        self.input_names = []
        self.output_names = []
        self._init_session()

    def _init_session(self):
        if os.path.exists(self.model_path) and os.path.getsize(self.model_path) > 50 * 1024 * 1024:
            try:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                low_mem = bool(os.environ.get("RENDER") or os.environ.get("LOW_MEM") == "1")
                opts.intra_op_num_threads = 1 if low_mem else 4
                opts.inter_op_num_threads = 1
                if low_mem:
                    opts.enable_cpu_mem_arena = False
                opts.log_severity_level = 3
                # Only Carve/lama.onnx hits the DFT shape-inference bug; 2025jan supports ORT_ENABLE_ALL!
                if os.path.basename(self.model_path) == "lama.onnx":
                    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
                else:
                    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self.session = ort.InferenceSession(
                    self.model_path, opts, providers=["CPUExecutionProvider"]
                )
                self.input_names = [inp.name for inp in self.session.get_inputs()]
                self.output_names = [out.name for out in self.session.get_outputs()]
            except Exception as e:
                print(f"[LaMa] Failed to initialize ONNX session: {e}")
                self.session = None

    def is_ready(self) -> bool:
        return self.session is not None

    def _run_512(self, img_512_bgr: np.ndarray, mask_512: np.ndarray) -> np.ndarray:
        """Run fixed 512x512 LaMa inference. Input [0..1] float32 -> Output [0..255] uint8 BGR."""
        rgb = cv2.cvtColor(img_512_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img_t = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]
        mask_t = (mask_512 > 0).astype(np.float32)[np.newaxis, np.newaxis, ...]

        outputs = self.session.run(
            self.output_names,
            {self.input_names[0]: img_t, self.input_names[1]: mask_t},
        )
        res = outputs[0][0]
        if res.shape[0] == 3:
            res = np.transpose(res, (1, 2, 0))

        # Carve/LaMa-ONNX outputs [0..255] directly; handle [0..1] just in case
        if res.max() <= 2.0 and res.min() >= -0.5:
            res = res * 255.0
        res = np.clip(res, 0, 255).astype(np.uint8)
        return cv2.cvtColor(res, cv2.COLOR_RGB2BGR)

    def inpaint_patch(self, patch_bgr: np.ndarray, patch_mask: np.ndarray) -> np.ndarray:
        """Inpaint a local square patch of arbitrary size using the 512x512 LaMa model."""
        if self.session is None:
            self._init_session()
        if self.session is None:
            return cv2.inpaint(patch_bgr, patch_mask, 3, cv2.INPAINT_TELEA)

        ph, pw = patch_bgr.shape[:2]
        if ph == 512 and pw == 512:
            return self._run_512(patch_bgr, patch_mask)

        interp_down = cv2.INTER_AREA if (ph > 512 or pw > 512) else cv2.INTER_LINEAR
        img_512 = cv2.resize(patch_bgr, (512, 512), interpolation=interp_down)
        mask_512 = cv2.resize(
            (patch_mask > 0).astype(np.uint8) * 255, (512, 512), interpolation=cv2.INTER_NEAREST
        )
        out_512 = self._run_512(img_512, mask_512)

        interp_up = cv2.INTER_LANCZOS4 if (ph > 512 or pw > 512) else cv2.INTER_LINEAR
        return cv2.resize(out_512, (pw, ph), interpolation=interp_up)

    def inpaint(self, img_bgr: np.ndarray, mask: np.ndarray, enhanced: bool = False) -> np.ndarray:
        """
        Seamlessly erase masked regions using LaMa AI neural inpainting.
        Unmasked pixels remain 100% untouched.
        """
        if not np.any(mask > 0):
            return img_bgr.copy()

        if self.session is None:
            self._init_session()
        if self.session is None:
            return cv2.inpaint(img_bgr, mask, 3, cv2.INPAINT_TELEA)

        result_img = img_bgr.copy()
        for crop in _iter_cluster_crops(result_img, mask, enhanced=enhanced):
            inpainted_full = self.inpaint_patch(crop["padded_img"], crop["padded_mask"])
            if enhanced:
                inpainted_full = self.inpaint_patch(inpainted_full, crop["padded_mask"])
            _apply_crop_result(result_img, crop, inpainted_full, enhanced=enhanced)

        return result_img


def _iter_cluster_boxes(img_h: int, img_w: int, mask: np.ndarray, enhanced: bool = False):
    """Yield square cluster coordinates and sub-masks without requiring image pixel allocation."""
    bin_mask = (mask > 0).astype(np.uint8) * 255
    cluster_dilate = max(25, int(min(img_h, img_w) * 0.03)) | 1
    k_cluster = cv2.getStructuringElement(cv2.MORPH_RECT, (cluster_dilate, cluster_dilate))
    clustered = cv2.dilate(bin_mask, k_cluster)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clustered, connectivity=8)

    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < 10:
            continue
        cluster_region = (labels == i)
        ys, xs = np.where((bin_mask > 0) & cluster_region)
        if len(xs) == 0:
            continue

        bx1, by1, bx2, by2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        bw, bh = bx2 - bx1, by2 - by1
        margin = max(96 if enhanced else 64, int(max(bw, bh) * (0.55 if enhanced else 0.35)))
        needed = max(bw, bh) + 2 * margin
        S = 512 if needed <= 512 else min(max(img_h, img_w), needed)
        cx, cy = (bx1 + bx2) // 2, (by1 + by2) // 2

        if img_w >= S and img_h >= S:
            x1 = max(0, min(img_w - S, cx - S // 2))
            y1 = max(0, min(img_h - S, cy - S // 2))
            x2, y2 = x1 + S, y1 + S
            sub_mask = np.where(cluster_region[y1:y2, x1:x2], bin_mask[y1:y2, x1:x2], 0).astype(np.uint8)
            pad_b, pad_r = 0, 0
            padded_mask = sub_mask
        else:
            x1 = max(0, cx - S // 2)
            y1 = max(0, cy - S // 2)
            x2 = min(img_w, x1 + S)
            y2 = min(img_h, y1 + S)
            sub_mask = np.where(cluster_region[y1:y2, x1:x2], bin_mask[y1:y2, x1:x2], 0).astype(np.uint8)
            pad_b = max(0, S - (y2 - y1))
            pad_r = max(0, S - (x2 - x1))
            padded_mask = cv2.copyMakeBorder(sub_mask, 0, pad_b, 0, pad_r, cv2.BORDER_CONSTANT, value=0)

        yield {
            "x1": x1, "y1": y1, "x2": x2, "y2": y2, "S": S,
            "pad_b": pad_b, "pad_r": pad_r,
            "sub_mask": sub_mask, "padded_mask": padded_mask,
        }


def _iter_cluster_crops(img_bgr: np.ndarray, mask: np.ndarray, enhanced: bool = False):
    """Yield standardized square cluster crop descriptors shared by server & browser LaMa."""
    img_h, img_w = img_bgr.shape[:2]
    for box in _iter_cluster_boxes(img_h, img_w, mask, enhanced=enhanced):
        sub_img = img_bgr[box["y1"]:box["y2"], box["x1"]:box["x2"]]
        if box["pad_b"] > 0 or box["pad_r"] > 0:
            padded_img = cv2.copyMakeBorder(sub_img, 0, box["pad_b"], 0, box["pad_r"], cv2.BORDER_REFLECT_101)
        else:
            padded_img = sub_img
        box["sub_img"] = sub_img
        box["padded_img"] = padded_img
        yield box


def _apply_crop_result(result_img: np.ndarray, crop: dict, inpainted_full: np.ndarray, enhanced: bool = False):
    sub_img = crop["sub_img"]
    sub_mask = crop["sub_mask"]
    inpainted_patch = inpainted_full[:sub_img.shape[0], :sub_img.shape[1]]

    if enhanced:
        alpha_raw = (sub_mask > 0).astype(np.float32)
        alpha = np.where(sub_mask > 0, cv2.GaussianBlur(alpha_raw, (5, 5), 1.0), 0.0)[:, :, np.newaxis]
    else:
        alpha = (sub_mask > 0).astype(np.float32)[:, :, np.newaxis]

    blended = (
        inpainted_patch.astype(np.float32) * alpha
        + sub_img.astype(np.float32) * (1.0 - alpha)
    ).astype(np.uint8)
    result_img[crop["y1"]:crop["y2"], crop["x1"]:crop["x2"]] = blended


def _encode_png_b64(arr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", arr)
    if not ok:
        raise RuntimeError("Failed to encode PNG patch")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _decode_png_b64(data_str: str) -> np.ndarray:
    raw = data_str.split(",", 1)[1] if "," in data_str else data_str
    arr = np.frombuffer(base64.b64decode(raw), dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("Failed to decode PNG patch")
    return img


def extract_mask_clusters_for_client(mask_small: np.ndarray, orig_w: int, orig_h: int, enhanced: bool = False) -> list:
    """Upscale detected mask to original dimensions and return cluster coordinates & masks for browser compositing."""
    if not np.any(mask_small > 0):
        return []
    sh, sw = mask_small.shape[:2]
    if sw != orig_w or sh != orig_h:
        upscale = max(orig_w / max(sw, 1), orig_h / max(sh, 1))
        up = cv2.resize(mask_small, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        mask_full = ((up > 64).astype(np.uint8) * 255)
        dil_k = max(3, int(round(upscale * 2.0)) | 1)
        k_safe = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k))
        mask_full = cv2.dilate(mask_full, k_safe)
    else:
        mask_full = (mask_small > 0).astype(np.uint8) * 255

    clusters = []
    for box in _iter_cluster_boxes(orig_h, orig_w, mask_full, enhanced=enhanced):
        p_mask = box["padded_mask"]
        ph, pw = p_mask.shape[:2]
        if ph != 512 or pw != 512:
            p_mask_512 = cv2.resize((p_mask > 0).astype(np.uint8) * 255, (512, 512), interpolation=cv2.INTER_NEAREST)
        else:
            p_mask_512 = (p_mask > 0).astype(np.uint8) * 255
        clusters.append({
            "x1": box["x1"],
            "y1": box["y1"],
            "x2": box["x2"],
            "y2": box["y2"],
            "S": box["S"],
            "mask512B64": _encode_png_b64(p_mask_512),
            "subMaskB64": _encode_png_b64(box["sub_mask"]),
        })
    return clusters


def extract_lama_patches_b64(img_bgr: np.ndarray, mask: np.ndarray, enhanced: bool = False) -> list:
    """Prepare 512x512 PNG crops & masks for client-side WebAssembly LaMa inference."""
    patches = []
    for crop in _iter_cluster_crops(img_bgr, mask, enhanced=enhanced):
        p_img = crop["padded_img"]
        p_mask = crop["padded_mask"]
        ph, pw = p_img.shape[:2]
        if ph != 512 or pw != 512:
            interp_down = cv2.INTER_AREA if (ph > 512 or pw > 512) else cv2.INTER_LINEAR
            p_img_512 = cv2.resize(p_img, (512, 512), interpolation=interp_down)
            p_mask_512 = cv2.resize((p_mask > 0).astype(np.uint8) * 255, (512, 512), interpolation=cv2.INTER_NEAREST)
        else:
            p_img_512 = p_img
            p_mask_512 = (p_mask > 0).astype(np.uint8) * 255
        patches.append({
            "patchB64": _encode_png_b64(p_img_512),
            "maskB64": _encode_png_b64(p_mask_512),
        })
    return patches


def apply_lama_patches_b64(img_bgr: np.ndarray, mask: np.ndarray, outputs_b64: list, enhanced: bool = False) -> np.ndarray:
    """Composite client-side 512x512 LaMa output patches onto img_bgr inside mask only."""
    result_img = img_bgr.copy()
    crops = list(_iter_cluster_crops(result_img, mask, enhanced=enhanced))
    if len(crops) != len(outputs_b64):
        raise ValueError(f"Patch count mismatch: expected {len(crops)}, got {len(outputs_b64)}")

    for crop, out_b64 in zip(crops, outputs_b64):
        out_512 = _decode_png_b64(out_b64)
        ph, pw = crop["padded_img"].shape[:2]
        if ph != 512 or pw != 512:
            interp_up = cv2.INTER_LANCZOS4 if (ph > 512 or pw > 512) else cv2.INTER_LINEAR
            inpainted_full = cv2.resize(out_512, (pw, ph), interpolation=interp_up)
        else:
            inpainted_full = out_512
        _apply_crop_result(result_img, crop, inpainted_full, enhanced=enhanced)

    return result_img


_lama_instance = None


def get_lama():
    global _lama_instance
    if _lama_instance is None:
        _lama_instance = LamaInpainter()
    return _lama_instance
