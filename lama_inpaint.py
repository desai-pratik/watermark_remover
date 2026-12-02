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

        img_h, img_w = img_bgr.shape[:2]
        bin_mask = (mask > 0).astype(np.uint8) * 255

        # Group nearby mask regions (e.g., individual letters of a logo) into unified context clusters
        # so LaMa sees the whole word/logo context rather than tiny isolated strokes.
        cluster_dilate = max(25, int(min(img_h, img_w) * 0.03)) | 1
        k_cluster = cv2.getStructuringElement(cv2.MORPH_RECT, (cluster_dilate, cluster_dilate))
        clustered = cv2.dilate(bin_mask, k_cluster)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(clustered, connectivity=8)

        result_img = img_bgr.copy()

        for i in range(1, num_labels):
            x, y, w, h, area = stats[i]
            if area < 10:
                continue

            # Extract the tight bounding box of actual (unclustered) mask pixels inside this cluster
            cluster_region = (labels == i)
            ys, xs = np.where((bin_mask > 0) & cluster_region)
            if len(xs) == 0:
                continue
            bx1, by1, bx2, by2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            bw, bh = bx2 - bx1, by2 - by1

            # Choose a square crop size S:
            # Prefer exact 512x512 (1:1 native pixels, zero resize blur) whenever mask + margin fits!
            margin = max(96 if enhanced else 64, int(max(bw, bh) * (0.55 if enhanced else 0.35)))
            needed = max(bw, bh) + 2 * margin
            S = 512 if needed <= 512 else min(max(img_h, img_w), needed)

            cx = (bx1 + bx2) // 2
            cy = (by1 + by2) // 2

            # Compute square crop bounds inside image
            if img_w >= S and img_h >= S:
                x1 = max(0, min(img_w - S, cx - S // 2))
                y1 = max(0, min(img_h - S, cy - S // 2))
                x2 = x1 + S
                y2 = y1 + S
                patch_img = result_img[y1:y2, x1:x2]
                patch_mask = np.where(cluster_region[y1:y2, x1:x2], bin_mask[y1:y2, x1:x2], 0).astype(np.uint8)
                inpainted_patch = self.inpaint_patch(patch_img, patch_mask)
                if enhanced:
                    # Refinement pass using pass-1 output as context to erase faint ghost edges
                    inpainted_patch = self.inpaint_patch(inpainted_patch, patch_mask)
            else:
                # Image smaller than S: pad with reflection
                x1 = max(0, cx - S // 2)
                y1 = max(0, cy - S // 2)
                x2 = min(img_w, x1 + S)
                y2 = min(img_h, y1 + S)
                sub_img = result_img[y1:y2, x1:x2]
                sub_mask = np.where(cluster_region[y1:y2, x1:x2], bin_mask[y1:y2, x1:x2], 0).astype(np.uint8)
                pad_b = max(0, S - sub_img.shape[0])
                pad_r = max(0, S - sub_img.shape[1])
                padded_img = cv2.copyMakeBorder(sub_img, 0, pad_b, 0, pad_r, cv2.BORDER_REFLECT_101)
                padded_mask = cv2.copyMakeBorder(sub_mask, 0, pad_b, 0, pad_r, cv2.BORDER_CONSTANT, value=0)
                inpainted_full = self.inpaint_patch(padded_img, padded_mask)
                if enhanced:
                    inpainted_full = self.inpaint_patch(inpainted_full, padded_mask)
                inpainted_patch = inpainted_full[:sub_img.shape[0], :sub_img.shape[1]]
                patch_img = sub_img
                patch_mask = sub_mask

            # Keep every unmasked pixel outside the mask 100.0% untouched.
            if enhanced:
                alpha_raw = (patch_mask > 0).astype(np.float32)
                alpha = np.where(patch_mask > 0, cv2.GaussianBlur(alpha_raw, (5, 5), 1.0), 0.0)[:, :, np.newaxis]
            else:
                alpha = (patch_mask > 0).astype(np.float32)[:, :, np.newaxis]

            blended = (
                inpainted_patch.astype(np.float32) * alpha
                + patch_img.astype(np.float32) * (1.0 - alpha)
            ).astype(np.uint8)
            result_img[y1:y2, x1:x2] = blended

        return result_img


_lama_instance = None


def get_lama():
    global _lama_instance
    if _lama_instance is None:
        _lama_instance = LamaInpainter()
    return _lama_instance
