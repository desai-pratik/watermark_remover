"""
Bulk Image Logo & Images Editor Studio - Non-Destructive High Precision
Removes logos and ✦ sparkle watermarks without altering or blurring the background behind them.
"""

import os
import sys
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageTk

from remover import full_watermark_and_logo_mask, inpaint

SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


def process_single_file(input_path: str, output_path: str) -> bool:
    try:
        data = np.fromfile(input_path, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            return False

        mask = full_watermark_and_logo_mask(img)
        cleaned = inpaint(img, mask, method="lama")

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        ext = Path(output_path).suffix
        success, encoded = cv2.imencode(ext, cleaned)
        if success:
            encoded.tofile(output_path)
            return True
        return False
    except Exception as e:
        print(f"Error processing {input_path}: {e}")
        return False


def make_thumbnail(img_bgr, size=130):
    h, w = img_bgr.shape[:2]
    scale = size / max(h, w)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    small = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    return ImageTk.PhotoImage(Image.fromarray(rgb))


class WatermarkRemoverApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("✦  Bulk Image Logo & Images Editor Studio (Clean Background)")
        self.geometry("980x700")
        self.minsize(800, 560)
        self.configure(bg="#181825")

        self.image_paths = []
        self.output_dir = tk.StringVar(value="")
        self._thumb_cache = []
        self.is_processing = False

        self._build_ui()

    def _build_ui(self):
        header = tk.Frame(self, bg="#181825")
        header.pack(fill="x", padx=20, pady=(16, 8))

        tk.Label(
            header,
            text="✦  Bulk Image Logo & Images Editor Studio",
            bg="#181825",
            fg="#cba6f7",
            font=("Segoe UI", 18, "bold")
        ).pack(anchor="w")

        tk.Label(
            header,
            text="Removes logos & watermarks cleanly. Background behind logo stays 100% original and sharp.",
            bg="#181825",
            fg="#a6adc8",
            font=("Segoe UI", 10)
        ).pack(anchor="w", pady=(2, 0))

        top_bar = tk.Frame(self, bg="#181825")
        top_bar.pack(fill="x", padx=20, pady=8)

        self._create_button(top_bar, "➕  Add Images", self._add_files, "#89b4fa", "#1e1e2e").pack(side="left", padx=(0, 8))
        self._create_button(top_bar, "📁  Add Folder", self._add_folder, "#b4befe", "#1e1e2e").pack(side="left", padx=(0, 8))
        self._create_button(top_bar, "📂  Set Output Folder", self._choose_output_dir, "#a6e3a1", "#1e1e2e").pack(side="left", padx=(0, 8))
        self._create_button(top_bar, "🗑  Clear All", self._clear_all, "#f38ba8", "#1e1e2e").pack(side="left")

        out_info = tk.Frame(self, bg="#181825")
        out_info.pack(fill="x", padx=20, pady=(2, 8))

        tk.Label(out_info, text="Saving to: ", bg="#181825", fg="#6c7086", font=("Segoe UI", 9, "bold")).pack(side="left")
        self.out_display = tk.Label(
            out_info,
            text="(Default: Same folder as original with '_clean' suffix)",
            bg="#181825",
            fg="#f9e2af",
            font=("Segoe UI", 9)
        )
        self.out_display.pack(side="left")

        grid_container = tk.Frame(self, bg="#181825")
        grid_container.pack(fill="both", expand=True, padx=20, pady=4)

        self.canvas = tk.Canvas(grid_container, bg="#1e1e2e", highlightthickness=1, highlightbackground="#313244")
        scrollbar = ttk.Scrollbar(grid_container, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=scrollbar.set)

        scrollbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)

        self.grid_frame = tk.Frame(self.canvas, bg="#1e1e2e")
        self.canvas_window = self.canvas.create_window((0, 0), window=self.grid_frame, anchor="nw")

        self.grid_frame.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfig(self.canvas_window, width=e.width))

        self.empty_label = tk.Label(
            self.grid_frame,
            text="✨ No images selected\n\nClick  ➕ Add Images  or  📁 Add Folder  to get started.\nSupports: JPG, PNG, WEBP, BMP, TIFF",
            bg="#1e1e2e",
            fg="#585b70",
            font=("Segoe UI", 13),
            pady=90
        )
        self.empty_label.pack(fill="both", expand=True)

        bottom_bar = tk.Frame(self, bg="#181825")
        bottom_bar.pack(fill="x", padx=20, pady=(10, 6))

        self.count_label = tk.Label(
            bottom_bar,
            text="0 images loaded",
            bg="#181825",
            fg="#cdd6f4",
            font=("Segoe UI", 10, "bold")
        )
        self.count_label.pack(side="left")

        self.run_button = tk.Button(
            bottom_bar,
            text="▶  Remove Watermarks & Logos from All Images",
            command=self._start_bulk_processing,
            bg="#a6e3a1",
            fg="#11111b",
            font=("Segoe UI", 12, "bold"),
            relief="flat",
            padx=22,
            pady=8,
            cursor="hand2"
        )
        self.run_button.pack(side="right")

        prog_bar_frame = tk.Frame(self, bg="#181825")
        prog_bar_frame.pack(fill="x", padx=20, pady=(4, 14))

        self.progress_val = tk.DoubleVar(value=0)
        self.prog_bar = ttk.Progressbar(
            prog_bar_frame,
            variable=self.progress_val,
            maximum=100,
            mode="determinate"
        )
        self.prog_bar.pack(side="left", fill="x", expand=True, padx=(0, 12))

        self.status_label = tk.Label(
            prog_bar_frame,
            text="Ready",
            bg="#181825",
            fg="#a6e3a1",
            font=("Segoe UI", 9, "bold")
        )
        self.status_label.pack(side="left")

    def _create_button(self, parent, text, command, bg, fg):
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=fg,
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            padx=12,
            pady=6,
            cursor="hand2"
        )

    def _add_files(self):
        files = filedialog.askopenfilenames(
            title="Select Image Files",
            filetypes=[("All Images", "*.jpg *.jpeg *.png *.webp *.bmp *.tiff *.tif"), ("All Files", "*.*")]
        )
        if files:
            new_files = [f for f in files if f not in self.image_paths]
            self.image_paths.extend(new_files)
            self._update_grid()

    def _add_folder(self):
        folder = filedialog.askdirectory(title="Select Folder of Images")
        if folder:
            found = []
            for item in Path(folder).rglob("*"):
                if item.suffix.lower() in SUPPORTED_EXT:
                    s_item = str(item)
                    if s_item not in self.image_paths:
                        found.append(s_item)
            self.image_paths.extend(found)
            self._update_grid()

    def _choose_output_dir(self):
        d = filedialog.askdirectory(title="Select Output Folder")
        if d:
            self.output_dir.set(d)
            self.out_display.config(text=d, fg="#a6e3a1")

    def _clear_all(self):
        self.image_paths.clear()
        self._update_grid()

    def _update_grid(self):
        for widget in self.grid_frame.winfo_children():
            widget.destroy()
        self._thumb_cache.clear()

        total = len(self.image_paths)
        self.count_label.config(text=f"{total} image{'s' if total != 1 else ''} loaded")

        if total == 0:
            self.empty_label = tk.Label(
                self.grid_frame,
                text="✨ No images selected\n\nClick  ➕ Add Images  or  📁 Add Folder  to get started.\nSupports: JPG, PNG, WEBP, BMP, TIFF",
                bg="#1e1e2e",
                fg="#585b70",
                font=("Segoe UI", 13),
                pady=90
            )
            self.empty_label.pack(fill="both", expand=True)
            return

        COLS = 6
        for idx, path in enumerate(self.image_paths):
            row = idx // COLS
            col = idx % COLS

            card = tk.Frame(self.grid_frame, bg="#313244", padx=6, pady=6)
            card.grid(row=row, column=col, padx=6, pady=6, sticky="nsew")

            try:
                data = np.fromfile(path, dtype=np.uint8)
                img = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if img is not None:
                    thumb = make_thumbnail(img, 120)
                    self._thumb_cache.append(thumb)
                    lbl = tk.Label(card, image=thumb, bg="#1e1e2e", relief="flat")
                    lbl.pack()
                else:
                    raise ValueError()
            except Exception:
                tk.Label(card, text="[Cannot Load]", bg="#1e1e2e", fg="#f38ba8", width=12, height=6).pack()

            filename = Path(path).name
            display_name = filename if len(filename) <= 15 else filename[:13] + "…"
            tk.Label(card, text=display_name, bg="#313244", fg="#cdd6f4", font=("Segoe UI", 8)).pack(pady=(4, 2))

            def _del_item(p=path):
                if p in self.image_paths:
                    self.image_paths.remove(p)
                    self._update_grid()

            tk.Button(
                card,
                text="✕ Remove",
                command=_del_item,
                bg="#45475a",
                fg="#f38ba8",
                font=("Segoe UI", 7),
                relief="flat",
                cursor="hand2"
            ).pack()

    def _determine_output_path(self, in_path: str) -> str:
        p = Path(in_path)
        dest_dir = self.output_dir.get().strip()
        if dest_dir:
            return str(Path(dest_dir) / f"{p.stem}_clean{p.suffix}")
        return str(p.parent / f"{p.stem}_clean{p.suffix}")

    def _start_bulk_processing(self):
        if self.is_processing:
            return
        if not self.image_paths:
            messagebox.showinfo("No Images", "Please add images first using ➕ Add Images or 📁 Add Folder.")
            return

        self.is_processing = True
        self.run_button.config(state="disabled")
        self.progress_val.set(0)

        images = list(self.image_paths)
        total = len(images)

        def worker():
            success_count = 0
            fail_count = 0

            for i, p in enumerate(images):
                out = self._determine_output_path(p)
                ok = process_single_file(p, out)
                if ok:
                    success_count += 1
                else:
                    fail_count += 1

                pct = ((i + 1) / total) * 100
                self.after(0, self._on_step, pct, i + 1, total, success_count, fail_count)

            self.after(0, self._on_finish, success_count, fail_count)

        threading.Thread(target=worker, daemon=True).start()

    def _on_step(self, pct, done, total, ok, fail):
        self.progress_val.set(pct)
        self.status_label.config(
            text=f"Cleaning {done}/{total}… (✔ {ok}  ✘ {fail})",
            fg="#f9e2af"
        )

    def _on_finish(self, ok, fail):
        self.is_processing = False
        self.run_button.config(state="normal")
        self.progress_val.set(100)
        self.status_label.config(
            text=f"Done! ✔ {ok} cleaned, ✘ {fail} failed",
            fg="#a6e3a1"
        )

        out_dest = self.output_dir.get().strip() or "same folder as originals (with _clean suffix)"
        messagebox.showinfo(
            "Logo & Watermark Removal Complete",
            f"Bulk cleaning complete!\n\n✔ Cleaned: {ok} images\n✘ Failed: {fail} images\n\nOutput saved to:\n{out_dest}"
        )


if __name__ == "__main__":
    app = WatermarkRemoverApp()
    app.mainloop()
