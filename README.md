# Gemini Watermark Remover Studio

Removes Google Gemini / Imagen sparkle watermarks, logos, date stamps, and text overlays from images using structure-preserving Navier-Stokes inpainting and seamless micro-texture synthesis.

---

## 🚀 Web UI Studio (Bulk Processing)

Start the graphical web interface with drag-and-drop, batch processing, and interactive Before/After sliders:

```powershell
python app.py
```
*This starts the local studio at `http://127.0.0.1:5000` and automatically opens it in your default browser.*

### Features in the Web UI:
- **Bulk Drag & Drop:** Drop dozens of images at once.
- **One-Click Batch Clean:** Clean all uploaded images simultaneously with live progress.
- **Before / After Comparison Slider:** Drag to compare original vs cleaned image side-by-side.
- **1-Click Batch Download:** Download all cleaned images bundled into a single `.ZIP` file.
- **Seamless Texture Matching:** Guarantees zero blurry smudges on silk, fabric, skin, or detailed backgrounds.

---

## 💻 CLI Usage

You can also run it directly from the terminal:

```powershell
# 1. Clean a single image (Gemini mode is default)
python remover.py photo.png

# 2. Batch process an entire directory
python remover.py ./images -o ./cleaned_images

# 3. Interactive manual brush mode
python remover.py photo.jpg --interactive

# 4. Remove a specific bounding box (X,Y,Width,Height)
python remover.py photo.jpg --box 20,500,220,60
```

---

## 📦 Setup & Dependencies

```powershell
python -m pip install -r requirements.txt
```
