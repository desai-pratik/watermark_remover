FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    WEB_CONCURRENCY=1 \
    LOW_MEM=1 \
    PORT=7860

RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user app.py remover.py lama_inpaint.py ai_badge_template.png ./
COPY --chown=user:user templates ./templates
COPY --chown=user:user models/inpainting_lama_2025jan.onnx ./models/inpainting_lama_2025jan.onnx

RUN mkdir -p uploads cleaned thumbs && chown -R user:user /app

USER user
EXPOSE 7860

CMD ["sh", "-c", "gunicorn --workers 1 --threads 2 --timeout 180 --bind 0.0.0.0:${PORT} app:app"]
