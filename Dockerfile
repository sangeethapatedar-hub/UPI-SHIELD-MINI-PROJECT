FROM node:20-slim AS frontend-build

WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim AS message-model-download

RUN pip install --no-cache-dir gdown==5.2.0 \
    && mkdir -p /models/multilingual_scam_model \
    && python -c "import gdown; gdown.download_folder(id='1zn5S58b6mlrSFeaS0h-kG387x_f3Jn9y', output='/models/multilingual_scam_model', quiet=False, use_cookies=False, remaining_ok=True)" \
    && test -s /models/multilingual_scam_model/model.safetensors \
    && test -s /models/multilingual_scam_model/config.json \
    && test -s /models/multilingual_scam_model/tokenizer.json \
    && (cd /models/multilingual_scam_model && echo "21641a46d8ecaea55b17d3f9ad3f14c1b97a27afee041aa9cb0e79ac1698b210  model.safetensors" | sha256sum -c -)

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libzbar0 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-render.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.7.1+cpu
RUN pip install --no-cache-dir -r requirements-render.txt

COPY backend/ ./backend/
COPY models/url_catboost_v2.cbm models/catboost_v3_lexical.joblib ./models/
COPY models/url_catboost_v2_features.json models/hybrid_thresholds_v2.json ./models/
COPY models/urlnet/urlnet_best.pth models/urlnet/preprocessor.json ./models/urlnet/
COPY --from=message-model-download /models/multilingual_scam_model/ ./models/multilingual_scam_model/
COPY --from=frontend-build /app/frontend/dist ./frontend/dist

EXPOSE 10000

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-10000}"]
