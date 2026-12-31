FROM node:22-alpine AS frontend

WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app/backend

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home studio

COPY backend/app/requirements.txt ./requirements.txt
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && python -m pip install --no-cache-dir -r requirements.txt

COPY --chown=studio:studio backend/app/ ./app/
COPY backend/serve.py ./
COPY --from=frontend /app/frontend/dist/ /app/frontend/dist/

USER studio
EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn serve:app --host 0.0.0.0 --port \"${PORT:-8000}\""]
