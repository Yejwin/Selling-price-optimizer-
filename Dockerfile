# Seller Pricing Optimizer (India) - prototype. One image, two services:
#   Streamlit UI  -> http://localhost:8501
#   FastAPI       -> http://localhost:8000/docs
# Build:  docker build -t seller-pricing .
# Run:    docker run --rm -p 8501:8501 -p 8000:8000 seller-pricing
# Only code, configs and the small artifacts/ folder are copied - never the dataset.

# Python version matches the one the models were trained/pickled with.
FROM python:3.13-slim

# libgomp1: OpenMP runtime required by LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1

COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY src/ src/
COPY api/ api/
COPY app/ app/
COPY config/ config/
COPY artifacts/ artifacts/
COPY docker/start.sh /start.sh
RUN chmod +x /start.sh && useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8501 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
    CMD curl -fs http://localhost:8000/health || exit 1
CMD ["/start.sh"]
