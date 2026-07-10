FROM python:3.13-slim

WORKDIR /app

# Dépendances système minimales
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Dépendances Python
COPY requirements-dev.txt .
RUN pip install --no-cache-dir -r requirements-dev.txt

# Code source
COPY main.py ./
COPY scripts/ ./scripts/
COPY config/ ./config/

ENV PORT=8000
EXPOSE 8000

# Lancement avec uvicorn (ASGI, supporte l'async natif de FastAPI)
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
