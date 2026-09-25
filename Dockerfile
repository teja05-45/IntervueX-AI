FROM python:3.12-slim

# Install system dependencies (FFmpeg is required by Whisper for audio decoding)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ffmpeg \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements and install dependencies first for better layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application
COPY . .

# Note: the vector store is seeded on first run (seed_if_empty in the API),
# not at build time, so no model download is needed during docker build.

# Expose port (documentation only; the app reads PORT at runtime)
EXPOSE 7860

# Healthcheck hits the /health endpoint
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD curl -fsS http://localhost:${PORT:-7860}/health || exit 1

# Run the API server, reading the port from environment variables
CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${PORT:-7860}"]
