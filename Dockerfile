FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TIKTOKEN_CACHE_DIR=/app/.tiktoken_cache

# Ensure up-to-date OS CA bundle for httpx2/truststore SSL verification
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /bin/bash appuser

WORKDIR /app

# Install pinned dependencies and pre-warm tiktoken cache in one cached layer
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')" \
    && chown -R appuser:appuser /app \
    && chmod -R a+rX /app/.tiktoken_cache

# Copy application source owned directly by non-root user
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser main.py .

USER appuser

# Works for both `docker run -e API_KEY=... doom` and `docker run -e API_KEY=... doom main.py`
ENTRYPOINT ["python"]
CMD ["main.py"]
