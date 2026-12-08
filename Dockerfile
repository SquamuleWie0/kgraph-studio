FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app/src
WORKDIR /app

COPY pyproject.toml README.md ./
RUN pip install --no-cache-dir --index-url https://pypi.org/simple \
    "fastapi==0.115.6" "fastembed==0.5.1" "numpy==1.26.4" \
    "pypdf==7.2.0" "python-multipart==0.0.20" \
    "tqdm==4.67.1" "uvicorn==0.34.0"

COPY src ./src
COPY web/dist ./web/dist

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/.cache /app/data_user_kg \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8765
CMD ["uvicorn", "kgrag.web:app", "--host", "0.0.0.0", "--port", "8765"]
