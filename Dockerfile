FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    REVIEWER_DATABASE=/var/lib/reviewer/reviewer.sqlite3
WORKDIR /app
COPY requirements.txt requirements-deploy.txt ./
RUN pip install --no-cache-dir -r requirements-deploy.txt \
    && useradd --system --uid 10001 --no-create-home reviewer \
    && install -d -o reviewer -g reviewer /var/lib/reviewer
COPY backend/ backend/

USER reviewer
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=4s --start-period=10s --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/ready', timeout=2).close()"]
CMD ["waitress-serve", "--listen=0.0.0.0:8000", "--max-request-body-size=20971520", "--call", "backend.app.server:configured_app"]
