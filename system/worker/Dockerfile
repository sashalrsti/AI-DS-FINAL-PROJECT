FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY worker.py .
# models/ is filled by ml/export_for_worker.py: <crop>.keras + <crop>.json
COPY models/ ./models/
# Healthy = the main loop touched /tmp/alive in the last minute.
HEALTHCHECK --interval=15s --timeout=3s --start-period=60s --retries=3 \
  CMD test -n "$(find /tmp/alive -mmin -1 2>/dev/null)"
CMD ["python", "-u", "worker.py"]
