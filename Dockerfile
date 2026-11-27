FROM python:3.11-slim

# Hugging Face Spaces runs containers as a non-root user (uid 1000).
RUN useradd -m -u 1000 app
WORKDIR /home/app/medguard

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=app:app . .
USER app

ENV PYTHONUNBUFFERED=1 \
    MEDGUARD_AUDIT_LOG=/tmp/medguard_audit.jsonl \
    PORT=7860
EXPOSE 7860

HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/')" || exit 1
CMD ["python", "app.py"]
