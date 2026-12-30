# One image for both ask-demo services. start.sh picks which one runs:
#   API (default):   uvicorn main:app
#   UI (SERVICE=ui): streamlit run demo_page.py
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8000

WORKDIR /app

# Install dependencies first so code changes don't reinstall them.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# Don't run as root.
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000

# start.sh runs the API, or the page when SERVICE=ui, on $PORT.
CMD ["sh", "start.sh"]
