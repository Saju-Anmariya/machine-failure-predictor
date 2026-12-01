# Predictive maintenance API + dashboard.
# The model is trained during the build, so the image is self-contained and
# the model always matches the scikit-learn version inside the image.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY predictor/ predictor/
COPY dashboard/ dashboard/
COPY scripts/ scripts/
COPY data/ data/

# Uses data/ai4i2020.csv if you already downloaded it, otherwise fetches it from UCI.
RUN python scripts/download_data.py \
    && python -m predictor.train --no-figures --reports /tmp/reports

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=2)"

CMD ["uvicorn", "predictor.api:app", "--host", "0.0.0.0", "--port", "8000"]
