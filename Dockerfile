# Disease prediction API + UI image.
# Build:  docker build -t disease-predictor .
# API:    docker run -p 8000:8000 disease-predictor
# UI:     docker run -p 8501:8501 disease-predictor streamlit run src/disease_predictor/app/streamlit_app.py --server.port 8501 --server.address 0.0.0.0
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src/ src/
COPY scripts/download_data.py scripts/train_final.py scripts/
COPY data/raw/aiml_healthcare_symptoms.csv data/raw/aiml_labelled_samples.json data/raw/aiml_healthcare_test_cases.txt data/raw/

# Bake data + trained models into the image so containers start instantly.
RUN python scripts/download_data.py && python scripts/train_final.py

# Run as a non-root user.
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "disease_predictor.api.main:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
