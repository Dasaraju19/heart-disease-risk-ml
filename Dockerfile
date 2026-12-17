FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

# LightGBM needs OpenMP
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY ml ml
COPY scripts scripts
COPY data data
COPY reports reports
COPY app app
COPY .streamlit .streamlit

# Train the model inside the image from the committed data (about a minute),
# so no pickled model is stored in git.
RUN python scripts/train_model_v2.py --force

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD curl -fs http://localhost:8000/health || exit 1
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
