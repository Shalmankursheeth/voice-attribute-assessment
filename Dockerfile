FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV OMP_NUM_THREADS=1
ENV MKL_NUM_THREADS=1
ENV PRETRAINED_MODEL_DIR=/app/pretrained_models/lang-id-voxlingua107-ecapa

WORKDIR /app

# Install CPU-only PyTorch wheels first so speechbrain does not pull CUDA wheels.
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu torchaudio==2.11.1+cpu && pip install --no-cache-dir -r requirements.txt

# Bake SpeechBrain ECAPA weights into the image at build time and drop HF download cache.
RUN python -c "from speechbrain.inference.classifiers import EncoderClassifier; from speechbrain.utils.fetching import LocalStrategy; EncoderClassifier.from_hparams(source='speechbrain/lang-id-voxlingua107-ecapa', savedir='/app/pretrained_models/lang-id-voxlingua107-ecapa', run_opts={'device': 'cpu'}, local_strategy=LocalStrategy.COPY)" && rm -rf /root/.cache/huggingface /root/.cache/pip

COPY app ./app
COPY tests ./tests

RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin appuser && chown -R appuser:appuser /app

ENV HF_HUB_OFFLINE=1
ENV OFFLINE_MODE=1

USER appuser
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
