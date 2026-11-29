# DScribe AD generation service as a Linux container. Authors: CODIA-Lab-KMUTT. Funder: NECTEC-A-MED.
#
# CPU only, no model weights inside: the vision-language model is called through OpenRouter (key in the environment).
# Built in: the four VachanaTTS Thai voices (VIZINTZOR/VachanaTTS, MIT), used to measure every line.
#
#   docker build -t dscribe .
#   docker run -p 8000:8000 -e OPENROUTER_API_KEY -v /path/to/media:/data:ro dscribe          # HTTP API, see docs/DOCKER.md
#   docker run --rm -e OPENROUTER_API_KEY -v /path/to/media:/data dscribe \
#       dscribe-ad run --video /data/ep1.mp4 --asr /data/ep1.asr.json -o /data/out                # one file, no server
FROM python:3.11-slim

ARG VERSION=dev
ARG REVISION=unknown
LABEL org.opencontainers.image.title="DScribe AD" \
      org.opencontainers.image.description="Thai audio description: video + transcript in, timed narration out" \
      org.opencontainers.image.authors="CODIA-Lab-KMUTT" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${REVISION}"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    AD_VOICE_DIR=/opt/vachana \
    DSCRIBE_DATA_DIR=/data \
    DSCRIBE_WORK_DIR=/tmp/dscribe-jobs

# libxcb1, libgl1, libsm6, libxext6, libxrender1: OpenCV's shared libraries need them when a package pulls the full
# opencv-python build next to the headless one (first Linux build, 2026-11-29: "libxcb.so.1: cannot open")
RUN apt-get update \
 && apt-get install -y --no-install-recommends libglib2.0-0 libxcb1 libgl1 libsm6 libxext6 libxrender1 \
      curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

COPY docker/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt \
 && pip list 2>/dev/null | grep -i -E "opencv|scenedetect|onnxruntime|fastapi" \
 && python -c "import cv2, scenedetect, onnxruntime, fastapi; print('imports ok, OpenCV', cv2.__version__)"

# the four voices and their shared config, at build time: a job never waits for a download
RUN mkdir -p /opt/vachana/voices && cd /opt/vachana/voices \
 && for f in voices/th_f_1.onnx voices/th_f_2.onnx voices/th_m_1.onnx voices/th_m_2.onnx speaker_config.json; do \
      curl -fsSL --retry 5 -o "$(basename "$f")" "https://huggingface.co/VIZINTZOR/VachanaTTS/resolve/main/$f" || exit 1; \
    done \
 && ls -la

COPY pyproject.toml /app/pyproject.toml
COPY src /app/src
RUN pip install --no-deps /app

# check: the Thai voice speaks, and its length is repeatable with noise_w_scale 0
RUN python -c "from vachanatts.voice import Voice; from vachanatts.config import SpeechConfig; v = Voice.load('/opt/vachana/voices/th_f_1.onnx', '/opt/vachana/voices/speaker_config.json'); c = SpeechConfig(volume=1.0, length_scale=1.0, noise_scale=0.667, noise_w_scale=0.0); n = [sum(len(x.audio_float_array) for x in v.synthesize('ทดสอบเสียงภาษาไทย', c)) for _ in range(2)]; assert n[0] == n[1] > 0, n; print('vachana ok', n[0] / v.config.sample_rate, 's')"

RUN useradd --create-home --uid 10001 dscribe \
 && mkdir -p /data /tmp/dscribe-jobs \
 && chown dscribe /data /tmp/dscribe-jobs
USER dscribe
WORKDIR /home/dscribe

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)" || exit 1
CMD ["uvicorn", "--factory", "dscribe_ad.api:create_app", "--host", "0.0.0.0", "--port", "8000"]
