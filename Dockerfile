FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg curl bzip2 ca-certificates && rm -rf /var/lib/apt/lists/*
RUN mkdir -p /opt/natia /opt/siwis \
 && curl -L https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-ka_GE-natia-medium.tar.bz2 | tar xj -C /opt/natia --strip-components=1 \
 && curl -L https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-fr_FR-siwis-medium.tar.bz2 | tar xj -C /opt/siwis --strip-components=1 \
 && ls /opt/natia/ka_GE-natia-medium.onnx /opt/siwis/fr_FR-siwis-medium.onnx
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 7860
CMD ["sh","-c","uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860}"]
