FROM python:3.11-slim

# ffmpeg: H.264 re-encode of the output video; libgl/libglib: runtime deps of OpenCV/torch
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .

# TORCH_VARIANT=cpu  (default): small image that runs on ANY machine.
# TORCH_VARIANT=cuda : uses PyTorch's default Linux build (bundles CUDA libs; several GB larger).
#                      Use via docker-compose.gpu.yml, which also reserves the GPU.
ARG TORCH_VARIANT=cpu
RUN if [ "$TORCH_VARIANT" = "cpu" ]; then \
        pip install --no-cache-dir torch torchvision --extra-index-url https://download.pytorch.org/whl/cpu; \
    fi \
    && pip install --no-cache-dir -r requirements.txt

COPY . .
ENTRYPOINT ["python", "track.py"]
CMD ["--help"]
