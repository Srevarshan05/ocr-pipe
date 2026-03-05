# =============================================================================
# OCR Backend — Dockerfile
# Base: NVIDIA CUDA 12.4 + cuDNN + Ubuntu 22.04
# Python: 3.10
# Target: WSL2 + Docker with RTX 4050 GPU passthrough
#
# IMAGE TAG NOTE:
#   Correct tag format on Docker Hub is: cudnn-runtime  (NOT cudnn9-runtime)
#   Verified: nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04 exists on Docker Hub
#   The tag nvidia/cuda:12.4.1-cudnn9-runtime-ubuntu22.04 does NOT exist.
# =============================================================================

FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

# -----------------------------------------------------------------------------
# 1. Prevent interactive prompts during apt installs
# -----------------------------------------------------------------------------
ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=Asia/Kolkata

# -----------------------------------------------------------------------------
# 2. System packages
#    - python3.10 + pip
#    - poppler-utils   → required by pdf2image (PDF → image conversion)
#    - libgl1          → required by OpenCV (headless rendering)
#    - libglib2.0-0    → required by OpenCV
#    - wget / curl     → for health checks and model downloads
# -----------------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3.10-dev \
    python3.10-distutils \
    python3-pip \
    poppler-utils \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    wget \
    curl \
    git \
    ca-certificates \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# -----------------------------------------------------------------------------
# 3. Set python3.10 as default python / pip
# -----------------------------------------------------------------------------
RUN update-alternatives --install /usr/bin/python  python  /usr/bin/python3.10 1 \
 && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1 \
 && update-alternatives --install /usr/bin/pip     pip     /usr/bin/pip3       1

# Upgrade pip
RUN pip install --upgrade pip setuptools wheel

# -----------------------------------------------------------------------------
# 4. CUDA / GPU environment variables
#    Tell PaddlePaddle and PyTorch-based libs which CUDA to use
# -----------------------------------------------------------------------------
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=${CUDA_HOME}/bin:${PATH}
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

# -----------------------------------------------------------------------------
# 5. PaddlePaddle GPU — CUDA 12.6 compatible wheel
#
#    IMPORTANT — Version explanation:
#    ─────────────────────────────────────────────────────────────────────────
#    PaddleOCR-VL-1.5 is part of PaddleOCR v3.x. The VL (Vision-Language)
#    pipeline was introduced in v3.x and REQUIRES PaddlePaddle >= 3.x.
#    PaddlePaddle 2.6.x does NOT support PaddleOCR-VL-1.5.
#
#    The correct install index for CUDA 12.6 is:
#      https://www.paddlepaddle.org.cn/packages/stable/cu126/
#
#    The old -f flag pointing to whl/linux/mkl/avx/stable.html only has
#    2.x wheels and is no longer the correct index for 3.x releases.
#
#    We install version 3.2.0 specifically because:
#      - It is the stable release tested with PaddleOCR-VL-1.5
#      - cu126 index is compatible with our RTX 4050 (CUDA 12.6 driver)
#      - Python 3.10 wheel is available at this index
#    ─────────────────────────────────────────────────────────────────────────
#    Must install BEFORE paddleocr to prevent pip from pulling the CPU
#    version of paddlepaddle as a dependency resolution fallback.
# -----------------------------------------------------------------------------
RUN pip install paddlepaddle-gpu==3.2.1 \
    -i https://www.paddlepaddle.org.cn/packages/stable/cu126/ \
    --no-cache-dir

# -----------------------------------------------------------------------------
# 6. Install all Python dependencies from requirements.txt
# -----------------------------------------------------------------------------
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# -----------------------------------------------------------------------------
# 7. Copy application source code
# -----------------------------------------------------------------------------
COPY ./app ./app

# -----------------------------------------------------------------------------
# 8. Create data directories inside container
#    These will be overlaid by the Docker volume mount at runtime
# -----------------------------------------------------------------------------
RUN mkdir -p /data/uploads /data/results /data/temp

# -----------------------------------------------------------------------------
# 9. Default environment (overridden by docker-compose env_file)
# -----------------------------------------------------------------------------
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PADDLE_OCR_MODEL_DIR=/data/models

# -----------------------------------------------------------------------------
# 10. Expose FastAPI port
# -----------------------------------------------------------------------------
EXPOSE 8000

# -----------------------------------------------------------------------------
# Default CMD — overridden per service in docker-compose.yml
# api service     → uses: uvicorn app.main:app
# worker service  → uses: celery -A app.core.celery_app worker
# -----------------------------------------------------------------------------
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
