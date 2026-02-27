# =============================================================================
# DOCKERFILE FOR CONTROLNET FINE-TUNING ON GCP VERTEX AI
# =============================================================================
#
# Build:
#   docker build -t gcr.io/YOUR_PROJECT/controlnet-finetune:v1 .
#
# Push to GCR:
#   docker push gcr.io/YOUR_PROJECT/controlnet-finetune:v1
#
# Run locally for testing:
#   docker run --gpus all -v $(pwd)/data:/app/data -v $(pwd)/outputs:/app/outputs \
#       gcr.io/YOUR_PROJECT/controlnet-finetune:v1
#
# =============================================================================

# Use NVIDIA CUDA base image with Python
FROM nvidia/cuda:11.8-cudnn8-runtime-ubuntu22.04

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3.10-venv \
    python3-pip \
    git \
    wget \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Set Python 3.10 as default
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1
RUN update-alternatives --install /usr/bin/pip pip /usr/bin/pip3 1

# Upgrade pip
RUN pip install --upgrade pip

# Set working directory
WORKDIR /app

# Copy requirements first (for Docker layer caching)
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY configs/ ./configs/

# Create directories for data and outputs
RUN mkdir -p data/conditions data/targets outputs logs pretrained_controlnet

# Set permissions
RUN chmod +x scripts/*.py

# Default command: run training
# Override this in Vertex AI custom job configuration
CMD ["python", "scripts/train.py", "--config", "configs/training_config.yaml"]

# =============================================================================
# ALTERNATIVE: Dockerfile for inference-only deployment
# =============================================================================
# If you only need inference (not training), use a smaller image:
#
# FROM python:3.10-slim
# 
# WORKDIR /app
# 
# RUN pip install torch diffusers transformers Pillow
# 
# COPY outputs/deployment/ ./model/
# COPY scripts/inference.py .
# 
# CMD ["python", "inference.py"]
# =============================================================================
