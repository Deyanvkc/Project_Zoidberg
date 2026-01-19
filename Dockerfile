# Use official PyTorch image with CUDA support as base
# This ensures we have the correct NVIDIA drivers and CUDA toolkit for GPU training
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

# Set environment variables
# PYTHONDONTWRITEBYTECODE: Prevents Python from writing pyc files
# PYTHONUNBUFFERED: Ensures stdout/stderr are flushed immediately (useful for logs)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive

# Set working directory
WORKDIR /app

# Install system dependencies
# glib2.0-0: Required by OpenCV (cv2)
# graphviz: For visualization
# git: For installing dependencies from git if needed
RUN apt-get update && apt-get install -y --no-install-recommends \
    glib2.0-0 \
    libgl1-mesa-glx \
    graphviz \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
# Copy requirements first to leverage Docker cache
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Expose ports
# 8501: Streamlit Dashboard
# 5000: MLflow UI (if run)
EXPOSE 8501 5000

# Default command matches "make pipeline" behavior but user can override
CMD ["python", "scripts/main_pipeline.py", "--skip-dl"]
