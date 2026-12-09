# Use a lightweight, official Python runtime as a parent image
FROM python:3.10-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PORT=5000

# Install system dependencies (build-essential, libgomp1, and libglib2.0-0 for OpenCV)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Set working directory inside the container
WORKDIR /app

# Copy the requirements file first to leverage Docker cache
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy web static assets, server file, model weights, and face detectors
COPY server.py .
COPY admin.html .
COPY admin.js .
COPY index.html .
COPY app.js .
COPY style.css .
COPY stainscan_logo.png .
COPY stainscan_model_v4_2_improved.keras .
COPY stainscan_model_v4_2_improved.h5 .
COPY stainscan_model_v4_1_improved.keras .
COPY stainscan_model_v4_1_improved.h5 .
COPY stainscan_model_v3_balanced.keras .
COPY stain_model.keras .
COPY stainscan_model_v3_balanced.h5 .
COPY stain_model.h5 .
COPY stainscan_model.pth .
COPY face_detection_yunet.onnx .
COPY haarcascade_frontalface_default.xml .
COPY users.json .
COPY scans.json .

# Expose port (default 5000)
EXPOSE 5000

# Run the Flask app with Gunicorn. 
# We use 1 worker and multiple threads to minimize RAM usage (under 512MB for free tiers) 
# and prevent duplicate model loading into memory.
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT} --workers 1 --threads 2 --timeout 180 server:app"]
