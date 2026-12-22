FROM paddlepaddle/paddle:3.3.1-gpu-cuda12.9-cudnn9.9

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1 libsm6 libxext6 libxrender1 tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV PYTHONPATH=/app/src

COPY pyproject.toml requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 7862 7863

CMD ["uvicorn", "traffic_alpr_vision.api.app:app", "--host", "0.0.0.0", "--port", "7862"]
