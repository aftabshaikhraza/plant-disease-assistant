FROM python:3.13-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1

# Install CPU-only PyTorch first. On Linux, the default PyPI build includes
# several GB of NVIDIA CUDA libraries that are useless on a CPU server.
RUN pip install --no-cache-dir \
    torch==2.15.0 torchvision==0.29.2 \
    --index-url https://download.pytorch.org/whl/cpu

# Install everything else. torch is already present, so pip skips it.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download the embedding model at build time so containers start without
# fetching it from Hugging Face. Then tell the HF libraries to stay offline
# and only use what is already saved in the image.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
ENV HF_HUB_OFFLINE=1

COPY app/ ./app/
COPY models/ ./models/
COPY data/disease_info.txt ./data/disease_info.txt

EXPOSE 8000
# Listen on $PORT if the platform sets it (Cloud Run does), otherwise 8000.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]