FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends make ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /artifact
COPY requirements.txt requirements-lock.txt ./
RUN python -m pip install --no-cache-dir -r requirements-lock.txt
COPY . .
CMD ["make", "all"]
