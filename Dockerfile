FROM python:3.11-slim

WORKDIR /app

# Java is required by PySpark.
RUN apt-get update && apt-get install -y --no-install-recommends \
    default-jre-headless && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
