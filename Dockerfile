FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY pyproject.toml README.md ./
COPY app ./app
COPY configs ./configs
COPY web ./web
RUN pip install --no-cache-dir .

RUN mkdir -p /app/data
EXPOSE 8000
CMD ["airadar", "serve", "--host", "0.0.0.0", "--port", "8000"]
