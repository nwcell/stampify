FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY sample ./sample

RUN pip install --no-cache-dir ".[web]" \
    && useradd -m -u 10001 app \
    && chown -R app:app /app

USER app

EXPOSE 8010

CMD ["uvicorn", "ink_print.webapp.app:app", "--host", "0.0.0.0", "--port", "8010", "--proxy-headers", "--forwarded-allow-ips=*"]
