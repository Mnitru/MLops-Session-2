# Stub for Session 4. Complete it when you build your prediction service.
FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[serving]"

# TODO (Session 4):
# - copy or download the registered model
# - run as a non-root user
# - add a HEALTHCHECK

EXPOSE 8000
CMD ["uvicorn", "mlproject.api:app", "--host", "0.0.0.0", "--port", "8000"]
