ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}
ARG INSTALL_EXTRA=
WORKDIR /app
COPY pyproject.toml ./
COPY src/ ./src/
RUN pip install --no-cache-dir ".${INSTALL_EXTRA}"
ENV PYTHONUNBUFFERED=1
CMD ["python", "-m", "monte_carlo_accelerator.cloud_worker"]
