# Headless simulation and rule evaluation. Full Python policies run in a separate
# disposable worker launched from a Docker-capable host, never via a mounted socket.
FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76
WORKDIR /app
ENV MUJOCO_GL=osmesa PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends libosmesa6 libglfw3 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-mac.txt .
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements-mac.txt
COPY hl/*.py hl/
COPY examples/*.py examples/
COPY lab.py control.py brick_policy.py penspin.py tracking.py docking.py evidence.py policy_sizes.py titles.py ./
RUN mkdir -p /app/output && chown 65534:65534 /app/output
ENV MESA_SHADER_CACHE_DISABLE=true
USER 65534:65534
ENTRYPOINT ["python", "-m", "hl"]
