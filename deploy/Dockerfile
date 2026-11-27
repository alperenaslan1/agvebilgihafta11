# One image for superlink, supernodes and inference: same pinned deps as the host venv (py3.12, ruling R1).
FROM python:3.12-slim

# iproute2: static routes to the other zones via fw; curl: S8 egress test; setpriv (util-linux): privilege drop.
RUN apt-get update \
 && apt-get install -y --no-install-recommends iproute2 curl util-linux \
 && rm -rf /var/lib/apt/lists/* \
 && setpriv --version

WORKDIR /opt/fliot
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY pyproject.toml .
COPY src/ src/
RUN pip install --no-cache-dir --no-deps .

COPY deploy/bin/ /opt/fliot/bin/
COPY deploy/inference/app.py /opt/fliot/bin/app.py
RUN groupadd -g 10001 app && useradd -u 10001 -g 10001 -M -s /usr/sbin/nologin app \
 && chmod 755 /opt/fliot/bin/*.sh

# Rootfs is read-only at runtime: HOME/FLWR_HOME live on the /tmp tmpfs. No telemetry or update check (edge has no internet).
ENV HOME=/tmp FLWR_HOME=/tmp/flwr PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    FLWR_TELEMETRY_ENABLED=0 FLWR_DISABLE_UPDATE_CHECK=1
USER app
ENTRYPOINT ["/opt/fliot/bin/entrypoint.sh"]
