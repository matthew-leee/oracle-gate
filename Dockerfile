FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/oracle-gate

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir . \
    && python -c "from oracle_gate.treesitter_packs import verify_offline_packs; verify_offline_packs(); import hypothesis, defusedxml, zstandard; import oracle_gate.job_r, oracle_gate.job_g, oracle_gate.uds_twin, oracle_gate.postgres_views, oracle_gate.validate_contract_runner" \
    && rm -rf /opt/oracle-gate \
    && mkdir -p /oracle-out \
    && chown 65532:65532 /oracle-out \
    && chmod 0755 /oracle-out

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    TMPDIR=/tmp

WORKDIR /tmp
USER 65532:65532

ENTRYPOINT ["oracle-gate"]
