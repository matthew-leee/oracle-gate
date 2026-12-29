FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends git nodejs \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/oracle-gate

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir . \
    && pip install --no-cache-dir "pytest>=8.0" \
    && python -c "from oracle_gate.treesitter_packs import verify_offline_packs; verify_offline_packs()" \
    && python -c "import oracle_gate.e_strict, oracle_gate.ed25519_verify, oracle_gate.journal, oracle_gate.live_uat, oracle_gate.qa_check, oracle_gate.governance, oracle_gate.v2_schemas, oracle_gate.redteam_selftest; from oracle_gate.cli import cli; required = {'qa-check','pack-docs','calibrate-judges','playbook-test','scan-contagion','drift-report','escalate','e-strict','journal-verify','live-uat','job1b-container-a','job1b-container-b','notary','redteam-selftest'}; missing = required - set(cli.commands); assert not missing, f'missing commands: {missing}'" \
    && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest --version \
    && node --version \
    && rm -rf /opt/oracle-gate \
    && mkdir -p /oracle-out \
    && chown 65532:65532 /oracle-out \
    && chmod 0755 /oracle-out

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONNOUSERSITE=1 \
    PYTHONSAFEPATH=1 \
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
    LC_ALL=C.UTF-8 \
    HOME=/tmp \
    TMPDIR=/tmp

WORKDIR /tmp
USER 65532:65532

ENTRYPOINT ["oracle-gate"]
