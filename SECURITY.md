# Security Policy

## Supported versions

KIARA is in early alpha. Only the latest pre-release receives fixes.

| Version         | Supported |
| --------------- | --------- |
| 0.1.0-alpha.x   | ✅ latest alpha only |
| older           | ❌ |

## Reporting a vulnerability

Please **do not** open public issues for security reports. Report privately:
open a **confidential issue** on the
[GitLab project](https://git.rwth-aachen.de/kiara/kiara-protoype/kiara-webservers/kiara_web_application/kiara_web_suite/-/issues/new?issue[confidential]=true),
or contact the maintainer through the project page.

Include: affected version/commit, environment (OS, GPU tier), a description
of the issue and — where possible — a minimal reproduction. You will get an
acknowledgement; there is no formal SLA while the project is in alpha.

## Scope notes

- KIARA is designed as a **local, single-user** tool. Exposing the API port
  beyond localhost is out of the supported deployment model.
- LLM API keys, HF tokens and other runtime secrets are stored
  **Fernet-encrypted at rest** (`backend/kiara/secrets_crypto.py`, `enc:v1:`
  prefix) — the key lives in `KIARA_SETTINGS_KEY` or `data/.settings.key`.
  Never paste tokens into issues, logs, traces or screenshots.
- LLM-generated CAD code executes only inside the sandboxed executor
  (`cad/sandbox.py`) — report sandbox escapes with high priority.
