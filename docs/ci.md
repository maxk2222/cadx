# GitLab CI (git.rwth-aachen.de/kiara/kiara_main/web_suite)

Die Pipeline (`.gitlab-ci.yml`) spiegelt die Repo-eigenen Verifikationskommandos
(`make lint`, `make test`) und läuft auf einem projekt-eigenen Runner — RWTH
stellt keine Shared-Runner bereit.

## Runner: kiara-dev

- systemd-user-Service `gitlab-runner.service` auf kiara-dev
  (`~/gitlab-runner/`, Config `~/.gitlab-runner/config.toml`, Log
  `~/gitlab-runner/logs/runner.log`), Autostart wie alle kiara-Services.
- docker-Executor, `concurrent = 4` (Schutz der Produktionslast auf derselben
  Maschine — 24 Kerne, aber GPU-Host).
- **`network_mode = "host"` ist kein Hack sondern Umgehung eines echten
  Host-Problems** — siehe nächsten Abschnitt. Job-Container teilen damit das
  Host-Netz; akzeptabel für dieses private Repo mit eigenem Code, aber keine
  fremden PRs/MRs ohne Review darauf laufen lassen.

## kiara-dev bridge-NAT ist strukturell eingeschraenkt (permanente Architektur)

Container auf bridge-Netzwerken haben **keine** Internet-Konnektivität, und
das ist nicht änderbar: `enp129s0` trägt **per IT-Vorgabe** die statische
Adresse `192.168.123.222/16` im NetworkManager-Profil `netplan-enp129s0`.
Die Adresse ist vorgegeben und bleibt. MASQUERADE wählt zwangsläufig die
erste Interface-Adresse als SNAT-Source — die statische statt der
DHCP-Adresse — sodass bridge-Container-Traffic mit einer im Heim-LAN
ungültigen Source austritt und verworfen wird (tcpdump-verifiziert).

Konsequenz — das ist die permanente korrekte Architektur, kein Workaround:

- **gitlab-runner läuft mit `network_mode = "host"`** (Job-Container
  teilen das funktionierende Host-Netz; akzeptabel für dieses private Repo
  mit eigenem Code, keine fremden MRs ohne Review darauf laufen lassen).
- **compose-Builds nutzen `network: host`** (docker-compose.override.yml
  auf kiara-dev) — derselbe Grund.
- **Produktions-Container brauchen kein Internet**: sie reden über die
  internen bridges mit Host-Services (mesh-server via host.docker.internal),
  Image-Pulls macht der Docker-Daemon auf dem Host selbst.

Host-Traffic ist davon unberührt, weil die Default-Route explizit
`src 192.168.0.51` trägt — nur NAT/Masquerade betrifft es.

## Jobs

| Job | Inhalt |
|---|---|
| lint:backend | ruff check + ruff format --check (ruff 0.17.0, gepinnt auf uv.lock) |
| lint:frontend | tsc --noEmit + eslint --max-warnings 0 + i18n-Parity |
| test:backend:{unit,cad,agent-guide,rest,femverify} | pytest-Shards, autark (sqlite/tmp, keine Services) |
| test:mesh-server | mesh_server pytest |
| test:frontend / build:frontend | vitest + vite build |
| test:edge | cargo test --locked |
| semgrep-sast / secret_detection | GitLab-Security-Templates (aus dem Repo-Scaffolding übernommen) |

Backend-Shards brauchen keine postgres/redis-Services — die Testsuite ist
per conftest auf sqlite+tmpdir ausgelegt.
