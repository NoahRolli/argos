#!/bin/bash
# Argos als systemd-Dienst (Linux, z. B. Thoth). Startet beim Booten, bei Absturz neu.
# Logs: journalctl -u argos -f
# Vorher in .env: ARGOS_HOST=0.0.0.0, ARGOS_TOKEN=<openssl rand -hex 32>,
#                 ARGOS_ALLOWED_IPS=127.0.0.1,::1,192.168.0.13 (Skylla-Pi), DEVICE=cuda
set -euo pipefail
ARGOS="$(cd "$(dirname "$0")/.." && pwd)"
PY="$ARGOS/.venv/bin/python"
[ -x "$PY" ] || { echo "Argos-venv fehlt: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"; exit 1; }

sudo tee /etc/systemd/system/argos.service >/dev/null <<UNIT
[Unit]
Description=Argos – Seh-Dienst (Gesichter, Objekte, Bibliothek)
After=network-online.target
Wants=network-online.target

[Service]
User=$(id -un)
WorkingDirectory=$ARGOS
ExecStart=$PY -m src.server
Restart=always
RestartSec=5
NoNewPrivileges=true
ProtectSystem=strict
ProtectHome=read-only
ReadWritePaths=$ARGOS/data $ARGOS/models $HOME/.cache $HOME/.config/Ultralytics
PrivateTmp=true

[Install]
WantedBy=multi-user.target
UNIT
mkdir -p "$ARGOS/data" "$ARGOS/models" "$HOME/.cache" "$HOME/.config/Ultralytics"
sudo systemctl daemon-reload
sudo systemctl enable --now argos
sudo systemctl restart argos
echo "Argos läuft. Logs: journalctl -u argos -f"
