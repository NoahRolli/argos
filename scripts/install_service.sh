#!/bin/bash
# Argos als Hintergrunddienst (launchd, macOS) – startet beim Anmelden, bei Absturz neu.
# Logs: ~/Library/Logs/argos.log   Stoppen: launchctl bootout gui/$(id -u)/ch.noahrolli.argos
# Auf Linux (Thoth) später: systemd-Unit statt dieses Skripts.
set -euo pipefail
LABEL="ch.noahrolli.argos"
ARGOS="$(cd "$(dirname "$0")/.." && pwd)"
PY="$ARGOS/.venv/bin/python"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
[ -x "$PY" ] || { echo "Argos-venv fehlt: $PY"; exit 1; }
"$PY" -c "import fastapi, uvicorn" 2>/dev/null || { echo "Zuerst: $PY -m pip install fastapi 'uvicorn[standard]'"; exit 1; }

mkdir -p "$HOME/Library/LaunchAgents"
cat > "$PLIST" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key>
  <array><string>$PY</string><string>-m</string><string>src.server</string></array>
  <key>WorkingDirectory</key><string>$ARGOS</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>5</integer>
  <key>ProcessType</key><string>Interactive</string>
  <key>StandardOutPath</key><string>$HOME/Library/Logs/argos.log</string>
  <key>StandardErrorPath</key><string>$HOME/Library/Logs/argos.log</string>
</dict>
</plist>
PL

launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
for _ in $(seq 1 20); do
  launchctl print "gui/$(id -u)/$LABEL" >/dev/null 2>&1 || break
  sleep 1
done
launchctl bootstrap "gui/$(id -u)" "$PLIST"
echo "Argos läuft: http://127.0.0.1:8020   (Logs: tail -f ~/Library/Logs/argos.log)"
