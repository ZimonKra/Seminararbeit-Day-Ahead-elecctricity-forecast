#!/bin/bash
# Setup script for BW Cloud VM
# Run once after cloning the repo to configure the environment and systemd timer.
#
# Usage:
#   git clone <your-repo-url> ~/ew1-modular
#   cd ~/ew1-modular
#   bash setup_vm.sh

set -euo pipefail

PROJECTDIR="$(cd "$(dirname "$0")" && pwd)"
SERVICE_NAME="ew1-submission"

echo "=== EW1 VM Setup ==="
echo "Project dir: $PROJECTDIR"

# 1) Python venv
if [ ! -d "$PROJECTDIR/.venv" ]; then
    echo "[1/5] Creating Python venv..."
    python3 -m venv "$PROJECTDIR/.venv"
fi

echo "[2/5] Installing Python dependencies..."
"$PROJECTDIR/.venv/bin/pip" install --upgrade pip -q
"$PROJECTDIR/.venv/bin/pip" install -r "$PROJECTDIR/requirements.txt" -q

# 2) Make shell script executable
echo "[3/5] Setting permissions..."
chmod +x "$PROJECTDIR/run_daily.sh"

# 3) Create submitted_payloads dir
mkdir -p "$PROJECTDIR/energy-arena-participate/submitted_payloads"
mkdir -p "$PROJECTDIR/logs"

# 4) Install systemd units (requires sudo)
echo "[4/5] Installing systemd units..."
ACTUAL_USER="${SUDO_USER:-$(whoami)}"
ACTUAL_HOME=$(eval echo "~$ACTUAL_USER")

# Patch the service file with actual paths and user
sed \
    -e "s|User=ubuntu|User=$ACTUAL_USER|g" \
    -e "s|/home/ubuntu/ew1-modular|$PROJECTDIR|g" \
    "$PROJECTDIR/ew1-submission.service" \
    | sudo tee /etc/systemd/system/${SERVICE_NAME}.service > /dev/null

sudo cp "$PROJECTDIR/ew1-submission.timer" /etc/systemd/system/${SERVICE_NAME}.timer

sudo systemctl daemon-reload
sudo systemctl enable --now ${SERVICE_NAME}.timer

echo "[5/5] Done."
echo
echo "Timer status:"
sudo systemctl status ${SERVICE_NAME}.timer --no-pager
echo
echo "Next run:"
systemctl list-timers ${SERVICE_NAME}.timer --no-pager

echo
echo "=== Setup complete ==="
echo "Make sure .env contains: ARENA_API_KEY=your_key_here"
echo "Test manually: bash run_daily.sh"
