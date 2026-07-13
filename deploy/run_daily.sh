#!/bin/bash
# Daily QRA Pipeline and Submission to Energy Arena Challenge 8 (DE-LU)
# Runs daily at 11:10 CET via systemd timer (ew1-submission.timer)
#
# Workflow:
#   1) Data Pipeline: Fetch current SMARD/ENTSO-E/Weather/Commodities data
#   2) QRA Payload:   Generate quantile forecast via custom_model.py
#   3) Submission:    Submit payload to Energy Arena API

set -euo pipefail

PROJECTDIR="$(cd "$(dirname "$0")" && pwd)"
EADIR="$PROJECTDIR/energy-arena-participate"
LOGSDIR="$PROJECTDIR/logs"

mkdir -p "$LOGSDIR"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOGFILE="$LOGSDIR/qra_daily_${TIMESTAMP}.log"

log() {
    echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOGFILE"
}

{
    echo "======================================================="
    echo "EW1 Daily QRA Pipeline - $(date)"
    echo "======================================================="
    echo
} | tee "$LOGFILE"

# Activate venv
if [ -f "$PROJECTDIR/.venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$PROJECTDIR/.venv/bin/activate"
fi

# ===== STEP 1: FETCH DAILY DATA =====
log "STEP 1: Fetching daily data (SMARD/ENTSO-E/Weather)..."
cd "$PROJECTDIR"

if ! python src/daily_pipeline.py >> "$LOGFILE" 2>&1; then
    log "ERROR: Daily pipeline failed"
    exit 1
fi
log "OK: Daily data pipeline completed"

# ===== STEP 2: QRA PAYLOAD =====
log "STEP 2: Generating QRA forecast payload..."
cd "$EADIR"

PAYLOAD_FILE="submitted_payloads/challenge_8_qra_${TIMESTAMP}.json"

if ! python run_forecast_model.py --challenge_id 8 --save_payload "$PAYLOAD_FILE" >> "$LOGFILE" 2>&1; then
    log "ERROR: QRA payload generation failed"
    exit 1
fi
log "OK: QRA payload created -> $PAYLOAD_FILE"

# ===== STEP 3: SUBMIT TO ENERGY ARENA =====
log "STEP 3: Submitting payload to Energy Arena API..."

if ! python submit_forecast_to_energy_arena.py --payload_path "$PAYLOAD_FILE" >> "$LOGFILE" 2>&1; then
    log "ERROR: Energy Arena submission failed"
    exit 1
fi
log "OK: Energy Arena submission completed"

echo | tee -a "$LOGFILE"
echo "=======================================================" | tee -a "$LOGFILE"
echo "OK - Daily QRA Pipeline completed successfully" | tee -a "$LOGFILE"
echo "=======================================================" | tee -a "$LOGFILE"
