#!/usr/bin/env bash
# Run one bench stage on a B300 and show its outcome.  scripts/stage.sh <stage> [timeout_s] [gpu, such as B200 or B300:2] [args]
cd "$(dirname "$0")/.."
LOG=$1_${3:-B300}.log
modal run modal_runner/app.py --stage "$1" --timeout "${2:-200}" --gpu "${3:-B300}" --args="${4:-}" > "$LOG" 2>&1
code=$?
grep -E "^budget|STOP|deadline|\"error\"|failed|^exit code|Error|resume:" "$LOG" | grep -v Xid | cut -c1-400 | head -30
exit $code
