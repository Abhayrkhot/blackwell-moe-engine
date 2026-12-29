#!/usr/bin/env bash
# Run one bench stage on a B300 and show its outcome.  scripts/stage.sh <stage> [timeout_s]
cd "$(dirname "$0")/.."
modal run modal_runner/app.py --stage "$1" --timeout "${2:-200}" > "$1.log" 2>&1
code=$?
grep -E "^budget|STOP|deadline|\"error\"|failed|^exit code|Error|resume:" "$1.log" | cut -c1-400 | head -30
exit $code
