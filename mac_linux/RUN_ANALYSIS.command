#!/bin/bash
# Runs the whole MSI analysis (per pixel + per sample).
# Usage: double click (a window opens to choose the data folder),
#        or from a terminal:  ./RUN_ANALYSIS.command "/path/to/data folder"
cd "$(dirname "$0")/.." || exit 1
source "mac_linux/_common.sh"
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8

if ! find_conda; then
    echo "[ERROR] Miniforge/conda was not found: run INSTALL.command first"
    pause_and_exit 1
fi
# shellcheck disable=SC1091
source "$CONDA_ROOT/etc/profile.d/conda.sh"
if ! conda activate "$ENV_NAME" 2>/dev/null; then
    echo "[ERROR] The ${ENV_NAME} environment does not exist: run INSTALL.command first"
    pause_and_exit 1
fi

echo "=========================================================="
echo "  MSI analysis: per pixel + per sample"
echo "  Do not close this window until"
echo "  \"Press Enter to close\" appears"
echo "=========================================================="
echo
python -m msi_stats.cli run-all "$@"
status=$?

echo
echo "=========================================================="
echo "  Done. The summary is in run_summary.txt"
echo "  inside the results folder (it opens automatically)."
echo "=========================================================="
pause_and_exit $status
