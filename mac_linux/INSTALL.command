#!/bin/bash
# Installs msi-stats on macOS or Linux: only needed the first time.
cd "$(dirname "$0")/.." || exit 1
source "mac_linux/_common.sh"

echo "=========================================================="
echo "  Installing msi-stats (only needed the first time)"
echo "=========================================================="
echo

if ! find_conda; then
    echo "Miniforge is not installed: downloading and installing it in $HOME/miniforge3 ..."
    os="$(uname)"; [ "$os" = "Darwin" ] && os="MacOSX"
    url="https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-${os}-$(uname -m).sh"
    installer="$(mktemp -t miniforge.XXXXXX)"
    if ! curl -fL -o "$installer" "$url"; then
        echo; echo "[ERROR] Could not download Miniforge. Check the internet connection."
        pause_and_exit 1
    fi
    if ! bash "$installer" -b -p "$HOME/miniforge3"; then
        echo; echo "[ERROR] Miniforge installation failed."
        pause_and_exit 1
    fi
    rm -f "$installer"
    find_conda || { echo "[ERROR] Miniforge was installed but cannot be found."; pause_and_exit 1; }
fi
echo "Found conda in: $CONDA_ROOT"
# shellcheck disable=SC1091
source "$CONDA_ROOT/etc/profile.d/conda.sh"

if conda env list | grep -q "^${ENV_NAME} "; then
    echo "The ${ENV_NAME} environment already exists: updating it..."
    conda env update -n "$ENV_NAME" -f environment.yml --prune || { echo "[ERROR] Update failed."; pause_and_exit 1; }
else
    echo "Creating the ${ENV_NAME} environment: this can take 5-15 minutes..."
    conda env create -n "$ENV_NAME" -f environment.yml || { echo "[ERROR] Could not create the environment."; pause_and_exit 1; }
fi

conda activate "$ENV_NAME" \
    && python -m pip install -e . \
    && python -m msi_stats.cli --help >/dev/null \
    || { echo; echo "[ERROR] The installation did not complete: send the text of this window to whoever gave you the program."; pause_and_exit 1; }

echo
echo "=========================================================="
echo "  INSTALLATION COMPLETE"
echo "  You can now use RUN_ANALYSIS.command"
echo "=========================================================="
pause_and_exit 0
