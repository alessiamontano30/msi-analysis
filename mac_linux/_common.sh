# Shared by INSTALLA.command and AVVIA_ANALISI.command (not meant to be run directly).

ENV_NAME="${MSI_STATS_ENV:-msi-stats}"   # override only for testing

pause_and_exit() {
    echo
    read -r -p "Premi Invio per chiudere questa finestra..." _
    exit "${1:-0}"
}

find_conda() {
    # Miniforge / Miniconda / Anaconda in their standard install locations
    for d in "$HOME/miniforge3" "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/mambaforge" \
             "/opt/homebrew/Caskroom/miniforge/base" "/usr/local/Caskroom/miniforge/base" \
             "/opt/miniforge3" "/opt/miniconda3" "/opt/anaconda3"; do
        if [ -f "$d/etc/profile.d/conda.sh" ]; then
            CONDA_ROOT="$d"
            return 0
        fi
    done
    return 1
}
