#!/bin/bash
# Installazione di msi-stats su Mac o Linux: serve solo la prima volta.
cd "$(dirname "$0")/.." || exit 1
source "mac_linux/_common.sh"

echo "=========================================================="
echo "  Installazione di msi-stats (serve solo la prima volta)"
echo "=========================================================="
echo

if ! find_conda; then
    echo "Miniforge non e' installato: lo scarico e lo installo in $HOME/miniforge3 ..."
    os="$(uname)"; [ "$os" = "Darwin" ] && os="MacOSX"
    url="https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-${os}-$(uname -m).sh"
    installer="$(mktemp -t miniforge.XXXXXX)"
    if ! curl -fL -o "$installer" "$url"; then
        echo; echo "[ERRORE] Download di Miniforge non riuscito. Controlla la connessione a internet."
        pause_and_exit 1
    fi
    if ! bash "$installer" -b -p "$HOME/miniforge3"; then
        echo; echo "[ERRORE] Installazione di Miniforge non riuscita."
        pause_and_exit 1
    fi
    rm -f "$installer"
    find_conda || { echo "[ERRORE] Miniforge installato ma non trovato."; pause_and_exit 1; }
fi
echo "Trovato conda in: $CONDA_ROOT"
# shellcheck disable=SC1091
source "$CONDA_ROOT/etc/profile.d/conda.sh"

if conda env list | grep -q "^${ENV_NAME} "; then
    echo "L'ambiente ${ENV_NAME} esiste gia': lo aggiorno..."
    conda env update -n "$ENV_NAME" -f environment.yml --prune || { echo "[ERRORE] Aggiornamento non riuscito."; pause_and_exit 1; }
else
    echo "Creo l'ambiente ${ENV_NAME}: puo' richiedere 5-15 minuti..."
    conda env create -n "$ENV_NAME" -f environment.yml || { echo "[ERRORE] Creazione dell'ambiente non riuscita."; pause_and_exit 1; }
fi

conda activate "$ENV_NAME" \
    && python -m pip install -e . \
    && python -m msi_stats.cli --help >/dev/null \
    || { echo; echo "[ERRORE] L'installazione non e' andata a buon fine: manda il testo di questa finestra a chi ti ha dato il programma."; pause_and_exit 1; }

echo
echo "=========================================================="
echo "  INSTALLAZIONE COMPLETATA"
echo "  Ora puoi usare AVVIA_ANALISI.command"
echo "=========================================================="
pause_and_exit 0
