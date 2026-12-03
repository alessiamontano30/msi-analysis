#!/bin/bash
# Avvia tutta l'analisi MSI (per pixel + per campione).
# Uso: doppio clic (si apre una finestra per scegliere la cartella dei dati),
#      oppure da terminale:  ./AVVIA_ANALISI.command "/percorso/cartella dati"
cd "$(dirname "$0")/.." || exit 1
source "mac_linux/_common.sh"
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8

if ! find_conda; then
    echo "[ERRORE] Non trovo Miniforge/conda: esegui prima INSTALLA.command"
    pause_and_exit 1
fi
# shellcheck disable=SC1091
source "$CONDA_ROOT/etc/profile.d/conda.sh"
if ! conda activate "$ENV_NAME" 2>/dev/null; then
    echo "[ERRORE] L'ambiente ${ENV_NAME} non esiste: esegui prima INSTALLA.command"
    pause_and_exit 1
fi

echo "=========================================================="
echo "  Analisi MSI: per pixel + per campione"
echo "  Non chiudere questa finestra finche' non compare"
echo "  \"Premi Invio per chiudere\""
echo "=========================================================="
echo
python -m msi_stats.cli run-all "$@"
status=$?

echo
echo "=========================================================="
echo "  Fine. Il riepilogo e' nel file run_summary.txt"
echo "  dentro la cartella dei risultati (si apre da sola)."
echo "=========================================================="
pause_and_exit $status
