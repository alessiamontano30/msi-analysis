"""
Interfaccia Streamlit per lanciare la pipeline MSI (gli script in script/) senza dover
ricordare l'ordine di esecuzione ne' i flag da riga di comando.

NON modifica ne' sostituisce nessuno script esistente: ogni step viene lanciato come
sottoprocesso separato (python3 script/<nome>.py --basedir ... --outdir ... --config ...),
esattamente come lo lanceresti a mano da terminale. Le dipendenze tra step (es. "Analiti
caratterizzanti" richiede prima "FDR pseudobulk" e "Marker per regione") vengono risolte e
ordinate automaticamente: puoi spuntare solo l'output finale che ti serve, gli step a monte
necessari vengono aggiunti da soli.

Uso (terminale, ambiente conda gia' attivo):
    streamlit run pipeline_app.py

Richiede: streamlit (oltre alle dipendenze dei singoli script, gia' in requirements.txt /
environment.yml).
"""

from __future__ import annotations

import base64
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
SCRIPT_DIR = BASE_DIR / "script"

st.set_page_config(page_title="Pipeline MSI", layout="wide")
st.title("Pipeline MSI — orchestratore")
st.caption(
    "Spunta gli output che ti servono, imposta il file di configurazione del campione e premi "
    "'Esegui'. Gli step a monte necessari (dipendenze) vengono aggiunti automaticamente."
)

# ----------------------------------------------------------------------------
# Configurazione campione
# ----------------------------------------------------------------------------

st.sidebar.header("Campione")
config_name = st.sidebar.text_input(
    "File di configurazione (JSON, nella cartella del progetto)", value="msi_config.json"
)
outdir_name = st.sidebar.text_input("Cartella di output", value="pca_output")
config_path = BASE_DIR / config_name
outdir_path = BASE_DIR / outdir_name

cfg = None
if config_path.exists():
    try:
        cfg = json.loads(config_path.read_text())
        st.sidebar.success(f"Config trovata: {config_name}")
        st.sidebar.json(
            {"region_files": cfg.get("region_files"), "average_file": cfg.get("average_file")},
            expanded=False,
        )
    except json.JSONDecodeError as e:
        st.sidebar.error(f"'{config_name}' non e' un JSON valido: {e}")
else:
    st.sidebar.error(
        f"Non trovo '{config_name}' in {BASE_DIR}. Copia msi_config.example.json, aggiorna "
        "region_files/average_file per il campione attuale, e indicane qui il nome."
    )

# ----------------------------------------------------------------------------
# Definizione degli step (id -> script, dipendenze, e opzioni esposte in UI)
# ----------------------------------------------------------------------------

STEPS: dict[str, dict] = {
    "pca": {
        "label": "PCA + statistiche (ANOVA/Tukey/MANOVA)",
        "script": "pca_msi_analysis.py",
        "requires": [],
    },
    "heatmap": {
        "label": "Heatmap aggregata per regione",
        "script": "pca_heatmap.py",
        "requires": ["pca"],
    },
    "heatmap_replicates": {
        "label": "Heatmap per pixel/replicato",
        "script": "pca_heatmap_replicates.py",
        "requires": ["pca"],
    },
    "heatmap_replicates_clustered": {
        "label": "Heatmap con clustering esatto (fastcluster)",
        "script": "pca_heatmap_replicates_clustered.py",
        "requires": ["pca"],
    },
    "tsne": {
        "label": "t-SNE",
        "script": "pca_msi_tsne.py",
        "requires": [],
    },
    "umap": {
        "label": "UMAP + statistiche associate (trustworthiness/silhouette/separazione)",
        "script": "pca_msi_umap.py",
        "requires": [],
    },
    "fdr": {
        "label": "Test per-analita su pixel grezzi + FDR",
        "script": "pca_msi_fdr.py",
        "requires": [],
    },
    "fdr_pseudobulk": {
        "label": "Test per-analita su pseudo-repliche + FDR (raccomandato)",
        "script": "pca_msi_fdr_pseudobulk.py",
        "requires": [],
    },
    "region_markers": {
        "label": "Marker per regione (log2FC vs le altre)",
        "script": "pca_msi_region_markers.py",
        "requires": [],
    },
    "characterizing_analytes": {
        "label": "Analiti caratterizzanti + dot plot",
        "script": "pca_msi_characterizing_analytes.py",
        "requires": ["fdr_pseudobulk", "region_markers"],
    },
    "roc": {
        "label": "ROC/AUC sugli analiti caratterizzanti",
        "script": "pca_msi_characterizing_analytes_roc.py",
        "requires": ["characterizing_analytes"],
    },
}

STEP_ORDER = list(STEPS.keys())  # ordine di visualizzazione nell'interfaccia


def resolve_order(selected: set[str]) -> list[str]:
    """Ordina gli step selezionati in modo che le dipendenze vengano sempre prima
    (topological sort via DFS), aggiungendo automaticamente le dipendenze mancanti."""
    resolved: list[str] = []

    def visit(step_id: str):
        if step_id in resolved:
            return
        for dep in STEPS[step_id]["requires"]:
            visit(dep)
        resolved.append(step_id)

    for step_id in selected:
        visit(step_id)
    return resolved


# ----------------------------------------------------------------------------
# UI: selezione step + opzioni principali
# ----------------------------------------------------------------------------

st.subheader("Output desiderati")
selected: set[str] = set()
extra_args: dict[str, list[str]] = {step_id: [] for step_id in STEPS}

col1, col2 = st.columns(2)
for i, step_id in enumerate(STEP_ORDER):
    step = STEPS[step_id]
    col = col1 if i % 2 == 0 else col2
    with col:
        checked = st.checkbox(step["label"], key=f"chk_{step_id}")
        if checked:
            selected.add(step_id)

with st.expander("Opzioni: Analiti caratterizzanti"):
    mode = st.radio(
        "Modalita' di selezione", ["stepwise", "threshold", "top-n-per-regione"], index=0,
        key="ca_mode",
    )
    if mode == "stepwise":
        n_steps = st.number_input("n-steps", value=2, min_value=0, key="ca_nsteps")
        extra_args["characterizing_analytes"] = ["--stepwise", "--n-steps", str(int(n_steps))]
        analytes_csv_name = "characterizing_analytes_stepwise.csv"
    elif mode == "threshold":
        log2fc_th = st.number_input("log2fc-threshold", value=1.0, key="ca_log2fc")
        eta2_th = st.number_input("eta2-threshold", value=0.14, key="ca_eta2")
        extra_args["characterizing_analytes"] = [
            "--log2fc-threshold", str(log2fc_th), "--eta2-threshold", str(eta2_th),
        ]
        analytes_csv_name = "characterizing_analytes_threshold.csv"
    else:
        top_n = st.number_input("top-n-per-regione", value=10, min_value=1, key="ca_topn")
        extra_args["characterizing_analytes"] = ["--top-n-per-region", str(int(top_n))]
        analytes_csv_name = f"characterizing_analytes_top{int(top_n)}perregion.csv"
    extra_args["roc"] = ["--analytes-table", f"{outdir_name}/tables/{analytes_csv_name}"]

with st.expander("Opzioni: FDR"):
    test_choice = st.radio("Test statistico", ["kruskal", "anova"], index=0, key="fdr_test")
    extra_args["fdr"] = ["--test", test_choice]
    extra_args["fdr_pseudobulk"] = ["--test", test_choice]

with st.expander("Opzioni: UMAP"):
    n_neighbors = st.number_input("n-neighbors", value=15, min_value=2, key="umap_nn")
    min_dist = st.number_input("min-dist", value=0.1, min_value=0.0, max_value=1.0, key="umap_md")
    extra_args["umap"] = ["--n-neighbors", str(int(n_neighbors)), "--min-dist", str(min_dist)]

# ----------------------------------------------------------------------------
# Esecuzione
# ----------------------------------------------------------------------------

run_clicked = st.button("Esegui", type="primary", disabled=(cfg is None or not selected))

if cfg is None:
    st.info("Imposta un file di configurazione valido nella barra laterale prima di eseguire.")
elif not selected:
    st.info("Spunta almeno un output.")

if run_clicked:
    ordered_steps = resolve_order(selected)
    auto_added = [s for s in ordered_steps if s not in selected]
    if auto_added:
        st.write(
            "Step aggiunti automaticamente perche' richiesti da altri: "
            + ", ".join(STEPS[s]["label"] for s in auto_added)
        )
    st.write("Ordine di esecuzione: " + " → ".join(STEPS[s]["label"] for s in ordered_steps))

    outdir_path.mkdir(parents=True, exist_ok=True)

    failed = False
    for step_id in ordered_steps:
        step = STEPS[step_id]
        st.markdown(f"### {step['label']}")
        cmd = [
            sys.executable, str(SCRIPT_DIR / step["script"]),
            "--basedir", str(BASE_DIR), "--outdir", str(outdir_path), "--config", str(config_path),
        ] + extra_args.get(step_id, [])
        st.code(" ".join(cmd), language="bash")

        log_placeholder = st.empty()
        buffer = ""
        proc = subprocess.Popen(
            cmd, cwd=SCRIPT_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        for line in proc.stdout:
            buffer += line
            log_placeholder.code(buffer, language=None)
        proc.wait()

        if proc.returncode != 0:
            st.error(f"'{step['script']}' e' terminato con errore (codice {proc.returncode}). Pipeline interrotta.")
            failed = True
            break
        st.success(f"'{step['script']}' completato.")

    if not failed:
        st.balloons()
        st.success("Pipeline completata.")

# ----------------------------------------------------------------------------
# Output generati
# ----------------------------------------------------------------------------

st.subheader("Output generati")
tables_dir = outdir_path / "tables"
figures_dir = outdir_path / "figures"

if tables_dir.exists() or figures_dir.exists():
    tab_tables, tab_figures = st.tabs(["Tabelle (CSV)", "Grafici (SVG)"])

    with tab_tables:
        csvs = sorted(tables_dir.glob("*.csv")) if tables_dir.exists() else []
        if not csvs:
            st.write("Nessuna tabella ancora generata.")
        for csv_path in csvs:
            with st.expander(csv_path.name):
                try:
                    df = pd.read_csv(csv_path)
                    st.dataframe(df.head(50))
                except Exception as e:
                    st.write(f"(anteprima non disponibile: {e})")
                st.download_button(
                    "Scarica CSV", data=csv_path.read_bytes(), file_name=csv_path.name,
                    key=f"dl_{csv_path.name}",
                )

    with tab_figures:
        svgs = sorted(figures_dir.glob("*.svg")) if figures_dir.exists() else []
        if not svgs:
            st.write("Nessun grafico ancora generato.")
        for svg_path in svgs:
            with st.expander(svg_path.name):
                b64 = base64.b64encode(svg_path.read_bytes()).decode()
                st.markdown(f'<img src="data:image/svg+xml;base64,{b64}" style="max-width:100%">', unsafe_allow_html=True)
                st.download_button(
                    "Scarica SVG", data=svg_path.read_bytes(), file_name=svg_path.name,
                    key=f"dl_{svg_path.name}",
                )
else:
    st.write("Nessun output ancora generato per questa cartella.")
