"""
Streamlit interface for running the MSI pipeline (the msi-stats package's CLI subcommands)
without having to remember the execution order or the command-line flags.

Does NOT reimplement any pipeline logic: each step is launched as a separate subprocess
(python -m msi_stats.cli <command> --basedir ... --outdir ... --config ...), exactly the same
CLI a user would run by hand from the terminal (see README.md). Dependencies between steps
(e.g. "Characterizing analytes" requires "FDR pseudobulk" and "Region markers" first) are
resolved and ordered automatically: you can check just the final output you need, and the
required upstream steps are added on their own.

Usage (terminal, with the conda environment already active and the package installed via
`pip install -e .`):
    streamlit run pipeline_app.py

Requires: streamlit (in addition to msi-stats's own dependencies, already listed in
requirements.txt / environment.yml / pyproject.toml).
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

st.set_page_config(page_title="MSI Pipeline", layout="wide")
st.title("MSI Pipeline — orchestrator")
st.caption(
    "Check the outputs you need, set the sample's configuration file, and click 'Run'. "
    "Required upstream steps (dependencies) are added automatically."
)

# ----------------------------------------------------------------------------
# Sample configuration
# ----------------------------------------------------------------------------

st.sidebar.header("Sample")
config_name = st.sidebar.text_input(
    "Configuration file (JSON, in the project folder)", value="msi_config.json"
)
outdir_name = st.sidebar.text_input("Output folder", value="pca_output")
config_path = BASE_DIR / config_name
outdir_path = BASE_DIR / outdir_name

cfg = None
if config_path.exists():
    try:
        cfg = json.loads(config_path.read_text())
        st.sidebar.success(f"Config found: {config_name}")
        st.sidebar.json(
            {"region_files": cfg.get("region_files"), "average_file": cfg.get("average_file")},
            expanded=False,
        )
    except json.JSONDecodeError as e:
        st.sidebar.error(f"'{config_name}' is not valid JSON: {e}")
else:
    st.sidebar.error(
        f"Can't find '{config_name}' in {BASE_DIR}. Copy msi_config.example.json, update "
        "region_files/average_file for your current sample, and enter its name here."
    )

# ----------------------------------------------------------------------------
# Step definitions (id -> msi-stats CLI subcommand, dependencies, and options exposed in the UI)
# ----------------------------------------------------------------------------

STEPS: dict[str, dict] = {
    "pca": {
        "label": "PCA + statistics (ANOVA/Tukey/MANOVA)",
        "command": "analyze",
        "requires": [],
    },
    "heatmap": {
        "label": "Aggregated heatmap per region",
        "command": "heatmap",
        "requires": ["pca"],
    },
    "heatmap_replicates": {
        "label": "Per-pixel/replicate heatmap",
        "command": "heatmap-replicates",
        "requires": ["pca"],
    },
    "heatmap_replicates_clustered": {
        "label": "Heatmap with exact clustering (fastcluster)",
        "command": "heatmap-replicates-clustered",
        "requires": ["pca"],
    },
    "tsne": {
        "label": "t-SNE",
        "command": "tsne",
        "requires": [],
    },
    "umap": {
        "label": "UMAP + associated statistics (trustworthiness/silhouette/separation)",
        "command": "umap",
        "requires": [],
    },
    "fdr": {
        "label": "Per-analyte test on raw pixels + FDR",
        "command": "fdr",
        "requires": [],
    },
    "fdr_pseudobulk": {
        "label": "Per-analyte test on pseudo-replicates + FDR (recommended)",
        "command": "fdr-pseudobulk",
        "requires": [],
    },
    "region_markers": {
        "label": "Region markers (log2FC vs the rest)",
        "command": "region-markers",
        "requires": [],
    },
    "characterizing_analytes": {
        "label": "Characterizing analytes + dot plot",
        "command": "characterizing-analytes",
        "requires": ["fdr_pseudobulk", "region_markers"],
    },
    "roc": {
        "label": "ROC/AUC on the characterizing analytes",
        "command": "characterizing-analytes-roc",
        "requires": ["characterizing_analytes"],
    },
}

STEP_ORDER = list(STEPS.keys())  # display order in the interface


def resolve_order(selected: set[str]) -> list[str]:
    """Orders the selected steps so dependencies always come first (topological sort via
    DFS), automatically adding any missing dependencies."""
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
# UI: step selection + main options
# ----------------------------------------------------------------------------

st.subheader("Desired outputs")
selected: set[str] = set()
extra_args: dict[str, list[str]] = {step_id: [] for step_id in STEPS}

# The heatmap-family commands default to a *relative* --top-loadings/--pca-scores path
# (pca_output/tables/...), which only resolves correctly if the process's cwd happens to
# match --outdir. Since that's not guaranteed here, point them explicitly at the actual
# configured output folder instead of relying on each command's own default.
_top_loadings_path = str(outdir_path / "tables" / "pca_loadings_top.csv")
_pca_scores_path = str(outdir_path / "tables" / "pca_scores.csv")
extra_args["heatmap"] = ["--top-loadings", _top_loadings_path]
extra_args["heatmap_replicates"] = ["--top-loadings", _top_loadings_path, "--pca-scores", _pca_scores_path]
extra_args["heatmap_replicates_clustered"] = ["--top-loadings", _top_loadings_path]

col1, col2 = st.columns(2)
for i, step_id in enumerate(STEP_ORDER):
    step = STEPS[step_id]
    col = col1 if i % 2 == 0 else col2
    with col:
        checked = st.checkbox(step["label"], key=f"chk_{step_id}")
        if checked:
            selected.add(step_id)

with st.expander("Options: Characterizing analytes"):
    mode = st.radio(
        "Selection mode", ["stepwise", "threshold", "top-n-per-region"], index=0,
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
        top_n = st.number_input("top-n-per-region", value=10, min_value=1, key="ca_topn")
        extra_args["characterizing_analytes"] = ["--top-n-per-region", str(int(top_n))]
        analytes_csv_name = f"characterizing_analytes_top{int(top_n)}perregion.csv"
    extra_args["roc"] = ["--analytes-table", f"{outdir_name}/tables/{analytes_csv_name}"]

with st.expander("Options: FDR"):
    test_choice = st.radio("Statistical test", ["kruskal", "anova"], index=0, key="fdr_test")
    extra_args["fdr"] = ["--test", test_choice]
    extra_args["fdr_pseudobulk"] = ["--test", test_choice]

with st.expander("Options: UMAP"):
    n_neighbors = st.number_input("n-neighbors", value=15, min_value=2, key="umap_nn")
    min_dist = st.number_input("min-dist", value=0.1, min_value=0.0, max_value=1.0, key="umap_md")
    extra_args["umap"] = ["--n-neighbors", str(int(n_neighbors)), "--min-dist", str(min_dist)]

# ----------------------------------------------------------------------------
# Execution
# ----------------------------------------------------------------------------

run_clicked = st.button("Run", type="primary", disabled=(cfg is None or not selected))

if cfg is None:
    st.info("Set a valid configuration file in the sidebar before running.")
elif not selected:
    st.info("Check at least one output.")

if run_clicked:
    ordered_steps = resolve_order(selected)
    auto_added = [s for s in ordered_steps if s not in selected]
    if auto_added:
        st.write(
            "Steps added automatically because other steps require them: "
            + ", ".join(STEPS[s]["label"] for s in auto_added)
        )
    st.write("Execution order: " + " → ".join(STEPS[s]["label"] for s in ordered_steps))

    outdir_path.mkdir(parents=True, exist_ok=True)

    failed = False
    for step_id in ordered_steps:
        step = STEPS[step_id]
        st.markdown(f"### {step['label']}")
        cmd = [
            sys.executable, "-m", "msi_stats.cli", step["command"],
            "--basedir", str(BASE_DIR), "--outdir", str(outdir_path), "--config", str(config_path),
        ] + extra_args.get(step_id, [])
        st.code(" ".join(cmd), language="bash")

        log_placeholder = st.empty()
        buffer = ""
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        for line in proc.stdout:
            buffer += line
            log_placeholder.code(buffer, language=None)
        proc.wait()

        if proc.returncode != 0:
            st.error(f"'msi-stats {step['command']}' exited with an error (code {proc.returncode}). Pipeline stopped.")
            failed = True
            break
        st.success(f"'msi-stats {step['command']}' completed.")

    if not failed:
        st.balloons()
        st.success("Pipeline completed.")

# ----------------------------------------------------------------------------
# Generated output
# ----------------------------------------------------------------------------

st.subheader("Generated output")
tables_dir = outdir_path / "tables"
figures_dir = outdir_path / "figures"

if tables_dir.exists() or figures_dir.exists():
    tab_tables, tab_figures = st.tabs(["Tables (CSV)", "Figures (SVG)"])

    with tab_tables:
        csvs = sorted(tables_dir.glob("*.csv")) if tables_dir.exists() else []
        if not csvs:
            st.write("No table generated yet.")
        for csv_path in csvs:
            with st.expander(csv_path.name):
                try:
                    df = pd.read_csv(csv_path)
                    st.dataframe(df.head(50))
                except Exception as e:
                    st.write(f"(preview not available: {e})")
                st.download_button(
                    "Download CSV", data=csv_path.read_bytes(), file_name=csv_path.name,
                    key=f"dl_{csv_path.name}",
                )

    with tab_figures:
        svgs = sorted(figures_dir.glob("*.svg")) if figures_dir.exists() else []
        if not svgs:
            st.write("No figure generated yet.")
        for svg_path in svgs:
            with st.expander(svg_path.name):
                b64 = base64.b64encode(svg_path.read_bytes()).decode()
                st.markdown(f'<img src="data:image/svg+xml;base64,{b64}" style="max-width:100%">', unsafe_allow_html=True)
                st.download_button(
                    "Download SVG", data=svg_path.read_bytes(), file_name=svg_path.name,
                    key=f"dl_{svg_path.name}",
                )
else:
    st.write("No output generated yet for this folder.")
