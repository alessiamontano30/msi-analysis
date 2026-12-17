"""
Runs the whole analysis on a folder of SCiLS exports with a single command, for users who
don't want to deal with the individual steps:

  1. per-pixel analysis: every msi-stats step, on all pixels (results in 1_pixel/);
  2. per-sample analysis (MetaboAnalyst-style, one row per tissue, `sample-level`), on the
     average file (results in 2_samples/);
  3. putative lipid annotation and lipid class profiles (`lipids`, results in 3_lipids/),
     with the lipid names also added to the characterizing-analyte tables of parts 1 and 2.
     The ion mode is read from "polarity" in msi_config.json (positive if absent).
  4. spatial analysis (`spatial`, results in 4_spatial/), only if the data folder (or a
     sub-folder) contains imzML files exported from SCiLS, one per tissue section: Moran's I,
     ion maps of the characterizing analytes of part 2, segmentation, lipid class maps.

`--only` runs just some of the three analyses: `stats` (parts 1 and 2), `lipids` (part 3),
`spatial` (part 4); without it, all of them run. `--ppm` sets the mass tolerance of the lipid
annotation (default 20 ppm, or "ppm" in msi_config.json), also used for the lipid class maps.

The data folder must contain the region CSVs exported from SCiLS (one per region/tissue) and
the average file. If it also contains an msi_config.json, that is used; otherwise the files
are recognized automatically and the configuration is written into the results folder (to
edit it, e.g. to set the experimental groups, copy it into the data folder as
msi_config.json and run again).

Each step runs as a separate process and its output is shown live and saved in a log. If a
step fails, only the steps that need its output are skipped; the others still run. A
summary is printed at the end and saved as run_summary.txt.

Usage:
    msi-stats run-all                      # asks for the data folder in a window
    msi-stats run-all "C:\\data\\my sample"
    msi-stats run-all DATA_DIR --skip-pixel   # only the per-sample analysis
    msi-stats run-all DATA_DIR --skip-tsne --skip-umap
    msi-stats run-all DATA_DIR --skip-lipids --skip-spatial
    msi-stats run-all DATA_DIR --only stats        # only the statistics (parts 1 and 2)
    msi-stats run-all DATA_DIR --only lipids --ppm 10
    msi-stats run-all DATA_DIR --only spatial
    msi-stats run-all DATA_DIR --only lipids spatial
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .analysis import detect_config

# analyses that --only can choose, in the order they run
ANALYSES = ("stats", "lipids", "spatial")

PIXEL_STEPS: list[tuple[str, list[str], list[str]]] = [
    # (command, extra args, required earlier commands)
    ("analyze", [], []),
    ("heatmap", [], ["analyze"]),
    ("heatmap-replicates", [], ["analyze"]),
    ("heatmap-replicates-clustered", [], ["analyze"]),
    ("fdr", [], []),
    ("fdr-pseudobulk", [], []),
    ("region-markers", [], []),
    ("characterizing-analytes", ["--stepwise"], ["fdr-pseudobulk", "region-markers"]),
    ("characterizing-analytes-roc", [], ["characterizing-analytes"]),
    # slowest steps last, so everything else is ready first
    ("umap", [], []),
    ("tsne", [], []),
]

def ask_for_folder() -> Path | None:
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        chosen = filedialog.askdirectory(title="Choose the folder with the SCiLS CSV files")
        root.destroy()
        return Path(chosen) if chosen else None
    except Exception:
        typed = input("Path of the folder with the SCiLS CSV files: ").strip().strip('"')
        return Path(typed) if typed else None


def open_folder(path: Path):
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)  # noqa: S606 - opening the results folder for the user
        elif sys.platform == "darwin":
            subprocess.run(["open", str(path)], check=False)
        else:
            subprocess.run(["xdg-open", str(path)], check=False)
    except Exception:
        pass


# ----------------------------------------------------------------------------
# Running the steps
# ----------------------------------------------------------------------------

class Logger:
    def __init__(self, path: Path):
        self.file = open(path, "a", encoding="utf-8")

    def __call__(self, text: str = ""):
        print(text, flush=True)
        self.file.write(text + "\n")
        self.file.flush()


def run_step(command: str, args: list[str], log: Logger, log_dir: Path) -> tuple[str, float]:
    cmd = [sys.executable, "-u", "-m", "msi_stats.cli", command, *args]
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    t0 = time.time()
    with open(log_dir / f"{command}.log", "w", encoding="utf-8") as step_log:
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace", bufsize=1, env=env)
        except OSError as e:
            log(f"   could not start: {e}")
            return "ERROR", 0.0
        for line in proc.stdout:
            line = line.rstrip("\n")
            if line.startswith("OMP: Info"):
                continue
            print("   " + line, flush=True)
            step_log.write(line + "\n")
        proc.wait()
    return ("OK" if proc.returncode == 0 else f"ERROR (code {proc.returncode})"), time.time() - t0


def fmt_duration(seconds: float) -> str:
    m, s = divmod(int(round(seconds)), 60)
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_dir", nargs="?", default=None,
                        help="Folder with the SCiLS CSVs (if omitted, a window asks for it)")
    parser.add_argument("--results-dir", default=None,
                        help="Where to write the results (default: a new 'results_<date-time>' folder inside the data folder)")
    parser.add_argument("--skip-pixel", action="store_true", help="Skip the per-pixel analysis")
    parser.add_argument("--skip-samples", action="store_true", help="Skip the per-sample analysis")
    parser.add_argument("--skip-tsne", action="store_true", help="Skip t-SNE (the slowest step with many pixels)")
    parser.add_argument("--skip-umap", action="store_true", help="Skip UMAP")
    parser.add_argument("--skip-lipids", action="store_true", help="Skip the lipid annotation and profiles")
    parser.add_argument("--skip-spatial", action="store_true", help="Skip the spatial analysis of the imzML files")
    parser.add_argument("--only", nargs="+", choices=list(ANALYSES), default=None, metavar="ANALYSIS",
                        help="Run only these analyses: stats (per pixel + per sample), lipids, spatial "
                             "(one or more; default: all)")
    parser.add_argument("--ppm", type=float, default=None,
                        help="Mass tolerance of the lipid annotation in ppm (default 20, or 'ppm' in msi_config.json)")
    parser.add_argument("--no-open", action="store_true", help="Don't open the results folder at the end")
    args = parser.parse_args()
    if args.ppm is not None and args.ppm <= 0:
        parser.error("--ppm must be a positive number")
    if args.only:
        chosen = set(args.only)
        args.skip_pixel = args.skip_pixel or "stats" not in chosen
        args.skip_samples = args.skip_samples or "stats" not in chosen
        args.skip_lipids = args.skip_lipids or "lipids" not in chosen
        args.skip_spatial = args.skip_spatial or "spatial" not in chosen

    data_dir = Path(args.data_dir) if args.data_dir else ask_for_folder()
    if data_dir is None:
        raise SystemExit("No folder chosen.")
    data_dir = data_dir.expanduser().resolve()
    if not data_dir.is_dir():
        raise SystemExit(f"Folder not found: {data_dir}")

    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M")
    results = Path(args.results_dir).resolve() if args.results_dir else data_dir / f"results_{stamp}"
    results.mkdir(parents=True, exist_ok=True)
    log_dir = results / "logs"
    log_dir.mkdir(exist_ok=True)
    log = Logger(results / "run_summary.txt")

    # Windows Notepad may silently save it as msi_config.json.txt
    candidates = [data_dir / "msi_config.json", data_dir / "msi_config.json.txt"]
    user_config = next((c for c in candidates if c.exists()), None)
    if user_config is not None:
        config_path = user_config
        try:
            cfg = json.loads(user_config.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as e:
            raise SystemExit(f"{user_config.name} is not valid JSON (line {e.lineno}, column {e.colno}): {e.msg}.\n"
                             "Check commas, quotes and braces, or delete the file to use automatic detection.")
        log(f"Configuration: {user_config}")
    else:
        cfg = detect_config(data_dir)
        config_path = results / "msi_config_used.json"
        config_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        log(f"Configuration recognized automatically, saved in: {config_path}")
    log(f"Data folder:    {data_dir}")
    log(f"Results folder: {results}")
    log(f"Regions ({len(cfg['region_files'])}): " + ", ".join(cfg["region_files"]))
    log(f"Average file:   {cfg['average_file']}")
    if args.only:
        log("Analyses:       " + ", ".join(a for a in ANALYSES if a in args.only) + " (--only)")
    ppm_args = ["--ppm", f"{args.ppm:g}"] if args.ppm is not None else []
    if args.ppm is not None and not (args.skip_lipids and args.skip_spatial):
        log(f"Lipid annotation tolerance: {args.ppm:g} ppm (--ppm)")

    plan: list[tuple[str, str, list[str], list[str]]] = []  # (part, command, args, requires)
    if not args.skip_pixel:
        pixel_out = results / "1_pixel"
        common = ["--basedir", str(data_dir), "--config", str(config_path), "--outdir", str(pixel_out)]
        for command, extra, requires in PIXEL_STEPS:
            if (command == "tsne" and args.skip_tsne) or (command == "umap" and args.skip_umap):
                continue
            plan.append(("1 per pixel", command, common + extra, requires))
    if not args.skip_samples:
        sample_out = results / "2_samples"
        plan.append(("2 per sample", "sample-level",
                     ["--basedir", str(data_dir), "--config", str(config_path), "--outdir", str(sample_out)], []))

    if not args.skip_lipids:
        lipid_args = ["--basedir", str(data_dir), "--config", str(config_path), "--outdir", str(results / "3_lipids")]
        if not args.skip_pixel:
            lipid_args += ["--annotate-table", str(results / "1_pixel" / "tables" / "characterizing_analytes_stepwise.csv")]
        if not args.skip_samples:
            lipid_args += ["--annotate-table", str(results / "2_samples" / "tables" / "characterizing_analytes_stepwise.csv")]
        plan.append(("3 lipids", "lipids", lipid_args + ppm_args, []))

    if not args.skip_spatial:
        imzml = [p for p in data_dir.rglob("*") if p.suffix.lower() == ".imzml"]
        if imzml:
            log(f"imzML files:    {len(imzml)} (spatial analysis in 4_spatial)")
            spatial_args = ["--basedir", str(data_dir), "--config", str(config_path),
                            "--outdir", str(results / "4_spatial"), "--lipid-classes"]
            if not args.skip_samples:
                spatial_args += ["--mz-table", str(results / "2_samples" / "tables" / "characterizing_analytes_stepwise.csv")]
            plan.append(("4 spatial", "spatial", spatial_args + ppm_args, []))
        elif args.only and "spatial" in args.only:
            raise SystemExit(f"--only spatial: no imzML files found in {data_dir} or its sub-folders. Export "
                             "one imzML per tissue section from SCiLS, with the same feature list as the average file.")

    status: dict[str, str] = {}
    timings: dict[str, float] = {}
    t_start = time.time()
    for i, (part, command, step_args, requires) in enumerate(plan, 1):
        log(f"\n{'=' * 78}\n[{i}/{len(plan)}] {part}: {command}   (started {dt.datetime.now():%H:%M})\n{'=' * 78}")
        failed_deps = [r for r in requires if status.get(r) != "OK"]
        if failed_deps:
            status[command] = "SKIPPED"
            log(f"   skipped: needs {', '.join(failed_deps)}, which did not complete")
            continue
        st, secs = run_step(command, step_args, log, log_dir)
        status[command], timings[command] = st, secs
        log(f"--> {command}: {st} in {fmt_duration(secs)}")

    log(f"\n{'=' * 78}\nSUMMARY (total time {fmt_duration(time.time() - t_start)})\n{'=' * 78}")
    for part, command, _, _ in plan:
        t = fmt_duration(timings[command]) if command in timings else ""
        log(f"  {part:13s} {command:30s} {status.get(command, ''):22s} {t}")
    n_bad = sum(1 for s in status.values() if s != "OK")
    if n_bad:
        log(f"\n{n_bad} step(s) did not complete: see the files in {log_dir}")
    else:
        log("\nAll steps completed.")
    log(f"Results: {results}")
    log(
        "\nHow to read the statistics:\n"
        "  1_pixel   p/q-values computed on pixels or on pixel sub-clusters of the same sections are a\n"
        "            descriptive RANKING of the m/z (read them with the effect size and the AUC), not\n"
        "            evidence that the regions differ: pixels are not independent replicates, and if the\n"
        "            regions are segments computed from the same spectra the comparison is circular.\n"
        "  2_samples one observation per tissue: this is the analysis to use to test whether the\n"
        "            experimental groups differ.\n"
        "  3_lipids  lipid names are putative (exact mass only, sum composition): check the flags;\n"
        "            per-region profiles are descriptive, per-group tests are one observation per tissue.\n"
        "  4_spatial Moran's I and the segmentation describe each section; the group comparisons use\n"
        "            one value per tissue. Sections exported with another feature list are left out."
    )

    if not args.no_open:
        open_folder(results)
    sys.exit(1 if n_bad else 0)


if __name__ == "__main__":
    main()
