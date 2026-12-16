#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Runs the cross-mould transfer pipeline (all stages, or one) and collects the manuscript
tables and figures.

  STAGE 1  train     KAN and MLP ensembles of mould A in three feature spaces
  STAGE 2  test      zero-shot test on moulds B, C and D
  STAGE 3  fewshot   0, 5, 10 and 20 labelled target shots
  STAGE 4  temporal  temporal reference of mould A and the period limit
  STAGE 5  compare   Tables 1 and 3 to 8, Figs. 1 to 3 and 5 to 10

Each stage runs in its own worker processes; --jobs sets how many run at once.
Folds and draws have fixed seeds, so the results do not depend on --jobs.
Finished work is checkpointed, so a stopped run continues where it ended.

Data: put the twelve CSV files (three characteristics x four moulds, see
data/README.md) in one folder and pass it with --folder. Results go to
<folder>/P7_outputs/ (Figures/, Tables/, P7_Results/ and a run log).

  python run_pipeline.py --folder path/to/data                  all stages
  python run_pipeline.py check --folder path/to/data            check the files only
  python run_pipeline.py train --folder path/to/data --jobs 3   one stage
  python run_pipeline.py all --folder path/to/data --chars Viscosity --spaces raw --draws 2
                                                                quick trial
"""
import os
import sys
import io
import time
import glob
import shutil
import logging
import argparse
import platform
import importlib
import subprocess
import traceback

# single-threaded CPU arithmetic for repeatable results (inherited by the workers)
for _k, _v in {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
               "NUMEXPR_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1", "PYTHONHASHSEED": "0",
               "CUDA_VISIBLE_DEVICES": "", "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"}.items():
    os.environ.setdefault(_k, _v)

# =============================================================================
# CONFIGURATION
# =============================================================================
SCRIPT_PATH = os.path.abspath(__file__)
SCRIPT_DIR = os.path.dirname(SCRIPT_PATH)
OUTPUT_NAME = "P7_outputs"

CHARACTERISTICS = ["MDK", "Viscosity", "Tensile"]
FEATURE_SPACES = ["raw", "dimensionless", "standardised"]
FEWSHOT_SPACES = ["raw", "standardised"]
TEMPORAL_SPACES = ["raw", "dimensionless"]
STAGES = ["train", "test", "fewshot", "temporal", "compare"]

# data files that must be in the data folder
DATA_FILES = {
    "A (source)": ["{c}_TrainingData.csv"],
    "B (target)": ["Mold_B_{c}_TrainingData.csv"],
    "C (target)": ["Mold_C_{c}_TrainingData.csv"],
    "D (target)": ["Mold_D_{c}_TrainingData.csv"],
}
# the same names with spaces instead of underscores
DATA_FILES_ALT = {
    "A (source)": ["Mold A_{c}_TrainingData.csv", "Mold_A_{c}_TrainingData.csv"],
    "B (target)": ["Mold B_{c}_TrainingData.csv"],
    "C (target)": ["Mold C_{c}_TrainingData.csv"],
    "D (target)": ["Mold D_{c}_TrainingData.csv"],
}


# =============================================================================
# LOGGING
# =============================================================================
logger = logging.getLogger("paper7_pipeline")
logger.setLevel(logging.INFO)
try:
    _stream = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace",
                               line_buffering=True) if hasattr(sys.stdout, "buffer") else sys.stdout
except Exception:
    _stream = sys.stdout
_ch = logging.StreamHandler(_stream)
_ch.setFormatter(logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S"))
logger.addHandler(_ch)


def attach_log(folder):
    os.makedirs(folder, exist_ok=True)
    fh = logging.FileHandler(os.path.join(folder, "Paper7_pipeline.log"), encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s  %(levelname)s  %(message)s", "%Y-%m-%d %H:%M:%S"))
    logger.addHandler(fh)


def banner(text):
    logger.info("=" * 78)
    logger.info(text)
    logger.info("=" * 78)


# =============================================================================
# SECTION 1  -  DATA FOLDER
# =============================================================================
def select_folder(args):
    f = os.path.abspath(args.folder)
    if not os.path.isdir(f):
        sys.exit(f"Folder not found: {f}")
    return f


def out_dir(folder):
    return os.path.join(folder, OUTPUT_NAME)


def results_root(folder):
    return os.path.join(out_dir(folder), "P7_Results")


# =============================================================================
# SECTION 2  -  DATA CHECK
# =============================================================================
def find_file(folder, mould, char):
    for pat in DATA_FILES[mould] + DATA_FILES_ALT[mould]:
        p = os.path.join(folder, pat.format(c=char))
        if os.path.exists(p):
            return p
    return None


def step_data(folder, chars):
    banner(f"DATA  {os.path.basename(folder)}")
    import csv
    missing, rows = [], []
    for mould in DATA_FILES:
        for c in chars:
            p = find_file(folder, mould, c)
            if p is None:
                missing.append(DATA_FILES[mould][0].format(c=c))
                continue
            with open(p, encoding="utf-8-sig", errors="replace", newline="") as fh:
                n = sum(1 for _ in csv.reader(fh)) - 1
            logger.info(f"  {mould:11s} {c:10s} {os.path.basename(p):38s} {n:7d} rows")
            rows.append(p)
    for m in missing:
        logger.error(f"  MISSING  {m}")
    if missing:
        logger.error(f"  {len(missing)} data file(s) missing in {folder}. See data/README.md.")
    else:
        logger.info(f"  all {len(rows)} data files found")
    return not missing


# =============================================================================
# SECTION 3  -  WORKER ENTRY
# =============================================================================
def worker_entry(argv):
    """Internal: python run_pipeline.py --run <module> <module arguments>"""
    name, rest = argv[0], argv[1:]
    sys.path.insert(0, SCRIPT_DIR)
    sys.argv = [name + ".py"] + rest
    importlib.import_module(name).main()


# =============================================================================
# SECTION 4  -  RUNNING THE STAGES (worker processes)
# =============================================================================
def launch(module, args, log_path):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    fh = open(log_path, "w", encoding="utf-8")
    cmd = [sys.executable, "-u", SCRIPT_PATH, "--run", module] + [str(a) for a in args]
    return subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=os.environ.copy(), cwd=SCRIPT_DIR)


def run_queue(tasks, jobs, logdir):
    """tasks: list of (label, module, args). At most `jobs` processes at once."""
    pending, running, failed = list(tasks), {}, []
    t0 = time.time()
    while pending or running:
        while pending and len(running) < max(jobs, 1):
            label, module, args = pending.pop(0)
            running[label] = launch(module, args, os.path.join(logdir, f"{label}.log"))
            logger.info(f"  started   {label}")
        time.sleep(3)
        for label in list(running):
            rc = running[label].poll()
            if rc is None:
                continue
            del running[label]
            if rc == 0:
                logger.info(f"  finished  {label}  ({(time.time() - t0) / 60:.1f} min)")
            else:
                failed.append(label)
                logger.error(f"  FAILED    {label} (exit {rc}), see {os.path.join(logdir, label + '.log')}")
    return failed


def stage_train(folder, chars, spaces, jobs):
    banner(f"STAGE 1  TRAIN  {', '.join(chars)}  x  {', '.join(spaces)}  ({jobs} process(es))")
    root, logdir = results_root(folder), os.path.join(out_dir(folder), "_runner_logs")
    base = lambda sp, ch: ["--feature-space", sp, "--data-dir", folder, "--out-root", root, "--chars", ch]
    order = sorted(chars, key=lambda c: {"MDK": 0, "Tensile": 1}.get(c, 2))
    # Raw and dimensionless first. Within mould A the standardised space is an
    # affine map of the raw space, which the min-max scaler removes, so it reuses
    # the raw hyperparameters and only refits the ensembles.
    first = [(f"train_{sp}_{ch}", "P7_Train_MouldA", base(sp, ch))
             for ch in order for sp in spaces if sp != "standardised"]
    failed = run_queue(first, jobs, logdir)
    if "standardised" in spaces:
        reuse = ["--reuse-params-from", os.path.join(root, "raw")] if "raw" in spaces else []
        failed += run_queue([(f"train_standardised_{ch}", "P7_Train_MouldA",
                              base("standardised", ch) + reuse) for ch in order], jobs, logdir)
    summarise_training(folder, spaces)
    return not failed


def summarise_training(folder, spaces):
    """Merges the nested-CV tables that the workers wrote per characteristic."""
    import pandas as pd
    for sp in spaces:
        base = os.path.join(results_root(folder), sp, "MouldA")
        rows = [pd.read_csv(p) for ch in CHARACTERISTICS
                for p in [os.path.join(base, ch, f"{ch}_NestedCV_Summary.csv")] if os.path.exists(p)]
        if rows:
            pd.concat(rows, ignore_index=True).to_csv(os.path.join(base, "A_NestedCV_Summary.csv"), index=False)


def stage_test(folder, chars, spaces, jobs, clip_only=False):
    banner("STAGE 2  ZERO-SHOT TEST ON THE TARGET MOULDS" + ("  (clipped inputs only)" if clip_only else ""))
    root, logdir = results_root(folder), os.path.join(out_dir(folder), "_runner_logs")
    tasks = [(f"test_{sp}" + ("_clip" if clip_only else ""), "P7_Test_CrossMould",
              ["--feature-space", sp, "--data-dir", folder, "--results-root", root, "--chars"] + chars
              + (["--clip-only"] if clip_only else []))
             for sp in spaces]
    return not run_queue(tasks, jobs, logdir)


def stage_fewshot(folder, chars, spaces, jobs, draws):
    banner("STAGE 3  FEW-SHOT ADAPTATION")
    root, logdir = results_root(folder), os.path.join(out_dir(folder), "_runner_logs")
    sp_list = [s for s in spaces if s in FEWSHOT_SPACES]
    tasks = [(f"fewshot_{sp}_{ch}", "P7_FewShot",
              ["--data-dir", folder, "--results-root", root, "--spaces", sp, "--chars", ch,
               "--draws", draws, "--tag", f"_{sp}_{ch}"]) for sp in sp_list for ch in chars]
    if run_queue(tasks, jobs, logdir):
        return False
    return not run_queue([("fewshot_merge", "P7_FewShot", ["--data-dir", folder, "--results-root", root,
                                                           "--merge"])], 1, logdir)


def stage_temporal(folder, chars, spaces, jobs, draws):
    banner("STAGE 4  TEMPORAL REFERENCE OF THE SOURCE MOULD")
    out, logdir = out_dir(folder), os.path.join(out_dir(folder), "_runner_logs")
    sp_list = [s for s in spaces if s in TEMPORAL_SPACES]
    if not sp_list:
        sp_list = ["raw"]
    tasks = []
    for sp in sp_list:
        for ch in chars:
            tasks.append((f"temporal_{sp}_{ch}", "P7_TemporalReference",
                          ["--data-dir", folder, "--out", out, "--chars", ch, "--spaces", sp,
                           "--draws", min(draws, 10)] + ([] if sp == "raw" else ["--no-fewshot"])))
    if run_queue(tasks, jobs, logdir):
        return False
    return not run_queue([("temporal_merge", "P7_TemporalReference",
                           ["--data-dir", folder, "--out", out, "--merge"])], 1, logdir)


def stage_compare(folder, jobs, chars, spaces):
    banner("STAGE 5  COMPARISON TABLES AND FIGURES")
    if set(chars) != set(CHARACTERISTICS) or set(spaces) != set(FEATURE_SPACES):
        logger.warning("  The comparison figures need all three characteristics and all three feature "
                       "spaces. Trial run on a subset: stage 5 skipped (stage results are in P7_Results).")
        return True
    root, logdir = results_root(folder), os.path.join(out_dir(folder), "_runner_logs")
    failed = run_queue([("compare", "P7_Compare_FeatureSets",
                         ["--results-root", root, "--data-dir", folder])], 1, logdir)
    collect_outputs(folder)
    return not failed


def collect_outputs(folder):
    """Copies figures and tables of the comparison into Figures/ and Tables/."""
    comp = os.path.join(results_root(folder), "Comparison")
    figs, tabs = os.path.join(out_dir(folder), "Figures"), os.path.join(out_dir(folder), "Tables")
    os.makedirs(figs, exist_ok=True)
    os.makedirs(tabs, exist_ok=True)
    nf = nt = 0
    for f in sorted(glob.glob(os.path.join(comp, "*"))):
        ext = os.path.splitext(f)[1].lower()
        if ext in (".png", ".pdf", ".svg", ".tif", ".tiff"):
            shutil.copy(f, figs)
            nf += 1
        elif ext == ".csv":
            shutil.copy(f, tabs)
            nt += 1
    logger.info(f"  {nf} figure files in {figs}")
    logger.info(f"  {nt} table files in {tabs}")


# =============================================================================
# SECTION 5  -  COMMAND LINE
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="Cross-mould transfer pipeline",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("command", nargs="?", default="all", choices=["all", "check"] + STAGES)
    ap.add_argument("--folder", required=True, help="folder with the twelve data files")
    ap.add_argument("--chars", nargs="+", choices=CHARACTERISTICS, default=CHARACTERISTICS)
    ap.add_argument("--spaces", nargs="+", choices=FEATURE_SPACES, default=FEATURE_SPACES)
    ap.add_argument("--draws", type=int, default=10, help="random draws of the few-shot study (default 10)")
    ap.add_argument("--jobs", type=int, default=1, help="parallel worker processes (default 1)")
    ap.add_argument("--clip-only", action="store_true",
                    help="with the command 'test': only the zero-shot test with inputs clipped to the "
                         "mould A range (CrossMould_Clip.csv); needs the stored model bundles")
    a = ap.parse_args()

    folder = select_folder(a)
    os.makedirs(out_dir(folder), exist_ok=True)
    attach_log(out_dir(folder))
    logger.info(f"command '{a.command}', data folder {folder}")
    logger.info(f"  Python {platform.python_version()}, characteristics {a.chars}, feature spaces {a.spaces}, "
                f"jobs {a.jobs}")
    t0 = time.time()
    if not step_data(folder, a.chars):
        sys.exit(1)
    if a.command == "check":
        return
    ok = True
    todo = STAGES if a.command == "all" else [a.command]
    for st in todo:
        if st == "train":
            ok = stage_train(folder, a.chars, a.spaces, a.jobs)
        elif st == "test":
            ok = stage_test(folder, a.chars, a.spaces, a.jobs, a.clip_only)
        elif st == "fewshot":
            ok = stage_fewshot(folder, a.chars, a.spaces, a.jobs, a.draws)
        elif st == "temporal":
            ok = stage_temporal(folder, a.chars, a.spaces, a.jobs, a.draws)
        elif st == "compare":
            ok = stage_compare(folder, a.jobs, a.chars, a.spaces)
        if not ok:
            logger.error(f"  stage '{st}' failed, later stages were not run. Fix the cause and start again "
                         "(finished work is check-pointed).")
            break
    logger.info(f"done in {(time.time() - t0) / 60:.1f} min")
    logger.info(f"results: {out_dir(folder)}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    try:
        if len(sys.argv) > 2 and sys.argv[1] == "--run":
            worker_entry(sys.argv[2:])
            sys.exit(0)
        main()
        sys.exit(0)
    except KeyboardInterrupt:
        sys.exit("interrupted")
    except SystemExit:
        raise
    except Exception:
        logger.error(traceback.format_exc())
        sys.exit(1)
