"""Rebuild the CCTV fight detection study from saved scores, without network access."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["PYTHONUTF8"] = "1"
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "analysis"))


def read(path):
    return json.loads(path.read_bytes())


def run(script, *args):
    subprocess.run([sys.executable, "-X", "utf8", script, *map(str, args)],
                   cwd=ROOT, check=True)


def ranking_table():
    from aggregation import audit, compare
    from plot_auroc import points

    estimates = {name: audit(name) for name in ("stream", "second")}
    compare(estimates, read(RESULTS / "aggregation.json"))
    if len(points()) != 6:
        raise ValueError("Incomplete AUROC plot")
    rows = []
    for group in estimates.values():
        for model, label in (("full224", "Full224"), ("a0", "A0")):
            scores = group["models"][model]
            delta = scores["pairs_minus_equal"]
            lo, hi = delta["ci95"]
            rows.append([str(group["n_mixed"]), label,
                         f"{scores['equal']['estimate']:.2f}",
                         f"{scores['pairs']['estimate']:.2f}",
                         f"{delta['estimate']:.2f} [{lo:.2f},{hi:.2f}]"])
    print("PASS: AUROC weighting, precision analysis and plot inputs", flush=True)
    return rows


def transfer_table(tmp, refit_only):
    from aggregation import compare

    if not refit_only:
        run("analysis/operating_points.py")
    output = tmp / "refit.json"
    run("analysis/refit_cutoffs.py", ROOT, "--out", output)
    fits = read(output)
    compare(fits, read(RESULTS / "refit.json"))
    rows = []
    for label, key in (("Original", "original"), ("48 px", "px48")):
        for target in ("10", "20"):
            block = fits["results"][key][target]
            row = [label, target]
            for model in ("full224", "a0"):
                for metric in ("recall_pct", "false_per_h"):
                    row.append(f"{block[model][metric]['estimate']:.2f}")
            gap = block["delta"]["recall_pct"]
            lo, hi = gap["refit95"]
            row.append(f"{gap['estimate']:.2f} [{lo:.2f},{hi:.2f}]")
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New JSON file for Tables II to VIII")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--quick", action="store_true",
                       help="Reuse archived scene intervals and initial cohort summaries")
    modes.add_argument("--refit-only", action="store_true",
                       help="Recompute only Table VIII and use archived Tables II to VII")
    args = parser.parse_args()
    if not __debug__ or sys.flags.optimize or os.environ.get("PYTHONOPTIMIZE"):
        parser.error("Run with Python assertions enabled.")
    if args.out and (args.out.exists() or not args.out.parent.is_dir()):
        parser.error("Choose a new output file in an existing directory.")
    reference = read(RESULTS / "tables.json")
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        tmp = Path(folder)
        if args.refit_only:
            tables = {key: rows for key, rows in reference.items() if key != "VIII"}
        else:
            base = tmp / "cohorts.json"
            flags = ["--quick"] if args.quick else []
            run("analysis/verify.py", *flags, "--out", base)
            run("review/export_csv.py")
            tables = read(base)
            tables["VII"] = ranking_table()
        tables["VIII"] = transfer_table(tmp, args.refit_only)
    if tables != reference:
        raise ValueError("A table differs from results/tables.json")
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(tables, handle, indent=2, allow_nan=False)
            handle.write("\n")
    mode = "refit only" if args.refit_only else "quick" if args.quick else "full"
    print(f"PASS ({mode}): Tables II–VIII match the reference ({sum(map(len, tables.values()))} rows).")


if __name__ == "__main__":
    main()
