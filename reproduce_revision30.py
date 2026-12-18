"""Reproduce the quantitative tables of Revision 30 from the frozen review archive."""
from pathlib import Path
import argparse
import os
import subprocess
import tempfile
import sys
import json

ROOT = Path(__file__).resolve().parent


def run(*args):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    subprocess.run([sys.executable, "-X", "utf8", *args], cwd=ROOT, check=True, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Use archived clip intervals and first-cohort aggregates")
    parser.add_argument("--out", type=Path, help="New JSON file for Tables II through VII")
    args = parser.parse_args()
    if args.out and args.out.exists():
        parser.error("Choose a new output path")
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        table_file = Path(folder) / "base.json"
        run("review/verify.py", *(["--quick"] if args.quick else []), "--out", str(table_file))
        tables = json.loads(table_file.read_bytes())
    run("review/export_csv.py")
    run("supplement/aggregation.py", "--check")
    add = json.loads((ROOT / "supplement/aggregation.json").read_bytes())
    rows = []
    for name in ("stream", "second"):
        d = add[name]
        for key, title in (("full224", "Full224"), ("a0", "A0")):
            m = d["models"][key]
            delta = m["pairs_minus_equal"]
            lo, hi = delta["ci95"]
            rows.append([str(d["n_mixed"]), title, f"{m['equal']['estimate']:.2f}",
                         f"{m['pairs']['estimate']:.2f}",
                         f"{delta['estimate']:.2f} [{lo:.2f},{hi:.2f}]"])
    tables["VII"] = rows
    if rows != json.loads((ROOT / "supplement/table_VII.json").read_bytes()):
        raise ValueError("Table VII mismatch")
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(tables, f, indent=2)
            f.write("\n")
    print("PASS Revision 30: 34 rows in Tables II-VII, numerical exports and aggregation audit.")


if __name__ == "__main__":
    main()
