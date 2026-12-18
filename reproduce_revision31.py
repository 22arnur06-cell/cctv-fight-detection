"""Reproduce Revision 31 from stored scores, with no GPU or external services."""
import argparse
from pathlib import Path
import sys
import json
import tempfile
from reproduce_revision30 import run, ROOT

sys.path.insert(0, str(ROOT / "supplement"))
from plot_auroc import points


def budget_table(d):
    rows = []
    for name,c in [("Original","original"),("48 px","px48")]:
        for target in (10,20):
            a = d["estimates"][c][f"held_{target}"]
            row = [name,str(target)]
            for model in ("full224","a0"):
                row.extend(f"{a[model][key]['mean']:.2f}" for key in ("recall_pct","false_per_h"))
            rows.append(row)
    return rows


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true", help="Reuse archived scene intervals and some initial aggregates")
    p.add_argument("--out", type=Path, help="New JSON file for Tables II through VIII")
    args = p.parse_args()
    if args.out and args.out.exists():
        p.error("Choose a new output file")
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        old = Path(folder) / "base.json"
        run("reproduce_revision30.py", *(["--quick"] if args.quick else []), "--out", str(old))
        tables = json.loads(old.read_bytes())
    run("supplement/operating_points.py")
    d = json.loads((ROOT/"supplement/operating_points.json").read_bytes())
    tables["VIII"] = budget_table(d)
    if tables["VIII"] != json.loads((ROOT/"supplement/table_VIII.json").read_bytes()):
        raise ValueError("Table VIII mismatch")
    if len(points()) != 6:
        raise ValueError("AUROC plot has missing estimates")
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(tables, f, indent=2)
            f.write("\n")
    print("PASS Revision 31: 38 main rows in Tables II-VIII, AUROC plot data and alert operating points.")


if __name__ == "__main__":
    main()
