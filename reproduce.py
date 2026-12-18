"""Recompute the seven paper tables and compare all cells with the reference."""
from pathlib import Path
import hashlib
import json
import sys

import rwf
import stream


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def main():
    checksums = json.loads((ROOT / "checksums.json").read_text(encoding="utf-8"))
    for name, expected in checksums.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {name}")
    reference = json.loads((ROOT / "reference.json").read_text(encoding="utf-8"))
    print("Replaying clip and stream scores on CPU ...", file=sys.stderr)
    tables = rwf.reproduce(DATA) | stream.reproduce(DATA)
    if tables.keys() != reference.keys():
        raise ValueError("Unexpected table identifiers")
    for key, rows in tables.items():
        expected = reference[key]["rows"]
        if len(rows) != len(expected):
            raise ValueError(f"Table {key}: row count differs")
        for number, (row, target) in enumerate(zip(rows, expected), 1):
            if row != target:
                raise ValueError(f"Table {key}, row {number}: {row} differs from {target}")
        print(f"Table {key}: {len(rows)} rows matched", file=sys.stderr)
    result = {k: {"columns": reference[k]["columns"], "rows": v} for k, v in tables.items()}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
