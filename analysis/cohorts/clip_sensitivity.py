"""Post hoc family-wise interval sensitivity for the six RWF conditions, CPU."""
from pathlib import Path
import hashlib, json
import numpy as np
from rwf import CONDITIONS, roc

root = Path(__file__).resolve().parent


def checked(name):
    key = "data/" + name + ".npz"
    path = root / key
    if hashlib.sha256(path.read_bytes()).hexdigest() != json.loads(
            (root / "checksums.json").read_text())[key]:
        raise ValueError("Input digest mismatch")
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def main():
    d = checked("rwf_development")
    label, scores, scene = (d[k] for k in ("label", "scores", "scene"))
    count = int(scene.max()) + 1
    rng = np.random.default_rng(42)
    w = np.ones((20001, count), dtype=np.int16)
    for row in w[1:]:
        row[:] = np.bincount(rng.integers(count, size=count), minlength=count)
    out = {}
    ref = json.loads((root / "reference.json").read_text())["II"]["rows"]
    for i, condition in enumerate(CONDITIONS):
        if condition == "Four conditions":
            y, groups = np.repeat(label, 4), np.repeat(scene, 4)
            runs = scores[:, :, 1:].transpose(0, 1, 3, 2).reshape(3, 3, -1)
        else:
            y, groups, runs = label, scene, scores[:, :, i]
        vals = np.array([[roc(y, run, groups, w) for run in runs[m]] for m in (0, 2)]) * 100
        delta = vals[1] - vals[0]
        out[condition] = {}
        for j, key in enumerate(["AUROC", "Recall"]):
            v = delta[:, j].mean(axis=0)
            q = .025 / len(CONDITIONS)
            lo, hi = np.quantile(v[1:5001], [.025,.975])
            out[condition][key] = {
                "delta_pp": float(v[0]), "seeds_pp": delta[:, j, 0].tolist(),
                "original_5000_95": [lo, hi],
                "bonferroni_six_20000": np.quantile(v[1:], [q,1-q]).tolist()}
            if j == 1:
                assert f"[{lo:.2f},{hi:.2f}]" == ref[i][-1]
        print(condition, flush=True)
    (root / "clip_sensitivity.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()

