"""Clip evaluation from frozen scores. Each bootstrap row represents a scene draw."""
from itertools import combinations
from pathlib import Path
import numpy as np

SEEDS = (42, 43, 44)
CONDITIONS = ("Clean", "48 px", "64 px", "96 px", "JPEG 35", "Four conditions")


def binary_metrics(label, probability):
    positive = probability >= 0.5
    fp = int(np.sum(positive & (label == 0)))
    fn = int(np.sum(~positive & (label == 1)))
    tp = int(np.sum(label)) - fn
    tn = label.size - tp - fp - fn
    macro = tp / (2 * tp + fp + fn) + tn / (2 * tn + fp + fn)
    return 100 * macro, fp, fn


def geometry(data_dir):
    with np.load(data_dir / "rwf_test.npz", allow_pickle=False) as archive:
        scores = archive["scores"]
        label = archive["label"]
    if scores.shape != (3, 3, 400) or label.sum() != 200:
        raise ValueError("Official test dimensions or class counts differ")
    rows = []
    for name, runs in zip(("Crop 112", "Full160", "Full224"), scores, strict=True):
        values = np.array([binary_metrics(label, run) for run in runs])
        f1, fp, fn = values.mean(axis=0)
        sd = values[:, 0].std(ddof=1)
        rows.append([name, f"{f1:.2f}", f"{sd:.2f}", f"{fp:.2f}", f"{fn:.2f}"])
    return rows


def roc(label, probability, scene, weights):
    """Area by trapezoids and recall attainable at an empirical FPR of at most 5%."""
    order = np.argsort(-probability, kind="stable")
    # Include ties as one block, since a threshold cannot split a tied score.
    ends = np.r_[np.flatnonzero(np.diff(probability[order])), len(order) - 1]
    truth = label[order]
    group = scene[order]
    areas = []
    recalls = []
    for start in range(0, len(weights), 100):
        mass = weights[start:start + 100, group]
        tp = np.cumsum(mass * truth, axis=1, dtype=np.int32)[:, ends]
        fp = np.cumsum(mass * (1 - truth), axis=1, dtype=np.int32)[:, ends]
        positives, negatives = tp[:, -1], fp[:, -1]
        if np.any((positives == 0) | (negatives == 0)):
            raise ValueError("An ROC draw requires both classes")
        width = np.diff(fp, axis=1, prepend=0)
        height = tp - 0.5 * np.diff(tp, axis=1, prepend=0)
        areas.append((width * height).sum(axis=1) / (positives * negatives))
        within_budget = 20 * fp <= negatives[:, None]
        recalls.append(np.where(within_budget, tp, 0).max(axis=1) / positives)
    return np.concatenate(areas), np.concatenate(recalls)


def stress(label, scores, scene):
    rng = np.random.default_rng(42)
    count = int(scene.max()) + 1
    # The first row evaluates the original sample. Each remaining draw is
    # shared across seeds, model variants and all copies of a source clip.
    weights = np.ones((5001, count), dtype=np.int16)
    for row in weights[1:]:
        row[:] = np.bincount(rng.integers(count, size=count), minlength=count)
    rows = []
    for i, condition in enumerate(CONDITIONS):
        if condition == "Four conditions":
            y, groups = np.repeat(label, 4), np.repeat(scene, 4)
            runs = scores[:, :, 1:].transpose(0, 1, 3, 2).reshape(3, 3, -1)
        else:
            y, groups, runs = label, scene, scores[:, :, i]
        estimates = []
        for model in (0, 2):
            per_seed = [roc(y, run, groups, weights) for run in runs[model]]
            estimates.append(np.mean(per_seed, axis=0) * 100)
        baseline, augmented = estimates
        delta = augmented[1] - baseline[1]
        low, high = np.quantile(delta[1:], [0.025, 0.975])
        rows.append([condition, f"{baseline[0, 0]:.2f}", f"{augmented[0, 0]:.2f}",
                     f"{baseline[1, 0]:.2f}", f"{augmented[1, 0]:.2f}",
                     f"{delta[0]:+.2f}", f"[{low:.2f},{high:.2f}]"])
    return rows


def clean_ensembles(label, scores, scene):
    full, video = scores[:2, :, 0]
    pairs = list(combinations(range(len(SEEDS)), 2))
    methods = {
        "Full224": full,
        "VideoMAE": video,
        "Full224 + Full224": [(full[a] + full[b]) / 2 for a, b in pairs],
        "VideoMAE + VideoMAE": [(video[a] + video[b]) / 2 for a, b in pairs],
        "Full224 + VideoMAE": (full + video) / 2,
    }
    rows = []
    weights = np.ones((1, int(scene.max()) + 1), dtype=np.int16)
    for name, runs in methods.items():
        values = []
        for prob in runs:
            f1 = binary_metrics(label, prob)[0]
            auc = roc(label, prob, scene, weights)[0][0]
            bins = np.minimum((prob * 15).astype(int), 14)
            residual = np.bincount(bins, weights=prob - label, minlength=15)
            values.append([f1, auc, 100 * np.abs(residual).sum() / len(label)])
        f1, auc, ece = np.mean(values, axis=0)
        rows.append([name, f"{f1:.2f}", f"{auc:.4f}", f"{ece:.2f}"])
    return rows


def breakdown(label, scores, scene):
    """Condition x predictor. Average metrics, never scores, across seeds."""
    weights = np.ones((1, int(scene.max()) + 1), dtype=np.int16)
    rows = []
    for i, condition in enumerate(CONDITIONS):
        if condition == "Four conditions":
            y, groups = np.repeat(label, 4), np.repeat(scene, 4)
            runs = scores[:, :, 1:].transpose(0, 1, 3, 2).reshape(3, 3, -1)
        else:
            y, groups, runs = label, scene, scores[:, :, i]
        full, video, a0 = runs
        row = [condition]
        for model in (full, a0, video, (full + video) / 2, (a0 + video) / 2):
            values = []
            for prob in model:
                auc, recall = roc(y, prob, groups, weights)
                values.append([binary_metrics(y, prob)[0], 100 * auc[0], 100 * recall[0]])
            row.extend(f"{v:.2f}" for v in np.mean(values, axis=0))
        rows.append(row)
    return rows


def reproduce(data_dir: Path):
    with np.load(data_dir / "rwf_development.npz", allow_pickle=False) as data:
        label, scores, scene, fold = (data[k] for k in ("label", "scores", "scene", "fold"))
    if scores.shape != (3, 3, 5, 1588) or label.sum() != 797:
        raise ValueError("Unexpected development set")
    if len(set(scene)) != 753 or len(set(zip(scene, fold))) != 753 or set(fold) != set(range(5)):
        raise ValueError("Check scene groups and outer folds")
    return {"I": geometry(data_dir), "II": stress(label, scores, scene),
            "III": breakdown(label, scores, scene), "IV": clean_ensembles(label, scores, scene)}
