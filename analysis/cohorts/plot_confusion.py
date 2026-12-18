"""Draw the seed-42 test confusion matrices using frozen predictions.

Run python plot_confusion.py output.pdf with Matplotlib installed. The table
reproduction command has no dependency on the plotting library.
"""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np


def matrices():
    root = Path(__file__).resolve().parent
    path = root / "data/rwf_test.npz"
    expected = json.loads((root / "checksums.json").read_text())["data/rwf_test.npz"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Test score checksum mismatch")
    with np.load(path, allow_pickle=False) as archive:
        label = archive["label"]
        prob = archive["scores"][:, 0, :]
    if prob.shape != (3, 400) or not np.isfinite(prob).all():
        raise ValueError("Unexpected test predictions")
    if not np.array_equal(np.bincount(label), [200, 200]):
        raise ValueError("Test class counts changed")
    predicted = prob >= 0.5
    for cls in (0, 1):
        changed = ((predicted[0] != label) & (predicted[2] == label) & (label == cls)).sum()
        reversed_ = ((predicted[0] == label) & (predicted[2] != label) & (label == cls)).sum()
        print(f"Crop 112 to Full224, class {cls}: {changed} corrected, {reversed_} new errors")
    return [np.bincount(2 * label + p, minlength=4).reshape(2, 2) for p in predicted]


def plot(path):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    mpl.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    width, height = 516, 118
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.axis("off")
    ink = "#152F48"

    def label(x, y, text, size=8, weight="normal", color=ink, align="center"):
        ax.text(x, y, text, fontsize=size, ha=align, va="center",
                fontweight=weight, color=color)

    label(47, 25, "Actual", 8.5, "bold", align="right")
    for row, name in enumerate(("Non-fight", "Fight")):
        label(47, 52 + row * 36, name, 8.4, align="right")
    for panel, (name, matrix) in enumerate(zip(("Crop 112", "Full160", "Full224"), matrices())):
        print(name, matrix.tolist())
        left = 53 + panel * 158
        label(left + 73, 7, name, 10, "bold")
        ax.plot([left, left + 146], [15, 15], color="#97A9BA", lw=0.55)
        for col, col_name in enumerate(("Pred. non-fight", "Pred. fight")):
            x = left + col * 74
            label(x + 36, 25, col_name)
            for row in range(2):
                y = 34 + row * 36
                n = matrix[row, col]
                pct = n / matrix[row].sum() * 100
                rate = (("TNR", "FPR"), ("FNR", "TPR"))[row][col]
                bg, fg = ("#164876", "white") if row == col else ("#FBE6D9", "#802B0A")
                ax.add_patch(Rectangle((x, y), 72, 34, facecolor=bg, linewidth=0))
                label(x + 36, y + 11, str(n), 12, "bold", fg)
                label(x + 36, y + 25, f"{rate} {pct:.1f}%", 8, "normal", fg)
        precision = matrix[1, 1] / matrix[:, 1].sum()
        label(left + 73, 112, f"Fight precision  {precision:.1%}", 8.4)
    fig.savefig(path, metadata={"Creator": "Matplotlib", "CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    plot(sys.argv[1] if len(sys.argv) > 1 else "errors.pdf")
