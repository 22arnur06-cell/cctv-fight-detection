"""Revision 31. Replay raw B001..B066 with the historical R3D policy on CPU.
The 17 December plan describes the two exploratory threshold comparisons.
No video, training, or network access required.
"""
from pathlib import Path
import argparse
import csv
import json
import os
import sys
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from aggregation import verified, compare, close, within

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "review" / "analysis"))
from stream import Recording, R3D, smooth, alerts, starts, transfer

GRID = np.unique(np.r_[np.linspace(0, 1, 101), np.linspace(.98, 1, 201), R3D.threshold, 1.01])
FIXED = int(np.flatnonzero(GRID == R3D.threshold)[0])
RULES = [R3D._replace(threshold=float(h)) for h in GRID]
METRICS = ["events", "recall_pct", "false_starts", "false_per_h", "background_active_pct"]
BUDGETS = (10, 20)
MODELS = ("full224", "a0")


def inputs():
    d = np.load(verified("analysis/data/second.npz"), allow_pickle=False)
    ref = np.load(verified("interactions/counts.npz"), allow_pickle=False)
    rec = []
    offset = 0
    for i, n in enumerate(d["windows"]):
        s = slice(offset, offset + n)
        times = d["seconds"][s].tolist()
        dur = float(d["duration"][i])
        events = [(a, b) for j, a, b in d["events"].tolist() if i == j]
        assert all(0 <= a < b <= dur for a, b in events)
        assert all(b <= c for (_, b), (c, _) in zip(events, events[1:]))
        assert times[-1] <= dur
        rec.append(Recording(s, times, dur, events, dur - sum(b-a for a, b in events)))
        offset += n
    assert len(rec) == 66 and offset == 14330 and sum(map(lambda r:len(r.events), rec)) == 115
    close([r.background for r in rec], ref["seconds"])
    close([len(r.events) for r in rec], ref["events"])
    return rec, d, ref


def raw(cond, records):
    keys = [f"{m}_fold{f}_score" for m in MODELS for f in range(5)]
    result = []
    for i, r in enumerate(records, 1):
        with verified(f"raw/{cond}/B{i:03d}.csv").open(encoding="utf-8-sig") as h:
            rows = list(csv.DictReader(h))
        close([float(x["seconds"]) for x in rows], r.times)
        result.extend([[float(row[k]) for k in keys] for row in rows])
    values = np.array(result)
    assert values.shape == (14330, 10) and ((0 <= values) & (values <= 1)).all()
    return values.T.reshape(2, 5, -1)


def grid_counts(rec, scores, ref, idx):
    # Last dimension contains unique hits, outside starts and seconds active outside fights.
    counts = np.zeros((66, len(GRID), 3))
    auc = []
    for i, r in enumerate(rec):
        series = scores[r.windows]
        if r.events:
            y = np.array([any(a <= t < b for a,b in r.events) for t in r.times])
            auc.append(within(series, y))
        values = smooth(series)
        for j, rule in enumerate(RULES):
            intervals = alerts(r, values, rule)
            hit, false = starts(r.events, intervals)
            sec = sum(y-x for x,y in intervals)
            sec -= sum(max(0.0, min(y,b)-max(x,a)) for x,y in intervals for a,b in r.events)
            counts[i,j] = hit, false, sec
    close(auc, ref["auc"][idx])
    close(counts[:,FIXED,0], ref["found"][idx])
    close(counts[:,FIXED,1], ref["starts"][idx])
    assert (counts[:, -1] == 0).all() and (counts[:,:,2] >= -1e-9).all()
    assert (counts[:,:,2] <= ref["seconds"][:,None]+1e-9).all()
    return counts


def select(hits, false, hours, budget):
    # Prefer most hits, then fewest outside starts, then the highest threshold.
    mask = false <= budget * hours[:, None]
    best_hits = np.where(mask, hits, -1).max(axis=1)
    mask &= hits == best_hits[:,None]
    best_false = np.where(mask, false, np.inf).min(axis=1)
    mask &= false == best_false[:,None]
    return len(GRID) - 1 - mask[:,::-1].argmax(axis=1)


def transform(x, ev, seconds):
    h, f, s = x.T
    return np.stack((h, h*100/ev, f, f*3600/seconds, s*100/seconds), axis=-1)


def operating_points(counts, weights, ev, seconds):
    n_ev, secs = weights @ ev, weights @ seconds
    result = {"fixed":transform(weights @ counts[:,FIXED,:], n_ev, secs)}
    training = counts.sum(0) - counts
    train_hr = (seconds.sum()-seconds)/3600
    # Row zero uses all recordings. Other rows use bootstrap samples.
    all_hits = weights @ counts[:,:,0].copy()
    all_false = weights @ counts[:,:,1].copy()
    all_secs = weights @ counts[:,:,2].copy()
    cuts = {}
    for b in BUDGETS:
        h = select(training[:,:,0], training[:,:,1], train_hr, b)
        held = counts[np.arange(len(h)), h]
        result[f"held_{b}"] = transform(weights @ held, n_ev, secs)
        j = select(all_hits, all_false, secs/3600, b)
        x = np.stack([a[np.arange(len(j)),j] for a in (all_hits, all_false, all_secs)], axis=1)
        result[f"apparent_{b}"] = transform(x, n_ev, secs)
        assert (result[f"apparent_{b}"][:,3] <= b+1e-8).all()
        cuts[str(b)] = dict(held_out_cutoffs=GRID[h].tolist(), apparent_cutoff=float(GRID[j[0]]))
    assert (result["apparent_20"][:,0] >= result["apparent_10"][:,0]).all()
    return result, cuts


def summaries(arr):
    out = {}
    for j,k in enumerate(METRICS):
        mean = arr[:,:,j].mean(0)
        out[k] = dict(mean=mean[0], ci95=np.quantile(mean[1:], [.025,.975]).tolist(),
                      folds=arr[:,0,j].tolist())
    return out


def calculate():
    rec, d, ref = inputs()
    ev, sec = ref["events"], ref["seconds"]
    g = np.random.default_rng(42)
    ids = np.column_stack([g.choice(np.flatnonzero(cls),(5000,33)) for cls in (ev>0, ev==0)])
    weights = np.vstack([np.ones(66),[np.bincount(b,minlength=66) for b in ids]])
    out = dict(n=66, events=int(ev.sum()), background_seconds=float(sec.sum()), windows=14330,
               draws=5000, seed=42, thresholds=GRID.tolist(), estimates={}, cutoffs={})
    ref_stats = json.loads(verified("interactions/results.json").read_bytes())
    fixed_gap = []
    for c,cond in enumerate(("original","px48")):
        values = raw(cond,rec)
        pairs = []
        out["cutoffs"][cond] = {}
        for m,model in enumerate(MODELS):
            if c == 0:
                close(values[m].T, d[model])
            series = []
            out["cutoffs"][cond][model] = []
            for f, s in enumerate(values[m]):
                counts = grid_counts(rec,s,ref,(c,m,f))
                res, cuts = operating_points(counts,weights,ev,sec)
                # Check the held-out cutoff selection against the original implementation.
                expected = transfer(rec,s,R3D)
                observed = [f"{int(res[f'held_{b}'][0,0])} / {res[f'held_{b}'][0,3]:.2f}" for b in BUDGETS]
                if expected != observed:
                    raise ValueError((cond,model,f,expected,observed))
                series.append(res)
                out["cutoffs"][cond][model].append(cuts)
            pairs.append({k:np.stack([v[k] for v in series]) for k in series[0]})
            print(cond, model, "5 checkpoints verified", flush=True)
        block = {}
        for k in pairs[0]:
            a,b = pairs[0][k], pairs[1][k]
            block[k] = dict(full224=summaries(a), a0=summaries(b), delta=summaries(b-a))
        fixed_gap.append(pairs[1]["fixed"]-pairs[0]["fixed"])
        out["estimates"][cond] = block
    out["interaction"] = summaries(fixed_gap[1]-fixed_gap[0])
    for key, name in (("recall_pct","recall"), ("false_per_h","false_per_h")):
        for cond in ("original","px48","change"):
            a = (out["interaction"] if cond=="change" else out["estimates"][cond]["fixed"]["delta"])[key]
            b = ref_stats[name][cond]
            close(a["mean"],b["mean"])
            close(a["ci95"],b["ci"])
            close(a["folds"],b["folds"])
    return out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,help="Create new results file instead of verifying published values.")
    args = p.parse_args()
    data = calculate()
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as h:
            json.dump(data,h,indent=2,allow_nan=False)
            h.write("\n")
    else:
        expected = json.loads((HERE / "operating_points.json").read_bytes())
        # The cutoffs are nested lists of dictionaries. Compare them exactly.
        if data.pop("cutoffs") != expected.pop("cutoffs"):
            raise ValueError("A selected threshold changed")
        compare(data,expected)
    print("PASS 132 CSVs, 20 series, fixed alerts, 2 budget targets, transferred cutoffs, paired intervals.")
