"""Post hoc aggregation and precision audit. No model fitting.
Run from any directory with the dependencies listed in requirements.txt.
"""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "review"
ANALYSIS = HERE / "cohorts"
HASH = json.loads((BASE / "files.sha256.json").read_bytes())


ANALYSIS_HASH = json.loads((HERE.parent/"checksums.json").read_bytes())


def verified(name):
    if not name.startswith("raw/"):
        path = HERE / name
        expected = ANALYSIS_HASH["analysis/"+name]
    else:
        path = BASE / name
        expected = HASH[name]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Changed input: {name}")
    return path


def close(x, y):
    np.testing.assert_allclose(x, y, atol=1e-8, rtol=0)


def summary(x):
    return dict(estimate=float(x[0]), ci95=np.quantile(x[1:5001], [.025, .975]).tolist(),
                omit_one_range=[float(x[5001:].min()), float(x[5001:].max())])


def mass(w):
    # Descriptive concentration only. Do not use as a sample size in inference.
    p = w.astype(float) / w.sum()
    return dict(max_share_pct=float(100*p.max()), inverse_concentration=float(1/(p@p)),
                top_three_share_pct=float(100*sum(sorted(p)[-3:])))


def within(x, y):
    n = int(y.sum())
    # Mann-Whitney concordance with half credit for ties.
    return 100*(rankdata(x, method="average")[y].sum()-n*(n+1)/2)/(n*(len(x)-n))


def audit(cohort):
    ref = json.loads(verified("cohorts/pair_audit.json").read_bytes())[cohort]
    pair = np.load(verified("interactions/counts.npz"), allow_pickle=False)
    d = np.load(verified(f"cohorts/data/{cohort}.npz"), allow_pickle=False)
    n = len(d["windows"])
    rec = np.repeat(np.arange(n), d["windows"])
    t = d["seconds"]
    y = np.zeros(len(t), dtype=bool)
    for i, a, b in d["events"]:
        y |= (rec == i) & (a <= t) & (t < b)
    events = np.bincount(d["events"][:, 0].astype(int), minlength=n)
    pos = np.bincount(rec[y], minlength=n)
    neg = d["windows"] - pos
    ids = np.flatnonzero((pos > 0) & (neg > 0))
    np.testing.assert_array_equal(ids, np.flatnonzero(events))
    m = len(ids)
    w = (pos*neg)[ids].astype(float)
    assert m*2 == n and w.sum() == ref["same_record_pairs"]
    # The original stratified bootstrap draws the positive recordings first.
    # Ordinary recordings have zero weight for both within-recording estimates.
    sel = np.random.default_rng(42).choice(np.arange(m), (5000, m))
    count = np.vstack([np.ones(m), [np.bincount(x, minlength=m) for x in sel],
                       1-np.eye(m)])
    weight = dict(equal=count/m, pairs=count*w)
    for k in weight:
        weight[k] = weight[k]/weight[k].sum(1, keepdims=True)
    out = dict(n_mixed=m, events=int(events.sum()), event_mass=mass(events[ids]),
               within_pair_mass=mass(w), models={})
    effect = {}
    for h, model in enumerate(("full224", "a0")):
        auc = np.array([[within(scores[rec == i], y[rec == i]) for i in ids]
                        for scores in d[model].T])
        raw = {k: v @ auc.mean(0) for k,v in weight.items()}
        close(raw["equal"][0], ref[model]["equal_record"])
        close(raw["pairs"][0], ref[model]["same_record_pair_weighted"])
        change = raw["pairs"] - raw["equal"]
        res = dict(equal=summary(raw["equal"]), pairs=summary(raw["pairs"]),
                   pairs_minus_equal=summary(change))
        if cohort == "second":
            np.testing.assert_array_equal(events, pair["events"])
            close(auc, pair["auc"][0,h])
            reduced = {k:v @ pair["auc"][1,h].mean(0) for k,v in weight.items()}
            res["px48"] = {k:summary(x) for k,x in reduced.items()}
            effect[model] = {k:reduced[k]-x for k,x in raw.items()}
        out["models"][model] = res
    if cohort == "second":
        # Planning illustration for the event-recall difference, in percentage points.
        # Linearize the ratio of mean paired hit difference to mean event count.
        # This does not alter the primary interval, the sample or the margin.
        np.testing.assert_array_equal(events, pair["events"])
        e = events[ids]
        hits = pair["found"][0]
        gain = (hits[1]-hits[0]).mean(0)[ids]
        delta = gain.sum()/e.sum()
        close(100*delta, json.loads(verified("interactions/results.json").read_bytes())["recall"]["original"]["mean"])
        sd = np.std(100*(gain-delta*e)/np.mean(e), ddof=1)
        out["precision_planning"] = dict(assume_independent_mixed_recordings=m,
            observed_delta_pp=float(100*delta), linearized_sd_pp=float(sd),
            approx_se_pp=float(sd/np.sqrt(m)), approx_normal_halfwidth_pp=float(1.96*sd/np.sqrt(m)),
            future_recordings_by_halfwidth_pp={str(h):int(np.ceil((1.96*sd/h)**2)) for h in (1,2,3)})
        diffs = {k:effect["a0"][k]-effect["full224"][k] for k in weight}
        out["auc_interaction_pp"] = {k:summary(x) for k,x in diffs.items()}
        old = json.loads(verified("interactions/results.json").read_bytes())["auc"]["change"]
        close(diffs["equal"][0], old["mean"])
        close(out["auc_interaction_pp"]["equal"]["ci95"], old["ci"])
        out["auc_interaction_pp"]["pairs_minus_equal"] = summary(diffs["pairs"]-diffs["equal"])
    return out


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            compare(a[key], b[key])
    else:
        close(a, b)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    result = {name:audit(name) for name in ["stream","second"]}
    if "--check" in sys.argv:
        compare(result, json.loads((HERE.parent/"results"/"aggregation.json").read_bytes()))
        print("PASS: both cohorts, model scores, paired intervals and sensitivity checks")
    else:
        print(json.dumps(result,indent=2,allow_nan=False))
