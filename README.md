# Does Training on Degraded Clips Improve Fight Detection in Continuous CCTV Video?

**Revision 32 · 18 December 2026**

Research materials for the IEEE DG 2027 manuscript draft. [Руководство по проверке на русском](supplement/REVIEW_RU.md)

The clip experiment found higher recall after synthetic downsampling. On 66 additional UBI-Fights recordings, neither the original event recall comparison nor the follow-up analysis of within-recording ranking established a clear benefit. At 48 pixels the augmented model (A0) found four more events on average at the frozen cutoff. It also spent 10.01% of background time in alarm, compared with 3.97% for Full224.

**Revision 32** keeps the point estimates and repeats threshold selection inside 5,000 paired bootstrap samples. All four intervals for the transferred recall difference now include zero. [Full empirical tables](supplement/r32/tables32.json) · [New analysis](supplement/r32/refit_cutoffs.py) · [Results with both interval methods](supplement/r32/refit.json) · [Run the checks](#reproduce-the-results)

## Start with the experiment record

| Question | Files |
|---|---|
| What was fixed before the second sample was scored? | [15 December protocol](review/protocols/2026-12-15_RU.md) · [Input hashes](review/protocols/lock.json) · [Dated journal](review/protocols/journal_excerpt.txt) |
| Where is the actual Kaggle log? | **[15 December run log](review/logs/ubi-heldout-replication-20261215.log)** · [Job and results](review/runs/original/) · [66 recordings](review/protocols/replication_cohort.csv) |
| What changed on 16 December? | [Additional 48 px analysis](review/protocols/2026-12-16_followup_RU.md) · [Run log](review/logs/ubi-paired-48px-20261216.log) · [Job and results](review/runs/px48/) |
| Where are the predictions? | [RWF clip scores, folds and scene groups](review/exports/RWF_dev.csv) · [UBI event times](review/exports/UBI_events.csv) · [Window scores at original resolution](review/raw/original/) · [Paired 48 px scores](review/raw/px48/) |
| How do I trace all exports? | [292 CSV checksums](review/raw/index.csv) · [21 archived logs](review/logs/) · [Log hashes](review/logs/index.csv) · [Kaggle versions and timestamps](review/runs/index.csv) |
| How are within-recording pairs weighted? | [Weighting and precision analysis](supplement/aggregation.py) · [Full estimates](supplement/aggregation.json) · [Table VII](supplement/table_VII.json) |
| How do transferred cutoffs perform? | [17 December plan](supplement/operating_points_plan.md) · [CPU replay](supplement/operating_points.py) · [Results and cutoffs](supplement/operating_points.json) · [Table VIII with refitted intervals](supplement/r32/tables32.json) |

### Which questions came first?

- On 15 December the local protocol designated the event recall difference on the 66 original recordings as primary. The [input register](review/protocols/lock.json) records the original local SHA-256. The [file index](review/files.sha256.json) covers the distributed review files.
- On 16 December the follow-up plan specified the change in the A0 minus Full224 gap in equally weighted within-recording AUROC. The original scores were known at that point. The 48 px replay had yet to be scored. The paths in that dated plan refer to the local experiment directory. See the [distributed cohort](review/protocols/replication_cohort.csv) and [original results](review/runs/original/results.json).
- On 17 December we examined the effect of weighting, background time under alert and cutoff transfer. All three are exploratory. The [additional plan](supplement/operating_points_plan.md) states which results were already known.

- On 18 December we added an exploratory sensitivity analysis of threshold uncertainty. In each draw, all copies of the held-out recording were excluded from threshold selection. The model checkpoints stayed fixed. The number of distinct training recordings varies across draws.

### Verify the original protocol

[The 15 December protocol](review/protocols/2026-12-15_RU.md) is included byte for byte. Its SHA-256 matches both fields in the [input record](review/protocols/lock.json) and the [dated journal excerpt](review/protocols/journal_excerpt.txt). This was a local plan. The hash alone cannot establish a registration date.

```text
0ac454c70651ba1337c04f640cdb3bdf4bc7e85f2aff0a9cb75d565586376802
```

Run this check from the repository root. It uses only the Python standard library.

```sh
python -c "import hashlib,json,pathlib as p; r=p.Path('review/protocols'); h=hashlib.sha256((r/'2026-12-15_RU.md').read_bytes()).hexdigest(); d=json.loads((r/'lock.json').read_bytes()); print(h); raise SystemExit(0 if h==d['original_protocol_sha256']==d['input_hashes']['protocol.md'] else 'SHA-256 mismatch')"
```

## AUROC depends on which windows are compared

![Full224 at original resolution with pointwise recording bootstrap intervals](supplement/auroc.png)

The top three estimates use the initial 40 recordings, the bottom three the additional 66. Pooled AUROC includes cross-recording comparisons. The two within-recording estimates give equal weight either to each recording with both classes (20 and 33) or to each eligible pair. In the second cohort the three largest contributors supplied 56% of within-recording pairs.

## Cutoffs estimated on the other 65 recordings

| Resolution | Target starts/h | Full224 recall | Full224 starts/h | A0 recall | A0 starts/h | A0 − Full224 recall, pp [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| Original | 10 | 7.30% | 7.72 | 5.91% | 8.41 | −1.39 [−3.33, 1.30] |
| Original | 20 | 10.43% | 18.21 | 9.04% | 22.36 | −1.39 [−5.35, 2.06] |
| 48 px | 10 | 5.74% | 9.91 | 5.04% | 14.17 | −0.70 [−3.95, 3.24] |
| 48 px | 20 | 7.48% | 24.43 | 6.61% | 28.92 | −0.87 [−6.14, 2.83] |

Rates count false starts per background hour. We chose cutoffs separately per checkpoint, model and resolution. Rates on held-out recordings can exceed their targets. Estimates at the same target can have different actual costs. Recording identifiers do not guarantee distinct cameras.

The last column uses [refitted thresholds](supplement/r32/refit.json). The [earlier output](supplement/operating_points.json) gives five fold values, paired intervals, all selected thresholds in B001 to B066 order and the following comparisons.

- `fixed` replays the original 0.70 cutoff with a 0.05 release margin.
- `held_10` and `held_20` evaluate held-out counts. Intervals condition on the fitted cutoffs and omit uncertainty from threshold selection.
- `apparent_10` and `apparent_20` choose and evaluate the cutoff on the same recordings under each ceiling. This optimistic reference repeats selection in every bootstrap draw.
- `interaction` subtracts the original model gap from the gap at 48 pixels under the fixed rule. Differences use unrounded values and all five checkpoint pairs.

## Reproduce the results

Use a writable checkout, Python 3.14 and a fresh virtual environment. From the repository root run

```sh
python -m pip install -r review/requirements.txt
python reproduce_revision32.py --out tables_r32.json
```

For a shorter integrity check, use `python reproduce_revision32.py --quick`. It reuses saved clip intervals and some initial aggregates. The full command rebuilds them. The output filename must be new. Omit `--out` to verify without writing a result file. Both modes run on CPU from saved predictions. The final success message starts with `PASS Revision 32`. Intermediate checks validate the earlier results through Revision 31. Both modes rerun the 66-recording cutoff experiment.

The optional `--refit-only` flag uses the archived Revision 31 rows and repeats just the new analysis. Run without either shortcut for the complete check.

To regenerate the AUROC figure, install the optional plotting dependency and run

```sh
python -m pip install matplotlib==3.10.9
python supplement/plot_auroc.py auroc.pdf
```

| Manuscript | Input or calculation |
|---|---|
| Table I | Literature comparison. Check the cited papers separately. |
| Tables II–III | [Scene bootstrap](review/analysis/clip_sensitivity.py) · [Estimates and paired differences](review/analysis/table_III_intervals.csv) |
| Tables IV–V | [Initial cohort](review/analysis/external.json) · [Boundary sensitivity](review/analysis/boundary.json) · [Replayed alerts](review/analysis/stream.py) |
| Table VI | [Paired resolution effects](review/interactions/results.json) · [Recalculation](review/interactions/recalculate.py) |
| Table VII | [Equal recording weights versus equal pair weights](supplement/aggregation.json) |
| Table VIII | [Refitted intervals](supplement/r32/refit.json) · [Threshold search](supplement/r32/refit_cutoffs.py) · [Original replay](supplement/operating_points.py) |
| Main replication result | [115 events in 66 recordings](review/analysis/replication.json) · [Influence of a long background recording](review/analysis/influence.json) |
| Figure 1 | [Confusion matrices on the 400 held-out test clips](review/analysis/figure2.py) |
| Figure 2 | [Plot code](supplement/plot_auroc.py) · [Plotted values](supplement/auroc.png) |
| Figure 3 | [Fold-level event and false-start values](review/analysis/external.json) |

## Reading the results

| Comparison | Estimate | Pointwise 95% interval |
|---|---:|---:|
| RWF, 48 px, augmented minus baseline recall at empirical FPR ≤5% | +7.44 pp | +2.42 to +12.75 |
| UBI, original resolution, augmented minus baseline event recall | −2.78 pp | −5.64 to 0.00 |
| UBI, change in mean within-recording AUROC gap, 48 px minus original | +1.42 pp | −1.17 to +4.11 |
| UBI, 48 px, augmented minus baseline event recall | +3.48 pp | +0.42 to +6.92 |
| UBI, 48 px, augmented minus baseline false starts per background hour | +33.19/h | +10.80 to +57.53 |
| UBI, 48 px, augmented minus baseline background time in alarm | +6.04 pp | +1.77 to +10.34 |
| UBI, original resolution, baseline within-recording AUROC, pair weighting minus equal recording weighting | −10.40 pp | −19.05 to −3.01 |

The UBI rows use the second sample. The first and second samples contain 40 and 66 disjoint recordings from the same corpus. The clip analysis selects cutoffs from the empirical ROC curve. The replay uses fixed alert rules. A clip false-positive rate cannot be converted directly into false starts per hour.

## Scope and provenance

Scripts verify numerical results from stored scores. Repeating video decoding or model training requires separate access to the datasets and model weights. This repository excludes source footage, identifiable frames, credentials and manuscript files. Some logs use recording codes. The log index gives both original and distributed hashes.

The [frozen archive](review/README.md) retains its Revision 29 numbering. Files in the root named `reproduce.py`, `reference.json`, `rwf.py`, `stream.py`, `data/` and `figure2.py` preserve the [earlier seven-table draft](reference.json). Use `reproduce_revision32.py` for the current manuscript.

Dataset references · [RWF-2000](https://doi.org/10.1109/ICPR48806.2021.9412502) · [UBI-Fights](https://doi.org/10.1016/j.patrec.2021.01.031)
