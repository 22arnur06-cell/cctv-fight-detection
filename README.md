# Does Training on Degraded Clips Improve Fight Detection in Continuous CCTV Video?

[Methods](docs/methods.md) · [Results](results/README.md) · [Data and protocols](review/README.md) · [Reproduce the analysis](#reproduce-the-analysis) · [На русском](docs/ru.md)

A fight detector can separate a crowded scene from an empty street and still miss the moment a fight starts. We tested whether training on degraded clips helps a detector distinguish a fight from the activity around it in the **same recording**.

We compared two R3D-18 models. **Full224** uses full frames at 224 × 224. **A0** adds random downsampling, blur and JPEG compression during training. We also evaluated VideoMAE V2 Small and probability averaging on clips and in the initial stream sample.

## Main findings

At 48 pixels, A0 recovered more fights in short RWF-2000 clips at a low empirical false-positive rate. The additional UBI-Fights sample did not establish a gain in event recall at native resolution. In a paired replay at 48 pixels, A0 detected four more events on average at a fixed threshold, with **57.6 additional false starts** per replay.

| Comparison | A0 minus Full224 | Paired 95% interval |
|---|---:|---:|
| RWF-2000 · 48 px · clip recall at empirical FPR ≤ 5% | +7.44 pp | +2.42 to +12.75 |
| RWF-2000 · native · clip AUROC | −0.85 pp | −1.41 to −0.32 |
| UBI-Fights · native · event recall, primary comparison | −2.78 pp | −5.64 to 0.00 |
| UBI-Fights · 48 px · event recall, fixed threshold | +3.48 pp | +0.42 to +6.92 |
| UBI-Fights · 48 px · false starts per background hour | +33.19 | +10.80 to +57.53 |

pp = percentage points. Intervals are pointwise and conditional on the fitted models. The clip threshold uses evaluation labels. Stream results above use a threshold fixed before the additional sample was scored. The two measures have different denominators.

### Which windows does AUROC compare?

![Full224 native-resolution AUROC. In the additional sample the pooled estimate is 64.41%, the mean across mixed recordings is 58.05%, and the pair-weighted mean is 47.65%.](results/auroc.png)

Full224 at native resolution. Bars show pointwise 95% intervals. Pooling allows comparisons across recordings. The two other estimates compare windows within each recording, weighting either each eligible recording or each positive–negative pair equally. Only 20 of 40 and 33 of 66 recordings contained both classes.

In the second sample, three recordings contributed 56% of the within-recording pairs. Weighting by pairs lowered Full224 AUROC by 10.40 points. It lowered A0 AUROC by 9.59 points. The large shifts in absolute scores largely cancelled when comparing the models. [Aggregation analysis](results/aggregation.json) · [Uncertainty and interpretation](docs/methods.md#ranking-within-recordings)

## Study design

| Data | Unit of analysis | Role |
|---|---|---|
| [RWF-2000](https://doi.org/10.1109/ICPR48806.2021.9412502) | 1,588 development clips in 753 inferred scene groups | Five held-out folds, three seeds, five input conditions |
| RWF-2000 official test | 400 clips | Input geometry comparison only |
| [UBI-Fights](https://doi.org/10.1016/j.patrec.2021.01.031) · A | 40 recordings, 92 episodes, 13,448 windows | Initial external evaluation |
| UBI-Fights · B | 66 recordings, 115 episodes, 14,330 windows | Prespecified recall comparison and paired 48 px follow-up |

A and B are disjoint samples from one dataset. Camera identities are uncertain. Synthetic resizing does not reproduce all characteristics of low-quality cameras. The observed false-start rates limit deployment. [Sampling, alert rules and limitations](docs/methods.md)

## Reproduce the analysis

Use Python 3.14 in a writable checkout. The analysis runs on CPU from saved scores. After installing NumPy and SciPy it requires no network access, GPU or Kaggle account.

```sh
python -m pip install -r requirements.txt
python reproduce.py --out tables_rebuilt.json
```

Use a new output name or omit `--out` for verification only. The default command validates input hashes, aligns 292 recording-level CSV files, checks the clip and event exports, recomputes intervals and compares 38 rows with [the reference tables](results/tables.json). Table I is a literature review.

| Command | Scope |
|---|---|
| `python reproduce.py` | Full analysis, including threshold selection inside 5,000 paired bootstrap draws |
| `python reproduce.py --quick` | Reuse archived clip intervals and selected initial summaries, repeat threshold analysis |
| `python reproduce.py --refit-only` | Recalculate threshold transfer for Table VIII, reuse Tables II–VII |
| `python review/audit_raw.py` | Check the 15 December protocol and reconstruct window alignment and alert counts |

## Research materials

- [Analysis code](analysis/README.md) covers clip scoring, alarm replay, weighting and threshold selection.
- [Data dictionary](review/README.md) describes the [clip predictions](review/exports/RWF_dev.csv), [episode labels](review/exports/UBI_events.csv), [window scores](review/raw/index.csv) and their units.
- [15 December protocol](review/protocols/2026-12-15_RU.md) · [16 December follow-up](review/protocols/2026-12-16_followup_RU.md) · [17 December operating points](review/protocols/2026-12-17_operating_points.md)
- [Run register](review/runs/index.csv) · [Log index](review/logs/index.csv) · [15 December log](review/logs/ubi-heldout-replication-20261215.log) · [16 December log](review/logs/ubi-paired-48px-20261216.log)

The plans were recorded locally. SHA-256 hashes verify file contents and do not independently establish a date. This repository supports numerical replication from model outputs. Training and inference from scratch require separate access to the source datasets and weights. Source footage, identifiable frames and trained weights are excluded.
