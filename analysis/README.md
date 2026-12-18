# Analysis workflow

Run [reproduce.py](../reproduce.py) from the repository root. It works in temporary directories so the archived score arrays and reference tables remain unchanged. Use Python 3.14 with [the pinned dependencies](../requirements.txt) and keep assertions enabled.

| Stage | Code | What it checks |
|---|---|---|
| 1. Provenance | [Input audit](../review/audit_raw.py) · [Exports](../review/export_csv.py) | Protocol hash, CSV checksums, paired frame indices, event counts, agreement with NumPy arrays |
| 2. Clip metrics | [RWF metrics](cohorts/rwf.py) · [Scene bootstrap](cohorts/intervals.py) · [Paired changes](cohorts/clip_sensitivity.py) | Geometry, AUROC, macro-F1 and recall at empirical FPR ≤ 5% |
| 3. Alert replay | [State machine](cohorts/stream.py) · [Initial sample](cohorts/external.py) · [Replication](cohorts/replicate.py) | Window scores, alert starts and overlap on the original recordings |
| 4. Sensitivity | [Boundary exclusions](cohorts/boundary.py) · [Recording influence](cohorts/influence.py) · [Recall ratio](cohorts/effect.py) | Effect of episode boundaries and uneven background exposure |
| 5. Paired resolution effects | [RWF](paired_rwf/paired_rwf.py) · [UBI](paired_ubi/contrast.py) · [Joint outcomes](interactions/recalculate.py) | Native vs 48 px on matched observations |
| 6. Aggregation | [Pair counts](cohorts/pair_audit.py) · [Weighting](aggregation.py) | Pooled AUROC, per-recording ranking, pair weighting and planning precision |
| 7. Operating points | [Cutoff search](operating_points.py) · [Refitting](refit_cutoffs.py) | Frozen, transferred and in-sample cutoffs and their uncertainty |

[verify.py](verify.py) assembles the clip and cohort calculations. It runs [compute.py](cohorts/compute.py) on scratch copies, verifies intermediate reference values and passes the first five empirical tables to the main program. Intermediate tables in [reference.json](cohorts/reference.json) include checks on calibration and ensembles. For the final table numbering use the [results index](../results/README.md).

## Regenerate figures

The numerical analysis runs without Matplotlib. For the plots, use new output filenames and run from the repository root.

```sh
python -m pip install matplotlib==3.10.9
python analysis/cohorts/plot_confusion.py confusion.pdf
python analysis/plot_auroc.py auroc.png
```

The confusion matrices use the official test scores for seed 42 at cutoff 0.5. The AUROC plot uses the native-resolution results for both UBI-Fights samples. Fold-level coordinates for the alert trade-off are in [external.json](cohorts/external.json).

## Integrity checks

[The research index](../checksums.json) covers numerical inputs and outputs outside the review directory. [The evidence index](../review/files.sha256.json) covers the archived experiment files including the original protocol, logs and CSV exports. A failed check stops the full run. Compare the affected file with the committed version before interpreting any results.

Run `python -m unittest discover -s tests -v` from the repository root for [six small numerical tests](../tests/test_metrics.py) covering ROC ties, the 5% boundary, smoothing, hysteresis and episode counting.
