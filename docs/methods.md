# Study design and estimands

[Overview](../README.md) · [Analysis code](../analysis/README.md) · [Data](../review/README.md) · [Results](../results/README.md)

## Research questions

**RQ1.** Does training with degraded clips improve recall at low resolution when the empirical false-positive rate is limited?

**RQ2.** Does the detector rank fight windows above background windows in the same recording when the resolution falls?

**RQ3.** Does it detect more episodes without increasing false starts?

These questions organize the study retrospectively. The dated plans below distinguish the primary comparison from follow-up and exploratory analyses.

## Timeline

| Date in 2026 | Decision | Evidence |
|---|---|---|
| 15 December | Before scoring sample B, select A0 minus Full224 event recall at native resolution on all 66 recordings. Check sensitivity to five previously cached recordings separately. | [Original plan](../review/protocols/2026-12-15_RU.md) · [Journal excerpt](../review/protocols/journal_excerpt.txt) |
| 16 December | After observing native scores, before scoring the resized windows, define the change in the within-recording AUROC gap. | [Follow-up plan](../review/protocols/2026-12-16_followup_RU.md) |
| 17 December | Explore false-start budgets and time in alarm using existing scores. | [Operating points](../review/protocols/2026-12-17_operating_points.md) |
| 18 December | Repeat cutoff selection inside each bootstrap sample after seeing the conditional intervals. | [Sensitivity analysis](../analysis/refit_cutoffs.py) |

The local plans do not constitute public preregistration. The 16 December document retains two links to the original workstation. The corresponding distributed files are the [coded cohort](../review/protocols/replication_cohort.csv) and [native-resolution results](../review/runs/original/results.json).

## Clip experiment

We separated the 400 official test clips before the degradation study. Five duplicates and seven clips from shared sources were excluded from development. The remaining 1,588 clips belong to 753 inferred scene groups. Filename, hash and visual checks may miss edited excerpts. The official test supports only the geometry comparison.

We used five scene-grouped folds and seeds 42, 43 and 44. The models scored 16 frames from the central two seconds. The comparison uses out-of-fold predictions. Full224 and A0 share R3D-18, full-frame 224 × 224 input, optimizer settings and epoch counts. Batch order and flips differed. For A0, a branch selected with probability 0.5 samples a short side from 48 through 224 pixels. Larger frames are downsampled at fixed aspect ratio. Within this branch Gaussian blur and framewise JPEG are each applied independently with probability 0.5. The settings stay constant across the clip.

The five conditions are native input, 48, 64 and 96 pixels on the short side, and framewise JPEG quality 35. The pooled row uses the four transformed copies. All copies of a clip move together with their scene in each bootstrap draw. A 48-pixel analysis received emphasis after seed 42 was seen.

For each seed, recall is the highest empirical recall with FPR ≤ 5%. In a single condition this allows at most 39 errors on 791 negative clips. This label-informed estimate is optimistic for deployment. Probability fusion averages the two scores before evaluating a seed. Reported means average metrics across seeds.

## Stream experiment

Each recording starts with an empty alert state. Every 0.5 seconds, the preceding two seconds provide a score. A window is positive if its endpoint lies inside an annotated half-open interval. In sample B, 2,008 of 14,330 windows meet this definition. Short events with no eligible endpoints remain in the event denominator.

The first score initializes the filter. Later scores receive weight 0.35 and the previous filtered score receives 0.65. Each detector uses the following fixed rules.

| System | Start at or above | Consecutive scores | Release below |
|---|---:|---:|---:|
| Full224 or A0 | 0.70 | 1 | 0.65 |
| VideoMAE | 0.45 | 2 | 0.35 |
| Probability average | 0.525 | 1 | 0.525 |

An event counts once when at least one new alert starts inside it. An alert that stays active through a later episode can overlap that episode without a new detection. False starts count alert onsets outside the annotated intervals. Their denominator is background hours, including gaps in recordings with fights. Time in alarm measures how much background was covered by an active alert.

The initial 40 recordings and additional 66 recordings are disjoint. They come from the same dataset and oversample recordings with fights. The screening excluded camera motion and cuts. Verified camera identities are unavailable. Do not interpret the two samples as independent datasets. Full224 and A0 use five matched checkpoint pairs from seed 42. VideoMAE fusion was assessed on the first sample using one transformer checkpoint.

## Ranking within recordings

AUROC is the fraction of positive–negative pairs ordered correctly, with half credit for ties. Following [Song and Lee](https://arxiv.org/abs/2608.21854v2), we distinguish three questions.

- **Pooled.** How well does a random positive window rank against a random negative window anywhere in the sample?
- **Equal recordings.** Choose a recording with both classes uniformly, then compare windows inside that recording.
- **Equal pairs.** Choose uniformly among all positive–negative pairs from the same recording. A recording with $p$ positives and $n$ negatives contributes $pn$ pairs.

Only the last two estimates require both classes in the same recording. In the follow-up we measured the A0 minus Full224 gap at each resolution, then subtracted the native gap from the 48-pixel gap on matched windows. This changes the pixels while keeping the recordings, time grid, labels and checkpoints fixed.

## Uncertainty and scope

We use paired percentile intervals, drawing 5,000 scene samples for clips and resampling whole recordings within class for streams. The same sampled identities are used across compared models and checkpoints. For Table II we also report Bonferroni-adjusted intervals over six conditions per metric using 20,000 draws. Other 95% intervals are pointwise. The fitted checkpoints remain fixed, and overlapping training folds are dependent.

Only 33 recordings contribute the 115 fights in sample B. The estimated linearized SD of the primary difference is 8.13 points. Under similar variability, approximately 64 independent positive recordings would give a nominal 95% half-width of two points. This is a planning approximation computed after the study. Neither sample size was set by a power calculation.

For threshold transfer, each held-out recording is excluded from a search over 301 rules. We maximize detections under the target rate, breaking ties by fewer false starts and then higher cutoff. During resampling all copies of the held-out recording are excluded. The actual rates can exceed the targets. Consequently these results do not compare systems at identical realized costs.
