# Results by research question

[Study overview](../README.md) · [Methods](../docs/methods.md) · [Rebuild the tables](../README.md#reproduce-the-analysis)

[Tables II–VIII](tables.json) contain the 38 published-format rows used for numerical verification. Each key is a table number. Table I summarizes earlier studies and has no computed rows.

| Table | Question | Data behind the estimates |
|---|---|---|
| II | How much does augmentation change clip recall and AUROC? | [A0 versus Full224](../analysis/cohorts/clip_sensitivity.json) |
| III | How do the single models and their averages perform on each input? | [Per-condition intervals](../analysis/cohorts/table_III_intervals.csv) |
| IV | What happens to AUROC when comparisons stay within a recording? | [Initial cohort](../analysis/cohorts/external.json) |
| V | How often do alerts start during fights and during background activity? | [Replay](../analysis/cohorts/stream.py) · [Additional cohort](../analysis/cohorts/replication.json) |
| VI | How does the difference between models change when we resize the same windows? | [Paired contrasts](../analysis/interactions/results.json) |
| VII | Which recordings dominate a pair-weighted AUROC? | [Aggregation](aggregation.json) · [Figure](auroc.png) |
| VIII | How well do false-start budgets transfer to other recordings? | [Thresholds](operating_points.json) · [Refitted intervals](refit.json) |

## Clip performance

At 48 px, A0 gained 5.65 percentage points of AUROC and 7.44 points of recall over Full224 at empirical FPR ≤ 5%. On native clips, AUROC fell by 0.85 points. The clip analysis chooses the best eligible cutoff using the scored labels. A camera operator cannot assume this cutoff will achieve the same error rate on new footage.

## Ranking and event detection

The main comparison used all 66 recordings in sample B at native resolution. A0 detected an average of 22.0 of 115 episodes across five checkpoint pairs. Full224 detected 25.2. The recall difference was −2.78 percentage points (95% interval −5.64 to 0.00). The false-start difference was +6.68 per background hour (−1.69 to +13.96). The interval reaching zero leaves the direction of the recall difference uncertain.

At 48 px, the change in the within-recording AUROC difference relative to native resolution was +1.42 points (−1.17 to +4.11). A0 detected more events at the fixed threshold but also triggered more false starts. The [influence analysis](../analysis/cohorts/influence.json) examines the effect of a long background recording. The [boundary analysis](../analysis/cohorts/boundary.json) excludes windows near episode boundaries.

## Transfer of alert thresholds

For each recording in sample B we chose a threshold on the other recordings. Recall is a percentage of episodes. Rates count false starts per hour outside annotated fights. The last column gives A0 minus Full224 in percentage points, with a 95% interval obtained by repeating the threshold search inside each resample.

| Input | Target per hour | Full224 recall | Full224 rate | A0 recall | A0 rate | Recall difference |
|---|---:|---:|---:|---:|---:|---:|
| Native | 10 | 7.30 | 7.72 | 5.91 | 8.41 | −1.39 [−3.33, 1.30] |
| Native | 20 | 10.43 | 18.21 | 9.04 | 22.36 | −1.39 [−5.35, 2.06] |
| 48 px | 10 | 5.74 | 9.91 | 5.04 | 14.17 | −0.70 [−3.95, 3.24] |
| 48 px | 20 | 7.48 | 24.43 | 6.61 | 28.92 | −0.87 [−6.14, 2.83] |

All four intervals include zero. The realized rates differ from the targets and between models. These estimates describe threshold transfer. They cannot establish superiority at equal realized cost.
