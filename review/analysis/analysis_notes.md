**Historical computation notes.** For the current mapping, including Revision 29 Table VI, use [the review guide](../README.md). Table III in the manuscript now displays AUROC and recall. The archived calculation also includes macro-F1.

# Reproducing the external validation revision

The manuscript title is *Does Training on Degraded Clips Improve Fight Detection in Continuous CCTV Video?* This archive reproduces the quantitative Tables II–V and the earlier supplementary analysis from saved predictions. Table I is a comparison of published studies. No videos, trained weights or personal file paths are required.

Use a clean environment with Python 3.14 and run the following from the extracted directory.

```sh
python -m pip install -r requirements.txt
python run_revision.py
```

The command checks input digests, reruns both bootstrap analyses, replays the alert rules, compares 26 original data rows with the numerical reference and writes results_revision.json. It overwrites external.json and clip_sensitivity.json in the extracted directory. Use `python run_revision.py --check-existing` to skip regeneration of those two files and table_III_intervals.csv. The script exits on a mismatched table. The results condition on a fixed set of fitted models. Generated probabilities are supplied as inputs. Video decoding and training are outside the scope of this archive.

## Estimands

- **Table II** compares augmentation (A0) with unaugmented R3D-18 (Full224). Each of 753 inferred RWF scene groups carries all its clips, transformations, and seeds. The pointwise 95% intervals use the first 5,000 draws. The 20,000-draw sensitivity analysis uses tail probability 0.025/6 separately for each of two families of six conditions. This does not correct for all analyses in the paper or earlier outcome selection.
- **Table III** averages per-seed metrics, including the empirical ROC envelope. Equal-weight pairs average raw probabilities before evaluation. Both models use the same seed. The pooled condition pools four copies per clip. Macro-F1 uses a cutoff of 0.5.
- **Table IV** computes AUROC before smoothing. Positives have a window end in [start, end). All and fight-only comparisons weight windows. Within-recording AUROC averages 20 individual recording AUROCs equally. Each fold is scored separately and averaged. Wins count ties as half. The two pooled rows have identical positive windows. Adding ordinary recordings changes only the negative pool. The alternative definition requires at least one second of overlap with the preceding two seconds.
- **Table V** counts new starts inside events, overlap separately, and starts per hour outside events. external.json also reports the original historical comparison and leave-one-recording sensitivity. The 5,000 stratified draws resample 20 records from each class with replacement. The resampled ratio uses the total event count or background duration in that draw. No window or checkpoint is treated as an independent replicate.
- **Supplementary transfer analysis** fits cutoffs on the other 39 recordings with no change to confirmation, smoothing or hysteresis. This secondary analysis uses historical Full224 and A0 fold 0. See stream.py for tie rules and the full grid.

The two one-sided tests in external.json are exploratory. The standard error for the recall difference uses the 20 positive-recording delete-one jackknife estimates. Thresholds of two and five percentage points are illustrative. Neither threshold was set as an operational tolerance. The cohort does not establish equivalence.

## Provenance

The file reference.json contains the previous layout's values and is retained for regression tests. Use expected_revision.json for the revised paper. The historical reproduce.py command targets the previous seven tables only. Three base NPZ files are unchanged. The stream input is arranged by recording and then by time. Event rows contain a recording index and start and end times in seconds. RWF development scores have axes model (Full224, VideoMAE, A0), seed (42, 43, 44), condition (clean, 48, 64, 96, JPEG 35), clip. Test scores have axes model (Crop 112, Full160, Full224), seed (42, 123, 2026), clip.

Optional figure script figure2.py from the base release plots what is now Figure 1. It requires Matplotlib. The 32-pixel stress result and native-size subgroups in the prose are separate archived analyses, outside this table-reproduction package.


## Additional analyses

The same command produces boundary.json for the first sample and replication.json for the second. Boundary masks exclude endpoints up to and including 2 or 3 seconds from either annotated boundary. Retain recordings with both window classes. The baseline_same_records field reports the unmasked value on that subset.

The input data/second.npz contains numeric time series for 66 different recordings, 33 with fights, in the same corpus. The last axis indexes five paired R3D checkpoints for seed 42. Each of 5,000 stratified draws uses the same recordings across all ten outputs. The planned primary contrast is A0 minus Full224 event recall, using integer count differences. Secondary rates refer to background hours. The 61-record analysis excludes five recordings previously in a technical cache. The single-record omission in ordinary footage is post hoc. Counts total_N and large_record_count sum five replays. They are not counts of distinct incidents.


## Exposure and recording weights

influence.json reports the original exposure-weighted estimate, the mean of per-record rates for ordinary footage, and a post hoc sensitivity analysis excluding the 1,184-second ordinary recording. All primary results retain it. The descriptive combined estimate uses 207 events and separate recording resampling within each cohort and class. The two additional rows of Table IV use the signed paired AUROC difference in percentage points after boundary masking. They are post hoc. The file boundary.json also contains the individual AUROC intervals.

## Revision 22

In Revision 22, Table III printed one line per metric in each of six conditions. The numerical reference for the 90 estimates retains the original wide format. The estimates and their pointwise 95% intervals are in table_III_intervals.csv. The same file contains 108 paired model differences and six paired 48-pixel minus clean changes. Units are percent for levels and percentage points for changes. R5 is the highest recall subject to an empirical false-positive rate of at most 5%. Do not subtract separate confidence limits. The primary paired contrasts in Table II use the same resampled scene groups. Multiplicity correction applies only to the two Table II families.

The secondary effect.json reports the ratio of A0 to Full224 event recall on the 66 additional recordings. It is the ratio of mean recalls over five paired checkpoints. Both have the same number of annotated events in every draw. Resampling uses 5,000 stratified draws with the same seed and assignments as the primary analysis. This additional relative measure is post hoc. The locally specified endpoint from 15 December 2026 remains the difference in percentage points. The 61-recording sensitivity set is not the primary cohort.

Expected outputs for the new calculations are expected_intervals.csv and expected_extra.json. Use the full command above for a fresh calculation. The two PDFs of the manuscript and the input graphics are separate from this archive. The absolute and relative effects cannot establish equivalence.

## Revision 24

Run python pair_audit.py from this directory to compute the post hoc pair counts and the two within-recording weighting schemes reported in Section V.B. The script checks input hashes and reconstructs each pooled AUROC as a weighted average over the two negative pools. It also confirms the Full224 pooled effects for both samples. Pair counts describe the composition of the data. The pairs are dependent. No new primary outcome was defined. The original tables and protocol are unchanged.
