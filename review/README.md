# Data dictionary and experiment records

[Study overview](../README.md) · [Statistical methods](../docs/methods.md) · [Analysis code](../analysis/README.md)

This directory retains the original recording codes and stable links to protocols, runs and exported scores. The two source datasets are [RWF-2000](https://doi.org/10.1109/ICPR48806.2021.9412502) and [UBI-Fights](https://doi.org/10.1016/j.patrec.2021.01.031). Source videos and model checkpoints are excluded.

## RWF-2000

[Clip scores](exports/RWF_dev.csv) contain 23,820 rows. Each of 1,588 clips occurs under three seeds and five conditions. Use `clip_id`, `seed` and `condition` together as the key. Repeated rows for a clip share a label and scene group.

| Field | Meaning |
|---|---|
| clip_id | Coded development clip |
| scene_id, fold_id | Inferred scene group and held-out fold |
| label | 1 for fight and 0 for non-fight |
| seed | 42, 43 or 44 |
| condition | Clean, 48 px, 64 px, 96 px or JPEG 35 |
| Full224, VideoMAE, A0 | Predicted fight scores for this clip |

The [development and test arrays](../analysis/cohorts/data/) are separate. See the [stress-test plan](protocols/OOF_STRESS_FROZEN_PROTOCOL_RU.md) and [augmentation plan](protocols/RWF_RESOLUTION_A0_A1_PROTOCOL_RU.md).

## UBI-Fights

[Event annotations](exports/UBI_events.csv) have 207 episode rows and 53 rows with empty event fields for ordinary recordings. Sum durations once per `recording_id`. Intervals include the start time and exclude the end. Multiple windows and episodes from a recording are dependent.

| Sample | Recordings | Unique windows per condition | Source files |
|---|---:|---:|---|
| A · initial | A001–A040 | 13,448 | [Historical](raw/first_historical/) · [Phase 1](raw/first_phase1/) · [Phase 2](raw/first_phase2/) · [Matched checkpoints](raw/first_matched/) |
| B · replication | B001–B066 | 14,330 | [Native](raw/original/) · [48 pixels](raw/px48/) |

Use [the CSV index](raw/index.csv) to locate each file and its SHA-256. The four exports for A provide different scores for the same windows. B has paired `window_end_frame` values at both resolutions. Each row records an endpoint in seconds and model-specific scores. For B, the score names identify the model and fold. The logit fields hold the class outputs before normalization. Do not count the two versions of B as separate recordings.

## Provenance

| Material | Location |
|---|---|
| Primary plan and file identity | [Original protocol](protocols/2026-12-15_RU.md) · [Input record](protocols/lock.json) · [Journal](protocols/journal_excerpt.txt) |
| Selection | [66 coded recordings](protocols/replication_cohort.csv) |
| Additional analyses | [Resolution replay](protocols/2026-12-16_followup_RU.md) · [Threshold transfer](protocols/2026-12-17_operating_points.md) |
| Kaggle jobs | [Versions and times](runs/index.csv) · [Checkpoint hashes](runs/checkpoint_hashes.json) |
| Outputs | [Native](runs/original/results.json) · [Resized](runs/px48/results.json) |
| Logs | [21 logs and digests](logs/index.csv) · [Native run](logs/ubi-heldout-replication-20261215.log) · [48 px run](logs/ubi-paired-48px-20261216.log) |

In the log register, `original_sha256` identifies the original log and `included_sha256` identifies the version distributed here. Recording names were replaced by codes where indicated. The original 15 December protocol has the same SHA-256 as both fields in the local input record.

To verify the protocol alone from the repository root, run

```sh
python -c "import hashlib,json,pathlib as p; r=p.Path('review/protocols'); h=hashlib.sha256((r/'2026-12-15_RU.md').read_bytes()).hexdigest(); d=json.loads((r/'lock.json').read_bytes()); print(h); raise SystemExit(0 if h==d['original_protocol_sha256']==d['input_hashes']['protocol.md'] else 'SHA-256 mismatch')"
```

The original protocol and plans document local research decisions. Access to the Git repository does not establish access rights to the underlying datasets.
