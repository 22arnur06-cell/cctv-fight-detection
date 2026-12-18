"""Replay the 40 recordings for the initial UBI cohort from numerical window scores.

stream.npz stores contiguous recordings in windows/duration order. Each event
row gives (zero-based recording index, start, end) in seconds. Full224 and A0
have one column per training fold. VideoMAE and historical Full224 each use
a single checkpoint. All intervals are half-open.
"""

from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import fmean
from typing import NamedTuple

import numpy as np


class Rule(NamedTuple):
    threshold: float
    margin: float
    confirmations: int


R3D = Rule(0.70, 0.05, 1)
VIDEO = Rule(0.45, 0.10, 2)
PAIR = Rule(0.525, 0.0, 1)


class Recording(NamedTuple):
    windows: slice
    times: list
    duration: float
    events: list
    background: float


def recordings(data):
    result = []
    offset = 0
    for i, n in enumerate(data["windows"]):
        section = slice(offset, offset + n)
        duration = float(data["duration"][i])
        events = [(a, b) for index, a, b in data["events"].tolist() if index == i]
        background = duration - sum(b - a for a, b in events)
        times = data["seconds"][section].tolist()
        if bool(events) != data["fight"][i] or times[-1] > duration:
            raise ValueError("Inconsistent recording metadata")
        result.append(Recording(section, times, duration, events, background))
        offset += n
    if len(result) != 40 or offset != 13448 or sum(len(r.events) for r in result) != 92:
        raise ValueError("Incomplete stream cohort")
    return result


def smooth(scores):
    values = scores.tolist()
    for i in range(1, len(values)):
        values[i] = values[i - 1] + 0.35 * (values[i] - values[i - 1])
    return values


def alerts(record, values, rule):
    """Each recording starts with no active alarm and its own initial score."""
    release = rule.threshold - rule.margin
    start = None
    streak = 0
    intervals = []
    for time, value in zip(record.times, values, strict=True):
        if start is not None:
            if value < release:
                intervals.append((start, time))
                start = None
                streak = 0
        else:
            streak = streak + 1 if value >= rule.threshold else 0
            if streak == rule.confirmations:
                start = time
    if start is not None:
        intervals.append((start, record.duration))
    return intervals


def starts(events, intervals):
    """Count each annotated episode once even when alerts restart inside it."""
    found = set()
    false_starts = 0
    index = 0
    for time, _ in intervals:
        while index < len(events) and time >= events[index][1]:
            index += 1
        if index == len(events) or time < events[index][0]:
            false_starts += 1
        else:
            found.add(index)
    return len(found), false_starts


def fixed_policy(records, scores, rule):
    detected = touched = ordinary_false = fight_false = 0
    active = covered = 0.0
    for record in records:
        spans = alerts(record, smooth(scores[record.windows]), rule)
        count, false = starts(record.events, spans)
        detected += count
        if record.events:
            fight_false += false
        else:
            ordinary_false += false
        active += sum(y - x for x, y in spans)
        for a, b in record.events:
            overlap = sum(max(0.0, min(y, b) - max(x, a)) for x, y in spans)
            touched += int(overlap > 0)
            covered += overlap

    ordinary = sum(r.duration for r in records if not r.events)
    gaps = sum(r.background for r in records if r.events)
    background = ordinary + gaps
    fight_time = sum(r.duration for r in records) - background
    return (detected, 3600 * (ordinary_false + fight_false) / background, touched,
            100 * covered / fight_time, 100 * (active - covered) / background,
            3600 * ordinary_false / ordinary, 3600 * fight_false / gaps)


def transfer(records, scores, rule):
    """Score the entire threshold grid once per recording, then leave each out."""
    grid = np.unique(np.r_[np.linspace(0, 1, 101), np.linspace(.98, 1, 201),
                           rule.threshold, 1.01])
    policies = [rule._replace(threshold=float(h)) for h in grid]
    counts = np.zeros((len(records), len(grid), 2), dtype=int)
    for i, record in enumerate(records):
        values = smooth(scores[record.windows])
        for j, policy in enumerate(policies):
            spans = alerts(record, values, policy)
            counts[i, j] = starts(record.events, spans)

    totals = counts.sum(axis=0)
    hours = sum(r.background for r in records) / 3600
    result = []
    for budget in (10, 20):
        held = np.zeros(2, dtype=int)
        for i, record in enumerate(records):
            train_hours = hours - record.background / 3600
            found, false = (totals - counts[i]).T
            eligible = np.flatnonzero(false <= budget * train_hours)
            # Prioritize detections, then fewer false starts, then a higher cutoff.
            best = max(eligible, key=lambda j: (found[j], -false[j], grid[j]))
            held += counts[i, best]
        result.append(f"{held[0]} / {held[1] / hours:.2f}")
    return result


def two_places(value):
    return str(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def reproduce(data_dir: Path) -> dict:
    """Return the manuscript cells including the model labels, in row order."""
    with np.load(data_dir / "stream.npz", allow_pickle=False) as archive:
        data = dict(archive)
    records = recordings(data)
    full, a0, video = data["full224"], data["a0"], data["videomae"]
    matched = [
        ("Full224", full, R3D), ("A0", a0, R3D),
        ("Full224 + VideoMAE", (full + video[:, None]) / 2, PAIR),
        ("A0 + VideoMAE", (a0 + video[:, None]) / 2, PAIR),
    ]
    tables = {"V": [], "VI": [], "VII": []}
    for label, matrix, rule in matched:
        folds = [fixed_policy(records, scores, rule) for scores in matrix.T]
        detected, rates, overlap, *other = zip(*folds)
        tables["V"].append([
            label,
            f"{fmean(detected):.1f} [{min(detected)}, {max(detected)}]",
            f"{fmean(rates):.2f} [{min(rates):.2f}, {max(rates):.2f}]",
        ])
        tables["VI"].append([
            label.replace("VideoMAE", "V"), f"{fmean(overlap):.1f}",
            *[two_places(fmean(values)) for values in other],
        ])

    # The separate transfer experiment uses historical Full224 and A0 fold 0.
    historical = data["historical"]
    for label, scores, rule in [
        ("Full224", historical, R3D), ("A0", a0[:, 0], R3D),
        ("VideoMAE", video, VIDEO),
        ("Full224 + VideoMAE", (historical + video) / 2, PAIR),
        ("A0 + VideoMAE", (a0[:, 0] + video) / 2, PAIR),
    ]:
        tables["VII"].append([label, *transfer(records, scores, rule)])
    return tables
