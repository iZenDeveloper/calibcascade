"""Calibration metrics, overall and per slice."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable, Sequence

from pydantic import BaseModel

from .schemas import CalibrationRecord


class ReliabilityBin(BaseModel):
    lower: float
    upper: float
    count: int
    avg_conf: float | None
    empirical_acc: float | None


class CalibrationMetrics(BaseModel):
    n: int
    accuracy: float
    avg_confidence: float
    # Signed: positive means overconfident.
    gap: float
    ece: float
    brier: float
    # avg confidence - accuracy over high-confidence bins; None if they are empty.
    overconfidence_rate: float | None
    n_high_conf: int
    bins: list[ReliabilityBin]


class AuditResult(BaseModel):
    n_bins: int
    high_conf: float
    overall: CalibrationMetrics
    slices: dict[str, CalibrationMetrics]


def compute_metrics(
    records: Sequence[CalibrationRecord], n_bins: int = 10, high_conf: float = 0.8
) -> CalibrationMetrics:
    """Metrics for one group of records.

    Bins are equal width and closed on the left, [lo, hi), with the last one
    including 1.0. That matches the router's `confidence >= tau` rule.
    Brier is the top-label form: mean((confidence - correct)^2).
    """
    if not records:
        raise ValueError("cannot audit an empty set of records")
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1")

    n = len(records)
    edges = [i / n_bins for i in range(n_bins + 1)]
    grouped: list[list[CalibrationRecord]] = [[] for _ in range(n_bins)]
    for r in records:
        grouped[min(bisect_right(edges, r.confidence) - 1, n_bins - 1)].append(r)

    bins, ece = [], 0.0
    for i, group in enumerate(grouped):
        conf, acc = _means(group) if group else (None, None)
        bins.append(
            ReliabilityBin(
                lower=edges[i], upper=edges[i + 1], count=len(group),
                avg_conf=conf, empirical_acc=acc,
            )
        )
        if group:
            ece += len(group) / n * abs(conf - acc)

    high = [r for i, g in enumerate(grouped) if edges[i] >= high_conf for r in g]
    high_gap = None
    if high:
        conf, acc = _means(high)
        high_gap = conf - acc

    avg_conf, accuracy = _means(records)
    return CalibrationMetrics(
        n=n, accuracy=accuracy, avg_confidence=avg_conf, gap=avg_conf - accuracy,
        ece=ece, brier=sum((r.confidence - r.correct) ** 2 for r in records) / n,
        overconfidence_rate=high_gap, n_high_conf=len(high), bins=bins,
    )


def audit(
    records: Sequence[CalibrationRecord], n_bins: int = 10, high_conf: float = 0.8
) -> AuditResult:
    return AuditResult(
        n_bins=n_bins,
        high_conf=high_conf,
        overall=compute_metrics(records, n_bins, high_conf),
        slices={
            tag: compute_metrics(group, n_bins, high_conf)
            for tag, group in group_by_slice(records).items()
        },
    )


def group_by_slice(records: Iterable[CalibrationRecord]) -> dict[str, list[CalibrationRecord]]:
    groups: dict[str, list[CalibrationRecord]] = defaultdict(list)
    for r in records:
        groups[r.slice_tag].append(r)
    return dict(sorted(groups.items()))


def _means(group: Sequence[CalibrationRecord]) -> tuple[float, float]:
    n = len(group)
    return sum(r.confidence for r in group) / n, sum(r.correct for r in group) / n
