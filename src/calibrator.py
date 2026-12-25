"""Threshold selection with exact Clopper-Pearson bounds."""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache

from scipy.stats import beta

from .auditor import group_by_slice
from .schemas import CalibrationRecord, Selection, SliceThreshold, ThresholdPolicy

# 0.50, 0.51, ..., 1.00. Fixed before looking at any labels, which the
# simultaneous guarantee relies on.
DEFAULT_TAUS: tuple[float, ...] = tuple(i / 100 for i in range(50, 101))


@lru_cache(maxsize=65536)
def clopper_pearson_upper(k: int, n: int, conf_level: float) -> float:
    """Exact one-sided upper confidence bound on an error rate.

    With k errors in n independent trials, the true rate is at or below the
    returned value with probability at least conf_level.
    """
    if not 0.0 < conf_level < 1.0:
        raise ValueError("conf_level must be strictly between 0 and 1")
    if n < 0 or not 0 <= k <= n:
        raise ValueError(f"need 0 <= k <= n, got k={k}, n={n}")
    if k == n:  # also covers n == 0: no data, so nothing is ruled out
        return 1.0
    return float(beta.ppf(conf_level, k + 1, n - k))


def min_samples(target_error: float, conf_level: float) -> int:
    """Fewest accepted samples that can pass, even with zero errors."""
    return math.ceil(math.log(1.0 - conf_level) / math.log(1.0 - target_error))


def per_tau_conf_level(conf_level: float, n_taus: int, selection: Selection) -> float:
    if selection is Selection.POINTWISE:
        return conf_level
    return 1.0 - (1.0 - conf_level) / n_taus


def select_threshold(
    records: Sequence[CalibrationRecord],
    target_error: float = 0.05,
    conf_level: float = 0.95,
    taus: Sequence[float] = DEFAULT_TAUS,
    selection: Selection = Selection.SIMULTANEOUS,
) -> SliceThreshold:
    """Lowest tau whose Clopper-Pearson upper bound is within target_error."""
    if not 0.0 < target_error < 1.0:
        raise ValueError("target_error must be strictly between 0 and 1")
    if not 0.0 < conf_level < 1.0:
        raise ValueError("conf_level must be strictly between 0 and 1")
    taus = _check_taus(taus)
    level = per_tau_conf_level(conf_level, len(taus), selection)

    n_total = len(records)
    closest: tuple[float, float, int, int] | None = None  # bound, tau, n, k
    for tau in taus:  # ascending, so the first pass has the most coverage
        accepted = [r for r in records if r.confidence >= tau]
        n = len(accepted)
        k = sum(not r.correct for r in accepted)
        bound = clopper_pearson_upper(k, n, level)
        if bound <= target_error:
            return SliceThreshold(
                tau=tau, feasible=True, n_total=n_total, n_accepted=n,
                k_errors=k, upper_bound=bound, coverage=n / n_total,
            )
        if n and (closest is None or bound < closest[0]):
            closest = (bound, tau, n, k)

    need = min_samples(target_error, level)
    if closest is None:
        detail = "no sample reaches any candidate tau"
    else:
        bound, tau, n, k = closest
        detail = f"closest was tau={tau:g} with {k} errors in {n} and upper bound {bound:.2%}"
    return SliceThreshold(
        tau=1.0, feasible=False, n_total=n_total, n_accepted=0, k_errors=0,
        upper_bound=None, coverage=0.0,
        warning=(
            f"No threshold meets target error {target_error:.2%}, so everything escalates: "
            f"{detail}. At least {need} accepted samples are needed even with zero errors."
        ),
    )


def calibrate(
    records: Sequence[CalibrationRecord],
    target_error: float = 0.05,
    conf_level: float = 0.95,
    *,
    per_slice: bool = True,
    taus: Sequence[float] = DEFAULT_TAUS,
    selection: Selection = Selection.SIMULTANEOUS,
    tier1_model: str | None = None,
) -> ThresholdPolicy:
    if not records:
        raise ValueError("cannot calibrate on an empty set of records")
    taus = _check_taus(taus)
    fingerprints = {r.tier1_fingerprint for r in records}
    if len(fingerprints) > 1:
        raise ValueError(
            "records come from different Tier-1 setups (model, prompt, labels or confidence "
            "source): calibrate each setup separately"
        )

    def fit(group: Sequence[CalibrationRecord]) -> SliceThreshold:
        return select_threshold(group, target_error, conf_level, taus, selection)

    return ThresholdPolicy(
        target_error=target_error,
        conf_level=conf_level,
        selection=selection,
        candidate_taus=taus,
        tier1_model=tier1_model,
        tier1_fingerprint=fingerprints.pop(),
        global_threshold=None if per_slice else fit(records),
        slices={t: fit(g) for t, g in group_by_slice(records).items()} if per_slice else {},
    )


def _check_taus(taus: Sequence[float]) -> list[float]:
    unique = sorted(set(taus))
    if not unique:
        raise ValueError("need at least one candidate tau")
    if not (unique[0] > 0.0 and unique[-1] <= 1.0):
        raise ValueError("candidate taus must be in (0, 1]")
    return unique
