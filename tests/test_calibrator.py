import random

import pytest
from scipy.stats import binom

from calibcascade.calibrator import (
    calibrate, clopper_pearson_upper, min_samples, select_threshold,
)
from calibcascade.schemas import CalibrationRecord, Selection

POINTWISE = Selection.POINTWISE


# --- the bound itself -------------------------------------------------------

@pytest.mark.parametrize("n", [1, 5, 59, 1000])
def test_zero_errors_matches_closed_form(n):
    assert clopper_pearson_upper(0, n, 0.95) == pytest.approx(1 - 0.05 ** (1 / n))


@pytest.mark.parametrize("n", [0, 1, 7, 500])
def test_all_errors_or_no_data_gives_one(n):
    assert clopper_pearson_upper(n, n, 0.95) == 1.0


@pytest.mark.parametrize("k,n", [(1, 3), (2, 10), (5, 40), (30, 1000), (99, 100)])
@pytest.mark.parametrize("level", [0.9, 0.95, 0.999])
def test_bound_inverts_the_exact_binomial(k, n, level):
    # Definition of the bound: the p at which P(X <= k) drops to delta.
    assert binom.cdf(k, n, clopper_pearson_upper(k, n, level)) == pytest.approx(1 - level)


@pytest.mark.parametrize("n,p", [(5, 0.3), (20, 0.05), (60, 0.05), (100, 0.5)])
def test_exact_coverage_is_never_below_nominal(n, p):
    # Sums over every outcome, so this is exact and not a simulation.
    covered = sum(
        binom.pmf(k, n, p) for k in range(n + 1) if clopper_pearson_upper(k, n, 0.95) >= p
    )
    assert covered >= 0.95 - 1e-12


def test_small_n_boundary():
    # 59 clean samples is the well-known minimum for 5% error at 95% confidence.
    assert min_samples(0.05, 0.95) == 59
    assert clopper_pearson_upper(0, 58, 0.95) > 0.05 >= clopper_pearson_upper(0, 59, 0.95)


@pytest.mark.parametrize("k,n,level", [(-1, 5, 0.95), (6, 5, 0.95), (0, -1, 0.95), (0, 5, 1.0)])
def test_bad_arguments(k, n, level):
    with pytest.raises(ValueError):
        clopper_pearson_upper(k, n, level)


# --- choosing tau -----------------------------------------------------------

def test_picks_the_lowest_passing_tau(make):
    data = make(400, k=0, confidence=0.9) + make(400, k=100, confidence=0.6)
    t = select_threshold(data)
    # Every tau above 0.60 drops the bad block; 0.61 is the lowest of them.
    assert (t.tau, t.n_accepted, t.k_errors, t.coverage) == (0.61, 400, 0, 0.5)
    assert t.feasible and t.upper_bound <= 0.05


def test_infeasible_target_escalates_even_confidence_one(make):
    t = select_threshold(make(200, k=100, confidence=1.0))
    assert not t.feasible and t.tau == 1.0 and t.coverage == 0.0
    assert "everything escalates" in t.warning
    assert not t.accepts(1.0)


def test_too_little_data_is_infeasible_and_says_how_much_is_needed(make):
    t = select_threshold(make(58, confidence=0.99), taus=[0.9])
    assert not t.feasible and "At least 59" in t.warning
    assert select_threshold(make(59, confidence=0.99), taus=[0.9]).feasible


def test_tau_of_one_can_be_genuinely_feasible(make):
    data = make(300, confidence=1.0) + make(300, k=150, confidence=0.99)
    t = select_threshold(data)
    assert t.feasible and t.tau == 1.0 and t.accepts(1.0) and not t.accepts(0.99)


def test_no_sample_reaches_any_tau(make):
    assert "no sample reaches" in select_threshold(make(10, confidence=0.1)).warning


def test_simultaneous_is_stricter_than_pointwise(make):
    data = make(100, confidence=0.9)
    assert select_threshold(data, selection=POINTWISE).feasible
    assert not select_threshold(data).feasible


def test_per_slice_isolates_the_overconfident_slice(make):
    data = make(2000, k=20, confidence=0.9) + make(300, k=60, confidence=0.9, slice_tag="vi")
    policy = calibrate(data)
    assert policy.slices["en"].feasible and not policy.slices["vi"].feasible
    # Pooling hides the problem: vi has 20% errors but the blend passes.
    pooled = calibrate(data, per_slice=False)
    assert pooled.global_threshold.feasible and not pooled.slices


@pytest.mark.parametrize("taus", [[], [0.0, 0.5], [0.5, 1.1]])
def test_bad_taus(make, taus):
    with pytest.raises(ValueError):
        calibrate(make(10), taus=taus)


def test_guarantee_holds_when_every_tau_is_unsafe():
    """True error is just over 5% at every tau, so any feasible answer is wrong.

    The simultaneous rule may do that in at most 5% of repeats. Taking the
    lowest passing tau at full delta does it far more often (about 18% here).
    """
    rng = random.Random(0)
    trials, n = 300, 600
    broken = {s: 0 for s in Selection}
    for _ in range(trials):
        data = [
            CalibrationRecord.model_construct(
                id=str(i), text="", slice_tag="x", confidence=rng.uniform(0.5, 1.0),
                predicted_label="a", ground_truth="b" if rng.random() < 0.0501 else "a",
            )
            for i in range(n)
        ]
        for s in Selection:
            broken[s] += select_threshold(data, selection=s).feasible
    assert broken[Selection.SIMULTANEOUS] / trials <= 0.05
    assert broken[POINTWISE] / trials > 0.10
