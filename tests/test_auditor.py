import pytest

from calibcascade.auditor import audit, compute_metrics


def test_perfectly_calibrated_bin_has_zero_ece(make):
    m = compute_metrics(make(100, k=10, confidence=0.9))
    assert m.ece == pytest.approx(0.0)
    assert m.brier == pytest.approx(0.9 * 0.1)  # p(1-p) when calibrated
    assert m.overconfidence_rate == pytest.approx(0.0)


def test_ece_and_brier_by_hand(make):
    # 0.95 with 60% accuracy (gap .35), 0.55 with 80% accuracy (gap -.25).
    m = compute_metrics(make(10, k=4, confidence=0.95) + make(30, k=6, confidence=0.55))
    assert m.ece == pytest.approx(0.25 * 0.35 + 0.75 * 0.25)
    brier = (6 * 0.05**2 + 4 * 0.95**2 + 24 * 0.45**2 + 6 * 0.55**2) / 40
    assert m.brier == pytest.approx(brier)
    assert m.overconfidence_rate == pytest.approx(0.35)  # only the 0.95 records
    assert m.gap == pytest.approx(0.65 - 0.75)  # signed


def test_brier_extremes(make):
    assert compute_metrics(make(5, k=0, confidence=1.0)).brier == 0.0
    assert compute_metrics(make(5, k=5, confidence=1.0)).brier == 1.0


@pytest.mark.parametrize(
    "conf,n_bins,index",
    [(0.0, 10, 0), (0.1, 10, 1), (0.3, 10, 3), (0.7, 10, 7), (0.8, 10, 8),
     (1.0, 10, 9), (0.29, 100, 29), (0.57, 100, 57), (0.5, 1, 0)],
)
def test_bin_edges_are_left_closed(make, conf, n_bins, index):
    bins = compute_metrics(make(1, confidence=conf), n_bins=n_bins).bins
    assert [i for i, b in enumerate(bins) if b.count] == [index]
    assert len(bins) == n_bins


def test_no_high_confidence_records(make):
    m = compute_metrics(make(5, confidence=0.4))
    assert m.overconfidence_rate is None and m.n_high_conf == 0


def test_audit_separates_slices(make):
    result = audit(make(50, k=5, confidence=0.9) + make(50, k=25, confidence=0.9, slice_tag="vi"))
    assert result.slices["en"].overconfidence_rate == pytest.approx(0.0)
    assert result.slices["vi"].overconfidence_rate == pytest.approx(0.4)
    assert result.overall.n == 100


def test_empty_input_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        compute_metrics([])
