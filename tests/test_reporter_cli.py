import json

import pytest

from calibcascade.auditor import audit
from calibcascade.calibrator import calibrate
from calibcascade.cli import main
from calibcascade.demo import run_demo, true_error
from calibcascade.reporter import ALL, build_report, estimate_cost, to_markdown
from calibcascade.schemas import ThresholdPolicy


@pytest.fixture
def data(make):
    return make(400, k=2, confidence=0.9) + make(100, k=40, confidence=0.9, slice_tag="vi")


@pytest.fixture
def dataset(tmp_path, data):
    f = tmp_path / "tickets.jsonl"
    f.write_text("\n".join(r.model_dump_json() for r in data), encoding="utf-8")
    return f


def test_cost_counts_tier1_on_every_item():
    c = estimate_cost(n=100, n_accepted=60, tier1_cost=1, tier2_cost=10)
    assert (c.baseline, c.cascade, c.savings_pct) == (1000, 500, 0.5)
    # With nothing accepted the cascade costs more than Tier 2 alone.
    assert estimate_cost(100, 0, 1, 10).savings == -100


def test_report_contents(data):
    report = build_report("d.jsonl", data, audit(data), calibrate(data), (1, 10))
    assert report.cascade["en"].coverage == 1.0 and report.cascade["vi"].coverage == 0.0
    assert report.cascade[ALL].coverage == 0.8
    assert report.cascade[ALL].observed_error == pytest.approx(2 / 400)
    assert report.cost.savings_pct == pytest.approx(0.7)
    md = to_markdown(report)
    assert "escalate all" in md and "No threshold meets target" in md
    assert "saves **70.0%**" in md


def test_global_bound_is_not_claimed_for_single_slices(make):
    data = make(2000, k=20) + make(200, k=20, slice_tag="vi")
    report = build_report("d", data, audit(data), calibrate(data, per_slice=False))
    assert report.cascade[ALL].upper_bound <= 0.05
    assert report.cascade["vi"].upper_bound is None
    assert "not each slice" in to_markdown(report)


def test_slice_missing_from_policy_is_reported(make):
    policy = calibrate(make(400))
    data = make(10, slice_tag="fr")
    assert "not in the policy" in to_markdown(build_report("d", data, audit(data), policy))


def test_calibrate_then_audit(dataset, tmp_path, capsys):
    out = tmp_path / "policy_thresholds.json"
    assert main(["calibrate", str(dataset), "--out", str(out), "--tier1-model", "m"]) == 0
    assert "WARNING [vi]" in capsys.readouterr().err
    policy = ThresholdPolicy.model_validate_json(out.read_text())
    assert policy.tier1_model == "m" and policy.slices["en"].feasible

    reports = tmp_path / "reports"
    assert main(["audit", str(dataset), "--policy", str(out), "--tier1-cost", "1",
                 "--tier2-cost", "10", "--out-dir", str(reports)]) == 0
    saved = json.loads((reports / "audit_report.json").read_text(encoding="utf-8"))
    assert saved["cost"]["savings_pct"] == pytest.approx(0.7)
    assert (reports / "audit_report.md").exists()


def test_cli_errors_are_readable(dataset, tmp_path, capsys):
    assert main(["audit", str(tmp_path / "missing.csv")]) == 2
    assert main(["audit", str(dataset), "--tier1-cost", "1"]) == 2
    assert main(["audit", str(dataset), "--policy", str(dataset)]) == 2
    err = capsys.readouterr().err
    assert err.count("error:") == 3 and "Traceback" not in err
    with pytest.raises(SystemExit):
        main(["calibrate", str(dataset), "--target-error", "5"])


def test_demo_shows_naive_failing_and_per_slice_holding(capsys):
    rows = {(s.name, s.slice_tag): s for s in run_demo().strategies}
    assert not rows["Naive 0.80", "vi"].holds
    assert not rows["CP, one global tau", "vi"].holds
    assert rows["CP, tau per slice", "vi"].holds and rows["CP, tau per slice", "en"].holds
    assert main(["demo"]) == 0
    assert "VIOLATED" in capsys.readouterr().out


def test_demo_with_an_unreachable_target():
    d = run_demo(target_error=0.0001)
    assert all(s.holds for s in d.strategies if s.name == "CP, tau per slice")


def test_demo_true_error_by_hand():
    assert true_error("en", 1.0) == 0.0
    assert true_error("vi", 0.8) > 0.05 > true_error("en", 0.8)
