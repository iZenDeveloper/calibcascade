import json

import httpx
import pytest

from calibcascade import cli
from calibcascade.batch import MAX_FAILURES_IN_A_ROW, predict_file, route_file
from calibcascade.calibrator import calibrate
from calibcascade.data import DatasetError, load_records
from calibcascade.router import HUMAN_REVIEW, CascadeRouter, ModelConfig, RouterConfig

LABELS = ["refund", "billing"]


def config(model="fast", source="json"):
    return RouterConfig(
        tier1=ModelConfig(model=model, base_url="http://one/v1"),
        tier2=ModelConfig(model=HUMAN_REVIEW), confidence_source=source,
    )


class Model:
    """Mocked Tier 1: right with 0.95 confidence; fails on texts in `broken`."""

    def __init__(self, broken=()):
        self.broken, self.calls = set(broken), 0

    def __call__(self, request):
        self.calls += 1
        text = json.loads(request.content)["messages"][-1]["content"]
        if text in self.broken or "*" in self.broken:
            return httpx.Response(401)
        reply = json.dumps({"label": text.split()[0], "confidence": 0.95})
        return httpx.Response(200, json={"choices": [{"message": {"content": reply}}]})


@pytest.fixture
def tickets(tmp_path):
    def _write(n, truth=None):
        f = tmp_path / "tickets.jsonl"
        f.write_text("\n".join(json.dumps({
            "id": i, "text": f"{LABELS[i % 2]} {i}", "slice_tag": "vi",
            "ground_truth": truth or LABELS[i % 2],
        }) for i in range(n)))
        return f
    return _write


def test_predict_calibrate_route(tickets, tmp_path):
    src, cal, out = tickets(200), tmp_path / "cal.jsonl", tmp_path / "out.jsonl"
    transport = httpx.MockTransport(Model())
    assert predict_file(src, cal, config(), LABELS, transport=transport).written == 200
    policy = calibrate(load_records(cal))
    assert policy.tier1_fingerprint and policy.slices["vi"].feasible

    # Label order does not matter, because the prompt sorts them.
    done = route_file(src, out, config(), policy, LABELS[::-1], transport=transport)
    assert done.counts == {("tier1", "accepted"): 200}
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert [r["id"] for r in rows] == [str(i) for i in range(200)]
    assert all("text" not in r for r in rows)
    assert route_file(src, out, config(), policy, LABELS, transport=transport).skipped == 200


@pytest.mark.parametrize(
    "cfg,labels",
    [(config(model="new"), LABELS), (config(source="logprob"), LABELS),
     (config(), [*LABELS, "account"])],
)
def test_policy_is_refused_after_any_tier1_change(tickets, tmp_path, cfg, labels):
    cal = tmp_path / "cal.jsonl"
    predict_file(tickets(5), cal, config(), LABELS, transport=httpx.MockTransport(Model()))
    with pytest.raises(ValueError, match="recalibrate"):
        CascadeRouter(cfg, calibrate(load_records(cal)), labels)
    with pytest.raises(DatasetError, match="different Tier-1 setup"):
        predict_file(tickets(5), cal, cfg, labels)


def test_rerun_retries_only_failures(tickets, tmp_path):
    src, cal = tickets(10), tmp_path / "cal.jsonl"
    first = predict_file(src, cal, config(), LABELS,
                         transport=httpx.MockTransport(Model(broken=["billing 3"])))
    assert (first.written, first.failed, first.first_error) == (9, 1, "HTTP 401")
    model = Model()
    again = predict_file(src, cal, config(), LABELS, transport=httpx.MockTransport(model))
    assert (again.written, again.skipped, model.calls) == (1, 9, 1)
    assert len(load_records(cal)) == 10


def test_stops_early_when_every_call_fails(tickets, tmp_path):
    src, policy = tickets(500), None
    model = Model(broken=["*"])
    with pytest.raises(DatasetError, match="failures in a row"):
        predict_file(src, tmp_path / "a", config(), LABELS, transport=httpx.MockTransport(model))
    assert model.calls <= MAX_FAILURES_IN_A_ROW + 8

    cal = tmp_path / "cal.jsonl"
    predict_file(src, cal, config(), LABELS, transport=httpx.MockTransport(Model()))
    policy = calibrate(load_records(cal))
    with pytest.raises(DatasetError, match="failures in a row"):
        route_file(src, tmp_path / "b", config(), policy, LABELS,
                   transport=httpx.MockTransport(model))


def test_unknown_ground_truth_is_caught_before_any_call(tickets, tmp_path):
    model = Model()
    with pytest.raises(DatasetError, match="not in --labels"):
        predict_file(tickets(3, truth="Refund"), tmp_path / "a", config(), LABELS,
                     transport=httpx.MockTransport(model))
    assert model.calls == 0


def test_cut_off_output_line_is_reported(tickets, tmp_path):
    out = tmp_path / "cal.jsonl"
    out.write_text('{"id": "0", "te')
    with pytest.raises(DatasetError, match="line 1"):
        predict_file(tickets(3), out, config(), LABELS)


def test_mixed_setups_cannot_be_calibrated_together(make):
    a, b = make(1)[0], make(1)[0].model_copy(update={"tier1_fingerprint": "x"})
    with pytest.raises(ValueError, match="different Tier-1 setups"):
        calibrate([a, b])


def test_labels_must_be_distinct():
    from calibcascade.router import Classifier
    with pytest.raises(ValueError, match="upper and lower case"):
        Classifier(config(), ["Refund", "refund"])


def test_cli_reports_missing_settings(tickets, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("TIER1_MODEL", raising=False)
    code = cli.main(["predict", str(tickets(1)), "--labels", "refund,billing",
                     "--env-file", str(tmp_path / "none")])
    assert code == 2 and "TIER1_MODEL is not set" in capsys.readouterr().err
