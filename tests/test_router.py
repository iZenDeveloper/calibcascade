import json
import logging
import math
import os
from pathlib import Path

import httpx
import pytest

from calibcascade.router import (
    HUMAN_REVIEW, CascadeRouter, Classifier, ModelConfig, Reason, RouterConfig,
)
from calibcascade.schemas import Selection, SliceThreshold, ThresholdPolicy

LABELS = ["Billing", "Refund"]


def threshold(tau, feasible=True):
    return SliceThreshold(
        tau=tau, feasible=feasible, n_total=100, n_accepted=50, k_errors=0, coverage=0.5
    )


def policy(**kw):
    kw = kw or {"slices": {"en": threshold(0.8), "vi": threshold(0.95),
                           "km": threshold(1.0, feasible=False)}}
    return ThresholdPolicy(target_error=0.05, conf_level=0.95, candidate_taus=[0.8, 0.95],
                           selection=Selection.SIMULTANEOUS, **kw)


def chat(content, **extra):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}, **extra}]})


def answer(label="Billing", confidence=0.9):
    return chat(json.dumps({"label": label, "confidence": confidence}))


class FakeServer:
    """Mocked HTTP layer: one canned reply per tier, and a log of requests."""

    def __init__(self, tier1, tier2=None):
        self.replies = {"t1": tier1, "t2": tier2 or chat('{"label": "Refund"}')}
        self.requests = []

    def __call__(self, request):
        body = json.loads(request.content)
        self.requests.append((request, body))
        reply = self.replies[body["model"]]
        if isinstance(reply, Exception):
            raise reply
        return reply

    @property
    def models(self):
        return [body["model"] for _, body in self.requests]


def router(server, pol=None, tier2="t2", source="json"):
    config = RouterConfig(
        tier1=ModelConfig(model="t1", base_url="http://one/v1/", api_key="secret-1"),
        tier2=ModelConfig(model=tier2, base_url="http://two/v1"),
        confidence_source=source,
    )
    return CascadeRouter(config, pol or policy(), LABELS, transport=httpx.MockTransport(server))


def test_same_confidence_routes_differently_per_slice():
    server = FakeServer(answer(confidence=0.9))
    with router(server) as r:
        en, vi = r.route("x", "en"), r.route("x", "vi")
    assert (en.tier, en.label, en.reason) == ("tier1", "Billing", Reason.ACCEPTED)
    assert (vi.tier, vi.label, vi.reason) == ("tier2", "Refund", Reason.BELOW_THRESHOLD)
    assert (vi.tau, vi.tier1_label, vi.tier1_confidence) == (0.95, "Billing", 0.9)
    assert server.models == ["t1", "t1", "t2"]  # accepted items never pay for Tier 2


def test_confidence_equal_to_tau_is_accepted():
    assert router(FakeServer(answer(confidence=0.8))).route("x", "en").tier == "tier1"


@pytest.mark.parametrize(
    "tag,reason",
    [("km", Reason.NO_SAFE_THRESHOLD), ("fr", Reason.UNCALIBRATED_SLICE),
     (None, Reason.UNCALIBRATED_SLICE)],
)
def test_full_confidence_still_escalates_without_a_valid_threshold(tag, reason):
    d = router(FakeServer(answer(confidence=1.0))).route("x", tag)
    assert (d.tier, d.reason) == ("tier2", reason)


def test_global_policy_ignores_slice():
    r = router(FakeServer(answer(confidence=0.9)), policy(global_threshold=threshold(0.85)))
    assert {r.route("x", tag).tier for tag in ("en", "fr", None)} == {"tier1"}


@pytest.mark.parametrize(
    "reply,detail",
    [
        (httpx.Response(500), "HTTP 500"),
        (httpx.Response(200, text="<html>"), "not a chat completion"),
        (httpx.Response(200, json={"choices": []}), "not a chat completion"),
        (httpx.Response(200, json={"choices": ["x"]}), "not a chat completion"),
        (httpx.ConnectTimeout("slow"), "ConnectTimeout"),
        (chat(None), "empty reply"),
        (chat("I think it is billing"), "not valid JSON"),
        (chat("[1]"), "not a JSON object"),
        (answer(label="Spam"), "allowed list"),
        (answer(label=None), "allowed list"),
        (answer(confidence=95), "outside 0 to 1"),
        (answer(confidence=math.nan), "outside 0 to 1"),
        (answer(confidence=True), "not a number"),
        (answer(confidence="0.99"), "not a number"),
        (chat('{"label": "Billing"}'), "not a number"),
    ],
)
def test_any_tier1_problem_escalates(reply, detail):
    d = router(FakeServer(reply)).route("x", "en")
    assert (d.tier, d.label, d.reason) == ("tier2", "Refund", Reason.TIER1_FAILED)
    assert detail in d.detail


@pytest.mark.parametrize("reply", [httpx.Response(429), chat("??"), chat('{"label": "Spam"}')])
def test_tier2_failure_goes_to_a_human(reply):
    d = router(FakeServer(answer(confidence=0.1), reply)).route("x", "en")
    assert (d.tier, d.label, d.reason) == ("human", None, Reason.BELOW_THRESHOLD)
    assert "tier 2 failed" in d.detail


def test_human_review_mode_makes_no_tier2_call():
    server = FakeServer(answer(confidence=0.1))
    d = router(server, tier2=HUMAN_REVIEW).route("x", "en")
    assert (d.tier, d.label, server.models) == ("human", None, ["t1"])


def test_fenced_json_and_label_case_are_tolerated():
    d = router(FakeServer(chat('```json\n{"label": "bILLING", "confidence": 1}\n```'))).route("x", "en")
    assert (d.tier, d.label, d.tier1_confidence) == ("tier1", "Billing", 1.0)


def test_logprob_confidence_is_the_label_probability():
    tokens = [{"token": "Bill", "logprob": math.log(0.9)}, {"token": "ing", "logprob": math.log(0.95)}]
    server = FakeServer(chat("Billing", logprobs={"content": tokens}))
    d = router(server, source="logprob").route("x", "en")
    assert d.tier == "tier1" and d.tier1_confidence == pytest.approx(0.855)
    assert server.requests[0][1]["logprobs"] is True


@pytest.mark.parametrize("extra", [{}, {"logprobs": None}, {"logprobs": {"content": []}}])
def test_missing_logprobs_escalate(extra):
    d = router(FakeServer(chat("Billing", **extra)), source="logprob").route("x", "en")
    assert d.reason is Reason.TIER1_FAILED


def test_request_format():
    server = FakeServer(answer(confidence=0.1))
    router(server).route("Hoàn tiền giúp tôi", "en")
    (one, body), (two, _) = server.requests
    assert str(one.url) == "http://one/v1/chat/completions"
    assert one.headers["authorization"] == "Bearer secret-1"
    assert "authorization" not in two.headers  # no key configured for Tier 2
    assert body["messages"][1] == {"role": "user", "content": "Hoàn tiền giúp tôi"}
    assert "Refund" in body["messages"][0]["content"]


def test_extra_body_is_sent_but_cannot_replace_the_prompt():
    server = FakeServer(answer(confidence=0.9))
    r = router(server)
    r.config.tier1.extra_body = {"reasoning": {"enabled": False}, "messages": []}
    r.route("x", "en")
    body = server.requests[0][1]
    assert body["reasoning"] == {"enabled": False} and len(body["messages"]) == 2


def test_extra_body_changes_the_fingerprint():
    def fingerprint(extra):
        tier1 = ModelConfig(model="t1", extra_body=extra)
        config = RouterConfig(tier1=tier1, tier2=ModelConfig(model=HUMAN_REVIEW))
        return Classifier(config, LABELS).fingerprint

    assert fingerprint({"a": 1, "b": 2}) == fingerprint({"b": 2, "a": 1}) != fingerprint({})


def test_suggested_openrouter_settings_load(monkeypatch):
    for name in [n for n in os.environ if n.startswith(("TIER1_", "TIER2_"))]:
        monkeypatch.delenv(name)
    config = RouterConfig.from_env(Path(__file__).parents[1] / ".env.openrouter.example")
    assert config.confidence_source == "logprob" and config.tier2.model == HUMAN_REVIEW
    assert config.tier1.extra_body["reasoning"] == {"enabled": False}
    monkeypatch.setenv("TIER1_EXTRA_BODY", "[1]")
    with pytest.raises(ValueError, match="TIER1_EXTRA_BODY"):
        RouterConfig.from_env(Path(__file__).parents[1] / ".env.openrouter.example")


def test_escalation_is_logged_without_ticket_text(caplog):
    with caplog.at_level(logging.INFO, logger="calibcascade.router"):
        router(FakeServer(answer(confidence=0.1))).route("my card is 4111", "en")
    assert "below_threshold" in caplog.text and "4111" not in caplog.text


def test_policy_for_another_model_is_refused():
    pol = policy().model_copy(update={"tier1_model": "other"})
    with pytest.raises(ValueError, match="recalibrate"):
        router(FakeServer(answer()), pol)


def test_config_from_env_file(tmp_path, monkeypatch):
    for tier in ("TIER1", "TIER2"):
        for name in ("MODEL", "BASE_URL", "API_KEY"):
            monkeypatch.delenv(f"{tier}_{name}", raising=False)
    env = tmp_path / ".env"
    env.write_text('# note\nTIER1_MODEL="fast"\nTIER1_BASE_URL=http://a/v1\nTIER1_API_KEY=k\n'
                   "TIER2_MODEL=HUMAN_REVIEW\nREQUEST_TIMEOUT_S=\n")
    config = RouterConfig.from_env(env)
    assert (config.tier1.model, config.tier2.model, config.timeout_s) == ("fast", HUMAN_REVIEW, 30)
    assert "api_key=SecretStr('**********')" in repr(config)

    monkeypatch.setenv("TIER1_MODEL", "override")
    assert RouterConfig.from_env(env).tier1.model == "override"
    monkeypatch.setenv("TIER2_MODEL", "strong")
    with pytest.raises(ValueError, match="TIER2_BASE_URL"):
        RouterConfig.from_env(env)
