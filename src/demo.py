"""Offline end-to-end simulation on synthetic bilingual triage data.

Nothing here calls a real model. Because we generate the data, the true error
of any threshold can be computed exactly, not just estimated from a sample.
"""

from __future__ import annotations

import json
import random
from bisect import bisect_left

import httpx
from pydantic import BaseModel

from .auditor import AuditResult, audit
from .calibrator import calibrate
from .reporter import ALL, estimate_cost, pct, pts, summarize_cascade, table
from .router import HUMAN_REVIEW, CascadeRouter, ModelConfig, RouterConfig
from .schemas import CalibrationRecord, Selection, SliceThreshold, ThresholdPolicy

LABELS = ("billing", "refund", "technical", "account")
TIER1_MODEL = "simulated-tier1"
NAIVE_TAU = 0.80
# Illustrative units, not real prices.
TIER1_COST, TIER2_COST = 1.0, 20.0

# Confidence values 0.50 to 1.00, mostly near the top as with real LLMs.
_CONFIDENCES = [i / 100 for i in range(50, 101)]
_WEIGHTS = [((c - 0.45) / 0.55) ** 8 for c in _CONFIDENCES]


def true_accuracy(slice_tag: str, confidence: float) -> float:
    """en is right exactly as often as it claims; vi is right less often."""
    return confidence if slice_tag == "en" else confidence**3


def true_error(slice_tag: str, tau: float) -> float:
    """Exact Tier-1 error among items with confidence >= tau."""
    i = bisect_left(_CONFIDENCES, tau)
    weights = _WEIGHTS[i:]
    wrong = (w * (1 - true_accuracy(slice_tag, c)) for w, c in zip(weights, _CONFIDENCES[i:]))
    return sum(wrong) / sum(weights)


def generate(n_per_slice: dict[str, int], seed: int, prefix: str) -> list[CalibrationRecord]:
    rng = random.Random(f"{prefix}-{seed}")
    records = []
    for tag, n in n_per_slice.items():
        for i, conf in enumerate(rng.choices(_CONFIDENCES, _WEIGHTS, k=n)):
            truth = rng.choice(LABELS)
            right = rng.random() < true_accuracy(tag, conf)
            predicted = truth if right else rng.choice([x for x in LABELS if x != truth])
            rid = f"{prefix}-{tag}-{i}"
            records.append(CalibrationRecord(
                id=rid, text=f"synthetic ticket {rid}", slice_tag=tag,
                predicted_label=predicted, confidence=conf, ground_truth=truth,
            ))
    return records


class Strategy(BaseModel):
    name: str
    slice_tag: str
    tau: float | None  # None means everything escalates
    coverage: float
    observed_error: float | None
    true_error: float | None
    holds: bool


class DemoResult(BaseModel):
    target_error: float
    conf_level: float
    n_calibration: int
    n_live: int
    audit: AuditResult
    policy: ThresholdPolicy
    strategies: list[Strategy]
    savings_pct: float


def run_demo(
    seed: int = 7, target_error: float = 0.05, conf_level: float = 0.95
) -> DemoResult:
    # English-heavy, as real logs often are. That is what lets a pooled
    # threshold look safe overall while failing on Vietnamese.
    calibration = generate({"en": 6000, "vi": 2000}, seed, "cal")
    live = generate({"en": 3000, "vi": 1000}, seed, "live")

    per_slice = calibrate(calibration, target_error, conf_level, tier1_model=TIER1_MODEL)
    pooled = calibrate(calibration, target_error, conf_level, per_slice=False)
    naive = pooled.model_copy(update={"global_threshold": SliceThreshold(
        tau=NAIVE_TAU, feasible=True, n_total=0, n_accepted=0, k_errors=0, coverage=0.0,
    ), "selection": Selection.POINTWISE})

    strategies = []
    for name, policy in (
        (f"Naive {NAIVE_TAU:.2f}", naive),
        ("CP, one global tau", pooled),
        ("CP, tau per slice", per_slice),
    ):
        rows = summarize_cascade(live, policy)
        for tag in ("en", "vi"):
            row = rows[tag]
            truth = true_error(tag, row.tau) if row.feasible else None
            strategies.append(Strategy(
                name=name, slice_tag=tag, tau=row.tau if row.feasible else None,
                coverage=row.coverage, observed_error=row.observed_error, true_error=truth,
                holds=truth is None or truth <= target_error,
            ))

    accepted = _route_through_router(live, per_slice)
    return DemoResult(
        target_error=target_error, conf_level=conf_level,
        n_calibration=len(calibration), n_live=len(live),
        audit=audit(calibration), policy=per_slice, strategies=strategies,
        savings_pct=estimate_cost(len(live), accepted, TIER1_COST, TIER2_COST).savings_pct,
    )


def _route_through_router(live: list[CalibrationRecord], policy: ThresholdPolicy) -> int:
    """Send the live set through the real router against a simulated Tier 1."""
    by_text = {r.text: r for r in live}

    def simulated_tier1(request: httpx.Request) -> httpx.Response:
        record = by_text[json.loads(request.content)["messages"][-1]["content"]]
        reply = json.dumps({"label": record.predicted_label, "confidence": record.confidence})
        return httpx.Response(200, json={"choices": [{"message": {"content": reply}}]})

    config = RouterConfig(
        tier1=ModelConfig(model=TIER1_MODEL, base_url="http://simulated/v1"),
        tier2=ModelConfig(model=HUMAN_REVIEW),
    )
    with CascadeRouter(
        config, policy, LABELS, transport=httpx.MockTransport(simulated_tier1)
    ) as router:
        accepted = sum(router.route(r.text, r.slice_tag).tier == "tier1" for r in live)
    if accepted != summarize_cascade(live, policy)[ALL].n_accepted:
        raise RuntimeError("router and report disagree on what Tier 1 accepts")
    return accepted


def render(d: DemoResult) -> str:
    out = [
        "CalibCascade demo: synthetic data, simulated models, no network calls",
        f"Target: Tier-1 error <= {d.target_error:.1%} at {d.conf_level:.0%} confidence. "
        f"Calibrated on {d.n_calibration} tickets, tested on {d.n_live} new ones.",
        "",
        "1. Audit",
        *table(
            ["Slice", "n", "Avg confidence", "Accuracy", "ECE", "Overconfidence (conf >= 0.8)"],
            [[s, str(m.n), pct(m.avg_confidence), pct(m.accuracy), f"{m.ece:.3f}",
              pts(m.overconfidence_rate)] for s, m in d.audit.slices.items()],
        ),
        "",
        "2. Naive threshold vs. Clopper-Pearson (CP) cascade",
        *table(
            ["Strategy", "Slice", "tau", "Tier-1 coverage", "Error, new tickets", "True error",
             "Target"],
            [[s.name, s.slice_tag, "escalate all" if s.tau is None else f"{s.tau:.2f}",
              pct(s.coverage), pct(s.observed_error), pct(s.true_error),
              "holds" if s.holds else "VIOLATED"] for s in d.strategies],
        ),
        "",
        "3. Per-slice policy",
        *(
            f"   {tag}: {t.warning}" if t.warning else
            f"   {tag}: tau={t.tau:.2f}, {t.k_errors} errors in {t.n_accepted} accepted, "
            f"upper bound {t.upper_bound:.2%}"
            for tag, t in d.policy.slices.items()
        ),
        f"   Cost vs. sending everything to Tier 2: {d.savings_pct:.1%} lower "
        f"(illustrative costs of {TIER1_COST:g} and {TIER2_COST:g} units).",
    ]
    return "\n".join(out)
