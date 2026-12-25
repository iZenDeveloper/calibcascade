"""JSON and Markdown audit reports."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field

from .auditor import AuditResult, CalibrationMetrics, group_by_slice
from .router import Reason, check_threshold
from .schemas import CalibrationRecord, Selection, ThresholdPolicy

ALL = "(all)"


class CascadeRow(BaseModel):
    """What the policy does to one slice of this dataset."""

    tau: float | None
    feasible: bool
    # From the calibration data. None if there is no valid threshold.
    upper_bound: float | None
    n: int
    n_accepted: int
    coverage: float
    # Measured on this dataset. None if Tier 1 accepted nothing.
    observed_error: float | None


class CostEstimate(BaseModel):
    """Every item pays for Tier 1; escalated items also pay for Tier 2."""

    tier1_cost: float
    tier2_cost: float
    baseline: float
    cascade: float
    savings: float
    savings_pct: float


class Report(BaseModel):
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    dataset: str
    audit: AuditResult
    policy: ThresholdPolicy | None = None
    cascade: dict[str, CascadeRow] = Field(default_factory=dict)
    cost: CostEstimate | None = None


def summarize_cascade(
    records: Sequence[CalibrationRecord], policy: ThresholdPolicy
) -> dict[str, CascadeRow]:
    rows = {tag: _row(g, policy, tag) for tag, g in group_by_slice(records).items()}
    accepted = sum(r.n_accepted for r in rows.values())
    errors = sum((r.observed_error or 0.0) * r.n_accepted for r in rows.values())
    shared = policy.global_threshold
    rows[ALL] = CascadeRow(
        tau=shared.tau if shared else None,
        feasible=any(r.feasible for r in rows.values()),
        upper_bound=shared.upper_bound if shared else None,
        n=len(records), n_accepted=accepted, coverage=accepted / len(records),
        observed_error=errors / accepted if accepted else None,
    )
    return rows


def _row(records: Sequence[CalibrationRecord], policy: ThresholdPolicy, tag: str) -> CascadeRow:
    threshold = policy.lookup(tag)
    accepted = [
        r for r in records if check_threshold(policy, r.confidence, tag)[0] is Reason.ACCEPTED
    ]
    return CascadeRow(
        tau=threshold.tau if threshold else None,
        feasible=bool(threshold and threshold.feasible),
        # A global bound covers the traffic mix, not any single slice.
        upper_bound=threshold.upper_bound if threshold and policy.slices else None,
        n=len(records), n_accepted=len(accepted), coverage=len(accepted) / len(records),
        observed_error=sum(not r.correct for r in accepted) / len(accepted) if accepted else None,
    )


def estimate_cost(n: int, n_accepted: int, tier1_cost: float, tier2_cost: float) -> CostEstimate:
    if tier1_cost < 0 or tier2_cost <= 0:
        raise ValueError("tier1_cost must be >= 0 and tier2_cost must be > 0")
    baseline = n * tier2_cost
    cascade = n * tier1_cost + (n - n_accepted) * tier2_cost
    return CostEstimate(
        tier1_cost=tier1_cost, tier2_cost=tier2_cost, baseline=baseline, cascade=cascade,
        savings=baseline - cascade, savings_pct=(baseline - cascade) / baseline,
    )


def build_report(
    dataset: str,
    records: Sequence[CalibrationRecord],
    audit: AuditResult,
    policy: ThresholdPolicy | None = None,
    costs: tuple[float, float] | None = None,
) -> Report:
    cascade = summarize_cascade(records, policy) if policy else {}
    cost = None
    if policy and costs:
        cost = estimate_cost(len(records), cascade[ALL].n_accepted, *costs)
    return Report(dataset=dataset, audit=audit, policy=policy, cascade=cascade, cost=cost)


def write_report(report: Report, out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path, md_path = out / "audit_report.json", out / "audit_report.md"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(to_markdown(report), encoding="utf-8")
    return json_path, md_path


def to_markdown(report: Report) -> str:
    a = report.audit
    groups = {ALL: a.overall, **a.slices}
    out = [
        "# Calibration audit",
        "",
        f"Dataset: `{report.dataset}` ({a.overall.n} records). "
        f"Generated {report.generated_at:%Y-%m-%d %H:%M} UTC.",
        "",
        "## Calibration by slice",
        "",
        *table(
            ["Slice", "n", "Accuracy", "Avg confidence", "Gap", "ECE", "Brier",
             f"Overconfidence (conf ≥ {a.high_conf:g})"],
            [[s, str(m.n), pct(m.accuracy), pct(m.avg_confidence), pts(m.gap), f"{m.ece:.3f}",
              f"{m.brier:.3f}", pts(m.overconfidence_rate)] for s, m in groups.items()],
        ),
        "",
        "Gap is average confidence minus accuracy, so a positive gap means overconfident.",
    ]
    if report.policy:
        out += ["", *_policy_section(report)]
    if report.cost:
        c = report.cost
        verb = "saves" if c.savings >= 0 else "costs an extra"
        out += [
            "", "## Estimated cost", "",
            f"The cascade {verb} **{abs(c.savings_pct):.1%}** compared with sending everything "
            f"to Tier 2: {c.cascade:,.2f} against {c.baseline:,.2f} for this dataset, at "
            f"{c.tier1_cost:g} per Tier-1 call and {c.tier2_cost:g} per Tier-2 call.",
        ]
    out += ["", "## Reliability tables"]
    for s, m in groups.items():
        out += ["", f"### {s}", "", *_bins(m)]
    return "\n".join(out) + "\n"


def _policy_section(report: Report) -> list[str]:
    p = report.policy
    out = [
        "## Cascade policy",
        "",
        *table(
            ["Slice", "tau", "Error upper bound", "Tier-1 coverage", "Observed error here"],
            [[s, _tau(s, r, p), pct(r.upper_bound), pct(r.coverage), pct(r.observed_error)]
             for s, r in report.cascade.items()],
        ),
        "",
        guarantee_text(p),
        "",
        "Observed error is optimistic if this is the dataset the policy was calibrated on.",
    ]
    thresholds = p.slices or {ALL: p.global_threshold}
    out += [f"\n> **{s}:** {t.warning}" for s, t in thresholds.items() if t.warning]
    out += [
        f"\n> **{s}:** not in the policy, so everything escalates."
        for s in report.cascade if s != ALL and p.lookup(s) is None
    ]
    return out


def guarantee_text(p: ThresholdPolicy) -> str:
    scope = "each slice, taken on its own" if p.slices else "all traffic combined, not each slice"
    if p.selection is Selection.POINTWISE:
        return (
            f"Pointwise selection: the {p.conf_level:.0%} level applies to a single tau fixed in "
            f"advance. Choosing among {len(p.candidate_taus)} candidates weakens it, so this is "
            "not a guarantee."
            if len(p.candidate_taus) > 1
            else f"With {p.conf_level:.0%} confidence, Tier-1 error is at most "
                 f"{p.target_error:.1%} for {scope}."
        )
    return (
        f"With {p.conf_level:.0%} confidence, Tier-1 error is at most {p.target_error:.1%} for "
        f"{scope}, including the choice among {len(p.candidate_taus)} candidate thresholds. "
        "This assumes live traffic resembles the calibration data."
    )


def _tau(tag: str, row: CascadeRow, policy: ThresholdPolicy) -> str:
    if tag == ALL and policy.slices:
        return "per slice"
    return f"{row.tau:.2f}" if row.feasible else "escalate all"


def _bins(m: CalibrationMetrics) -> list[str]:
    last = len(m.bins) - 1
    return table(
        ["Confidence", "Count", "Avg confidence", "Accuracy"],
        [[f"[{b.lower:.2f}, {b.upper:.2f}{']' if i == last else ')'}", str(b.count),
          pct(b.avg_conf), pct(b.empirical_acc)] for i, b in enumerate(m.bins) if b.count],
    )


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    """Aligned Markdown table that also reads well in a terminal."""
    rows = [[c.replace("|", "\\|") for c in r] for r in rows]
    widths = [max(map(len, col)) for col in zip(header, *rows)]

    def line(cells: list[str]) -> str:
        first, *rest = zip(cells, widths)
        return "| " + " | ".join([first[0].ljust(first[1]), *(c.rjust(w) for c, w in rest)]) + " |"

    rule = "|" + "|".join(
        "-" * (w + 2) if i == 0 else "-" * (w + 1) + ":" for i, w in enumerate(widths)
    ) + "|"
    return [line(header), rule, *map(line, rows)]


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def pts(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:+.1f} pts"
