"""Command line interface: predict, calibrate, audit, route, demo."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from .auditor import audit
from .calibrator import DEFAULT_TAUS, calibrate
from .batch import predict_file, route_file
from .data import load_records
from .demo import render, run_demo
from .reporter import build_report, guarantee_text, pct, pts, table, write_report
from .router import RouterConfig
from .schemas import Selection, ThresholdPolicy


def _fraction(value: str) -> float:
    try:
        x = float(value)
    except ValueError:
        x = -1.0
    if not 0.0 < x < 1.0:
        raise argparse.ArgumentTypeError(f"{value!r} must be strictly between 0 and 1")
    return x


def _taus(value: str) -> list[float]:
    try:
        return [float(v) for v in value.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError("use a comma-separated list, e.g. 0.8,0.9,0.95") from None


def _labels(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def _workers(value: str) -> int:
    if not value.isdigit() or not 1 <= int(value) <= 64:
        raise argparse.ArgumentTypeError("must be a whole number from 1 to 64")
    return int(value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="calibcascade", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    a = sub.add_parser("audit", help="measure calibration and write a JSON + Markdown report")
    a.add_argument("dataset", help=".jsonl or .csv file")
    a.add_argument("--bins", type=int, default=10)
    a.add_argument("--high-conf", type=_fraction, default=0.8,
                   help="where the overconfidence rate starts (default 0.8)")
    a.add_argument("--policy", help="policy_thresholds.json, to report coverage and cost")
    a.add_argument("--tier1-cost", type=float, help="cost per Tier-1 call, any unit")
    a.add_argument("--tier2-cost", type=float, help="cost per Tier-2 call or human review")
    a.add_argument("--out-dir", default="reports")
    a.set_defaults(func=cmd_audit)

    c = sub.add_parser("calibrate", help="choose thresholds and save the policy")
    c.add_argument("dataset", help=".jsonl or .csv file")
    c.add_argument("--target-error", type=_fraction, default=0.05)
    c.add_argument("--conf-level", type=_fraction, default=0.95)
    c.add_argument("--global", dest="one_global", action="store_true",
                   help="one tau for all traffic instead of one per slice")
    c.add_argument("--taus", type=_taus, default=DEFAULT_TAUS,
                   help="candidate thresholds, chosen before seeing the data "
                        "(default 0.50 to 1.00 in steps of 0.01)")
    c.add_argument("--selection", type=Selection, choices=list(Selection),
                   default=Selection.SIMULTANEOUS,
                   help="'pointwise' skips the correction for trying many taus")
    c.add_argument("--tier1-model", help="recorded in the policy; the router then rejects others")
    c.add_argument("--out", default="policy_thresholds.json")
    c.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("predict", help="run Tier 1 on resolved tickets to get calibration data")
    p.add_argument("tickets", help=".jsonl or .csv with id, text, slice_tag, ground_truth")
    p.add_argument("--out", default="calibration.jsonl")
    p.set_defaults(func=cmd_predict)

    r = sub.add_parser("route", help="send tickets through the cascade")
    r.add_argument("tickets", help=".jsonl or .csv with id, text, slice_tag")
    r.add_argument("--policy", default="policy_thresholds.json")
    r.add_argument("--out", default="decisions.jsonl")
    r.set_defaults(func=cmd_route)

    for s in (p, r):
        s.add_argument("--labels", type=_labels, required=True,
                       help="comma-separated; use the same list for predict and route")
        s.add_argument("--env-file", default=".env")
        s.add_argument("--workers", type=_workers, default=4, help="parallel requests (default 4)")

    d = sub.add_parser("demo", help="offline simulation: naive threshold vs. this cascade")
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--target-error", type=_fraction, default=0.05)
    d.add_argument("--conf-level", type=_fraction, default=0.95)
    d.set_defaults(func=cmd_demo)
    return parser


def cmd_audit(args: argparse.Namespace) -> None:
    costs = (args.tier1_cost, args.tier2_cost)
    if costs != (None, None) and (None in costs or not args.policy):
        raise ValueError("a cost estimate needs --policy, --tier1-cost and --tier2-cost")
    records = load_records(args.dataset)
    policy = None
    if args.policy:
        policy = ThresholdPolicy.model_validate_json(Path(args.policy).read_text(encoding="utf-8"))
    report = build_report(
        Path(args.dataset).name, records, audit(records, args.bins, args.high_conf),
        policy, None if None in costs else costs,
    )
    groups = {"(all)": report.audit.overall, **report.audit.slices}
    print("\n".join(table(
        ["Slice", "n", "Accuracy", "ECE", "Brier", "Overconfidence"],
        [[s, str(m.n), pct(m.accuracy), f"{m.ece:.3f}", f"{m.brier:.3f}",
          pts(m.overconfidence_rate)] for s, m in groups.items()],
    )))
    for path in write_report(report, args.out_dir):
        print(f"Wrote {path}")


def cmd_calibrate(args: argparse.Namespace) -> None:
    policy = calibrate(
        load_records(args.dataset), args.target_error, args.conf_level,
        per_slice=not args.one_global, taus=args.taus, selection=args.selection,
        tier1_model=args.tier1_model,
    )
    thresholds = policy.slices or {"(all)": policy.global_threshold}
    print("\n".join(table(
        ["Slice", "tau", "Accepted", "Errors", "Upper bound", "Coverage"],
        [[s, f"{t.tau:g}" if t.feasible else "escalate all", f"{t.n_accepted}/{t.n_total}",
          str(t.k_errors), "n/a" if t.upper_bound is None else f"{t.upper_bound:.2%}",
          pct(t.coverage)] for s, t in thresholds.items()],
    )))
    print(guarantee_text(policy))
    for s, t in thresholds.items():
        if t.warning:
            print(f"WARNING [{s}]: {t.warning}", file=sys.stderr)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(policy.model_dump_json(indent=2), encoding="utf-8")
    print(f"Wrote {out}")


def cmd_predict(args: argparse.Namespace) -> None:
    done = predict_file(
        args.tickets, args.out, RouterConfig.from_env(args.env_file), args.labels, args.workers
    )
    print(f"{done.written} predicted, {done.skipped} already done, {done.failed} failed")
    if done.failed:
        # Leaving failures out is sound: the router escalates them, so they
        # are never among the tickets the error bound is about.
        print(f"Failures are left out (first: {done.first_error}). Rerun to retry them.",
              file=sys.stderr)
    print(f"Wrote {args.out}")


def cmd_route(args: argparse.Namespace) -> None:
    policy = ThresholdPolicy.model_validate_json(Path(args.policy).read_text(encoding="utf-8"))
    done = route_file(
        args.tickets, args.out, RouterConfig.from_env(args.env_file), policy, args.labels,
        args.workers,
    )
    print(f"{done.written} routed, {done.skipped} already done")
    print("\n".join(table(
        ["Tier", "Reason", "Tickets"],
        [[tier, reason, str(n)] for (tier, reason), n in sorted(done.counts.items())],
    )))
    print(f"Wrote {args.out}")


def cmd_demo(args: argparse.Namespace) -> None:
    print(render(run_demo(args.seed, args.target_error, args.conf_level)))


def main(argv: Sequence[str] | None = None) -> int:
    # Windows consoles may default to a code page without Vietnamese.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except ValidationError as exc:
        print(f"error: invalid policy or settings: {exc.errors()[0]['msg']}", file=sys.stderr)
        return 2
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
