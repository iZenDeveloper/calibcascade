"""Run a file of tickets through Tier 1 (predict) or the whole cascade (route).

Results are written as they arrive. Rerunning with the same output file skips
finished tickets, so an interrupted run does not pay for them twice.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from .data import DatasetError, load_tickets
from .router import (
    CascadeRouter, Classifier, ModelOutputError, Reason, RouterConfig, describe_error,
)
from .schemas import CalibrationRecord, ThresholdPolicy, Ticket

# Stop early when nothing works, e.g. a wrong key or URL.
MAX_FAILURES_IN_A_ROW = 20


@dataclass
class BatchResult:
    written: int = 0
    skipped: int = 0
    failed: int = 0
    first_error: str | None = None
    counts: Counter[tuple[str, str]] = field(default_factory=Counter)


def predict_file(
    tickets_path: str | Path, out_path: str | Path, config: RouterConfig,
    labels: Sequence[str], workers: int = 4, *, transport: httpx.BaseTransport | None = None,
) -> BatchResult:
    """Write a CalibrationRecord for every resolved ticket Tier 1 can answer."""
    tickets = load_tickets(tickets_path)
    classifier = Classifier(config, labels, transport)
    try:
        for t in tickets:
            if t.ground_truth not in classifier.labels:
                raise DatasetError(
                    f"ticket {t.id!r}: ground_truth {t.ground_truth!r} is not in --labels"
                )
        fingerprint = classifier.fingerprint
        finished = _read_finished(out_path)
        if any(row.get("tier1_fingerprint") != fingerprint for row in finished.values()):
            raise DatasetError(
                f"{out_path} was made with a different Tier-1 setup: choose another --out"
            )

        def ask(t: Ticket) -> CalibrationRecord | str:
            try:
                label, confidence = classifier.ask_tier1(t.text)
            except (httpx.HTTPError, ModelOutputError) as exc:
                return describe_error(exc)
            return CalibrationRecord(
                id=t.id, text=t.text, slice_tag=t.slice_tag, predicted_label=label,
                confidence=confidence, ground_truth=t.ground_truth,
                tier1_fingerprint=fingerprint,
            )

        todo = [t for t in tickets if t.id not in finished]
        result = BatchResult(skipped=len(tickets) - len(todo))
        in_a_row = 0
        with _open_append(out_path) as f:
            for _, answer in _parallel(ask, todo, workers):
                if isinstance(answer, str):
                    result.failed += 1
                    result.first_error = result.first_error or answer
                    in_a_row += 1
                    if in_a_row >= MAX_FAILURES_IN_A_ROW:
                        raise DatasetError(
                            f"stopped after {in_a_row} failures in a row (latest: {answer}). "
                            "Check the TIER1 settings, then rerun to continue"
                        )
                    continue
                in_a_row = 0
                f.write(answer.model_dump_json() + "\n")
                f.flush()
                result.written += 1
        return result
    finally:
        classifier.close()


def route_file(
    tickets_path: str | Path, out_path: str | Path, config: RouterConfig,
    policy: ThresholdPolicy, labels: Sequence[str], workers: int = 4,
    *, transport: httpx.BaseTransport | None = None,
) -> BatchResult:
    """Write one routing decision per ticket. The text itself is not copied."""
    tickets = load_tickets(tickets_path)
    finished = _read_finished(out_path)
    todo = [t for t in tickets if t.id not in finished]
    result = BatchResult(skipped=len(tickets) - len(todo))
    in_a_row = 0
    with (
        CascadeRouter(config, policy, labels, transport=transport) as router,
        _open_append(out_path) as f,
    ):
        for t, d in _parallel(lambda t: router.route(t.text, t.slice_tag), todo, workers):
            f.write(json.dumps({"id": t.id, **d.model_dump(mode="json")}, ensure_ascii=False))
            f.write("\n")
            f.flush()
            result.written += 1
            result.counts[d.tier, d.reason.value] += 1
            in_a_row = in_a_row + 1 if d.reason is Reason.TIER1_FAILED else 0
            if in_a_row >= MAX_FAILURES_IN_A_ROW:
                raise DatasetError(
                    f"stopped after {in_a_row} Tier-1 failures in a row (latest: {d.detail}), "
                    "because every ticket was escalating. Check the TIER1 settings. Tickets "
                    f"already in {out_path} stay escalated unless you delete their lines"
                )
    return result


def _parallel(work: Callable, tickets: Sequence[Ticket], workers: int) -> Iterator[tuple]:
    """Yield (ticket, result) in order, a small chunk at a time.

    Chunks keep an early stop cheap: at most one chunk is already under way.
    """
    size = workers * 2
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(0, len(tickets), size):
            chunk = tickets[i : i + size]
            yield from zip(chunk, pool.map(work, chunk))


def _read_finished(path: str | Path) -> dict[str, dict]:
    path = Path(path)
    if not path.exists():
        return {}
    rows = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            rows[row["id"]] = row
        except (ValueError, KeyError, TypeError) as exc:
            raise DatasetError(
                f"{path} line {number} is not a finished result (perhaps cut off by an "
                "interrupted run): delete that line or choose another --out"
            ) from exc
    return rows


def _open_append(path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open("a", encoding="utf-8")
