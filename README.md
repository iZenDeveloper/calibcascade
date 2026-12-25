# CalibCascade

Audits how far a fast model's confidence can be trusted, then routes tickets through a two-tier cascade: Tier 1 keeps a ticket only when its error rate is statistically bounded under your target, and everything else goes to a stronger model or a person.

Motivated by *Confident, Not Calibrated* ([arXiv:2612.00235](https://arxiv.org/abs/2612.00235)), which recommends recalibrating per deployment and gating automation on risk-controlled thresholds. This is an independent implementation, not the paper's code.

## Quick start

Needs Python 3.11+.

```bash
pip install -e ".[dev]"
pytest
calibcascade demo
```

The demo is offline and synthetic. It shows a naive 0.80 threshold, and even a single calibrated threshold for all traffic, missing a 5% error target on Vietnamese while per-slice thresholds hold it.

## Use your own tickets

Copy `.env.example` to `.env` and fill in your endpoints, or start from `.env.openrouter.example`, a suggested OpenRouter setup. Then:

**1. Predict.** Take a random sample of past tickets that people have already resolved, as JSONL or CSV:

```json
{"id": "T-1", "text": "Tôi muốn hoàn tiền", "slice_tag": "vi", "ground_truth": "refund"}
```

`slice_tag` is a language, domain, or any group that may behave differently. `ground_truth` must be one of your labels.

```bash
calibcascade predict resolved.jsonl --labels billing,refund,technical --out calibration.jsonl
```

This calls Tier 1 once per ticket, so it costs money on a paid API. Rerunning skips finished tickets, and it stops after 20 failures in a row. The output contains ticket text.

**2. Calibrate, then audit.**

```bash
calibcascade calibrate calibration.jsonl --target-error 0.05 --conf-level 0.95
calibcascade audit calibration.jsonl --policy policy_thresholds.json --tier1-cost 0.0002 --tier2-cost 0.01
```

The first writes `policy_thresholds.json`. The second writes `reports/audit_report.json` and `.md`. Replace the costs with your own, in any unit.

**3. Route new tickets** (`id`, `text`, `slice_tag`):

```bash
calibcascade route new.jsonl --labels billing,refund,technical --out decisions.jsonl
```

Or from Python:

```python
from pathlib import Path
from calibcascade.router import CascadeRouter, RouterConfig
from calibcascade.schemas import ThresholdPolicy

policy = ThresholdPolicy.model_validate_json(Path("policy_thresholds.json").read_text())
labels = ["billing", "refund", "technical"]
with CascadeRouter(RouterConfig.from_env(), policy, labels) as router:
    decision = router.route("Tôi muốn hoàn tiền", slice_tag="vi")
    print(decision.tier, decision.label, decision.reason)
```

`tier` is `tier1`, `tier2` or `human`. The router escalates whenever it is unsure: low confidence, a slice that was never calibrated, malformed output, or an HTTP error. If Tier 2 fails, the ticket goes to a human. It does not retry requests.

`predict` stamps its output with a fingerprint of the Tier-1 model name, extra request fields, prompt, labels and confidence source. The router refuses a policy whose fingerprint differs, because its thresholds would no longer be valid. It cannot see a provider changing the model behind the same name.

**Already have predictions?** Skip step 1 and give `calibrate` a file that also has `predicted_label` and `confidence` (0 to 1). There is no fingerprint then, so make sure they came from the prompt you deploy, and pass `--tier1-model` to have at least the model name checked.

## The guarantee

For a threshold `tau`, take the `n` calibration tickets with `confidence >= tau` and count the `k` errors. The exact one-sided Clopper-Pearson upper bound on the true error rate is

```
U(k, n) = Beta.ppf(1 - delta, k + 1, n - k)      (1 if k = n)
```

It comes from the binomial distribution itself, with no normal approximation, so it is valid for small `n`.

**Choosing among thresholds.** That bound covers one `tau` fixed in advance. Trying `m` of them and keeping the lowest that passes gives `m` chances to pass by luck. So the default, `simultaneous`, uses `delta / m` at each candidate (a union bound), which covers whichever one is chosen:

> With probability at least `conf_level` over the calibration sample, the Tier-1 error rate among accepted tickets in a slice is at most `target_error`.

`--selection pointwise` skips the correction. In simulations with the true error just above a 5% target, it accepted an unsafe threshold in up to 23% of runs, against under 1% for the default. The price of the default is lower coverage. To win some back, pass a short list fixed before you look at the data, such as `--taus 0.8,0.9,0.95,0.98`.

**How much data.** Accepted tickets needed per slice at 95% confidence with the default 51 candidates:

| Target error | With zero errors | If observed error is half the target |
|---|---:|---:|
| 10% | 66 | about 300 |
| 5% | 136 | about 620 |
| 2% | 343 | about 1,600 |
| 1% | 690 | about 3,300 |

If nothing qualifies, the policy marks the slice as infeasible and everything in it escalates, including tickets with confidence 1.0.

## What it does not cover

- **Drift.** Live tickets must resemble the calibration sample. Recalibrate after changing the model, prompt, label list or confidence source, and on a schedule.
- **Manipulated tickets.** A message can try to talk the model into high confidence. `TIER1_CONFIDENCE_SOURCE=logprob` avoids self-reported confidence but is not a full defense.
- **Several slices at once.** The confidence level applies to each slice separately. For all `S` slices together, use `--conf-level` of `1 - delta/S`, such as 0.975 for two slices at 95% overall.
- **Tier 2 mistakes.** The bound is on tickets Tier 1 keeps, not on the whole pipeline.

## Metric definitions

- **ECE:** gap between confidence and accuracy per equal-width bin, weighted by bin size. Bins are `[lo, hi)`, matching the router's `>=`.
- **Brier:** mean of `(confidence - correct)^2` for the predicted label.
- **Overconfidence rate:** average confidence minus accuracy over bins starting at 0.8 or higher. Positive means overconfident.

## Layout

```
src/schemas.py     records and policy        src/router.py    two-tier routing
src/data.py        JSONL and CSV loading     src/reporter.py  JSON and Markdown reports
src/auditor.py     calibration metrics       src/demo.py      offline simulation
src/calibrator.py  bounds and thresholds     src/cli.py       commands
src/batch.py       predict and route files
```

The source folder is `src/`, and it is imported as `calibcascade`.

## License

[MIT](LICENSE)
