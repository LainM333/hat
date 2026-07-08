# HAT — Human-Machine Alignment Tool (Module 1)

A free, private diagnostic instrument that reads your own AI conversation export
and shows what extended AI use is doing to your capacity for independent judgment —
are you practicing judgment, or offloading it?

**Privacy by architecture:** the dashboard is a self-contained browser page.
Nothing is uploaded; your conversation file never leaves your device.
Zero external requests — verified at runtime (headless browser with a network
listener; see the `fonts-fix` commit).

## Contents
| Path | What it is |
|---|---|
| `labeling harness+dashboard update (v0.75)/hat_dashboard.html` | **Canonical dashboard (v0.75).** Open in a browser, drop a ChatGPT `conversations.json`. |
| `labeling harness+dashboard update (v0.75)/hat_labeling_harness.html` | Blind, seeded, stratified labeling harness for ground-truth classifier validation. |
| `hat_substrate_analyzer.py` | Python analysis engine — monthly agency/coherence signals with confound controls (windowed TTR, code-text exclusion, bounded log-ratios, per-month confidence flags). |
| `hat_regression_tests.py` | The gate. Known-answer tests: a flat healthy control must not trip, an engineered fake-capture corpus must be refused, a true capture signature must be detected. Run after any engine change. |

## The gate
```
python3 hat_regression_tests.py hat_substrate_analyzer.py
```
All four tests must pass before anything ships. The tags (`audited-2026-07-07`,
`fonts-fix`, `claude-copy-fix`) mark independently audited states; commit
messages carry the audit trail, including one flagged deviation, because an
instrument about honest measurement should keep honest books about itself.

## Status
Module 1, validation phase. ChatGPT exports supported; Claude export support in
development. Thresholds are provisional and documented in-app. Grounded in the
published M(t) framework (papers on Zenodo) — including the instance where this
instrument failed to reproduce its own author's headline result, the confound
was root-caused, and the more durable signal underneath was kept. The tool is
allowed to correct the theory. Not a medical device; not a diagnosis.
