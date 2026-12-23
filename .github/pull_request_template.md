<!--
The one rule of this repo: numbers must be reproducible from the repo.
"Every claim is a script" — if your change moves a metric, show the script run.
-->

## What changed

<!-- one or two sentences: the lever you pulled, the file it lives in -->

## Evidence

- [ ] `python tests/test_smoke.py` passes (CPU, no checkpoint needed)
- [ ] `python scripts/eval/quality_floor.py --self-test` passes
- [ ] Decoder changes: measured before/after below (or "no metric change" and why)
- [ ] New dependency? Justify against the "torch + tokenizers is the whole stack" rule
- [ ] Docs/report numbers updated if a measured value moved

## Measured before / after

<!-- paste the probe output, e.g. scripts/eval/quality_probe.py or the smoke lines -->
