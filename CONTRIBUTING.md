# Contributing to HAIKU ZERO

Thanks for reading the code. This repo has one unusual rule, and everything
else follows from it:

> **Every number a PR claims must be reproducible from the repo.** If you
> report a metric (exact rate, invented words, latency), it comes from a
> script checked in here — `scripts/eval/*.py` — or from a run of
> `tests/test_smoke.py`. Screenshots of numbers are not evidence.

## What is worth contributing

- **More authentic haiku data.** The measured conclusion of the report is
  that data is the one lever left (more parameters made raw output *worse*;
  more pretraining tokens cut invented words 34% → 24%). If you can help
  assemble and vet a larger public-domain haiku corpus, that is the highest-
  value contribution. See `docs/DATA_PLAN.md` for the three routes.
- **A real syllable checker.** `backend/meter_check.py` is a heuristic
  (±1 syllable on unusual words). A dictionary-based or CMUdict-backed
  counter, behind the same `line_syllables()` interface, would upgrade every
  "100% exact" claim to "exact under a real counter". The API must stay
  stdlib-offline.
- **Non-English forms.** Everything here is English 5-7-5. A mora-aware
  Japanese variant (5-7-5 *on*, not syllables) is a separate decoder, not a
  re-skin of this one.
- Bug fixes and docs, as usual.

## Dev setup (no GPU needed)

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build is enough for tests
pip install "tokenizers>=0.20,<1.0"                                  # 1.0 removed the training API
make test                                                            # smoke + gate self-test
```

`make test` passes on a fresh clone: the smoke test builds its own fixture
corpus, trains a 2-layer model for 2 steps and exercises the decoder and the
HTTP API on CPU. No checkpoint is required.

## Before you open a PR

- [ ] `python tests/test_smoke.py` passes (CPU is fine)
- [ ] `python scripts/eval/quality_floor.py --self-test` passes
- [ ] If you touched the decoder: say in the PR description what changed in
      the measured metrics, or "no metric change, tested with ..." — the
      gate (`make gate`) needs a trained checkpoint and is the author's
      promotion step, not a CI step
- [ ] No new heavy dependency in `backend/` (torch + tokenizers is the whole
      model stack; the server is stdlib)

## Style

The code has a voice on purpose: docstrings state the *why* and the failed
experiments behind a rule, tests carry the regression story in comments.
Keep both when you edit. Column limit ~110, no formatter config in the repo
by design — match the file you are in.

## License

By contributing you agree your contributions are licensed under the same
terms as [LICENSE](LICENSE) (PolyForm Noncommercial 1.0.0 with a commercial
licensing notice).
