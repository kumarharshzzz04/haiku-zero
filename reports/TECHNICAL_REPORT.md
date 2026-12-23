# HAIKU ZERO — Technical Report

**Form by construction in a 15.8M-parameter haiku model**

Kumar Harsh · October 2026, revised December 2026
Code: <https://github.com/kumarharshzzz04/haiku-zero>

> 📄 **PDF version:** [`reports/TECHNICAL_REPORT.pdf`](TECHNICAL_REPORT.pdf) (7 pages, A4).
> This Markdown file is the text source of the same report.

---

## Abstract

HAIKU ZERO is a 15.79M-parameter language model that writes three-line haiku. It is trained in two stages on one consumer GPU (RTX 4050 Laptop, 6 GB): 54.35M tokens of public-domain poetry teach English, then 40,924 authentic haiku (0.79M tokens) teach the shape. The central finding is negative and useful: at this scale the weights **cannot** reliably count syllables, so the form is enforced by a metered decoder that masks every token that would overshoot a line target. The decoder, not the model, turns a 0% exact-rate baseline into 100% on a fixed 24-poem gate. We report the baseline, an ablation of each training and decoding lever, and the failures that remain open: thin meaning, a heuristic syllable counter, raw-sample artefacts (24% invented words, 26% repeats), and a stage-2 corpus that is too small for more parameters to help.

| | |
|---|---|
| **15.79M** | parameters, trained from scratch, tied embeddings |
| **100%** | exact 5-7-5, seed present, 0% waste — fixed 24-poem strict gate |
| **24% → 0%** | poems with an invented word: raw model vs. production decoder |
| **0.9 s** | per poem, best-of 4, RTX 4050 Laptop; 0 network calls |

---

## 1. Introduction

Small language models are easy to evaluate on loss and hard to evaluate on form. A model can lower its validation loss and still fail the one hard constraint a haiku has: three lines of 5, 7 and 5 syllables. HAIKU ZERO was built to test a specific claim: **when the parameter budget is too small to hold the constraint in its weights, put the constraint in the decoder and measure what is left for the weights to do.**

The report answers three questions with numbers measured on the live checkpoint (`checkpoints/best.pt`, run `poetry-then-haiku-v2`, epoch 6):

- **What is the baseline?** The raw model (free sampling, no filters, best-of 1) writes 0% exact 5-7-5, invents a word in 24% of poems and repeats a content word in 26%.
- **Which levers move the result?** Data and decoding. More parameters do not; a 33.65M model with better validation loss made every sample-level metric worse.
- **What still fails?** Meaning is thin, the syllable counter is a heuristic, and the form guarantee belongs entirely to the decoder — a fact this report states plainly rather than hiding behind the 100% table.

---

## 2. System

### Model

| Spec | Value |
|---|---|
| Parameters | 15.79M, tied input/output embeddings |
| Shape | 8 layers · 8 heads · 384 dim · FFN 1536 · 64-token context |
| Tokenizer | byte-level BPE, 4,096 tokens, trained in-repo |
| Precision | mixed fp16, fp32 logits and LM head |
| Training | AdamW, warmup + cosine, grad clip 1.0; 65 min total |
| Decoding | temperature 0.8, top-p 0.9, repetition penalty 1.3, best-of 4 |

### Corpora

| Stage | Corpus | Size |
|---|---|---|
| 1 · English | Project Gutenberg poetry, 1,954 books | 54.35M tokens |
| 2 · form | Authentic haiku (statworx, gutenberg, tempslibres, sballas, img2poems) | 40,924 poems · 0.79M tokens |
| aux | Authored haiku, hand-written and meter-verified | 180 poems (×6 in mix runs) |

Stage 1 trains on 3-line passages from 1,954 public-domain poetry books (1.35M passages, 272k distinct words, 5 epochs). Stage 2 fine-tunes the same weights for 25 epochs on real haiku with the 5-7-5 form and a seed token in front. Stage 1 alone is the diagnostic control: it writes fluent long-lined verse with 6.5 words per line and only 2% of lines within ±1 syllable of a haiku target. Stage 2 is what makes lines close.

### Constrained decoding — where the form is enforced

1. **Meter mask.** At each step the decoder counts syllables already on the current line and masks any candidate token that would overshoot the line target (5, 7, 5). Newlines are allowed only on target. There is no retry loop and no rejection sampling.
2. **Lexical guards.** Punctuation, digits, double spaces, floating quotes, stutters and letter seams ("riverstreams") are masked. A word not present in the training wordlist gets weight 0 unless nothing else fits.
3. **Reranking.** Four candidates are drawn and ranked on mean token log-likelihood, meter distance, real-word fraction, seed use and content-word repeats. The seed word is led into line 1 by preference; the seed is excluded from the loss during training.
4. **Honest measurement.** Every poem returns its syllable pattern, distance from 5-7-5, log-likelihood, repeat rate, unattested-word rate and whether it used the seed. The same function backs the CLI, the HTTP API and the bundled desk sheet.

---

## 3. Evaluation protocol and baseline

**Baseline definition.** The baseline is the raw model: `best-of 1`, filter weights neutralised (`word_weight 0`), free sampling, no reranker. It is the honest picture of the weights. The production pipeline is strict metering with best-of 4 and the full reranker.

Metrics:

- **exact** — the poem is three lines and the heuristic counter reads exactly 5-7-5.
- **seed** — the poem contains the requested seed word (strict, seed-leading on; topic-mode rows turn it off).
- **repeat** — a content word occurs twice in the poem (function words excluded).
- **nonword** — a word absent from the 145,026-entry training wordlist; **junk** — punctuation-only or malformed tokens.

**Cohorts.** The regression gate `scripts/eval/quality_floor.py` is a fixed, CPU-seeded 24-poem set (4 seeds × 6) that reproduces byte-for-byte across runs and exits 1 when any floor is crossed. The `quality_probe` run covers 150 strict samples; raw probes cover 240 poems per model (12 words × 20). The gate is a regression fence, not a capability measure: every checkpoint tested saturates it (100% exact, 0% junk), which is why the raw probe exists.

| Baseline vs. production (same checkpoint) | exact 5-7-5 | seed present | repeat | invented words | junk |
|---|---|---|---|---|---|
| Raw model — best-of 1, filters off, free sampling (240 poems) | 0% | 93% | 26% | 24% | — |
| Stage 1 only — poetry pretrain, no haiku fine-tune | 0% | n/a | — | 1% | 0% |
| **Production** — strict metered decoder + best-of 4 + reranker (150 poems) | **100%** | **100%** | **0%** | **0%** | **0%** |
| Fixed gate (24 poems; floors: exact ≥ 0.98, seed ≥ 0.95, repeat ≤ 0.06, nonword ≤ 0.04, junk ≤ 0.02) | 100% | 100% | 0% | 0% | 0% |

**Figure 1 (in the PDF).** Raw model vs. production pipeline on exact 5-7-5, invented words, content repeats and seed presence. Free mode (no decoder, no best-of) reaches 0% exact and 23% within ±1 syllable (48 samples), with 3.5 words per line.

---

## 4. Ablations

Each row changes one lever and keeps the rest fixed. Rows marked *raw* are measured with filters off; rows marked *strict* use the production decoder.

| Lever changed | Comparison | Measured effect | Source |
|---|---|---|---|
| **Stage 2 fine-tune** | Stage-1 weights only → + 25 epochs on haiku | Free: 0% exact, 6.5 words/line, 2% within ±1 → 0% exact, 3.5 words/line, 23% within ±1. Strict exact 100%. The pretrain writes verse; stage 2 teaches the line shape. | RUNBOOK §3a, §4 |
| **Stage-1 corpus** | v1: 611 books, 15.41M tokens → v2: 1,954 books, 54.35M tokens (same architecture, same tokenizer) | Stage-1 val 3.5145 → 3.4573; stage-2 val 3.9203 → 3.8363. Raw invented words **34% → 24%**; seed mention 85% → 93%; repeats 28% → 26%; verbatim lines 1/180 → 2/180. | RUNBOOK §3b |
| **Model size** | 15.79M → 33.65M (512×10×2048), same token budget and data | Val improved (stage 1 3.4573 → 3.3713; stage 2 3.8363 → 3.7759) but raw invented words went 28% → 32%, repeats 25% → 28%, syllable distance 9.78 → 10.29. With dropout 0.15: val 3.7735, repeats still 32%. **Not promoted.** | RUNBOOK §3c |
| **Haiku corpus** | 5.8M model: 78%-tweet corpus → balanced 75,920 (36% tweets) → authentic-only 40,924 | Under strict decoding all reached 100% exact; the weights differed: invented words 4% / 5% / 4% at 5.8M, then 3% on 15.8M. Voice was the visible change; structurally the decoder dominates. | PROGRESS.md, RUNBOOK §4 |
| **Authored texts** | 40,924 authentic → + 180 hand-written poems ×6 (2.6% of the mix) | Val 3.9203 → 3.5646 on the same split (best epoch 1); 0 authored lines copied into 75 generated lines, 1 authentic line copied. No strict probe column moved (already saturated). | SYNTH_CORPUS_REPORT.md |
| **Self-distillation** | 900 decoder-clean pairs + 3,000 authentic poems, 3 epochs | Raw invented words **30% → 18%** of poems (≈4σ), seed adherence 83% → 86% (noise), repeats 19% → 25% (worse), raw exact 0% everywhere. Pure distillation without the authentic mix: 40–54% repeats. | RUNBOOK §4b |
| **Meter-state input** | Feed syllables-so-far and line index to the model; fine-tune on 5,930 exact 5-7-5 poems | Raw within ±1: 0% → 28% (control without the feature 24%; feature worth ≈6pp), mean distance 9.70 → 3.42. Free-mode seed adherence fell 92% → 50% (83% with distilled pairs). Not promoted. | RUNBOOK §4c |
| **Top-p bug fix** | Top-p mask applied to the unsorted vector → sorted space | Strict exact **0/10 → 8/10** on the v3 model. Before the fix, random low-probability tokens survived and made junk. | PROGRESS.md |
| **Best-of n** | 1 → 4 → 16 candidates, reranked by log-likelihood | Strict exact 8/10 → **10/10**; mean log-likelihood −2.68 → −2.27 (n=16: −2.17). Default 4. Cost: 1.77 s/poem at n=8 vs 0.89 s at n=4. | PROGRESS.md |
| **Seed conditioning** | Log-likelihood rerank only → seed-use bonus + seed-leading in line 1 | Seed present 0/10 → **100%** for "autumn". With seed-leading off, the live model still mentions the seed in 98% of poems at best-of 5 (79% at best-of 1) and places it inside the poem 85% of the time. | PROGRESS.md, seed_placement logs |
| **Repeat controls** | Repetition penalty 1.1 → 1.3, seed counts as used, repeat-tier rerank | Strict poems with a repeated content word **44% → 6%**; repeat probe then 0% in all four cells (both models × strict/free). | PROGRESS.md |
| **Junk filter** | Mask punctuation/digits, stutters, double space, floating quotes; strip "?" from targets | Samples containing the corpus's "?" filler: **56% → 0%** (14/25 → 0/32). Root cause was real ASCII "?" used as line-end padding under strict meter. | PROGRESS.md |
| **Invented-word rerank** | Unattested-word penalty + rerank tier + wordlist hygiene | Strict and free invented words **1% → 0%**; free lines over 10 syllables 16% → 0% (max 23 → 10). | RUNBOOK §4, §7 |
| **Decoding knobs** | Temperature 0.7–1.0, penalty 1.1–1.3, best-of 4/8 (strict and free) | Quality columns already at ceiling at every setting. Only fluency and cost moved: T=0.7 mean log-likelihood −3.06 vs −3.18 at 0.8; penalty 1.2 worth 0.05; best-of 8: −2.96 for 2× the time. | PROGRESS.md, inference_sweep |

*Table 2 in the PDF. "Val" is validation loss on each run's own split and is not comparable across corpora; probes are the comparison that matters.*

**Figure 2 (in the PDF).** Raw invented-word rate: Pretrain v1 (15.4M tokens) 34% → Pretrain v2 (54.35M tokens, live) 24% → 33.65M params 32% → self-distilled weights 18%. More pretraining data cut it by ten points; a bigger model with better loss made it worse; offline self-distillation cut it to 18% but was never promoted.

---

## 5. Failure analysis

### 5.1 The form lives in the decoder, not in the weights

Removing the decoder drops exact 5-7-5 from 100% to 0%. Every weight-level attempt to internalise meter failed or stalled: raw exact stayed at 0% for the live model, the 33.6M model and every self-distilled variant; the best meter-state recipe reached 28% within ±1 syllable, not 5-7-5. The model supplies vocabulary and imagery; the decoder supplies the form. Any report that quoted only the 100% table would be misleading.

### 5.2 Meaning is thin and local

A 15.8M model over 0.79M stage-2 tokens writes plausible phrases, not ideas. Stage-2 validation loss plateaued across epochs and a larger model overfit the small corpus (train−val gap 0.90 → 1.51 at 25 epochs; dropout closed the gap to 0.54 without improving quality). Representative strict outputs:

> old pond tree is in / dry wood and white and green with / nearer the sky fors — seed "old pond"
>
> autumn leaves fall / from the old stone walls and reel / the last of my life — seed "autumn"

Grammar holds; sense drifts. The binding constraint is the 0.79M-token stage-2 corpus. More parameters, more epochs and more dropout all left sample quality flat or worse; more authentic haiku is the lever that remains.

### 5.3 Raw artefacts: invented words and repeats

The weights still invent words (24% of raw poems) and repeat content words (26%). Both are hidden at product level by masking and reranking, so the honest place to see them is the raw probe. The vocabulary source is OCR'd public-domain poetry: the wordlist of 145,026 entries drops 489 entries that cannot be English at all (line-join garbage such as `ahkond`); no automatic rule separates that class from modern English, and a poetry-only rule would drop 5.2% of the list including `zucchini` and `gearbox`. Remaining exposure is about 1 poem in 240.

### 5.4 The syllable counter is a heuristic

The meter check is a rule-based counter with no pronunciation dictionary. It is roughly ±1 syllable on unusual words, which is why the API reports a `distance` from 5-7-5 rather than claiming a perfect haiku. Hand-writing 180 exact haiku produced 7 near-misses against this same counter; every line was repaired against the counter, not by guessing syllables. The 100% exact figures should be read as "exact under this counter".

### 5.5 Free mode is bounded, not shaped

Without strict metering, lines close between 0 and 10 syllables and 23% of samples land within ±1 syllable of a target (48 samples). A length ceiling removed run-ons (lines over 10 syllables 16% → 0%, max 23 → 10) but free poems often open on the seed word alone. Strict mode is the only mode that looks like a haiku.

### 5.6 Seed handling has a tail

A common image word lands reliably (96–98% at best-of 5; 79% at best-of 1 with the reranker off), but a randomly chosen seed word landed only 69% of the time in self-distillation draws. When a word must appear, the fix is draws, not placement: looping best-of draws until the word appears and the meter holds landed 48/48 at best-of 5 and 96/96 at best-of 1 (mean 1.3 draws). That is a guarantee bought with compute — 406 of 1,325 draws were rejected for missing the seed in the distillation run.

### 5.7 Memorisation and AI-batch contamination

The live model copied 2 of 180 lines verbatim from the training corpus across 60 strict poems — negligible. The risk appeared with synthetic data: fine-tuning on AI-written batches oversampled ×6 produced 5 verbatim AI-batch lines in 60 generated lines (8%). The same data at ×2 copied 0 of 75, which is why ×2 is the documented setting. Authored poems at ×6 copied 0 of 75.

### 5.8 The evaluation ceiling hides model differences

All ten checkpoints tested scored 100% exact, 0% junk and 0% "?" under `quality_probe --n 8`. The strict gate can detect regressions (a self-test proves it fails on injected repeat, nonword, exact, junk and seed errors) but cannot rank good models against better ones. Model selection therefore relies on raw probes, memorisation checks and seed-placement probes — smaller signals with wider error bars (e.g. n=240 poems per model, ≈4σ on the 30% → 18% self-distillation shift).

### 5.9 Latency and serving limits

0.9 s per poem at best-of 4; best-of 8 doubles the cost for a 0.1-nat fluency gain. The server holds a single model lock, so concurrent requests queue, and the first request pays a load unless pre-warmed. Lowering the repetition penalty to 1.2 buys 0.05 nats but reopens the repeat bug that penalty 1.3 fixed — rejected for that reason.

---

## 6. Limitations and threats to validity

- **Exactness is defined by the heuristic counter.** A dictionary-based or model-based syllable checker could move the exact-rate on edge words in either direction.
- **Small evaluation sets.** The fixed gate is 24 poems; probes are 48–240. Effects under ~5 percentage points should not be treated as settled.
- **Checkpoints are not in git.** Weights, corpora and the tokenizer are rebuilt by scripts; cross-run comparisons use probes on the same split, never raw validation loss across different corpora.
- **One language, one form.** Every finding applies to English 5-7-5 haiku; nothing here claims generality to other meters or languages.

---

## 7. Reproducibility

All numbers come from artefacts committed to the repository. The weights are rebuilt from public corpora with the commands in `docs/RUNBOOK.md` (training ≈65 min on an RTX 4050 Laptop). The checks that produced this report:

```powershell
python scripts/eval/quality_floor.py              # 24-poem gate vs logs/quality_floor.json; exit 1 on regression
python scripts/eval/quality_floor.py --self-test  # proves the gate can fail on all five metrics
python scripts/eval/quality_probe.py --n 12       # strict + free probes across checkpoints
python scripts/self_distill.py --stage probe --n 20   # raw (filters-off) probe used for invented words / repeats
python scripts/eval/seed_placement_probe.py       # where the seed word lands
python scripts/eval/inference_sweep.py            # temperature / penalty / best-of vs seconds
python tests/test_smoke.py                        # pipeline, decoder rules and HTTP API on CPU
```

**What a reader should take away:** the useful contribution is not "a small model writes haiku". It is a measured separation of concerns: at 15.8M parameters, **data buys vocabulary, a second stage buys line shape, and the decoder buys the guarantee**. The report also shows the price — a model that still invents a word in one of four raw poems, needs 1M tokens of form data, and cannot be made better by adding parameters.

### Artifacts referenced

1. Checkpoint gate: `logs/quality_floor.json`; scripts `scripts/eval/quality_floor.py`, `quality_probe.py`, `inference_sweep.py`, `seed_placement_probe.py`.
2. Run logs: `logs/training/*.csv`; probe outputs `logs/seed_placement*.md`, `logs/synth_compare.md`.
3. Experiment log and commands: `docs/PROGRESS.md`, `docs/RUNBOOK.md` §3–§7, `docs/SYNTH_CORPUS_REPORT.md`.
4. Model, tokenizer, decoder and server: `backend/`; API contract in `README.md`.

*Report date: 23 December 2026. All measurements are from repository logs recorded 16–18 October 2026 on an RTX 4050 Laptop GPU (6 GB). The fixed gate was re-run on 18 October 2026 and was identical on two consecutive runs.*
