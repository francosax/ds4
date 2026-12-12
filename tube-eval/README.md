# Acceptance tube for lossy GGUF variants (Qwen4-35B-A3B, ROCm)

Working tools, published as they are, for judging whether a lossy variant (here: the routed recipe with the 399
dense matrices in Q8_0 instead of BF16) is as good as an already accepted one (the upstream Q4_K routed / BF16
dense recipe). Comments in the scripts are in Italian and the paths assume my local layout (`bench/` next to the
ds4 worktrees); read them as a description of the method rather than as something that runs unchanged.

## Method

Fixed text, teacher forcing: every model scores the same tokens and dumps the full log-softmax per position
(`qwen4-ppl-dump.diff` adds `DS4_PPL_PREFIX` / `DS4_PPL_DUMP` to `--perplexity-file`; `qwen4-fixed-text.sh` drives it).

- REF = full BF16 GGUF. BASE = accepted recipe. X = variant under test.
- Per position: KL(REF || model).
- Noise: REF executed again through different numeric paths (`--prefill-chunk 256`; `--prefill-chunk 128` with
  `DS4_QWEN4_NO_ATTN_MM=1`). Same weights, valid runs, different rounding.
- Tube: the 95th percentile of BASE's KL, per class of REF entropy (8 classes), fitted on half of the windows
  and applied to the other half. A position of X is "out" when its KL is above the band.
- Statistic: out-of-tube positions of X divided by those of BASE, 95% interval by resampling windows.

Decision rule (`qwen4-tube-verdict.py`, top of file). Version 1 was written before the first validation runs;
version 2 (same day) changes only how the tube is calibrated, and was tested on two cases not seen before:

1. A window is dropped when a REF re-execution has more than 5% of its positions out of the tube.
2. The split of the windows into fitting half and scoring half is repeated 101 times at random (fixed seed);
   ratio and interval limits are the median over the splits. With a single split the ratio of borderline cases
   moved by +-0.04 depending on the split, more than their distance from the margin, and the interval did not
   account for it.
3. ACCEPTED if the upper limit of the ratio is <= 1.20; REJECTED if the lower limit is > 1.00 and the upper
   limit is > 1.20; UNDECIDED otherwise. A verdict that fewer than 90% of the single splits agree with is
   flagged "borderline".
4. Null test: BASE executed again must be ACCEPTED with 1 inside the interval, or the bench is not valid.

## Results (2026-12-11, Ryzen AI Max+ 395, ROCm 10.1; 23 windows x 1024 positions, prefixes 128 to 32768 tokens)

Noise between two executions of the full BF16: mean KL 0.0026, same top token 98.6%. Upstream recipe: mean KL
0.0306 (11.8 times the noise). Dense-Q8_0 variant: 0.0306. The two noise executions turned out to be close to
each other (mean KL 0.0013 between them), so the noise estimate rests on less than two independent samples.

| case | mean KL increase | tube ratio (rule v2) | splits agreeing | verdict | mean-KL ratio |
|---|---|---|---|---|---|
| upstream recipe, re-executed, path 2 (null) | 0% | 1.009 [0.975, 1.043] | 100% | accepted | 1.003 [0.988, 1.019] |
| upstream recipe, re-executed, path 3 (null) | +1% | 1.007 [0.978, 1.037] | 100% | accepted | 1.008 [0.995, 1.023] |
| dense-Q8_0 variant | 0% | 0.991 [0.928, 1.054] | 100% | accepted | 1.000 [0.973, 1.021] |
| variant, re-executed, path 2 | 0% | 0.996 [0.930, 1.062] | 100% | accepted | 0.998 [0.972, 1.018] |
| variant, re-executed, path 3 | 0% | 0.989 [0.922, 1.052] | 100% | accepted | 0.996 [0.968, 1.017] |
| variant, layers 28-31 rounded to 6 bits | +1% | 1.001 [0.942, 1.066] | 100% | accepted | 1.008 [0.983, 1.031] |
| variant, layer 30 rounded to 4 bits | +3% | 1.016 [0.951, 1.080] | 100% | accepted | 1.027 [0.996, 1.050] |
| variant, layers 16-19 rounded to 6 bits | +5% | 1.071 [1.018, 1.128] | 99% | accepted | 1.050 [1.021, 1.078] |
| variant, layers 4-7 rounded to 5 bits | +9% | 1.173 [1.119, 1.236] | 79% | rejected (borderline) | 1.094 [1.066, 1.123] |
| variant, layer 16 rounded to 4 bits | +13% | 1.162 [1.104, 1.229] | 87% | rejected (borderline) | 1.132 [1.094, 1.180] |
| variant, layers 22-25 rounded to 5 bits | +13% | 1.174 [1.110, 1.257] | 94% | rejected | 1.130 [1.103, 1.167] |
| variant, layers 16-19 rounded to 5 bits | +19% | 1.286 [1.220, 1.372] | 100% | rejected | 1.190 [1.148, 1.246] |
| variant, all layers rounded to 6 bits | +36% | 1.553 [1.452, 1.707] | 100% | rejected | 1.364 [1.316, 1.442] |
| variant, layers 16-19 rounded to 4 bits | +73% | 2.045 [1.843, 2.344] | 100% | rejected | 1.726 [1.619, 1.893] |

The injected defects are copies of the variant with the Q8_0 codes of some tensors rounded to fewer levels
(`gguf-q8-coarsen.py`). "Path 2" is `--prefill-chunk 256`, "path 3" is `--prefill-chunk 128` with
`DS4_QWEN4_NO_ATTN_MM=1`. Removing any single window leaves every verdict unchanged, except layer 16 at 4 bits
(22 of 23). The last null and the layers 22-25 case were run after rule v2 was fixed; the other rows are the
same data re-scored. Full output: `verdict-2026-12-11-rule-v2.txt`.

What the numbers say:

- Rejection starts around +9% of mean KL and is clear-cut from +19%; between +9% and +13% it is borderline.
- Tube versus plain mean KL with the same 1.20 margin: the three defects between +9% and +13% are rejected by
  the tube and accepted by the mean. The mean has tighter intervals on the null tests.
- The same defect weighs very differently by depth (41 layers): 5 bits on four layers gives +9% at layers 4-7,
  +19% at 16-19, +13% at 22-25; 6 bits on layers 28-31 gives +1% against +5% on 16-19; one layer at 4 bits
  gives +13% at layer 16 and +3% at layer 30.
- Other statistics of the per-position KL were tried as criteria (`qwen4-tube-moments.py`): the standard
  deviation is the worst (dominated by a few extreme positions), the median behaves like the tube and gave the
  same verdict in every case, so it is printed but does not enter the verdict. Injected defects shift the whole
  distribution multiplicatively and do not widen it (`qwen4-tube-plot.py`).
- Borderline cases (`qwen4-tube-border.py`, `qwen4-tube-splits.py`): the excess is spread over entropy classes
  and positions, not concentrated; even in the null test about 500 positions are out only in one model and 500
  only in the other, against 800 in common, so a borderline excess of about 200 is a small difference over a
  large turnover.
- Noise and quantization loss sit in the same positions, those where the reference is uncertain (rank
  correlation 0.87-0.92 between noise, recipe KL and reference entropy): the KL of a position is mostly a
  property of the position, which is why the band is per entropy class.

The logit dumps (about 12 GB per model) were deleted after scoring; the verdicts are recomputed from a small
per-position cache (KL and reference entropy) that is not in this repository.

## Real cases (2026-12-12, rule v2 unchanged, criteria written before the runs)

Four files made by real recipes instead of injected defects, all scored against the upstream recipe
(`qwen4-tube-real.sh`). The full BF16 reference had to be executed again because the dumps were gone:
`qwen4-tube-refcheck.py` found its per-position entropy identical to the cached one on 23 windows of 23, so the
cached recipe and noise KL still apply (negative control: comparing against the next window reports a mismatch).
Sanity criterion fixed in advance: the all-8-bit file must be accepted with a ratio below 1.

| case | KL / noise | tube ratio (rule v2) | splits agreeing | verdict | mean-KL ratio |
|---|---|---|---|---|---|
| everything at 8 bits, experts included (our converter) | 4.5 | 0.261 [0.227, 0.307] | 100% | accepted | 0.380 [0.350, 0.421] |
| our own recipe (other converter: experts Q4_K without imatrix, dense and hyper-connection Q8_0) | 12.2 | 1.050 [0.991, 1.109] | 100% | accepted | 1.028 [1.005, 1.052] |
| upstream recipe with `--down mxfp4` (dense BF16) | 15.2 | 1.390 [1.315, 1.472] | 100% | rejected | 1.289 [1.263, 1.314] |
| the same with `--dense q8_0` | 15.4 | 1.444 [1.368, 1.526] | 100% | rejected | 1.307 [1.269, 1.346] |

- No real case fell in the borderline band; removing any single window leaves all four verdicts unchanged; tube,
  mean and median agree on all four.
- MXFP4 on the down projection is rejected by a wide margin, more than the injected defect of 5 bits on layers
  16-19. This agrees, on the model output, with the weight-error figures in `docs/QWEN4_35B.md` (11.6-11.9%
  against 7.1-7.4% for Q4_K).
- Dense Q8_0 on top of MXFP4 adds little (overlapping intervals), as it does on top of Q4_K.
- Our own recipe is accepted but distinguishable on the mean KL (+2.8%, 1 outside the interval); on half corpora
  it is accepted 180 times of 200. It comes from another converter, so the difference is not quantization alone.
- The all-8-bit file sits 4.5 times the reference noise away from the reference (the recipe 11.9).

The first two files come from another converter and the all-8-bit one carries the older MTP module, which
fixed-text scoring does not use. Not tried: Q4_K on the dense matrices, other importance matrices. Full output:
`verdict-2026-12-12-real-cases.txt`.

## Two things found on the way

- **What is in front of the text changes the measure.** Positions 256-510 of the same text (full BF16):
  perplexity 1.4 as plain text, 43 with the single word `system` and a newline in front, 56 after
  `<|im_start|>assistant`, 93 after `<|im_start|>user`, 184 after `<|im_start|>system`. Italian prose: 15 plain,
  55, 56, 286. llama.cpp b13004 on its own Q8_0 gives 1.5 / 48 / 55 on the three plain texts, so it is the model
  and not the engine (`qwen4-chat-head.sh`, `qwen4-head-llama.sh`). Fixed-text scoring of plain text is therefore
  a different regime from chat use, and texts that carry chat markers are bad test texts.
- **One window can fake a trend.** A window taken 16K tokens into a transcript with chat markers had KL 0.43
  between two executions of the reference itself and made the noise look ten times larger and growing with context.
  There the reference has perplexity 52; llama.cpp degrades at the same points of the same text. Rule 1 drops it.

## Limits

One model, one corpus, one family of injected defects plus four real files, plain text only (not chat format). Rule v1 was written
after seeing the variant and the first control, rule v2 after seeing twelve cases; the 1.20 margin is a choice,
not derived.
