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

Decision rule, written before the validation runs (`qwen4-tube-verdict.py`, top of file):

1. A window is dropped when a REF re-execution has more than 5% of its positions out of the tube.
2. ACCEPTED if the upper limit of the ratio is <= 1.20; REJECTED if the lower limit is > 1.00 and the upper
   limit is > 1.20; UNDECIDED otherwise.
3. Null test: BASE executed again must be ACCEPTED with 1 inside the interval, or the bench is not valid.

## Results (2026-12-11, Ryzen AI Max+ 395, ROCm 10.1; 23 windows x 1024 positions, prefixes 128 to 32768 tokens)

Noise between two executions of the full BF16: mean KL 0.0026, same top token 98.6%. Upstream recipe: mean KL
0.0306 (11.8 times the noise). Dense-Q8_0 variant: 0.0306.

| case | mean KL increase | tube ratio | verdict | mean-KL ratio |
|---|---|---|---|---|
| upstream recipe, re-executed (null) | 0% | 0.98 [0.94, 1.01] | accepted | 1.003 [0.988, 1.019] |
| dense-Q8_0 variant | 0% | 0.98 [0.92, 1.04] | accepted | 1.000 [0.973, 1.021] |
| variant, layers 16-19 rounded to 6 bits | +5% | 1.05 [0.99, 1.11] | accepted | 1.050 [1.021, 1.078] |
| variant, layer 16 rounded to 4 bits | +13% | 1.14 [1.07, 1.22] | rejected (borderline) | 1.132 [1.094, 1.180] |
| variant, layers 16-19 rounded to 5 bits | +19% | 1.28 [1.23, 1.35] | rejected | 1.190 [1.148, 1.246] |
| variant, all layers rounded to 6 bits | +36% | 1.53 [1.44, 1.66] | rejected | 1.364 [1.316, 1.442] |
| variant, layers 16-19 rounded to 4 bits | +73% | 2.00 [1.81, 2.26] | rejected | 1.726 [1.619, 1.893] |

The injected defects are copies of the variant with the Q8_0 codes of some tensors rounded to fewer levels
(`gguf-q8-coarsen.py`). Verdicts for the variant and for the 5-bit, all-layer and 4-layer defects do not change
when any single window is removed. Full output: `verdict-2026-12-11.txt`.

Tube versus plain mean KL: the tube gives larger ratios on medium and large defects and rejects the +13% one that
the mean accepts; the mean has tighter intervals and separates the smallest defect (+5%) from 1 where the tube
does not. Neither is better everywhere.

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

One model, one corpus, one family of injected defects, plain text only (not chat format). The rule was written
after seeing the variant and the first control; the 1.20 margin is a choice, not derived.
