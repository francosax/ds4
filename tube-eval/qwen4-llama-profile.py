#!/usr/bin/env python3
"""qwen4-llama-profile.py FILE [FILE...] [--block 512] [--ref TESTO]  (dal venv con --ref: $QWEN4_PY -I)

Profilo lungo il testo dal file di logit di llama-perplexity (--kl-divergence-base FILE), letto a pezzi: per blocchi
di posizioni nll media del token vero, perplessita', entropia, quota col token vero primo candidato, probabilita'
media di <|endoftext|> (248044). Stesse colonne di bench/qwen4-ppl-profile.py (ds4): "da" = posizione del token
predetto. Le code sotto (massimo - 16) sono schiacciate da llama-perplexity: l'entropia e' appena sottostimata.
--ref TESTO: controlla che i token di llama.cpp siano quelli del tokenizer di riferimento sul testo (senza token
di controllo, senza BOS). Non lancia modelli. Stampa "llama-profile OK".
"""
import sys, os
import numpy as np
argv = sys.argv[1:]; B = 512; ref = None; EOS = 248044
if '--block' in argv: i = argv.index('--block'); B = int(argv[i + 1]); del argv[i:i + 2]
if '--ref' in argv: i = argv.index('--ref'); ref = argv[i + 1]; del argv[i:i + 2]
want = None
if ref:
    here = os.path.dirname(os.path.abspath(__file__)); src = open(os.path.join(here, "qwen4-tok-parity.py"), encoding="utf-8").read()
    ns = {}; exec("import os, json\n" + src[src.index("PAT_STR = ("):src.index("def corpus")], ns)
    enc, _ = ns["reference"](os.path.join(os.path.dirname(here), "checkpoints/Qwen4-35B-A3B"))
    want = enc.encode(open(ref, encoding="utf-8").read(), disallowed_special=())
bad = 0
for path in argv:
    with open(path, "rb") as f:
        assert f.read(8) == b"_logits_", path
        n_ctx, V, n_chunk = (int(x) for x in np.fromfile(f, dtype=np.int32, count=3))
        toks = np.fromfile(f, dtype=np.int32, count=n_ctx * n_chunk).reshape(n_chunk, n_ctx)[0]
        print(f"\n{path}: n_ctx {n_ctx}, blocchi {n_chunk} (letto il primo), posizioni predette {n_ctx // 2 + 1}..{n_ctx - 1}")
        if want is not None:
            same = list(map(int, toks)) == want[:n_ctx]; bad += not same
            print("token uguali al tokenizer di riferimento:", "si'" if same else f"NO (primi llama {list(toks[:6])}, riferimento {want[:6]})")
        first = n_ctx // 2; n = n_ctx - 1 - first; row = V + 4
        print(f"{'da':>7} {'n':>5} {'nll':>7} {'ppl':>10} {'entropia':>9} {'vero=primo':>11} {'p(eos)':>8}")
        for s in range(0, n, B):
            m = min(B, n - s); raw = np.fromfile(f, dtype=np.uint16, count=m * row).reshape(m, row)
            hd = raw[:, :4].copy().view(np.float32); lp = hd[:, :1] * raw[:, 4:].astype(np.float32) + hd[:, 1:2]
            tgt = toks[first + s + 1:first + s + 1 + m]; i = np.arange(m)
            nll = -lp[i, tgt].astype(np.float64); p = np.exp(lp)
            print(f"{first + s + 1:7d} {m:5d} {nll.mean():7.3f} {np.exp(nll.mean()):10.1f} {-(p * lp).sum(1).mean():9.3f} "
                  f"{(lp.argmax(1) == tgt).mean():11.1%} {p[:, EOS].mean():8.4f}")
print("\nllama-profile OK" if not bad else "\nllama-profile FALLITO: token diversi"); sys.exit(bad != 0)
