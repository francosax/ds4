#!/usr/bin/env python3
"""qwen4-ppl-profile.py DUMP [DUMP...] [--block 512]

Profilo lungo il testo di un dump a testo fisso (bench/qwen4-fixed-text.sh), anche molto lungo (letto a pezzi):
per blocchi di posizioni nll media del token vero, perplessita', entropia media, quota di posizioni in cui il
token vero e' il primo candidato, probabilita' media data a <|endoftext|> (248044). Con piu' dump le colonne
stanno affiancate (stesse posizioni di partenza attese). Non lancia modelli. Stampa "ppl-profile OK".
"""
import sys
import numpy as np
V = 248320; EOS = 248044
argv = sys.argv[1:]; B = 512
if '--block' in argv: i = argv.index('--block'); B = int(argv[i + 1]); del argv[i:i + 2]
rec = np.dtype([('pos', '<i4'), ('tok', '<i4'), ('lp', '<f2', (V,))])
out = []
for f in argv:
    X = np.memmap(f, dtype=rec, mode='r'); rows = []
    for s in range(0, len(X), B):
        c = X[s:s + B]; lp = c['lp'].astype(np.float32); tok = c['tok']; i = np.arange(len(c))
        nll = -lp[i, tok].astype(np.float64); p = np.exp(lp)
        rows.append((int(c['pos'][0]), len(c), nll.mean(), -(p * lp).sum(1).mean(), (lp.argmax(1) == tok).mean(), p[:, EOS].mean()))
    out.append(rows)
for f, rows in zip(argv, out):
    print(f"\n{f}")
    print(f"{'da':>7} {'n':>5} {'nll':>7} {'ppl':>10} {'entropia':>9} {'vero=primo':>11} {'p(eos)':>8}")
    for r in rows: print(f"{r[0]:7d} {r[1]:5d} {r[2]:7.3f} {np.exp(r[2]):10.1f} {r[3]:9.3f} {r[4]:11.1%} {r[5]:8.4f}")
print("\nppl-profile OK")
