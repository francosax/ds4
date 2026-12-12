#!/usr/bin/env python3
"""qwen4-tube-refcheck.py [REF] [--shift] [--skip FINESTRA,...]: il riferimento rieseguito e' lo stesso di quello in cache?

Dopo la cancellazione dei dump, della vecchia esecuzione del riferimento resta solo l'entropia per posizione
(tube/cache/REF__REF.npz). Questo script ricalcola l'entropia dai dump nuovi (fixed/REF/*.bin) e la confronta
finestra per finestra. Se la differenza massima e' sotto TOL (1e-9: stessa esecuzione, stesso float16) stampa
"refcheck OK": allora le KL di ricetta e rumore gia' in cache valgono anche contro i dump nuovi. Altrimenti stampa
quanto differiscono e "refcheck DIVERSO" (rc 1): la ricetta e il rumore vanno rieseguiti.
--skip = finestre non rieseguite apposta (es. sec-16k, esclusa dalla regola R1): non contano come assenti.
--shift = controprova: confronta ogni finestra con l'entropia in cache della finestra successiva; deve dare DIVERSO.
"""
import sys, os, glob
import numpy as np
V = 248320; TOL = 1e-9
argv = [a for a in sys.argv[1:] if a != '--shift']; shift = '--shift' in sys.argv; skip = []
if '--skip' in argv: i = argv.index('--skip'); skip = argv[i + 1].split(','); del argv[i:i + 2]
REF = argv[0] if argv else 'v3-ref0'
here = os.path.dirname(os.path.abspath(__file__))
root = os.path.join(here, 'qwen4-35b/equiv/fixed'); z = np.load(os.path.join(here, f'qwen4-35b/equiv/tube/cache/{REF}__{REF}.npz'))
rec = np.dtype([('pos', '<i4'), ('tok', '<i4'), ('lp', '<f2', (V,))])
names = sorted(n for n in z.files if n not in skip); worst = 0.0; nbad = 0; missing = 0
for i, name in enumerate(names):
    f = f"{root}/{REF}/{name}.bin"
    if not os.path.exists(f): missing += 1; print(f"{name}: dump assente"); continue
    R = np.memmap(f, dtype=rec, mode='r'); lr = R['lp'].astype(np.float32)
    ent = -(np.exp(lr) * lr).sum(1).astype(np.float64)
    old = z[names[(i + 1) % len(names)] if shift else name]
    if len(old) != len(ent): d = np.inf
    else: d = float(np.abs(ent - old).max())
    worst = max(worst, d); nbad += d > TOL
    print(f"{name:20s} n={len(ent):5d} diff max {d:.3e}  entropia media {ent.mean():.4f} / {old.mean():.4f}")
print(f"finestre {len(names)}, diverse {nbad}, assenti {missing}, differenza massima {worst:.3e}")
if nbad == 0 and missing == 0: print("refcheck OK")
else: print("refcheck DIVERSO"); sys.exit(1)
