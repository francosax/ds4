#!/usr/bin/env python3
"""qwen4-tube-moments.py REF BASE X [X...] [--exclude FINESTRA,...]

Confronto fra statistiche della KL per posizione come criterio X contro BASE: media, deviazione standard,
deviazione standard di ln(KL), mediana, 95o e 99o percentile. Per ognuna il rapporto X/BASE con intervallo al 95%
ricampionando le finestre (2000 volte, seme fisso) e la larghezza relativa dell'intervallo: una statistica e' un
buon criterio se sta su 1 nella prova nulla, cresce coi difetti e ha l'intervallo stretto. Usa la cache per
posizione di bench/qwen4-tube-verdict.py (da lanciare prima). Non lancia modelli. Stampa "tube-moments OK".
"""
import sys, os
import numpy as np
argv = sys.argv[1:]; excl = []
if '--exclude' in argv: i = argv.index('--exclude'); excl = argv[i + 1].split(','); del argv[i:i + 2]
REF, BASE, XS = argv[0], argv[1], argv[2:]
cdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'qwen4-35b/equiv/tube/cache')
load = lambda m: dict(np.load(f"{cdir}/{REF}__{m}.npz"))
B = load(BASE); wins = [w for w in sorted(B) if w not in excl]
STATS = [('media', np.mean), ('dev.std', np.std), ('dev.std ln', lambda k: np.std(np.log(np.maximum(k, 1e-12)))),
         ('mediana', np.median), ('95o', lambda k: np.quantile(k, .95)), ('99o', lambda k: np.quantile(k, .99))]
rng = np.random.default_rng(1); IX = rng.integers(0, len(wins), (2000, len(wins)))
b0 = np.concatenate([B[w] for w in wins])
print(f"REF={REF} BASE={BASE}; {len(wins)} finestre, {len(b0)} posizioni. BASE: " + ", ".join(f"{n} {f(b0):.4g}" for n, f in STATS))
print(f"\n{'X':10} " + " ".join(f"{n:>24}" for n, _ in STATS))
for m in XS:
    X = load(m); ws = [w for w in wins if w in X]; cells = []
    for n, f in STATS:
        r = f(np.concatenate([X[w] for w in ws])) / f(np.concatenate([B[w] for w in ws])); v = []
        for ix in IX[:, :len(ws)] % len(ws):
            v.append(f(np.concatenate([X[ws[i]] for i in ix])) / f(np.concatenate([B[ws[i]] for i in ix])))
        lo, hi = np.percentile(v, [2.5, 97.5]); cells.append(f"{r:6.3f} [{lo:5.3f},{hi:5.3f}] ±{50 * (hi - lo) / r:3.0f}%")
    print(f"{m[-10:]:10} " + " ".join(f"{c:>24}" for c in cells))
print("\ntube-moments OK")
