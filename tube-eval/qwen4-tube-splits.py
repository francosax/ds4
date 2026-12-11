#!/usr/bin/env python3
"""qwen4-tube-splits.py REF BASE X [X...] [--exclude FINESTRA,...] [--n 300]

Quanto dipende il verdetto del tubo da QUALI finestre tarano la banda: rifa' il tubo con N assegnazioni a caso delle
finestre alle due meta' di taratura (la prima e' quella della regola, finestre alterne) e stampa per ogni X la
dispersione del rapporto X/BASE, del limite superiore e dei verdetti (margine 1.20). Cache per posizione di
bench/qwen4-tube-verdict.py. Non lancia modelli. Stampa "tube-splits OK".
"""
import sys, os
import numpy as np
argv = sys.argv[1:]; excl = []; N = 300
if '--exclude' in argv: i = argv.index('--exclude'); excl = argv[i + 1].split(','); del argv[i:i + 2]
if '--n' in argv: i = argv.index('--n'); N = int(argv[i + 1]); del argv[i:i + 2]
REF, BASE, XS = argv[0], argv[1], argv[2:]
cdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'qwen4-35b/equiv/tube/cache'); load = lambda m: dict(np.load(f"{cdir}/{REF}__{m}.npz"))
ENT = load(REF); KL = {m: load(m) for m in [BASE] + XS}; wins = [w for w in sorted(ENT) if w not in excl]; n = len(wins); rng = np.random.default_rng(3)
def run(assign):
    cnt = {m: np.zeros(n) for m in KL}
    for fold in (0, 1):
        cal = [i for i in range(n) if assign[i] == fold]; ev = [i for i in range(n) if assign[i] != fold]
        ce = np.concatenate([ENT[wins[i]] for i in cal]); ck = np.concatenate([KL[BASE][wins[i]] for i in cal])
        edges = np.quantile(ce, np.linspace(0, 1, 9)[1:-1]); cc = np.digitize(ce, edges); band = np.array([np.quantile(ck[cc == c], .95) for c in range(8)])
        for i in ev:
            b = band[np.digitize(ENT[wins[i]], edges)]
            for m in KL: cnt[m][i] = (KL[m][wins[i]] > b).sum()
    return cnt
IX = np.random.default_rng(1).integers(0, n, (2000, n)); res = {m: [] for m in XS}
for t in range(N):
    a = np.arange(n) % 2
    if t: a = np.zeros(n, int); a[rng.permutation(n)[:n // 2]] = 1
    c = run(a)
    for m in XS:
        v = c[m][IX].sum(1) / c[BASE][IX].sum(1); res[m].append((c[m].sum() / c[BASE].sum(), *np.percentile(v, [2.5, 97.5])))
print(f"{N} assegnazioni delle finestre alle due meta' di taratura; 'usata' = finestre alterne")
for m in XS:
    r = np.array(res[m]); p = lambda k, q: np.percentile(r[:, k], q)
    print(f"{m[-8:]:8} usata {r[0, 0]:.3f} [{r[0, 1]:.3f},{r[0, 2]:.3f}] | rapporto: mediana {p(0, 50):.3f}, 5-95% {p(0, 5):.3f}-{p(0, 95):.3f} | limite sup.: mediana {p(2, 50):.3f}, "
          f"5-95% {p(2, 5):.3f}-{p(2, 95):.3f} | rifiutata {100 * np.mean((r[:, 2] > 1.2) & (r[:, 1] > 1)):.0f}%  accettata {100 * np.mean(r[:, 2] <= 1.2):.0f}%")
print("tube-splits OK")
