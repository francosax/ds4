#!/usr/bin/env python3
"""qwen4-tube-border.py REF BASE X [X...] [--exclude FINESTRA,...]

Analisi dei casi al limite del tubo: DOVE stanno le uscite in piu' di X rispetto a BASE. Per ogni X: eccesso
(uscite X - uscite BASE) per finestra con la quota del totale, per classe di entropia del riferimento, per
lunghezza del prefisso, per quarto della finestra (posizione dentro i 1024 token); concentrazione (quante finestre
fanno meta' dell'eccesso); rapporto e intervallo togliendo le finestre una alla volta (quali spostano di piu');
sovrapposizione fra le posizioni uscite dei diversi X. Stessa taratura del tubo di qwen4-tube-verdict.py (cache per
posizione). Non lancia modelli. Stampa "tube-border OK".
"""
import sys, os
import numpy as np
argv = sys.argv[1:]; excl = []
if '--exclude' in argv: i = argv.index('--exclude'); excl = argv[i + 1].split(','); del argv[i:i + 2]
REF, BASE, XS = argv[0], argv[1], argv[2:]; Q = 0.95; M = 1.20
cdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'qwen4-35b/equiv/tube/cache')
load = lambda m: dict(np.load(f"{cdir}/{REF}__{m}.npz"))
ENT = load(REF); KL = {m: load(m) for m in [BASE] + XS}; wins = [w for w in sorted(ENT) if w not in excl]
panel = os.path.join(os.path.dirname(cdir), '..', 'corpus/v3/panel.txt')
PFX = {l.split('|')[0]: int(l.split('|')[3]) for l in open(panel) if '|' in l}

def tube(ws):
    out = {m: {} for m in KL}; cls = {}
    for fold in (0, 1):
        cal = [w for i, w in enumerate(ws) if i % 2 == fold]; ev = [w for i, w in enumerate(ws) if i % 2 != fold]
        ce = np.concatenate([ENT[w] for w in cal]); ck = np.concatenate([KL[BASE][w] for w in cal])
        edges = np.quantile(ce, np.linspace(0, 1, 9)[1:-1]); cc = np.digitize(ce, edges)
        band = np.array([np.quantile(ck[cc == c], Q) for c in range(8)])
        for w in ev:
            cls[w] = np.digitize(ENT[w], edges)
            for m in KL: out[m][w] = KL[m][w] > band[cls[w]]
    return out, cls
def ci(num, den):
    num = np.asarray(num, float); den = np.asarray(den, float); n = len(num); ix = np.random.default_rng(1).integers(0, n, (2000, n))
    v = num[ix].sum(1) / np.maximum(den[ix].sum(1), 1e-12); return num.sum() / den.sum(), *np.percentile(v, [2.5, 97.5])
out, cls = tube(wins); nb = np.array([out[BASE][w].sum() for w in wins])
print(f"REF={REF} BASE={BASE}; {len(wins)} finestre; uscite di BASE {nb.sum()}")
for m in XS:
    nx = np.array([out[m][w].sum() for w in wins]); ex = nx - nb; r, lo, hi = ci(nx, nb)
    print(f"\n===== {m}: uscite {nx.sum()} contro {nb.sum()}, rapporto {r:.3f} [{lo:.3f},{hi:.3f}], eccesso {ex.sum()}")
    o = np.argsort(-ex); cum = np.cumsum(ex[o]); half = int(np.searchsorted(cum, ex.sum() / 2)) + 1
    print(f"concentrazione: {half} finestre su {len(wins)} fanno meta' dell'eccesso; finestre con eccesso negativo {int((ex < 0).sum())}")
    print(f"{'finestra':18} {'prefisso':>8} {'BASE':>5} {'X':>5} {'eccesso':>7} {'quota':>6} {'X/BASE':>7} {'KL X/BASE':>9}   senza questa finestra")
    for i in o:
        w = wins[i]; sub = [x for x in wins if x != w]; os_, _ = tube(sub)
        r2, l2, h2 = ci([os_[m][x].sum() for x in sub], [os_[BASE][x].sum() for x in sub])
        print(f"{w:18} {PFX.get(w, -1):8d} {nb[i]:5d} {nx[i]:5d} {ex[i]:7d} {100 * ex[i] / ex.sum():5.0f}% {nx[i] / max(nb[i], 1):7.2f} {KL[m][w].mean() / KL[BASE][w].mean():9.3f}   {r2:.3f} [{l2:.3f},{h2:.3f}] {'ACC' if h2 <= M else 'RIF'}")
    C = np.concatenate([cls[w] for w in wins]); OX = np.concatenate([out[m][w] for w in wins]); OB = np.concatenate([out[BASE][w] for w in wins])
    KX = np.concatenate([KL[m][w] for w in wins]); KB = np.concatenate([KL[BASE][w] for w in wins]); E = np.concatenate([ENT[w] for w in wins])
    print("per classe di entropia del riferimento (0 = piu' sicuro):")
    for c in range(8):
        s = C == c; print(f"  classe {c} entropia {E[s].mean():6.3f}: uscite BASE {int(OB[s].sum()):4d}  X {int(OX[s].sum()):4d}  rapporto {OX[s].sum() / max(OB[s].sum(), 1):5.2f}  KL media X/BASE {KX[s].mean() / KB[s].mean():5.3f}  mediana X/BASE {np.median(KX[s]) / max(np.median(KB[s]), 1e-12):5.3f}")
    P = np.concatenate([np.full(len(ENT[w]), PFX.get(w, -1)) for w in wins]); print("per lunghezza del prefisso:")
    for a, b in ((0, 1025), (1025, 8193), (8193, 10 ** 9)):
        s = (P >= a) & (P < b); print(f"  {a:5d}-{min(b - 1, P.max()):5d}: uscite BASE {int(OB[s].sum()):4d}  X {int(OX[s].sum()):4d}  rapporto {OX[s].sum() / max(OB[s].sum(), 1):5.2f}  KL media X/BASE {KX[s].mean() / KB[s].mean():5.3f}")
    I = np.concatenate([np.arange(len(ENT[w])) * 4 // len(ENT[w]) for w in wins]); print("per quarto della finestra: " + "  ".join(f"{q + 1}: {OX[I == q].sum() / max(OB[I == q].sum(), 1):4.2f}" for q in range(4)))
    only = OX & ~OB; print(f"posizioni uscite solo in X {int(only.sum())}, solo in BASE {int((OB & ~OX).sum())}, in entrambe {int((OX & OB).sum())}; "
          f"KL di X nelle 'solo X': mediana {np.median(KX[only]):.3f}, di BASE nelle stesse {np.median(KB[only]):.3f}; quota entro il 25% sopra la banda: {100 * np.mean(KX[only] < 1.25 * KB[only] + 1e-9):.0f}%")
if len(XS) > 1:
    print("\nSovrapposizione delle posizioni uscite solo in X (Jaccard) fra i casi:")
    S = {m: np.concatenate([out[m][w] & ~out[BASE][w] for w in wins]) for m in XS}
    for a in XS: print(f"  {a[-8:]:8} " + " ".join(f"{(S[a] & S[b]).sum() / max((S[a] | S[b]).sum(), 1):5.2f}" for b in XS))
    EX = {m: np.array([out[m][w].sum() for w in wins]) - nb for m in XS}
    print("Correlazione fra finestre dell'eccesso:"); 
    for a in XS: print(f"  {a[-8:]:8} " + " ".join(f"{np.corrcoef(EX[a], EX[b])[0, 1]:5.2f}" for b in XS))
print("\ntube-border OK")
