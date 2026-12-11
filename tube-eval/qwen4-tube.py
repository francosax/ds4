#!/usr/bin/env python3
"""qwen4-tube.py REF BASE X [X...] [--noise R1,R2] [--dir DIR] [--q 0.95] [--exclude FINESTRA,...]

Tubo di accettabilita' a testo fisso (idea dei banchi software-in-the-loop). REF = riferimento (BF16 pieno),
BASE = variante gia' accettata (ricetta di antirez), X = varianti in prova (anche una controprova rovinata
apposta). --noise = altre esecuzioni VALIDE del riferimento (stessi pesi, percorso numerico diverso): danno il
rumore. Dati: i dump di bench/qwen4-fixed-text.sh (per posizione: token vero e log-softmax completo).

Segnali per posizione, sempre contro REF: d = logprob del token vero (X - REF) e KL(REF||X).
Due tubi, per classe di incertezza del riferimento (entropia di REF, 8 classi a pari numero di posizioni):
  tubo-rumore   = quantile q di KL delle esecuzioni di rumore (quanto escono i modelli dal solo rumore);
  tubo-accettato = quantile q di KL di BASE (la perdita gia' accettata), tarato su meta' delle finestre e
                   applicato all'altra meta' (due giri a finestre alterne).
Stampa: rumore e rapporto segnale/rumore, quota di posizioni fuori dai due tubi con intervallo al 95%
(ricampionando le finestre), rapporto contro BASE sia delle uscite sia della KL media (tubo contro media),
uscite consecutive, scambi del token piu' probabile per margine di REF, righe per lunghezza del prefisso e per
finestra. --exclude toglie finestre per nome (es. una dove il riferimento stesso non e' affidabile); un nome
che non esiste e' un errore. Non lancia modelli. Stampa "qwen4-tube OK" alla fine.
"""
import sys, os, glob
import numpy as np

V = 248320
argv = sys.argv[1:]
def opt(name, default):
    if name in argv:
        i = argv.index(name); v = argv[i + 1]; del argv[i:i + 2]; return v
    return default
root = opt('--dir', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'qwen4-35b/equiv/fixed'))
Q = float(opt('--q', '0.95'))
noise = [x for x in opt('--noise', '').split(',') if x]
excl = [x for x in opt('--exclude', '').split(',') if x]
REF, BASE = argv[0], argv[1]; XS = argv[2:]
models = [BASE] + XS + noise
rec = np.dtype([('pos', '<i4'), ('tok', '<i4'), ('lp', '<f2', (V,))])
names = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{root}/{REF}/*.bin"))
rng = np.random.default_rng(1)
for x in excl: assert x in names, f'--exclude: finestra sconosciuta {x}'
names = [x for x in names if x not in excl]
if excl: print('finestre escluse: ' + ', '.join(excl))

rows = []; prefix = []
for w, name in enumerate(names):
    R = np.memmap(f"{root}/{REF}/{name}.bin", dtype=rec, mode='r')
    tok = np.asarray(R['tok']); n = len(tok); i = np.arange(n); prefix.append(int(R['pos'][0]))
    lr = R['lp'].astype(np.float32); pr = np.exp(lr)
    ent = -(pr * lr).sum(1).astype(np.float64)
    top2 = np.partition(lr, V - 2, axis=1)[:, V - 2:]
    margin = (top2.max(1) - top2.min(1)).astype(np.float64); ar = lr.argmax(1)
    cols = [np.full(n, w), ent, margin]
    for m in models:
        X = np.memmap(f"{root}/{m}/{name}.bin", dtype=rec, mode='r')
        assert len(X) == n and (X['tok'] == tok).all(), (m, name)
        lx = X['lp'].astype(np.float32)
        cols += [(lx[i, tok] - lr[i, tok]).astype(np.float64), (pr * (lr - lx)).sum(1).astype(np.float64),
                 (lx.argmax(1) != ar).astype(np.float64)]
        del lx
    rows.append(np.stack(cols, 1)); del lr, pr
    print(f"letta {name} ({n} posizioni, prefisso {prefix[-1]})", file=sys.stderr)
A = np.concatenate(rows); W = A[:, 0].astype(int); ENT = A[:, 1]; MARG = A[:, 2]
MI = {m: k for k, m in enumerate(models)}
def col(m, k): return A[:, 3 + 3 * MI[m] + k]        # k: 0 d, 1 kl, 2 scambio
NW = len(names); N = len(A); PFX = np.array(prefix)[W]
widx = [np.flatnonzero(W == w) for w in range(NW)]

def boot(f):
    v = [f(np.concatenate([widx[w] for w in rng.integers(0, NW, NW)])) for _ in range(2000)]
    return np.percentile(v, [2.5, 97.5])
def runs(b):
    best = n3 = 0
    for ix in widx:
        cur = 0
        for v in b[ix]:
            cur = cur + 1 if v else 0; best = max(best, cur); n3 += (cur == 3)
    return best, n3
short = lambda m: m[-14:]

print(f"Tubo a testo fisso: REF={REF} BASE={BASE}; {N} posizioni, {NW} finestre; quantile della banda {Q:g}")

# 1. rumore e rapporto segnale/rumore
if noise:
    nk = np.mean([col(m, 1) for m in noise], 0)
    print("\n1. Rumore (esecuzioni valide del riferimento) e rapporto segnale/rumore sulla KL")
    print(f"{'modello':16} {'KL media':>10} {'KL mediana':>11} {'KL 95o':>9} {'stesso token':>13} {'KL/rumore':>10}")
    for m in noise + [BASE] + XS:
        k = col(m, 1)
        print(f"{short(m):16} {k.mean():10.5f} {np.median(k):11.6f} {np.quantile(k, .95):9.5f} {100 * (1 - col(m, 2).mean()):12.2f}% {k.mean() / nk.mean():10.1f}")

# 2. tubi
cls_all = np.digitize(ENT, np.quantile(ENT, np.linspace(0, 1, 9)[1:-1]))
out_n = {}
if noise:
    for m in models:
        o = np.zeros(N, bool)
        for c in range(8):
            s = cls_all == c; band = np.quantile(np.concatenate([col(x, 1)[s] for x in noise]), Q)
            o[s] = col(m, 1)[s] > band
        out_n[m] = o
out = {m: np.zeros(N, bool) for m in models}
for fold in (0, 1):
    cal = (W % 2 == fold); ev = ~cal
    cls = np.digitize(ENT, np.quantile(ENT[cal], np.linspace(0, 1, 9)[1:-1]))
    for c in range(8):
        band = np.quantile(col(BASE, 1)[cal & (cls == c)], Q); e = ev & (cls == c)
        for m in models: out[m][e] = col(m, 1)[e] > band

print("\n2. Posizioni fuori dal tubo")
print(f"{'modello':16} {'fuori tubo-rumore':>18} {'fuori tubo-accettato':>30} {'max consec.':>11} {'serie>=3':>8}")
for m in [BASE] + XS + noise:
    a, b = boot(lambda ix: out[m][ix].mean()); mx, n3 = runs(out[m])
    on = f"{100 * out_n[m].mean():17.2f}%" if noise else f"{'-':>18}"
    print(f"{short(m):16} {on} {100 * out[m].mean():13.2f}% [{100 * a:5.2f},{100 * b:5.2f}] {mx:11d} {n3:8d}")

print("\n3. Decisione: X contro BASE, sul tubo e sulla media (intervalli al 95%; distinguibile se non comprende 1)")
print(f"{'X':16} {'uscite X/BASE':>26} {'KL media X/BASE':>26} {'solo X':>7} {'solo BASE':>9}")
for m in XS:
    r = out[m].mean() / out[BASE].mean(); a, b = boot(lambda ix: out[m][ix].mean() / max(out[BASE][ix].mean(), 1e-12))
    k = col(m, 1).mean() / col(BASE, 1).mean(); c, d = boot(lambda ix: col(m, 1)[ix].mean() / col(BASE, 1)[ix].mean())
    print(f"{short(m):16} {r:10.2f} [{a:5.2f},{b:5.2f}] {k:12.3f} [{c:5.3f},{d:5.3f}] {int((out[m] & ~out[BASE]).sum()):7d} {int((out[BASE] & ~out[m]).sum()):9d}")

print("\n4. Scambi del token piu' probabile rispetto a REF, per margine di REF fra primo e secondo (nat)")
print(f"{'margine REF':>12} {'posizioni':>10} " + " ".join(f"{short(m):>15}" for m in [BASE] + XS + noise))
for lo, hi in ((0, 0.5), (0.5, 1), (1, 2), (2, 4), (4, 99)):
    s = (MARG >= lo) & (MARG < hi)
    print(f"{f'{lo:g}-{hi:g}':>12} {int(s.sum()):10d} " + " ".join(f"{int(col(m, 2)[s].sum()):15d}" for m in [BASE] + XS + noise))

print("\n5. Per lunghezza del prefisso: KL media e quota fuori dal tubo-accettato")
print(f"{'prefisso':>14} {'posizioni':>10} " + " ".join(f"{short(m):>22}" for m in [BASE] + XS + noise))
for lo, hi in ((0, 1025), (1025, 8193), (8193, 10 ** 9)):
    s = (PFX >= lo) & (PFX < hi)
    if s.any():
        print(f"{f'{lo}-{min(hi - 1, PFX.max())}':>14} {int(s.sum()):10d} " + " ".join(f"{col(m, 1)[s].mean():11.4f} {100 * out[m][s].mean():9.2f}%" for m in [BASE] + XS + noise))

print("\n6. Per finestra: KL media / posizioni fuori dal tubo-accettato")
print(f"{'finestra':18} {'prefisso':>8} " + " ".join(f"{short(m):>20}" for m in [BASE] + XS + noise))
for w, name in enumerate(names):
    ix = widx[w]
    print(f"{name:18} {prefix[w]:8d} " + " ".join(f"{col(m, 1)[ix].mean():12.4f} {int(out[m][ix].sum()):7d}" for m in [BASE] + XS + noise))
print("\nqwen4-tube OK")
