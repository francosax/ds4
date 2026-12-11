#!/usr/bin/env python3
"""qwen4-tube-verdict.py REF BASE --noise R1,R2 [--x X1,X2,...] [--null N1,...] [--expect NOME=VERDETTO,...]

Verdetto del tubo di accettabilita' con una REGOLA FISSATA PRIMA di guardare i dati (11/12/2026), piu' le prove
che servono a dire il tubo validato. Legge i dump di bench/qwen4-fixed-text.sh (una volta: poi usa la cache per
posizione in bench/qwen4-35b/equiv/tube/cache/). Non lancia modelli.

REGOLA (non si tocca dopo aver visto un risultato; cambiarla = nuova versione dichiarata):
  R1 finestra valida: una finestra si ESCLUDE se in una riesecuzione valida del riferimento (--noise) piu' del 5%
     delle sue posizioni esce dal tubo-accettato. Li' il riferimento stesso non e' riproducibile e non giudica.
     Dipende solo da riferimento e BASE, mai dalla variante in prova.
  R2 statistica: rapporto fra le posizioni fuori dal tubo-accettato di X e di BASE (banda = 95o percentile della KL
     di BASE per 8 classi di entropia del riferimento, tarata su meta' delle finestre e applicata all'altra meta'),
     intervallo al 95% ricampionando le finestre (2000 volte, seme fisso).
  R3 verdetto, margine M = 1.20:
       ACCETTATA  se il limite superiore <= 1.20 (non peggiore della BASE oltre il margine);
       RIFIUTATA  se il limite inferiore  > 1.00 e il limite superiore > 1.20;
       INDECISA   altrimenti (serve piu' corpus).
  R4 prova nulla: una riesecuzione valida di BASE (--null, stessi pesi, percorso numerico diverso) deve risultare
     ACCETTATA con l'intervallo che comprende 1; altrimenti il banco non e' valido e nessun verdetto conta.
Per confronto la stessa R3 e' applicata al rapporto delle KL medie ("media").

Prove di robustezza stampate: verdetto togliendo una finestra alla volta; verdetto su due meta' disgiunte del
corpus (200 divisioni a caso, ogni meta' tarata su se stessa). X senza qualche finestra (giri fatti su un pannello
ridotto) si giudica sulle finestre che ha. --expect: verdetti attesi (es. v3-ctrl=RIFIUTATA): se uno non torna esce
con 1. Stampa "tube-verdict OK" solo se la prova nulla (se data) passa e tutti gli --expect tornano.
"""
import sys, os, glob
import numpy as np

V = 248320; M = 1.20; Q = 0.95; MAXBAD = 0.05
argv = sys.argv[1:]
def opt(name, default=''):
    if name in argv:
        i = argv.index(name); v = argv[i + 1]; del argv[i:i + 2]; return v
    return default
here = os.path.dirname(os.path.abspath(__file__))
root = opt('--dir', os.path.join(here, 'qwen4-35b/equiv/fixed')); cdir = os.path.join(here, 'qwen4-35b/equiv/tube/cache')
lst = lambda s: [x for x in s.split(',') if x]
noise = lst(opt('--noise')); XS = lst(opt('--x')); NULL = lst(opt('--null'))
expect = dict(e.split('=') for e in lst(opt('--expect')))
REF, BASE = argv[0], argv[1]
os.makedirs(cdir, exist_ok=True)
rec = np.dtype([('pos', '<i4'), ('tok', '<i4'), ('lp', '<f2', (V,))])
names = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{root}/{REF}/*.bin"))

def cache(model):
    """per finestra: KL(REF||model) per posizione (per REF: entropia). Calcolata una volta dai dump."""
    path = f"{cdir}/{REF}__{model}.npz"
    if os.path.exists(path):
        z = np.load(path); return {k: z[k] for k in z.files}
    d = {}
    for name in names:
        f = f"{root}/{model}/{name}.bin"
        if not os.path.exists(f): continue
        R = np.memmap(f"{root}/{REF}/{name}.bin", dtype=rec, mode='r'); X = np.memmap(f, dtype=rec, mode='r')
        assert len(X) == len(R) and (X['tok'] == R['tok']).all() and (X['pos'] == R['pos']).all(), (model, name)
        lr = R['lp'].astype(np.float32); pr = np.exp(lr)
        if model == REF: d[name] = -(pr * lr).sum(1).astype(np.float64)
        else: d[name] = (pr * (lr - X['lp'].astype(np.float32))).sum(1).astype(np.float64)
        print(f"  cache {model}/{name}", file=sys.stderr)
    np.savez(path, **d); return d

ENTW = cache(REF); KL = {m: cache(m) for m in [BASE] + noise + XS + NULL}
for m in [BASE] + noise: assert set(KL[m]) == set(names), f"{m}: mancano finestre"

def tube(wins):
    """uscite dal tubo-accettato per finestra: {modello: {finestra: bool[n]}} con la taratura a meta' alterne."""
    out = {m: {} for m in KL}
    ent = {w: ENTW[w] for w in wins}
    for fold in (0, 1):
        cal = [w for i, w in enumerate(wins) if i % 2 == fold]; ev = [w for i, w in enumerate(wins) if i % 2 != fold]
        if not cal or not ev: continue
        ce = np.concatenate([ent[w] for w in cal]); ck = np.concatenate([KL[BASE][w] for w in cal])
        edges = np.quantile(ce, np.linspace(0, 1, 9)[1:-1]); cc = np.digitize(ce, edges)
        band = np.array([np.quantile(ck[cc == c], Q) if (cc == c).any() else np.inf for c in range(8)])
        for w in ev:
            b = band[np.digitize(ent[w], edges)]
            for m in KL:
                if w in KL[m]: out[m][w] = KL[m][w] > b
    return out

def ratio_ci(num, den, seed=1):
    """rapporto di somme per finestra e intervallo al 95% ricampionando le finestre."""
    num = np.asarray(num, float); den = np.asarray(den, float); n = len(num); rng = np.random.default_rng(seed)
    ix = rng.integers(0, n, (2000, n)); v = num[ix].sum(1) / np.maximum(den[ix].sum(1), 1e-12)
    lo, hi = np.percentile(v, [2.5, 97.5]); return num.sum() / max(den.sum(), 1e-12), lo, hi
def rule(lo, hi):
    return 'ACCETTATA' if hi <= M else ('RIFIUTATA' if lo > 1.0 else 'INDECISA')
def judge(m, wins, out):
    ws = [w for w in wins if w in KL[m] and w in out[m] and w in out[BASE]]
    t = ratio_ci([out[m][w].sum() for w in ws], [out[BASE][w].sum() for w in ws])
    k = ratio_ci([KL[m][w].sum() for w in ws], [KL[BASE][w].sum() for w in ws])
    return ws, t, k

# R1: finestre valide
out0 = tube(names); excl = []
print(f"Verdetto del tubo: REF={REF} BASE={BASE}; margine {M}, banda {Q:g}, soglia di esclusione {MAXBAD:.0%}")
print("\nR1. Finestre: quota massima di posizioni fuori dal tubo-accettato in una riesecuzione del riferimento")
for w in names:
    worst = max(out0[m][w].mean() for m in noise) if noise else 0.0
    if worst > MAXBAD: excl.append(w)
    if worst > MAXBAD or worst > 0.01: print(f"  {w:18} {100 * worst:6.2f}%{'  ESCLUSA' if worst > MAXBAD else ''}")
wins = [w for w in names if w not in excl]; out = tube(wins)
print(f"  escluse {len(excl)} ({', '.join(excl) or '-'}); restano {len(wins)} finestre, {sum(len(ENTW[w]) for w in wins)} posizioni")
nk = np.mean([np.concatenate([KL[m][w] for w in wins]).mean() for m in noise]) if noise else float('nan')

print("\nR2-R3. Verdetti (rapporto contro BASE, intervallo al 95%)")
print(f"{'modello':16} {'finestre':>8} {'KL/rumore':>9} {'uscite X/BASE':>24} {'TUBO':>10} {'KL media X/BASE':>26} {'MEDIA':>10}")
verd = {}; bad = 0
for m in NULL + XS:
    ws, t, k = judge(m, wins, out); verd[m] = rule(t[1], t[2])
    kn = np.concatenate([KL[m][w] for w in ws]).mean() / nk
    print(f"{m[-16:]:16} {len(ws):8d} {kn:9.1f} {t[0]:10.2f} [{t[1]:5.2f},{t[2]:5.2f}] {verd[m]:>10} {k[0]:12.3f} [{k[1]:5.3f},{k[2]:5.3f}] {rule(k[1], k[2]):>10}"
          + ("   (prova nulla)" if m in NULL else ""))
    if m in NULL and not (verd[m] == 'ACCETTATA' and t[1] <= 1.0 <= t[2]):
        print(f"  R4 FALLITA per {m}: il banco non e' valido"); bad = 1
for m, v in expect.items():
    if verd.get(m) != v: print(f"  ATTESO {m}={v}, ottenuto {verd.get(m)}"); bad = 1

print("\nRobustezza 1: togliendo una finestra alla volta (taratura rifatta): rapporto minimo-massimo e verdetti")
for m in NULL + XS:
    rs = []; vs = {}
    for w in wins:
        sub = [x for x in wins if x != w]; ws, t, _ = judge(m, sub, tube(sub)); rs.append(t[0]); v = rule(t[1], t[2]); vs[v] = vs.get(v, 0) + 1
    print(f"{m[-16:]:16} {min(rs):5.2f}-{max(rs):5.2f}  " + ", ".join(f"{v} {n}" for v, n in sorted(vs.items())))

print("\nRobustezza 2: due meta' disgiunte del corpus, 200 divisioni a caso (400 mezzi corpus): verdetti")
rng = np.random.default_rng(7); cnt = {m: {} for m in NULL + XS}
for _ in range(200):
    p = rng.permutation(len(wins)); h = len(wins) // 2
    for half in (sorted(p[:h]), sorted(p[h:])):
        sub = [wins[i] for i in half]; o = tube(sub)
        for m in NULL + XS:
            ws, t, _ = judge(m, sub, o)
            v = rule(t[1], t[2]) if len(ws) >= 4 else 'troppo poche'; cnt[m][v] = cnt[m].get(v, 0) + 1
for m in NULL + XS: print(f"{m[-16:]:16} " + ", ".join(f"{v} {n}" for v, n in sorted(cnt[m].items())))

if bad: sys.exit(1)
print("\ntube-verdict OK")
