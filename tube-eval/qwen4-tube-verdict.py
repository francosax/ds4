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
     VERSIONE 2 (11/12 ore 17, decisa con Franco dopo l'analisi dei casi al limite, PRIMA del giro v3-m5): la
     divisione delle finestre in due meta' non e' piu' una sola (alterne) ma KSPLIT = 101 divisioni a caso a seme
     fisso; rapporto e limiti dell'intervallo sono la MEDIANA sulle divisioni. Motivo: con una divisione sola il
     rapporto dei casi al limite cambiava di +-0.04 secondo la divisione, piu' della distanza dal margine, e
     l'intervallo non lo contava. "div. concordi" = quota delle divisioni che da sole danno lo stesso verdetto;
     sotto il 90% il verdetto e' marcato "al limite" (annotazione: il verdetto resta quello della mediana).
  R3 verdetto, margine M = 1.20:
       ACCETTATA  se il limite superiore <= 1.20 (non peggiore della BASE oltre il margine);
       RIFIUTATA  se il limite inferiore  > 1.00 e il limite superiore > 1.20;
       INDECISA   altrimenti (serve piu' corpus).
  R4 prova nulla: una riesecuzione valida di BASE (--null, stessi pesi, percorso numerico diverso) deve risultare
     ACCETTATA con l'intervallo che comprende 1; altrimenti il banco non e' valido e nessun verdetto conta.
  R5 (aggiunta l'11/12 alle 13:30, PRIMA dei giri v3-var2 / v3-e5 / v3-l6 / v3-l1; non cambia R1-R4): secondo
     indicatore = rapporto fra le MEDIANE della KL per posizione di X e di BASE, stesso intervallo sulle finestre
     e stessa R3 con lo stesso margine 1.20. "distinguibile" = l'intervallo non comprende 1 (rivelazione, senza
     margine). Dall'11/12 pomeriggio (deciso con Franco dopo la seconda serie: stesso verdetto del tubo in 11 casi
     su 11, nessun difetto visto solo dalla mediana, meno stabile sul caso al limite) la mediana e' SOLO
     INFORMATIVA: il verdetto FINALE e' quello del tubo. La colonna "concordi" dice se i due verdetti coincidono:
     un "NO" segnala un difetto di tipo nuovo (che cambia la forma della distribuzione) e va guardato a mano.
Per confronto la stessa R3 e' applicata al rapporto delle KL medie ("media").

Prove di robustezza stampate: verdetto togliendo una finestra alla volta (25 divisioni di taratura ciascuna);
verdetto del tubo su due meta' disgiunte del corpus (100 divisioni a caso, ogni meta' tarata su se stessa con 9 divisioni). X senza qualche finestra (giri fatti su un pannello
ridotto) si giudica sulle finestre che ha. --expect: verdetti attesi (es. v3-ctrl=RIFIUTATA): se uno non torna esce
con 1. Stampa "tube-verdict OK" solo se la prova nulla (se data) passa e tutti gli --expect tornano.
"""
import sys, os, glob
import numpy as np

V = 248320; M = 1.20; Q = 0.95; MAXBAD = 0.05; KSPLIT = 101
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
if os.path.exists(f"{cdir}/{REF}__{REF}.npz"):      # cache del riferimento presente: i nomi delle finestre vengono da li'
    names = sorted(np.load(f"{cdir}/{REF}__{REF}.npz").files)   # (dump cancellati, o riferimento rieseguito su meno finestre)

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

def splits(n, k, seed=11):
    rng = np.random.default_rng(seed); out = []
    for _ in range(k):
        a = np.zeros(n, int); a[rng.permutation(n)[:n // 2]] = 1; out.append(a)
    return out
def tube(wins, assign):
    """uscite dal tubo-accettato per finestra {modello: {finestra: numero}}: banda tarata sulle finestre di una meta'
    (assign 0/1) e applicata a quelle dell'altra, nei due versi."""
    out = {m: {} for m in KL}
    for fold in (0, 1):
        cal = [w for w, a in zip(wins, assign) if a == fold]; ev = [w for w, a in zip(wins, assign) if a != fold]
        ce = np.concatenate([ENTW[w] for w in cal]); ck = np.concatenate([KL[BASE][w] for w in cal])
        edges = np.quantile(ce, np.linspace(0, 1, 9)[1:-1]); cc = np.digitize(ce, edges)
        band = np.array([np.quantile(ck[cc == c], Q) if (cc == c).any() else np.inf for c in range(8)])
        for w in ev:
            b = band[np.digitize(ENTW[w], edges)]
            for m in KL:
                if w in KL[m]: out[m][w] = int((KL[m][w] > b).sum())
    return out
def tubes(wins, k): return [tube(wins, a) for a in splits(len(wins), k)]

_IX = {}
def boot_ix(n):
    if n not in _IX: _IX[n] = np.random.default_rng(1).integers(0, n, (2000, n))
    return _IX[n]
def ratio_ci(num, den):
    """rapporto di somme per finestra e intervallo al 95% ricampionando le finestre."""
    num = np.asarray(num, float); den = np.asarray(den, float); ix = boot_ix(len(num))
    v = num[ix].sum(1) / np.maximum(den[ix].sum(1), 1e-12)
    lo, hi = np.percentile(v, [2.5, 97.5]); return num.sum() / max(den.sum(), 1e-12), lo, hi
def median_ci(m, ws):
    X = [KL[m][w] for w in ws]; B = [KL[BASE][w] for w in ws]
    f = lambda ix: np.median(np.concatenate([X[i] for i in ix])) / max(np.median(np.concatenate([B[i] for i in ix])), 1e-12)
    v = [f(ix) for ix in boot_ix(len(ws))]; lo, hi = np.percentile(v, [2.5, 97.5]); return f(range(len(ws))), lo, hi
def rule(lo, hi):
    return 'ACCETTATA' if hi <= M else ('RIFIUTATA' if lo > 1.0 else 'INDECISA')
def judge(m, wins, T):
    """T = tubi di piu' divisioni: mediana di rapporto e limiti, e quota di divisioni concordi col verdetto."""
    ws = [w for w in wins if w in KL[m]]
    r = np.array([ratio_ci([o[m][w] for w in ws], [o[BASE][w] for w in ws]) for o in T]); t = np.median(r, 0); v = rule(t[1], t[2])
    return ws, t, v, float(np.mean([rule(a[1], a[2]) == v for a in r]))

# R1: finestre valide (quota media sulle divisioni)
T0 = tubes(names, KSPLIT); excl = []
print(f"Verdetto del tubo (regola versione 2): REF={REF} BASE={BASE}; margine {M}, banda {Q:g}, soglia di esclusione {MAXBAD:.0%}, {KSPLIT} divisioni di taratura")
print("\nR1. Finestre: quota massima di posizioni fuori dal tubo-accettato in una riesecuzione del riferimento")
for w in names:
    worst = max(np.mean([o[m][w] for o in T0]) / len(ENTW[w]) for m in noise) if noise else 0.0
    if worst > MAXBAD: excl.append(w)
    if worst > MAXBAD or worst > 0.01: print(f"  {w:18} {100 * worst:6.2f}%{'  ESCLUSA' if worst > MAXBAD else ''}")
wins = [w for w in names if w not in excl]; T = tubes(wins, KSPLIT)
print(f"  escluse {len(excl)} ({', '.join(excl) or '-'}); restano {len(wins)} finestre, {sum(len(ENTW[w]) for w in wins)} posizioni")
nk = np.mean([np.concatenate([KL[m][w] for w in wins]).mean() for m in noise]) if noise else float('nan')

print("\nR2-R3. Verdetti (rapporto contro BASE, intervallo al 95%; tubo = mediana sulle divisioni di taratura)")
print(f"{'modello':16} {'finestre':>8} {'KL/rumore':>9} {'uscite X/BASE':>26} {'div.concordi':>12} {'TUBO':>22} {'KL media X/BASE':>26} {'MEDIA':>10} {'mediana X/BASE':>26} {'MEDIANA':>10} {'concordi':>8}")
verd = {}; bad = 0
for m in NULL + XS:
    ws, t, v, agree = judge(m, wins, T); verd[m] = v
    k = ratio_ci([KL[m][w].sum() for w in ws], [KL[BASE][w].sum() for w in ws]); kn = np.concatenate([KL[m][w] for w in ws]).mean() / nk
    q = median_ci(m, ws); vm = rule(q[1], q[2]); tag = v + (" (al limite)" if agree < 0.90 else "")
    print(f"{m[-16:]:16} {len(ws):8d} {kn:9.1f} {t[0]:10.3f} [{t[1]:5.3f},{t[2]:5.3f}] {100 * agree:11.0f}% {tag:>22} {k[0]:12.3f} [{k[1]:5.3f},{k[2]:5.3f}] {rule(k[1], k[2]):>10}"
          f" {q[0]:12.3f} [{q[1]:5.3f},{q[2]:5.3f}] {vm:>10} {'si' if v == vm else 'NO':>8}" + ("   (prova nulla)" if m in NULL else ""))
    if m in NULL and not (v == 'ACCETTATA' and t[1] <= 1.0 <= t[2]):
        print(f"  R4 FALLITA per {m}: il banco non e' valido"); bad = 1
for m, v in expect.items():
    if verd.get(m) != v: print(f"  ATTESO {m}={v}, ottenuto {verd.get(m)}"); bad = 1

print("\nRobustezza 1: togliendo una finestra alla volta (25 divisioni di taratura ciascuna): rapporto minimo-massimo e verdetti")
LOO = [([x for x in wins if x != w], None) for w in wins]; LOO = [(sub, tubes(sub, 25)) for sub, _ in LOO]
for m in NULL + XS:
    rs = []; vs = {}
    for sub, Ts in LOO:
        _, t, v, _ = judge(m, sub, Ts); rs.append(t[0]); vs[v] = vs.get(v, 0) + 1
    print(f"{m[-16:]:16} {min(rs):5.3f}-{max(rs):5.3f}  " + ", ".join(f"{v} {n}" for v, n in sorted(vs.items())))

print("\nRobustezza 2: due meta' disgiunte del corpus, 100 divisioni a caso (200 mezzi corpus, 9 divisioni di taratura ciascuno): verdetti")
rng = np.random.default_rng(7); cnt = {m: {} for m in NULL + XS}
for _ in range(100):
    p = rng.permutation(len(wins)); h = len(wins) // 2
    for half in (sorted(p[:h]), sorted(p[h:])):
        sub = [wins[i] for i in half]; Ts = tubes(sub, 9)
        for m in NULL + XS:
            ws, t, v, _ = judge(m, sub, Ts)
            v = v if len(ws) >= 4 else 'troppo poche'; cnt[m][v] = cnt[m].get(v, 0) + 1
for m in NULL + XS: print(f"{m[-16:]:16} " + ", ".join(f"{v} {n}" for v, n in sorted(cnt[m].items())))

if bad: sys.exit(1)
print("\ntube-verdict OK")
