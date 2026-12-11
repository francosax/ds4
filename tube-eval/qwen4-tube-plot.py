#!/usr/bin/env python3
"""qwen4-tube-plot.py [OUT.png]: distribuzione della KL per posizione (scala logaritmica) dalla cache di
bench/qwen4-tube-verdict.py: rumore del riferimento, ricetta accettata, variante, difetto iniettato. Tre riquadri
con lo stesso asse, la ricetta in tutti come termine di paragone. Senza sec-16k. Non lancia modelli."""
import sys, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
here = os.path.dirname(os.path.abspath(__file__)); T = os.path.join(here, "qwen4-35b/equiv/tube")
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(T, "kl-distribuzioni.png")
def kl(m):
    z = np.load(f"{T}/cache/v3-ref0__{m}.npz"); return np.concatenate([z[w] for w in sorted(z.files) if w != "sec-16k"])
C = {"ricetta": "#257de0", "variante": "#f47230", "rumore": "#00b894", "difetto": "#f2a600"}; INK = "#191919"; SUB = "#666666"
edges = np.arange(-7, 0.76, 0.25)
def hist(k): h, _ = np.histogram(np.log10(np.clip(k, 1e-7, 10 ** 0.74)), edges); return 100 * h / len(k)
B = kl("v3-base")
panels = [("Rumore: il riferimento rieseguito", "rumore", kl("v3-ref1"), "rumore"),
          ("Variante coi densi Q8_0", "variante", kl("v3-var"), "variante"),
          ("Difetto iniettato: layer 16-19 a 4 bit", "difetto", kl("v3-ctrl"), "difetto")]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
fig, axs = plt.subplots(3, 1, figsize=(9, 9.5), sharex=True)
for ax, (title, key, K, lab) in zip(axs, panels):
    for name, k in (("ricetta", B), (key, K)):
        ax.stairs(hist(k), edges, color=C[name], linewidth=2, label=f"{name if name != 'ricetta' else 'ricetta di antirez'}: mediana {np.median(k):.2g}, media {k.mean():.2g}")
        ax.axvline(np.log10(np.median(k)), color=C[name], linewidth=1, linestyle=(0, (4, 3)))
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold")
    ax.legend(frameon=False, loc="upper right", labelcolor=INK, fontsize=10)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb"); ax.tick_params(colors=SUB, length=0)
    ax.set_ylabel("% delle posizioni", color=SUB)
axs[0].annotate("qui anche tutte le posizioni\ncon KL sotto 1e-7", xy=(-6.87, 29), xytext=(-6.3, 22), color=SUB, fontsize=9,
                arrowprops=dict(arrowstyle="-", color="#bbbbbb"))
axs[0].set_ylim(0, 33); axs[1].set_ylim(0, 13); axs[2].set_ylim(0, 13)
ticks = np.arange(-7, 1); axs[-1].set_xticks(ticks); axs[-1].set_xticklabels(["≤1e-7"] + [f"1e{t}" if t < -2 else f"{10.0 ** t:g}" for t in ticks[1:]])
axs[-1].set_xlabel("KL per posizione contro il BF16 pieno (nat, scala logaritmica); linea tratteggiata = mediana", color=SUB)
fig.suptitle("Distribuzione della KL per posizione, 23 finestre, 23552 posizioni", x=0.07, ha="left", color=INK, fontsize=14, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(out, dpi=130, facecolor="white"); print("tube-plot OK", out)

# Seconda figura: prova nulla e difetti graduati, come DIFFERENZA dalla ricetta per scalino (punti percentuali):
# gli istogrammi sovrapposti dei difetti piccoli non si distinguono a occhio, lo spostamento di massa si'.
out2 = out[:-4] + "-difetti.png"
rows = [("Prova nulla: ricetta rieseguita", "v3-base1", "ricetta"), ("Layer 16-19 a 6 bit (KL media +5%)", "v3-c6", "difetto"),
        ("Solo layer 16 a 4 bit (+13%)", "v3-c1l", "difetto"), ("Layer 16-19 a 5 bit (+19%)", "v3-c5", "difetto"),
        ("Tutti i layer a 6 bit (+36%)", "v3-cd6", "difetto"), ("Layer 16-19 a 4 bit (+73%)", "v3-ctrl", "difetto")]
fig, axs = plt.subplots(len(rows), 1, figsize=(9, 12), sharex=True, sharey=True); hb = hist(B); ctr = edges[:-1] + 0.125
for ax, (title, m, key) in zip(axs, rows):
    k = kl(m); d = hist(k) - hb
    ax.bar(ctr, d, width=0.21, color=C[key]); ax.axhline(0, color="#bbbbbb", linewidth=1)
    ax.set_title(f"{title}: mediana {np.median(k):.2g} contro {np.median(B):.2g}", loc="left", color=INK, fontsize=11, fontweight="bold")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8); ax.set_axisbelow(True)
    for s in ("top", "right", "left", "bottom"): ax.spines[s].set_visible(False)
    ax.tick_params(colors=SUB, length=0); ax.set_ylabel("punti %", color=SUB)
axs[-1].set_xticks(ticks); axs[-1].set_xticklabels(["≤1e-7"] + [f"1e{t}" if t < -2 else f"{10.0 ** t:g}" for t in ticks[1:]])
axs[-1].set_xlabel("KL per posizione contro il BF16 pieno (nat, scala logaritmica)", color=SUB)
fig.suptitle("Posizioni in piu' o in meno della ricetta di antirez, per scalino di KL", x=0.07, ha="left", color=INK, fontsize=14, fontweight="bold")
fig.text(0.07, 0.955, "Sopra lo zero: il caso ha piu' posizioni della ricetta a quella KL; sotto: ne ha meno. 23552 posizioni.", color=SUB, fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(out2, dpi=130, facecolor="white"); print("tube-plot OK", out2)
