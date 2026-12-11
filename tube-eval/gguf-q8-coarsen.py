#!/usr/bin/env python3
"""gguf-q8-coarsen.py SRC DST --select REGEX [--bits 4] [--dry]

Controprova per il tubo di accettabilita' (bench/qwen4-tube.py): fa una copia DST del GGUF SRC e, nei soli
tensori Q8_0 il cui nome corrisponde a REGEX, arrotonda i codici int8 a 2^(8-bits) livelli (--bits 4 = passo 16:
una quantizzazione piu' grossa nello stesso formato, quindi il file si carica con gli stessi kernel). Il resto
del file e' identico byte per byte. E' un difetto LOCALIZZATO in un gruppo di tensori, iniettato apposta.
--dry: elenca i tensori scelti e non scrive niente. Dopo la scrittura rilegge ogni tensore toccato e verifica
che i codici siano davvero multipli del passo; stampa "q8-coarsen OK (n tensori, m byte)".
"""
import os, re, struct, subprocess, sys
import numpy as np

SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

def read_header(path):
    with open(path, "rb") as f:
        def rd(fmt):
            n = struct.calcsize("<" + fmt); return struct.unpack("<" + fmt, f.read(n))
        def rstr():
            (n,) = rd("Q"); return f.read(n).decode("utf-8", "replace")
        def rval(t):
            if t in SCALARS: return rd(SCALARS[t])[0]
            if t == 8: return rstr()
            if t == 9:
                (et,) = rd("I"); (n,) = rd("Q"); return [rval(et) for _ in range(n)]
            raise SystemExit(f"tipo di metadato {t} non gestito")
        if f.read(4) != b"GGUF": raise SystemExit(f"{path}: non e' un GGUF")
        rd("I"); nt, nkv = rd("QQ"); kv = {}
        for _ in range(nkv):
            k = rstr(); (t,) = rd("I"); kv[k] = rval(t)
        tensors = []
        for _ in range(nt):
            name = rstr(); (nd,) = rd("I"); dims = rd("Q" * nd); (typ,) = rd("I"); (off,) = rd("Q")
            tensors.append((name, dims, typ, off))
        align = kv.get("general.alignment", 32)
        return tensors, (f.tell() + align - 1) // align * align

def main():
    a = sys.argv[1:]
    dry = "--dry" in a; a = [x for x in a if x != "--dry"]
    def opt(n, d):
        if n in a:
            i = a.index(n); v = a[i + 1]; del a[i:i + 2]; return v
        return d
    sel = re.compile(opt("--select", None) or sys.exit("serve --select REGEX")); bits = int(opt("--bits", "4"))
    src, dst = a[0], a[1]; step = 1 << (8 - bits)
    tensors, data = read_header(src)
    chosen = [(n, d, o) for n, d, t, o in tensors if t == 8 and sel.search(n)]
    if not chosen: sys.exit("nessun tensore Q8_0 corrisponde")
    tot = sum(int(np.prod(d)) // 32 * 34 for _, d, _ in chosen)
    for n, d, _ in chosen: print(f"  {n} {list(d)}")
    print(f"{len(chosen)} tensori Q8_0, {tot} byte, passo {step} ({bits} bit)")
    if dry: return
    if os.path.exists(dst): sys.exit(f"{dst} esiste gia': non lo sovrascrivo")
    subprocess.run(["cp", "--reflink=auto", "--", src, dst], check=True)
    mm = np.memmap(dst, dtype=np.uint8, mode="r+")
    for n, d, o in chosen:
        nb = int(np.prod(d)) // 32 * 34
        blk = mm[data + o:data + o + nb].reshape(-1, 34)
        q = blk[:, 2:].view(np.int8).astype(np.int16)
        blk[:, 2:] = np.clip(np.rint(q / step) * step, -127, 127).astype(np.int8).view(np.uint8)
    mm.flush(); del mm
    chk = np.memmap(dst, dtype=np.uint8, mode="r"); ref = np.memmap(src, dtype=np.uint8, mode="r"); changed = 0
    for n, d, o in chosen:      # rilettura: il difetto deve essere davvero nel file
        nb = int(np.prod(d)) // 32 * 34
        blk = np.asarray(chk[data + o:data + o + nb]).reshape(-1, 34); org = np.asarray(ref[data + o:data + o + nb]).reshape(-1, 34)
        q = blk[:, 2:].view(np.int8).astype(np.int16)
        bad = ((q % step != 0) & (np.abs(q) != 127)).sum()
        if bad or not (blk[:, :2] == org[:, :2]).all(): sys.exit(f"{n}: rilettura fallita ({bad} codici non arrotondati)")
        changed += int((blk != org).sum())
    if changed == 0: sys.exit("nessun byte cambiato")
    print(f"q8-coarsen OK ({len(chosen)} tensori, {changed} byte cambiati su {tot})")

main()
