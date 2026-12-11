#!/bin/bash
# qwen4-tube-validate.sh [passi]: giri per validare il tubo (bench/qwen4-tube-verdict.py), corpus v3 senza sec-16k
# (esclusa dalla regola R1). Un modello alla volta sotto memwatch. Passi (default tutti):
#   build  diagnostica bench/qwen4-ppl-dump.diff sul ramo ribasato ("BUILD-DIAG OK")
#   base1  PROVA NULLA: ricetta di antirez rieseguita con --prefill-chunk 256 (stessi pesi, altro percorso numerico)
#   var1   la variante rieseguita allo stesso modo
#   c5 c6 c1l cd6  CURVA DI SENSIBILITA': copie della variante coi codici Q8_0 arrotondati (bench/gguf-q8-coarsen.py):
#          c5 = layer 16-19 a 5 bit, c6 = layer 16-19 a 6 bit, c1l = solo layer 16 a 4 bit, cd6 = TUTTI i layer a
#          6 bit (difetto diffuso). Con v3-ctrl (layer 16-19 a 4 bit, gia' fatto) sono cinque difetti graduati.
#          Ogni copia (64 GB) e' cancellata dopo il suo giro.
#   clean  toglie la diagnostica e ricompila pulito ("CLEAN OK")
# Dump in bench/qwen4-35b/equiv/fixed/v3-*, registro tube/validate.log, "tube-validate FINITO" alla fine.
set -u
PRJ=$(cd "$(dirname "$0")/.." && pwd); R=$PRJ/ds4-wt-var-rebase; E=$PRJ/bench/qwen4-35b/equiv; T=$E/tube; G=$PRJ/ds4/gguf
export PATH=$PATH:/opt/rocm/bin WT=$R; grep -v '^sec-16k|' "$E/corpus/v3/panel.txt" > "$T/validate-panel.txt"; export PANEL_FILE=$T/validate-panel.txt
RB=gguf/Qwen4-35B-A3B-1207-Q4_K-Routed-BF16.gguf; RQ=gguf/Qwen4-35B-A3B-1207v-Q4_K-Routed-Q8_0.gguf
log() { echo "$(date '+%F %T') $*" | tee -a "$T/validate.log"; }
run() { tag=$1; model=$2; shift 2; log "$tag inizio"; ( cd "$PRJ" && env "$@" bench/qwen4-fixed-text.sh $tag $model > "$T/$tag.out" 2>&1 )
        log "$tag: $(tail -1 "$T/$tag.out")"; grep -q "fixed-text OK ($tag)" "$T/$tag.out"; }
ctrl() { # tag file regex bit
  [ -e "$2" ] && { log "$1: $2 esiste gia', salto"; return 1; }
  python3 "$PRJ/bench/gguf-q8-coarsen.py" "$G/Qwen4-35B-A3B-1207v-Q4_K-Routed-Q8_0.gguf" "$2" --select "$3" --bits $4 > "$T/$1.coarsen" 2>&1
  log "$1: $(tail -1 "$T/$1.coarsen")"; grep -q 'q8-coarsen OK' "$T/$1.coarsen" || return 1
  run $1 gguf/$(basename "$2") X=1; }
for s in ${*:-build base1 var1 c5 c6 c1l cd6 clean}; do case $s in
build) ( cd "$R" && { strings ds4 2>/dev/null | grep -q DS4_PPL_DUMP || { git apply "$PRJ/bench/qwen4-ppl-dump.diff" && make clean >/dev/null 2>&1 && make strix-halo -j32 > "$T/build-diag4.log" 2>&1; }; } )
       ( cd "$R" && strings ds4 | grep -q DS4_PPL_DUMP ) && log "BUILD-DIAG OK (warning $(grep -c 'warning:' "$T/build-diag4.log" 2>/dev/null))" || { log "BUILD-DIAG FALLITO"; exit 1; };;
base1) run v3-base1 $RB EXTRA="--prefill-chunk 256";;
var1)  run v3-var1 $RQ EXTRA="--prefill-chunk 256";;
c5)    ctrl v3-c5 "$G/Qwen4-35B-A3B-1207v-Q4_K-Routed-Q8_0-c5.gguf" 'blk\.(1[6-9])\.' 5; rm -f "$PRJ/ds4/gguf/Qwen4-35B-A3B-1207v-Q4_K-Routed-Q8_0-c5.gguf";;
c6)    ctrl v3-c6 "$G/Qwen4-35B-A3B-1207v-Q4_K-Routed-Q8_0-c6.gguf" 'blk\.(1[6-9])\.' 6; rm -f "$PRJ/ds4/gguf/Qwen4-35B-A3B-1207v-Q4_K-Routed-Q8_0-c6.gguf";;
c1l)   ctrl v3-c1l "$G/Qwen4-35B-A3B-1207v-Q4_K-Routed-Q8_0-c1l.gguf" 'blk\.16\.' 4; rm -f "$PRJ/ds4/gguf/Qwen4-35B-A3B-1207v-Q4_K-Routed-Q8_0-c1l.gguf";;
cd6)   ctrl v3-cd6 "$G/Qwen4-35B-A3B-1207v-Q4_K-Routed-Q8_0-cd6.gguf" 'blk\.[0-9]+\.' 6; rm -f "$PRJ/ds4/gguf/Qwen4-35B-A3B-1207v-Q4_K-Routed-Q8_0-cd6.gguf";;
clean) ( cd "$R" && git restore -- ds4_cli.c && make clean >/dev/null 2>&1 && make strix-halo -j32 > "$T/rebuild-clean4.log" 2>&1
         [ "$(strings ds4 | grep -c DS4_PPL_)" = 0 ] && [ -z "$(git status --short)" ] ) && log "CLEAN OK (warning $(grep -c 'warning:' "$T/rebuild-clean4.log"), $(git -C "$R" rev-parse --short HEAD))" || log "CLEAN FALLITO";;
esac; done
log "kernel: $(journalctl -k --since '-300 min' --no-pager 2>/dev/null | grep -ciE 'out of memory|oom-kill|amdgpu.*(error|timeout|reset)')"
log "tube-validate FINITO"
