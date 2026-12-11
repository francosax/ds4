#!/bin/bash
# qwen4-tube-run.sh [passi]: giri a testo fisso per il tubo di accettabilita' (bench/qwen4-tube.py) sul corpus v3
# (bench/qwen4-tube-corpus.sh). Un modello alla volta, sotto memwatch (lo fa qwen4-fixed-text.sh).
# Passi (default tutti, in quest'ordine): build smoke var base ref0 ref1 ref2 [ctrl]
#   build = diagnostica bench/qwen4-ppl-dump.diff sul ramo ribasato + compilazione (stampa "BUILD-DIAG OK")
#   smoke = una finestra corta con le opzioni dei giri di rumore: se fallisce, ref1/ref2 non partono
#   var/base = variante Q8_0 e ricetta di antirez; ref0 = BF16 pieno; ref1/ref2 = lo stesso BF16 pieno con il
#   prefisso elaborato a blocchi diversi (256; 128 + DS4_QWEN4_NO_ATTN_MM): esecuzioni valide diverse = rumore
#   ctrl = file di controllo CTRL (variante rovinata apposta), solo se esiste
# Dump in bench/qwen4-35b/equiv/fixed/v3-*, registro in bench/qwen4-35b/equiv/tube/run.log.
set -u
PRJ=$(cd "$(dirname "$0")/.." && pwd); R=$PRJ/ds4-wt-var-rebase; E=$PRJ/bench/qwen4-35b/equiv; T=$E/tube; G=gguf
mkdir -p "$T"; export PATH=$PATH:/opt/rocm/bin WT=$R PANEL_FILE=${PANEL_FILE:-$E/corpus/v3/panel.txt}
FULL=$G/Qwen4-35B-A3B-1207v-BF16.gguf; RB=$G/Qwen4-35B-A3B-1207-Q4_K-Routed-BF16.gguf; RQ=$G/Qwen4-35B-A3B-1207v-Q4_K-Routed-Q8_0.gguf
CTRL=${CTRL:-$G/Qwen4-35B-A3B-1207v-Q4_K-Routed-Q8_0-ctrl.gguf}
log() { echo "$(date '+%F %T') $*" | tee -a "$T/run.log"; }
run() { tag=$1; model=$2; shift 2; log "$tag inizio"; ( cd "$PRJ" && env "$@" bench/qwen4-fixed-text.sh $tag $model > "$T/$tag.out" 2>&1 )
        log "$tag: $(tail -1 "$T/$tag.out")"; grep -q "fixed-text OK ($tag)" "$T/$tag.out"; }
noise_ok=1
for s in ${*:-build smoke var base ref0 ref1 ref2 ctrl}; do case $s in
build) ( cd "$R" && { strings ds4 2>/dev/null | grep -q DS4_PPL_DUMP || { git apply "$PRJ/bench/qwen4-ppl-dump.diff" && make clean >/dev/null 2>&1 && make strix-halo -j32 > "$T/build-diag.log" 2>&1; }; } )
       ( cd "$R" && strings ds4 | grep -q DS4_PPL_DUMP ) && log "BUILD-DIAG OK (warning $(grep -c 'warning:' "$T/build-diag.log" 2>/dev/null))" || { log "BUILD-DIAG FALLITO"; exit 1; };;
smoke) grep '^py-campaign|' "$PANEL_FILE" | sed 's/|[0-9]*$/|64/' > "$T/smoke-panel.txt"
       ( export PANEL_FILE=$T/smoke-panel.txt; run v3-smoke1 $RQ EXTRA="--prefill-chunk 256" && run v3-smoke2 $RQ EXTRA="--prefill-chunk 128" DS4_QWEN4_NO_ATTN_MM=1 ) || { noise_ok=0; log "smoke FALLITO: ref1/ref2 saltati"; };;
var)   run v3-var $RQ X=1 || { log "var FALLITO: mi fermo (pannello da correggere)"; exit 1; };;
base)  run v3-base $RB X=1;;
ref0)  run v3-ref0 $FULL X=1;;
ref1)  [ $noise_ok = 1 ] && run v3-ref1 $FULL EXTRA="--prefill-chunk 256";;
ref2)  [ $noise_ok = 1 ] && run v3-ref2 $FULL EXTRA="--prefill-chunk 128" DS4_QWEN4_NO_ATTN_MM=1;;
ctrl)  [ -f "$PRJ/ds4/$CTRL" ] && run v3-ctrl $CTRL X=1 || log "ctrl: file $CTRL assente, saltato";;
esac; done
log "kernel: $(journalctl -k --since '-600 min' --no-pager 2>/dev/null | grep -ciE 'out of memory|oom-kill|amdgpu.*(error|timeout|reset)')"
log "tube-run FINITO"
