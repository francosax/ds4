#!/bin/bash
# qwen4-tube-real.sh [passi]: il tubo (regola versione 2, bench/qwen4-tube-verdict.py) su CASI REALI, cioe' file
# fatti da ricette vere e non da difetti iniettati. Corpus v3 senza sec-16k, un modello alla volta sotto memwatch.
# I dump dell'11/12 sono stati cancellati: serve di nuovo il riferimento (passo ref0), che viene confrontato con
# l'entropia per posizione rimasta nella cache (bench/qwen4-tube-refcheck.py): se coincide, la KL di ricetta e
# rumore gia' in cache resta valida.
# Passi:
#   build   diagnostica bench/qwen4-ppl-dump.diff sul ramo ribasato ("BUILD-DIAG OK")
#   mxq     quantizza dal BF16 pieno con lo strumento di antirez: --down mxfp4 --dense bf16 (file -MXFP4-Routed-BF16)
#   mxq8q   lo stesso con --dense q8_0 (file -MXFP4-Routed-Q8_0)
#   smoke   una finestra da 64 token con ognuno dei file dei casi: dice quali si caricano ("smoke NOME OK")
#   ref0    BF16 pieno, percorso normale (copia prima i log vecchi in v3-ref0/old-20261210)
#   ours    r-ours = ds4/gguf/Qwen4-35B-A3B-Q4-1207.gguf, la NOSTRA ricetta (bench/qwen4-convert.sh: esperti Q4_K
#           senza imatrix, densi e hyper-connection Q8_0)
#   q8      r-q8   = ds4/gguf/Qwen4-35B-A3B-Q8.gguf, tutto a 8 bit (anche gli esperti)
#   mx      r-mx   = MXFP4-Routed-BF16 (ricetta di antirez con la proiezione down in MXFP4: lui misura 11.6-11.9%
#           di errore sui pesi contro 7.1-7.4% del Q4_K, docs/QWEN4_35B.md)
#   mxq8    r-mxq8 = MXFP4-Routed-Q8_0
#   rmfiles cancella i due file MXFP4 creati qui
#   clean   toglie la diagnostica e ricompila pulito ("CLEAN OK")
# Registro tube/real.log, "tube-real FINITO" alla fine.
set -u
PRJ=$(cd "$(dirname "$0")/.." && pwd); R=$PRJ/ds4-wt-var-rebase; E=$PRJ/bench/qwen4-35b/equiv; T=$E/tube; G=$PRJ/ds4/gguf
export PATH=$PATH:/opt/rocm/bin WT=$R; grep -v '^sec-16k|' "$E/corpus/v3/panel.txt" > "$T/validate-panel.txt"; export PANEL_FILE=$T/validate-panel.txt
FULL=gguf/Qwen4-35B-A3B-1207v-BF16.gguf; MX=Qwen4-35B-A3B-1207v-MXFP4-Routed-BF16.gguf; MXQ8=Qwen4-35B-A3B-1207v-MXFP4-Routed-Q8_0.gguf
L=$PRJ/llama.cpp/dist/vulkan-b13004/llama-b13004; IM=$PRJ/bench/qwen4-35b/1207/importance.gguf
log() { echo "$(date '+%F %T') $*" | tee -a "$T/real.log"; }
run() { tag=$1; model=$2; shift 2; [ -f "$PRJ/ds4/$model" ] || { log "$tag: manca $model, salto"; return 1; }
        log "$tag inizio"; ( cd "$PRJ" && env "$@" bench/qwen4-fixed-text.sh $tag $model > "$T/$tag.out" 2>&1 )
        log "$tag: $(tail -1 "$T/$tag.out")"; grep -q "fixed-text OK ($tag)" "$T/$tag.out"; }
quant() { # file dense
  [ -e "$G/$1" ] && { log "quant $1: esiste gia', salto"; return 0; }
  pgrep -x 'ds4|ds4-bench|ds4-server|llama-server' >/dev/null && { log "quant: un processo con modello e' attivo"; return 1; }
  ( . "$PRJ/bench/qwen4-env-setup.sh" --env > /dev/null && cd "$R" && "$PRJ/bench/memwatch.sh" "$T/quant-$1.log" -- "$QWEN4_PY" gguf-tools/qwen4_35b_quantize.py \
      --input "$G/Qwen4-35B-A3B-1207v-BF16.gguf" --imatrix "$IM" --library "$L/libggml-base.so" --down mxfp4 --dense $2 --threads 16 \
      --output "$G/$1" > /dev/null 2>&1 ) && log "quant $1 fatto $(stat -c %s "$G/$1") byte" || { log "quant $1 FALLITO"; return 1; }; }
for s in "$@"; do case $s in
build) ( cd "$R" && { strings ds4 2>/dev/null | grep -q DS4_PPL_DUMP || { git apply "$PRJ/bench/qwen4-ppl-dump.diff" && make clean >/dev/null 2>&1 && make strix-halo -j32 > "$T/build-diag5.log" 2>&1; }; } )
       ( cd "$R" && strings ds4 | grep -q DS4_PPL_DUMP ) && log "BUILD-DIAG OK (warning $(grep -c 'warning:' "$T/build-diag5.log" 2>/dev/null))" || { log "BUILD-DIAG FALLITO"; exit 1; };;
mxq)   quant $MX bf16;;
mxq8q) quant $MXQ8 q8_0;;
smoke) grep '^py-campaign|' "$PANEL_FILE" | sed 's/|[0-9]*$/|64/' > "$T/smoke-panel.txt"
       for c in ours:gguf/Qwen4-35B-A3B-Q4-1207.gguf q8:gguf/Qwen4-35B-A3B-Q8.gguf mx:gguf/$MX mxq8:gguf/$MXQ8; do
         ( export PANEL_FILE=$T/smoke-panel.txt; run v3-smoke-${c%%:*} ${c#*:} X=1 ) && log "smoke ${c%%:*} OK" || log "smoke ${c%%:*} FALLITO"; done;;
ref0)  [ -d "$E/fixed/v3-ref0/old-20261210" ] || { mkdir -p "$E/fixed/v3-ref0/old-20261210" && cp -p "$E"/fixed/v3-ref0/*.log "$E/fixed/v3-ref0/old-20261210/"; }
       run v3-ref0 $FULL X=1;;
ours)  run v3-r-ours gguf/Qwen4-35B-A3B-Q4-1207.gguf X=1;;
q8)    run v3-r-q8 gguf/Qwen4-35B-A3B-Q8.gguf X=1;;
mx)    run v3-r-mx gguf/$MX X=1;;
mxq8)  run v3-r-mxq8 gguf/$MXQ8 X=1;;
rmfiles) rm -f "$PRJ/ds4/gguf/Qwen4-35B-A3B-1207v-MXFP4-Routed-BF16.gguf" "$PRJ/ds4/gguf/Qwen4-35B-A3B-1207v-MXFP4-Routed-Q8_0.gguf"; log "file MXFP4 cancellati";;
clean) ( cd "$R" && git restore -- ds4_cli.c && make clean >/dev/null 2>&1 && make strix-halo -j32 > "$T/rebuild-clean5.log" 2>&1
         [ "$(strings ds4 | grep -c DS4_PPL_)" = 0 ] && [ -z "$(git status --short)" ] ) && log "CLEAN OK (warning $(grep -c 'warning:' "$T/rebuild-clean5.log"), $(git -C "$R" rev-parse --short HEAD))" || log "CLEAN FALLITO";;
*) log "passo sconosciuto: $s"; exit 2;;
esac; done
log "kernel: $(journalctl -k --since '-400 min' --no-pager 2>/dev/null | grep -ciE 'out of memory|oom-kill|amdgpu.*(error|timeout|reset)')"
log "tube-real FINITO"
