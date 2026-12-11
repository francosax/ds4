#!/bin/bash
# qwen4-fixed-text.sh TAG MODEL: confronto a testo fisso dei pesi (come "Fixed-text comparison of the weights" in
# docs/QWEN4_AGENT_QA.md di upstream): per ogni finestra del pannello il modello riceve lo stesso prefisso di P token
# e segna i 256 token veri successivi. Serve il binario con bench/qwen4-ppl-dump.diff (WT, default
# ds4-wt-main-qwen4; TEXT = albero dei testi, default WT). Scrive bench/qwen4-35b/equiv/fixed/TAG/NOME.{bin,log}: per posizione int32 posizione, int32
# token vero, log-softmax completo in float16. Stampa "fixed-text OK (TAG)" se tutte le finestre hanno 256 posizioni.
# Riassunto e confronto fra modelli: bench/qwen4-fixed-text-summary.py.
set -u
PRJ=$(cd "$(dirname "$0")/.." && pwd); TAG=$1; MODEL=$2; WT=${WT:-$PRJ/ds4-wt-main-qwen4}; N=${N:-256}
E=$PRJ/bench/qwen4-35b/equiv; O=$E/fixed/$TAG; mkdir -p "$O" "$E/corpus"
pgrep -x 'ds4|ds4-bench|ds4-server|llama-server' >/dev/null && { echo "un processo con modello e' gia' attivo"; exit 2; }
M=${TEXT:-$WT}; C=$E/corpus   # TEXT = albero da cui prendere i testi del pannello (per tenerli uguali fra binari)
# nome | file | byte da cui partire | token di prefisso
PANEL="
c-kvstore|$M/ds4_kvstore.c|0|128
c-agent|$M/ds4_agent.c|0|4096
c-server|$M/ds4_server.c|200000|1024
c-rocm-kernel|$M/rocm/ds4_rocm_qwen4.cuh|40000|512
py-quantize|$M/gguf-tools/qwen4_35b_quantize.py|0|512
py-test|$M/tests/test_qwen4_logit_dump.py|0|128
sh-download|$M/download_model.sh|0|512
readme-en|$M/README.md|0|768
docs-en|$M/docs/QWEN4_AGENT_QA.md|0|2048
contributing-en|$M/CONTRIBUTING.md|0|256
it-prosa|$M/speed-bench/promessi_sposi.txt|0|1024
it-prosa-2|$M/speed-bench/promessi_sposi.txt|300000|256
it-tecnico|$PRJ/setup-strix-halo-report.md|0|512
zh-wiki|$C/zh.txt|0|512
storia-fatti|$M/tests/long_context_story_prompt.txt|0|2048
csv-numeri|$PRJ/bench/qwen4-35b/bf16-verify-pr/fix3/sweep.csv|0|128
"
# PANEL_FILE = file con righe "nome|file|byte|prefisso[|N]" al posto del pannello qui sopra (N per finestra);
# EXTRA = opzioni in piu' per ds4 (es. "--prefill-chunk 256"); il contesto e' max(8192, P+N+256).
[ -n "${PANEL_FILE:-}" ] && PANEL=$(grep -v '^#' "$PANEL_FILE")
bad=0; N0=$N
cd "$WT" || exit 2
for row in $PANEL; do IFS='|' read -r name file off P NW <<< "$row"; N=${NW:-$N0}
  CTXW=$((P+N+256)); [ $CTXW -lt 8192 ] && CTXW=8192
  [ -f "$file" ] || { echo "$name: manca $file"; bad=1; continue; }
  # fetta abbondante: abbastanza byte per P+N token anche col testo piu' denso; taglio su confine UTF-8 con iconv -c
  tail -c +$((off+1)) "$file" | head -c $(((P+N)*12+4096)) | iconv -f UTF-8 -t UTF-8 -c > "$O/$name.txt"
  DS4_PPL_PREFIX=$P DS4_PPL_DUMP="$O/$name.bin" "$PRJ/bench/memwatch.sh" "$O/$name.log" -- ./ds4 -m "$MODEL" --ctx $CTXW ${EXTRA:-} \
     --perplexity-file "$O/$name.txt" -n $N > /dev/null 2>&1 || { echo "$name: FALLITO"; bad=1; continue; }
  want=$((N*(8+248320*2))); got=$(stat -c %s "$O/$name.bin" 2>/dev/null || echo 0)
  [ "$got" = "$want" ] || { echo "$name: dump di $got byte, attesi $want"; bad=1; }
  echo "$name P=$P $(grep -a -o 'ppl=[0-9.]*' "$O/$name.log" | tail -1)"
done
[ $bad = 0 ] && echo "fixed-text OK ($TAG)"
