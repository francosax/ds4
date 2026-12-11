#!/bin/bash
# qwen4-head-llama.sh: oracolo esterno per bench/qwen4-chat-head.sh sui testi NUDI (llama-perplexity non riconosce i
# token di controllo): lo stesso prompt con in testa il marcatore DeepSeek scritto (orig), con "system\n" (cc-nudo)
# e la prosa con "system\n" (prosa-nudo). llama.cpp b13004 Vulkan sul suo Q8_0, contesto 512: segna le posizioni
# 256..510 del primo blocco, da confrontare con le stesse posizioni dei dump di ds4 (qwen4-ppl-profile.py).
# Un processo alla volta sotto memwatch. Uscita in bench/qwen4-35b/equiv/llama-head/; "head-llama FINITO" alla fine.
set -u
PRJ=$(cd "$(dirname "$0")/.." && pwd); E=$PRJ/bench/qwen4-35b/equiv; O=$E/llama-head; mkdir -p "$O"
L=$PRJ/llama.cpp/dist/vulkan-b13004/llama-b13004; LM=$PRJ/llama.cpp/models/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf
MW=$PRJ/bench/memwatch.sh
log() { echo "$(date '+%F %T') $*" | tee -a "$O/run.log"; }
pgrep -x 'ds4|ds4-bench|ds4-server|llama-server|llama-perplexity' >/dev/null && { log "un processo con modello e' gia' attivo"; exit 2; }
head -c 10624 "$E/corpus/v3/sec-16k.txt" | iconv -f UTF-8 -t UTF-8 -c > "$O/orig.txt"
cp "$E/fixed/w-head/cc-nudo.txt" "$O/cc-nudo.txt"; cp "$E/fixed/w-head/prosa-nudo.txt" "$O/prosa-nudo.txt"
for t in orig cc-nudo prosa-nudo; do
  "$MW" "$O/$t.log" -- "$L/llama-perplexity" -m "$LM" -f "$O/$t.txt" -c 512 --chunks 1 -ngl 99 -fa on --no-escape \
      --kl-divergence-base "$O/$t.logits" > /dev/null 2>&1
  log "llama $t: rc=$? $(grep -a -o 'Final estimate.*' "$O/$t.log" | tail -1)"
done
log "kernel: $(journalctl -k --since '-30 min' --no-pager 2>/dev/null | grep -ciE 'out of memory|oom-kill|amdgpu.*(error|timeout|reset)')"
log "head-llama FINITO"
