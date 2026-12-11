#!/bin/bash
# qwen4-chat-head.sh: prova 3 di sec-16k col binario diagnostico (bench/qwen4-ppl-dump.diff, che stampa i primi id).
# Stesso corpo (prompt di sistema di Claude Code, poi prosa italiana) segnato per 512 token dopo un prefisso di 32,
# con teste diverse: nessuna, <|im_start|>system, <|im_start|>assistant, <|im_start|>user. Verifica che il token di
# testa sia davvero 248045 (e che senza DS4_PPL_HEAD non lo sia: controllo negativo). BF16 pieno, tag w-head.
# Stampa "chat-head OK" solo se tutti i giri sono riusciti e gli id di testa sono quelli attesi.
set -u
PRJ=$(cd "$(dirname "$0")/.." && pwd); E=$PRJ/bench/qwen4-35b/equiv; W=$E/corpus/win; T=$E/tube; O=$E/fixed/w-head
export WT=$PRJ/ds4-wt-var-rebase PATH=$PATH:/opt/rocm/bin; cd "$PRJ"
IM=248045
body() { tail -n +2 "$W/sec-chat.txt"; }                 # prompt di sistema senza la riga "system"
prose() { head -c 12000 "$WT/speed-bench/promessi_sposi.txt"; }
for r in system assistant user; do { echo $r; body; } > "$W/head-cc-$r.txt"; { echo $r; prose; } > "$W/head-prosa-$r.txt"; done
bad=0; : > "$T/chat-head.txt"
run() { # nome file testa(vuota = nessuna)
  echo "$1|$W/$2|0|32|512" > "$T/chat-head.panel"
  if [ -n "$3" ]; then PANEL_FILE=$T/chat-head.panel DS4_PPL_HEAD="$3" bench/qwen4-fixed-text.sh w-head gguf/Qwen4-35B-A3B-1207v-BF16.gguf
  else PANEL_FILE=$T/chat-head.panel bench/qwen4-fixed-text.sh w-head gguf/Qwen4-35B-A3B-1207v-BF16.gguf; fi > "$T/chat-head.out" 2>&1
  grep -q 'fixed-text OK' "$T/chat-head.out" || { echo "$1: FALLITO $(tr '\n' ';' < "$T/chat-head.out")"; bad=1; return; }
  ids=$(grep -a -o 'ppl first tokens.*' "$O/$1.log" | tail -1); first=$(echo "$ids" | sed 's/.*): *//' | cut -d' ' -f1)
  if [ -n "$3" ]; then [ "$first" = $IM ] || { echo "$1: testa $first, atteso $IM"; bad=1; }
  else [ -n "$first" ] && [ "$first" != $IM ] || { echo "$1: controllo negativo fallito (testa '$first')"; bad=1; }; fi
  echo "$1 | $(grep -a -o 'ppl=[0-9.]*' "$O/$1.log" | tail -1) | $ids" | tee -a "$T/chat-head.txt"
}
run cc-nudo head-cc-system.txt ''
run cc-system head-cc-system.txt '<|im_start|>'
run cc-assistant head-cc-assistant.txt '<|im_start|>'
run cc-user head-cc-user.txt '<|im_start|>'
run prosa-nudo head-prosa-system.txt ''
run prosa-system head-prosa-system.txt '<|im_start|>'
run prosa-assistant head-prosa-assistant.txt '<|im_start|>'
echo "kernel: $(journalctl -k --since '-30 min' --no-pager 2>/dev/null | grep -ciE 'out of memory|oom-kill|amdgpu.*(error|timeout|reset)')" | tee -a "$T/chat-head.txt"
[ $bad = 0 ] && echo "chat-head OK" | tee -a "$T/chat-head.txt"
