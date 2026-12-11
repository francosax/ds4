#!/bin/bash
# qwen4-tube-corpus.sh: congela il corpus v3 del tubo di accettabilita' (bench/qwen4-tube.py) e scrive il pannello.
# I testi vengono copiati una volta in bench/qwen4-35b/equiv/corpus/v3/NOME.txt (fetta dal byte indicato, tagliata
# su confine UTF-8), cosi' tutti i modelli vedono gli stessi byte anche se i file di origine cambiano.
# Pannello: bench/qwen4-35b/equiv/corpus/v3/panel.txt, righe "nome|file|0|prefisso|N" per PANEL_FILE di
# bench/qwen4-fixed-text.sh. Stampa "tube-corpus OK (n finestre, m posizioni)".
set -u
PRJ=$(cd "$(dirname "$0")/.." && pwd); M=${TEXT:-$PRJ/ds4-wt-main-qwen4}; C=$PRJ/bench/qwen4-35b/equiv/corpus; O=$C/v3; N=${N:-1024}
mkdir -p "$O"; : > "$O/panel.txt"; bad=0; tot=0; n=0
# nome | file | byte da cui partire | token di prefisso
SRC="
c-ds4-a|$M/ds4.c|100000|1024
c-ds4-long16|$M/ds4.c|1000000|16384
c-ds4-long32|$M/ds4.c|2500000|32768
c-server|$M/ds4_server.c|400000|2048
c-agent|$M/ds4_agent.c|200000|512
c-cli|$M/ds4_cli.c|0|4096
cuh-rocm|$M/rocm/ds4_rocm_qwen4.cuh|60000|1024
metal|$M/metal/qwen4.metal|100000|2048
objc-metal|$M/ds4_metal.m|1200000|8192
py-grade|$M/tests/qwen4_agent_qa/grade.py|0|256
py-campaign|$M/tests/qwen4_agent_qa/campaign.py|0|128
sh-download|$M/download_model.sh|0|1024
en-readme|$M/README.md|0|512
en-qa|$M/QA_BEFORE_RELEASES.md|20000|4096
en-qwen4doc|$M/docs/QWEN4_35B.md|0|256
it-prosa-a|$M/speed-bench/promessi_sposi.txt|100000|256
it-prosa-long16|$M/speed-bench/promessi_sposi.txt|400000|16384
it-prosa-long32|$M/speed-bench/promessi_sposi.txt|700000|32768
it-tecnico|$PRJ/setup-strix-halo-progress.md|50000|8192
it-report|$PRJ/setup-strix-halo-report.md|0|1024
zh-wiki|$C/zh.txt|0|1024
fatti-8k|$M/tests/long_context_story_prompt.txt|0|8192
fatti-24k|$M/tests/long_context_story_prompt.txt|0|24576
sec-16k|$M/tests/long_context_security_prompt.txt|0|16384
"
for row in $SRC; do IFS='|' read -r name file off P <<< "$row"
  [ -f "$file" ] || { echo "$name: manca $file"; bad=1; continue; }
  tail -c +$((off+1)) "$file" | head -c $(((P+N)*12+4096)) | iconv -f UTF-8 -t UTF-8 -c > "$O/$name.txt"
  echo "$name|$O/$name.txt|0|$P|$N" >> "$O/panel.txt"; tot=$((tot+N)); n=$((n+1))
done
[ $bad = 0 ] && echo "tube-corpus OK ($n finestre, $tot posizioni)"
