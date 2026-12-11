#!/bin/bash
# Uso: memwatch.sh LOG -- comando...  Esegue il comando nel suo process group e lo
# termina se la memoria utilizzabile (MemAvailable - CmaFree) scende sotto 3 GiB.
LOG=$1; shift; [ "$1" = "--" ] && shift
usable() { awk '/^MemAvailable:/{a=$2} /^CmaFree:/{c=$2} END{u=a-c; if(u<0)u=0; print int(u/1024)}' /proc/meminfo; }
# Il comando scrive in append: con ">" ogni sua scrittura successiva cancellerebbe le righe che memwatch aggiunge
# in coda (WATCHDOG, interrotto), perche' il suo offset non tiene conto di quelle righe.
: >"$LOG"; setsid "$@" >>"$LOG" 2>&1 &
PID=$!; MIN=$(usable); KILLED=0
# Ctrl-C / TERM su memwatch fermano anche il comando (che con setsid non riceverebbe il segnale).
trap 'echo "memwatch: interrotto, stop del comando" >>"$LOG"; kill -TERM -$PID 2>/dev/null' INT TERM
while kill -0 $PID 2>/dev/null; do
    U=$(usable); [ "$U" -lt "$MIN" ] && MIN=$U
    if [ "$U" -lt 3072 ]; then echo "WATCHDOG: usable ${U} MiB < 3 GiB, stop" >>"$LOG"; kill -TERM -$PID; sleep 5; kill -KILL -$PID 2>/dev/null; KILLED=1; break; fi
    sleep 1
done
wait $PID; RC=$?
echo "memwatch: exit=$RC killed=$KILLED min_usable=${MIN} MiB" | tee -a "$LOG"
# esce col codice del comando (prima usciva con quello di tee, sempre 0: gli "rc=$?" dei chiamanti erano falsi)
exit $RC
