#!/bin/sh
# Wait for a quiet machine, take the cross-process benchmark lock, run a command, always release.
#   run_locked.sh <command...>
# Load gate: 1-minute load average must be <= 6 (up to 10 tries, 30 s apart).
# Lock: `mkdir /tmp/cadence-bench.lock`, retried every 5 s; removed on exit (also on failure/signal).
LOCK=/tmp/cadence-bench.lock
for i in 1 2 3 4 5 6 7 8 9 10; do
  LA=$(sysctl -n vm.loadavg | tr -d '{}' | awk '{print $1}')
  echo "loadavg(1m)=$LA try=$i" >&2
  if awk "BEGIN{exit !($LA <= 6)}"; then break; fi
  [ "$i" = 10 ] && echo "load stayed above 6 after 10 tries; running anyway" >&2 || sleep 30
done
HAVE=0
cleanup() { [ "$HAVE" = 1 ] && rmdir "$LOCK" 2>/dev/null; }
trap cleanup EXIT INT TERM
n=0
until mkdir "$LOCK" 2>/dev/null; do
  n=$((n+1)); [ "$n" -gt "${LOCK_TRIES:-240}" ] && { echo "lock not obtained after ${LOCK_TRIES:-240} tries of 5 s" >&2; exit 75; }
  sleep 5
done
HAVE=1
echo "lock taken; vm.loadavg=$(sysctl -n vm.loadavg)" >&2
"$@"
RC=$?
echo "exit=$RC" >&2
exit $RC
