#!/bin/zsh
# A/B of who ends the user's turn on the Gemini Live bridge: Google's detector vs Smart Turn.
# Same virtual-microphone sentences for both; one server at a time, niced.
#   local/ab_turn_end.sh > /tmp/ab-turn.log 2>&1
cd "${0:A:h}/.."
export PYTHONPATH=src
for round in {1..${ROUNDS:-2}}; do
  for mode in google smart; do
    echo "=== round $round, turn end by $mode (load $(sysctl -n vm.loadavg))"
    CADENCE_GEMINI_TURN=$mode nice -n 19 .venv/bin/python -m cadence.local --gemini --port 18782 \
      > /tmp/ab-turn-server-$mode-$round.log 2>&1 &
    server=$!
    for _ in {1..60}; do curl -s -o /dev/null http://127.0.0.1:18782/ && break; sleep 1; done
    sleep 5  # Smart Turn loads on the first connection; let the first one warm it
    nice -n 19 .venv/bin/python local/bench_loop_e2e.py --port 18782 --barge-rounds 3 | grep -v "turns with an opener"
    for pause in 450 700 1000; do
      nice -n 19 .venv/bin/python local/probe_midpause.py --port 18782 --pause $pause | tail -1
    done
    log=/tmp/ab-turn-server-$mode-$round.log
    echo "turn ends: smart $(grep -c 'turn over (smart' $log), silence $(grep -c 'turn over (silence' $log), went on $(grep -c 'went on after' $log)"
    kill $server; wait $server 2>/dev/null
  done
done
