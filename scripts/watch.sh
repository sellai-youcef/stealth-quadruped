#!/bin/bash
# watch.sh RUN_NAME SECONDS: wait up to SECONDS (less if the run ends), then print its curves
for ((i=0;i<$2;i+=5)); do pgrep -f "run_name $1( |$)" >/dev/null || { echo "run $1 is not running"; break; }; sleep 5; done
R=$(ls -d ~/stealth-quadruped/logs/rsl_rl/*/*_$1 | tail -1)
$PY ~/stealth-quadruped/scripts/curves.py $R difficulty/difficulty difficulty/level frontier_success stealth/success stealth/seen closest mean_reward fallen too_slow std 2>/dev/null
