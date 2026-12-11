#!/usr/bin/env bash
# p3e8 formal: the fixed 30 official OpenDoor episodes, one at a time, on the card with the most free memory once it
# has >= 20000 MiB (the launcher re-checks its own 16384). An episode that did not play (start-up failure) is moved to
# infra-failed/ and tried again (at most 30 times); a played one is never rerun.
# usage: p3e8_formal.sh <commander> <tag> <steps> [run_oracle args]
cd "$(dirname "$0")/../../.."
source agentic/env.local.sh
export KVLA_DDS_DOMAIN=88
C=$1; T=$2; N=$3; shift 3
RUNS=${RUNS:-$(cd ../.. && pwd)/runs}
PY=${PY:-$(cd ../.. && pwd)/kvla-cache/envs/policy/bin/python}
L=$RUNS/p3e8-logs/formal-$T
mkdir -p $L
$PY agentic/pilot_experiments3/experiment8/exp8_eval_episodes.py --out $L/episodes.json
n=$($PY -c "import json;print(len(json.load(open('$L/episodes.json'))))")
for i in $(seq 0 $((n-1))); do
  $PY -c "import json;e=json.load(open('$L/episodes.json'));json.dump([e[$i]],open('$L/one.json','w'))"
  name=$($PY -c "import json;e=json.load(open('$L/one.json'))[0];print('p3e8eval-open_door-$C-$T-g%dr%02d'%(e['group_seed'],e['repeat_idx']))")
  R=$RUNS/$name
  if [ -f $R/episode.json ]; then echo "SKIP $name (played)"; continue; fi
  for attempt in $(seq 1 30); do
    g=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | awk -F', ' '$2>=20000{print $1; exit}')
    if [ -z "$g" ]; then sleep 60; continue; fi
    echo "$(date +%T) $name attempt $attempt gpu $g"
    out=$($PY agentic/pilot_experiments2/experiment3/exp3_run.py --task open_door --commander $C --tag $T --gpus $g \
      --episodes $L/one.json --formal --condition formal --steps $N --tries 1 \
      --config agentic/pilot_experiments3/experiment8/exp8_harness.json --prefix p3e8 -- --tracker heft --gpu-min-free-mib 16384 "$@" 2>&1)
    echo "$out" | grep -E "played" | tail -1
    if echo "$out" | grep -q "played True"; then break; fi
    mkdir -p $RUNS/infra-failed
    for f in $R $R.launch.log $R.lock; do [ -e $f ] && mv $f $RUNS/infra-failed/$(basename $f).try$attempt; done
    sleep 60
  done
  echo "EPISODE_END $name"
done
echo FORMAL_END
