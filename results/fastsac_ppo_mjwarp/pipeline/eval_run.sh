# Usage: bash eval_run.sh <run name> [extra frozen_eval args]
# Frozen evaluation of every checkpoint of a run -> ~/exp/mj/eval/<run name>/
source $HOME/exp/mj/env_mj.sh
NAME=$1; shift
# Sweep runs: evaluate every 500 iterations (~16 checkpoints) to keep evaluation time manageable.
case $NAME in fastsac_upd*|fastsac_lr*) set -- --every 500 "$@";; esac
D=$(ls -dt $HOME/holosoma-team/logs/hv-g1-manager/*-$NAME-* | head -1)
python $HOME/exp/mj/frozen_eval.py --run-dir $D --out $HOME/exp/mj/eval/$NAME "$@" > $HOME/exp/mj/eval_$NAME.log 2>&1
echo "eval $NAME exit=$?"
grep -a -E '^model_|Error|Traceback' $HOME/exp/mj/eval_$NAME.log | tail -25
