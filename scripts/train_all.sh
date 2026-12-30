#!/bin/bash
# The training stages behind the released policies, with the settings each one used. About 3.5 hours on an RTX 5070.
# Usage: source env.sh; bash scripts/train_all.sh walk | s1 | s2 | s3      ENVS=4096 by default
set -e
T="$PY scripts/train.py --rl_library rsl_rl --num_envs ${ENVS:-4096}"
last() { ls -d logs/rsl_rl/$1 | tail -1 | xargs -I{} sh -c 'ls {}/model_*.pt' | sort -V | tail -1; }
case $1 in
  walk)
    $T --task Stealth-Walk-Go2 --run_name v1 --max_iterations ${ITERS:-601} env.commands.base_velocity.turn_share=0.0
    $T --task Stealth-Walk-Go2 --run_name v2 --max_iterations ${ITERS:-500} --checkpoint "$(last 'walk_go2/*_v1')"
    $PY scripts/eval_walk.py --task Stealth-Walk-Go2 --noise --policy "$(last 'walk_go2/*_v2')" --jit_out checkpoints/walk_policy.pt ;;
  s1) $T --task Stealth-Go2 --run_name s1 --max_iterations ${ITERS:-1051} "env.actions.walk.scale=[1.0,0.6,1.0]" \
        env.rewards.seen.weight=-10.0 env.rewards.failed.weight=-5.0 env.rewards.box_contact.weight=-0.5 \
        agent.algorithm.gamma=0.995 agent.algorithm.entropy_coef=0.003 ;;
  s2) $T --task Stealth-Go2 --run_name s2 --max_iterations ${ITERS:-401} --checkpoint "$(last 'stealth_go2/*_s1')" \
        env.commands.stealth.init_difficulty=1.2 env.rewards.failed.weight=-5.0 env.rewards.box_contact.weight=-0.5 \
        agent.algorithm.entropy_coef=0.001 ;;
  s3) $T --task Stealth-Go2 --run_name s3 --max_iterations ${ITERS:-1000} --checkpoint "$(last 'stealth_go2/*_s2')" \
        env.commands.stealth.init_difficulty=1.65 ;;
  *) echo "stage: walk, s1, s2 or s3"; exit 1 ;;
esac
