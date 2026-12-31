#!/bin/bash
# The training stages behind the released policies, with the settings each one used. About 3.5 hours on an RTX 5070.
# Usage: source env.sh; bash scripts/train_all.sh walk | s1 | s2 | s3      ENVS=4096 by default
# Version 2 (about 3 more hours, starts from the version 1 policy): bash scripts/train_all.sh f1 | f2 | c3      SEED=1 by default
set -e
T="$PY scripts/train.py --rl_library rsl_rl --num_envs ${ENVS:-4096}"
SEED=${SEED:-1}; TAG=$([ $SEED = 1 ] || echo "_seed$SEED")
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
  f1) # version 2, first stage: without the hiding-pose inputs, which were added later
      $PY scripts/widen_policy.py checkpoints/stealth_policy.pt logs/f1_start_$SEED.pt 0.25 152
      $T --task Stealth-Go2-V2 --seed $SEED --run_name f1$TAG --max_iterations ${ITERS:-701} --checkpoint $SQ/logs/f1_start_$SEED.pt \
        env.commands.stealth.init_difficulty=0.5 env.observations.policy.hiding=null ;;
  f2) $PY scripts/widen_policy.py "$(ls -d logs/rsl_rl/stealth_go2_v2/*_f1$TAG | tail -1)/model_700.pt" logs/f2_start_$SEED.pt 0.22
      $T --task Stealth-Go2-V2 --seed $SEED --run_name f2$TAG --max_iterations ${ITERS:-900} --checkpoint $SQ/logs/f2_start_$SEED.pt \
        env.commands.stealth.init_difficulty=1.9 ;;
  c3|f3) # train longer. c3 made the released policies. f3 is the comparison with a penalty for standing side-on to the viewer
      $PY scripts/widen_policy.py "$(ls -d logs/rsl_rl/stealth_go2_v2/*_f2$TAG | tail -1)/model_899.pt" logs/$1_start_$SEED.pt 0.22
      $T --task Stealth-Go2-V2 --seed $SEED --run_name $1$TAG --max_iterations ${ITERS:-600} --checkpoint $SQ/logs/$1_start_$SEED.pt \
        env.commands.stealth.init_difficulty=1.9 env.rewards.sideways.weight=$([ $1 = f3 ] && echo -0.3 || echo 0.0) ;;
  *) echo "stage: walk, s1, s2, s3, f1, f2, c3 or f3"; exit 1 ;;
esac
