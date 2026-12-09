#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ $# != 1 || -e "$1" ]]; then
  echo "Usage: bash residual_suite.sh NEW_OUTPUT_DIRECTORY" >&2
  exit 2
fi
output="$1"
python=../g2_dp3_training/.venv/bin/python
read -r count warm mild full seed eval_seed < <("$python" -c '
import json
cfg = json.load(open("residual_config.json"))["suite"]
print(*(cfg[key] for key in ("num_envs", "nominal_updates", "mild_updates", "full_updates", "train_seed", "evaluation_seed")))
')

# Validate the held-out push, video export, and frozen controller before training.
bash run.sh --rl evaluate --profile backward --num-envs "$count" --seed "$eval_seed" \
  --output "$output/evaluation/backward/frozen"

# One warmup, then matched training budgets with and without self-imitation.
bash run.sh --rl train --profile nominal --num-envs "$count" --updates "$warm" --seed "$seed" --output "$output/warmup"
for arm in ppo ppo_sil; do
  imitation=()
  if [[ $arm == ppo_sil ]]; then imitation=(--self-imitation); fi
  bash run.sh --rl train --profile mild --num-envs "$count" --updates "$mild" --seed "$((seed+1))" \
    --residual "$output/warmup/residual.pt" "${imitation[@]}" --output "$output/${arm}_mild"
  bash run.sh --rl train --profile full --num-envs "$count" --updates "$full" --seed "$((seed+2))" \
    --residual "$output/${arm}_mild/residual.pt" "${imitation[@]}" --output "$output/$arm"
done

for profile in nominal full forward backward; do
  for controller in frozen ppo ppo_sil; do
    if [[ $profile == backward && $controller == frozen ]]; then continue; fi
    residual=()
    if [[ $controller != frozen ]]; then residual=(--residual "$output/$controller/residual.pt"); fi
    bash run.sh --rl evaluate --profile "$profile" --num-envs "$count" --seed "$eval_seed" \
      "${residual[@]}" --output "$output/evaluation/$profile/$controller"
  done
done
"$python" residual_report.py "$output"
