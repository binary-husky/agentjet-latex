# Experiment Log - KL Type: mse (k2)

## Experiment Purpose
Evaluate mean squared error (mse/k2) loss type for GRPO training on GSM8K math dataset.

## Start Time
2026-04-10 17:34:30

## Configuration
- exp_codebase_dir: /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/codebase/agentjet
- exp_venv_exe: /mnt/data_cpfs/qingxu.fu/agentjet/good-luck-agentjet/.venv/bin/python
- exp_yaml_path: /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/subject_ajet_kl_study/exp_stage_1/blueprints/blueprint_3.yaml
- CUDA_VISIBLE_DEVICES: 4,5
- n_gpus_per_node: 2
- kl_loss_type: mse
- kl_loss_coef: 0.002

## Launch Command
```bash
cd /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/codebase/agentjet && \
source /mnt/data_cpfs/qingxu.fu/agentjet/good-luck-agentjet/.venv/bin/activate && \
export CUDA_VISIBLE_DEVICES=4,5 && \
python -m ajet.launcher --conf /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/subject_ajet_kl_study/exp_stage_1/blueprints/blueprint_3.yaml --skip-check-avail-gpu --with-ray
```

## Status
Experiment started at: 2026-04-10 17:34:30
Max runtime: 4 hours

## Termination
Experiment was terminated at: 2026-04-10 22:50:58
Termination reason: Node crash (Owner's node has crashed)
Final step reached: ~42

## Validation Results (from val.md)
| Step | task_pass_rate@1 | task_pass_rate@4 | task_pass_rate@2 |
|------|------------------|------------------|------------------|
| 0    | 0.1247 (12.47%) | 0.1926 (19.26%) | 0.1592 (15.92%) |
| 10   | 0.1188 (11.88%) | 0.1895 (18.95%) | 0.1539 (15.39%) |
| 20   | 0.1300 (13.00%) | 0.1994 (19.94%) | 0.1645 (16.45%) |
| 30   | 0.1264 (12.64%) | 0.1986 (19.86%) | 0.1600 (16.00%) |
| 40   | 0.1325 (13.25%) | 0.2002 (20.02%) | 0.1607 (16.07%) |

## Summary
- The experiment ran from step 0 to step 40 (terminated at step 42 due to node crash)
- The model showed improvement from initial validation (12.47%) to final validation (13.25%)
- task_pass_rate@1 improved from 12.47% to 13.25% (+0.78%)
- task_pass_rate@4 improved from 19.26% to 20.02% (+0.76%)
- Experiment was affected by node crash before reaching 4-hour time limit
