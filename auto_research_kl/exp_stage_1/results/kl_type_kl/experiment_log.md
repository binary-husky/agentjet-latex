# Experiment Log - KL Loss Type: kl (k1)

## Experiment Purpose
Evaluate standard KL divergence (k1) loss type for GRPO training on GSM8K math dataset.

## Experiment Details
- **exp_codebase_dir**: /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/codebase/agentjet
- **exp_venv_exe**: /mnt/data_cpfs/qingxu.fu/agentjet/good-luck-agentjet/.venv/bin/python
- **exp_yaml_path**: /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/subject_ajet_kl_study/exp_stage_1/blueprints/blueprint_1.yaml
- **exp_result_dir**: /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/subject_ajet_kl_study/exp_stage_1/results/kl_type_kl
- **exp_max_time**: 4 hours

## Launch Command
```bash
cd /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/codebase/agentjet && \
source /mnt/data_cpfs/qingxu.fu/agentjet/good-luck-agentjet/.venv/bin/activate && \
export CUDA_VISIBLE_DEVICES=0,1 && \
python -m ajet.launcher --conf /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/subject_ajet_kl_study/exp_stage_1/blueprints/blueprint_1.yaml --skip-check-avail-gpu --with-ray
```

## Execution Log

### 2026-04-10 17:36 - Training Started
- Created tmux session `ajet_kl_type_kl`
- Launched training command with CUDA_VISIBLE_DEVICES=0,1
- Training process PID: 1878776
- vLLM server started successfully
- Ray cluster connected at 10.56.2.255:6379
- Swanlab tracking run: kl_type_kl
- Training from scratch (no checkpoint)

### 2026-04-10 17:37-17:48 - Training Progress
- hermes_tool_parser errors observed (can be ignored per instructions)
- Model generating responses but with JSON parsing issues in tool call extraction
- Training appears to be running (not stuck)

### 2026-04-10 17:53-17:54 - Initial Validation Complete
- val.md created with validation results
- Initial validation (step 0, before training):
  - pass_n: 4, total_tasks: 1319
  - num_all_success_tasks: 84
  - num_pass_n_tasks(pass@4): 269
  - task_pass_rate@1: 0.1236
  - task_pass_rate@4: 0.2039
  - mean_reward: 0.1236
  - std_reward: 0.3291
- Training started after validation

### 2026-04-10 21:21 - Experiment Time Limit Reached
- Terminated training process at PID 1878776
- Time limit exceeded (4 hours max, started at 17:35, terminated at 21:21)
- Final validation results at step 30:
  - step 0: task_pass_rate@1: 0.1236 (initial)
  - step 10: task_pass_rate@1: 0.1219
  - step 20: task_pass_rate@1: 0.1321 (best)
  - step 30: task_pass_rate@1: 0.1260
- Created finish.flag at /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/subject_ajet_kl_study/exp_stage_1/results/kl_type_kl/finish.flag
- Deleted running_flag at /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/subject_ajet_kl_study/exp_stage_1/blueprints/blueprint_1.md.running_flag

## Final Results Summary
| Step | task_pass_rate@1 | task_pass_rate@4 | mean_reward |
|------|-----------------|-----------------|------------|
| 0    | 0.1236         | 0.2039          | 0.1236      |
| 10   | 0.1219         | 0.1941          | 0.1219      |
| 20   | 0.1321         | 0.2130          | 0.1321      |
| 30   | 0.1260         | 0.2039          | 0.1260      |

Note: The experiment showed initial improvement at step 20 but performance decreased at step 30.
hermes_tool_parser errors were observed throughout training (can be ignored per instructions).
