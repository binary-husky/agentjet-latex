# Experiment Log - abs_coef_0_01

## Experiment Purpose
Evaluate medium KL loss coefficient (0.01) with abs KL type for GRPO training on GSM8K.

## Experiment Configuration
- kl_loss_coef: 0.01
- kl_loss_type: abs
- lora_rank: 16
- lora_alpha: 16
- n_gpus_per_node: 2
- test_freq: 10
- execute_test: false
- val_before_train: true

## Execution Log

### Launch Command
```bash
cd /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/codebase/agentjet && \
source /mnt/data_cpfs/qingxu.fu/agentjet/good-luck-agentjet/.venv/bin/activate && \
export CUDA_VISIBLE_DEVICES=4,5 && \
python -m ajet.launcher --conf /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/subject_ajet_kl_study/exp_stage_2/blueprints/blueprint_3.yaml --skip-check-avail-gpu --with-ray
```

### Previous Attempt (Failed due to GPU contention)
The experiment was attempted before but failed due to GPU 0,1,4,5 being occupied by other processes.

### Current Attempt
GPUs 4 and 5 are now free. Attempting to run again.

### Start Time
Experiment started at: 2026-04-11 04:32

## Monitoring Log

### 05:00 - Initial val results generated
- val.md created with initial validation results
- task_pass_rate@1: 0.1315 (13.15%)
- task_pass_rate@4: 0.2085 (20.85%)
- mean_reward: 0.1315
- total_tasks: 1319

### 05:05 - Training progressing
- train.md shows training logs for steps 1-3
- KL loss working: actor/kl_loss = 0.014 (non-zero)
- kl_coef = 0.01 as configured
- grad_norm normal: ~0.02-0.03

### 05:14 - Training progressing
- Training continuing, processes running
- GPUs 0,1 being utilized (~35% GPU util)
- Experiment expected to run for 4 hours max

### 08:53 - Experiment Completed
- Training reached time limit and completed
- Total of 5 validation checkpoints (steps 0, 10, 20, 30, 40)

## Final Validation Results (Step 40)
- task_pass_rate@1: 0.1365 (13.65%)
- task_pass_rate@4: 0.2176 (21.76%)
- task_pass_rate@2: 0.1751 (17.51%)
- mean_reward: 0.1365
- num_all_success_tasks: 97
- num_pass_n_tasks(pass@4): 287
- total_tasks: 1319

## Training Progress Summary
- Initial (Step 0): pass@1=13.15%, pass@4=20.85%
- Step 10: pass@1=12.72%, pass@4=20.77%
- Step 20: pass@1=12.00%, pass@4=19.48%
- Step 30: pass@1=12.74%, pass@4=19.94%
- Step 40 (Final): pass@1=13.65%, pass@4=21.76%

## Experiment Status: COMPLETED
The experiment ran for approximately 4 hours and completed successfully.
KL loss coefficient (0.01) with abs type is working as configured.

