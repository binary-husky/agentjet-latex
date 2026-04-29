# Experiment Log - abs_coef_0_1

## Experiment Info
- **Purpose**: Evaluate large KL loss coefficient (0.1) with abs KL type for GRPO training on GSM8K
- **Blueprint**: blueprint_4.md
- **Start Time**: $(date)

## Configuration
- kl_loss_coef: 0.1
- kl_loss_type: abs
- lora_rank: 16
- lora_alpha: 16
- n_gpus_per_node: 2
- test_freq: 10
- execute_test: false
- val_before_train: true

## Command
```bash
cd /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/codebase/agentjet && \
source /mnt/data_cpfs/qingxu.fu/agentjet/good-luck-agentjet/.venv/bin/activate && \
export CUDA_VISIBLE_DEVICES=6,7 && \
python -m ajet.launcher --conf /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/subject_ajet_kl_study/exp_stage_2/blueprints/blueprint_4.yaml --skip-check-avail-gpu --with-ray
```

## Progress

### Validation Results
| Step | task_pass_rate@1 | task_pass_rate@4 | mean_reward |
|------|-----------------|-----------------|-------------|
| 0    | 0.128          | 0.199          | 0.128       |
| 10   | 0.121          | 0.184          | 0.121       |
| 20   | 0.126          | 0.196          | 0.126       |
| 30   | 0.132          | 0.207          | 0.132       |
| 40   | 0.133          | 0.206          | 0.133       |

### Final Status
- Training completed 42 global steps
- Final validation at step 40: task_pass_rate@1 = 0.133
- Initial performance (step 0): 0.128
- Performance change: +0.005 (slight improvement)
- Experiment ended naturally (process completed)

### Notes
- hermes_tool_parser errors were present but can be ignored per skill documentation
- Training was stable throughout the experiment
- No critical errors encountered

