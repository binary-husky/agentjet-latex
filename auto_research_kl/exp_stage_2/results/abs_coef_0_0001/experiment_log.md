# Experiment Log - abs_coef_0_0001

## Experiment Start
- **Date**: 2026-04-10
- **Purpose**: Evaluate very small KL loss coefficient (0.0001) with abs KL type for GRPO training on GSM8K
- **Key Config**: kl_loss_coef=0.0001, kl_loss_type=abs, lora_rank=16, lora_alpha=16, n_gpus_per_node=2

## Training Command
```bash
cd /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/codebase/agentjet && \
source /mnt/data_cpfs/qingxu.fu/agentjet/good-luck-agentjet/.venv/bin/activate && \
export CUDA_VISIBLE_DEVICES=6,7 && \
python -m ajet.launcher --conf /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/subject_ajet_kl_study/exp_stage_2/blueprints/blueprint_1.yaml --skip-check-avail-gpu --with-ray
```

## GPU Status at Start (checked 2026-04-11 00:40)
- GPU 0: 82570 MiB / 97871 MiB (in use)
- GPU 1: 82504 MiB / 97871 MiB (in use)
- GPU 2: 26361 MiB / 97871 MiB (99% utilized)
- GPU 3: 26361 MiB / 97871 MiB (99% utilized)
- GPU 6: 668 MiB / 97871 MiB (free)
- GPU 7: 668 MiB / 97871 MiB (free)

## Execution Log

### 2026-04-11 00:40 - Agent Resume
- Experiment already running (started by previous agent)
- Process: PID 2405679 (python -m ajet.launcher)
- Using CUDA_VISIBLE_DEVICES=2,3 (GPUs 2,3 are heavily utilized)
- train.md has 11 lines (steps 1-11 logged)
- val.md has 2 entries (step 0 and step 10)
- Current step: 11
- Step timing: ~270 seconds per step
- Initial task_pass_rate@1: 0.121 (step 0)
- After 10 steps: task_pass_rate@1: 0.125 (step 10)

### 2026-04-11 03:25 - Experiment Termination
- Process exceeded 4-hour time limit (running 4h5m)
- Final step reached: 39 (train.md shows step 39 as last completed step)
- Validation completed at steps: 0, 10, 20, 30
- Validation results:
  - Step 0: task_pass_rate@1 = 0.121 (12.1%)
  - Step 10: task_pass_rate@1 = 0.125 (12.5%)
  - Step 20: task_pass_rate@1 = 0.130 (13.0%)
  - Step 30: task_pass_rate@1 = 0.129 (12.9%)
- Final status: Slight improvement in success rate from 12.1% to 12.9% after 30 steps of training
- Experiment terminated due to time limit exceeded

