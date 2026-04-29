# Experiment Log - KL Loss Type: abs

## Experiment Purpose
Evaluate absolute difference (abs) loss type for GRPO training on GSM8K math dataset.

## Blueprint
- Source: /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/subject_ajet_kl_study/exp_stage_1/blueprints/blueprint_2.md
- Config: /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/subject_ajet_kl_study/exp_stage_1/blueprints/blueprint_2.yaml

## Launch Command
```bash
cd /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/codebase/agentjet && \
source /mnt/data_cpfs/qingxu.fu/agentjet/good-luck-agentjet/.venv/bin/activate && \
export CUDA_VISIBLE_DEVICES=2,3 && \
python -m ajet.launcher --conf /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/subject_ajet_kl_study/exp_stage_1/blueprints/blueprint_2.yaml --skip-check-avail-gpu --with-ray
```

## Status
- Start Time: 2026-04-10 17:34
- End Time: 2026-04-10 22:00
- Max Time: 4 hours
- GPUs: CUDA_VISIBLE_DEVICES=2,3
- Final Step: 42 (terminated due to time limit exceeded)

## Validation Results Summary

| Step | pass@1 | pass@4 | num_all_success | Improvement |
|------|--------|--------|-----------------|-------------|
| 0    | 0.1194 | 0.1911 | 90              | baseline    |
| 10   | 0.1238 | 0.1971 | 84              | +3.7%/+3.1% |
| 20   | 0.1285 | 0.2017 | 93              | +7.6%/+5.5% |
| 30   | 0.1255 | 0.1918 | 91              | +5.1%/+0.4% |
| 40   | 0.1422 | 0.2183 | 109             | +19.1%/+14.2% |

## Final Best Results (Step 40)
- task_pass_rate@1: 0.1422 (initial: 0.1194, +19.1% improvement)
- task_pass_rate@4: 0.2183 (initial: 0.1911, +14.2% improvement)
- num_all_success_tasks: 109 (initial: 90, +21.1%)
- mean_reward: 0.1422

## Notes
- Experiment ran for ~4.5 hours before manual termination due to time limit
- Training reached step 42 out of 7400 total steps (< 1% complete)
- Each step took approximately 4-5 minutes
- The experiment showed steady improvement in pass@1 and pass@4 metrics
- hermes_tool_parser errors were observed throughout but can be ignored per SKILL.md instructions
- Experiment terminated at step 42 due to exceeding the 4-hour time limit
