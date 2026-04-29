# Experiment Log - abs_coef_0_001

## Experiment Setup
- **Purpose**: Evaluate small KL loss coefficient (0.001) with abs KL type for GRPO training on GSM8K
- **Codebase**: /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/codebase/agentjet
- **YAML Config**: /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/subject_ajet_kl_study/exp_stage_2/blueprints/blueprint_2.yaml
- **Result Dir**: /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/subject_ajet_kl_study/exp_stage_2/results/abs_coef_0_001
- **Max Time**: 4 hours
- **Start Time**: 2026-04-11 03:30:55

## Training Command
```bash
cd /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/codebase/agentjet && \
source /mnt/data_cpfs/qingxu.fu/agentjet/good-luck-agentjet/.venv/bin/activate && \
export CUDA_VISIBLE_DEVICES=6,7 && \
python -m ajet.launcher --conf /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/subject_ajet_kl_study/exp_stage_2/blueprints/blueprint_2.yaml --skip-check-avail-gpu --with-ray
```

## GPU Status at Start
- GPU 0: 82570 MiB / 97871 MiB (in use by abs_coef_0_0001)
- GPU 1: 82504 MiB / 97871 MiB (in use by abs_coef_0_0001)
- GPU 2: 26361 MiB / 97871 MiB (in use)
- GPU 3: 26361 MiB / 97871 MiB (in use)
- GPU 4: 82512 MiB / 97871 MiB (in use by abs_coef_0_0001)
- GPU 5: 82598 MiB / 97871 MiB (in use by abs_coef_0_0001)
- GPU 6: 668 MiB / 97871 MiB (free)
- GPU 7: 668 MiB / 97871 MiB (free)

## Issue Encountered

### Attempt 1: CUDA_VISIBLE_DEVICES=6,7
**Error**: `ValueError: Total available GPUs 0 is less than total desired GPUs 2`

**Root Cause Analysis**:
- The Ray cluster only reports 2 GPUs total (even though system has 8)
- The existing experiment `abs_coef_0_0001` has a placement group holding 2 GPUs
- Ray available resources show `GPU` resource with 0 available
- Even though `CUDA_VISIBLE_DEVICES=6,7` is set, Ray doesn't see GPUs properly

### Ray Cluster Status
```
Cluster resources: {'GPU': 2.0, ...}
Available resources: {'GPU': 0, ...} (all 2 GPUs reserved by placement group)
Placement Group: 1282bb48 with 2 bundles of CPU 3.0, GPU 1.0 each
```

## Debugging Attempts

1. **Attempt with CUDA_VISIBLE_DEVICES=6,7**: Failed - Ray sees 0 available GPUs
2. **Attempt with CUDA_VISIBLE_DEVICES=0,1**: Failed - Same error
3. **Attempt without CUDA_VISIBLE_DEVICES**: Pending

## Ray Cluster Restarted
- Previous Ray cluster was stopped to free GPU resources
- Ray cluster has been stopped successfully

## Restart Attempt
- **New Start Time**: 2026-04-11 03:49:30
- Ray cluster was not running - restarting experiment

## Attempt 2: 2026-04-11 03:49:30
- **Error**: CUDA OOM on GPU 0
- **Root Cause**: Ray workers were assigned to GPU 0 which had ghost memory (stale allocation from previous experiment)
- **Resolution**: Ray was restarted without GPU residual processes. Ghost memory on GPU 0/1/4/5 but GPUs 6/7 confirmed free.

## Attempt 3: 2026-04-11 03:50:00
- Restarting experiment with CUDA_VISIBLE_DEVICES=6,7
- **Error**: Same CUDA OOM on GPU 0 (ghost VLLM processes still holding memory)

## Attempt 4: 2026-04-11 03:53:00
- All zombie VLLM processes killed
- GPUs 0-7 all showing 0 MiB (all free)
- Starting fresh experiment

## Attempt 5: 2026-04-11 03:54:00
- Experiment started successfully
- Initial validation completed (step 0): task_pass_rate@1=0.128
- Training ran from step 0 to step 5
- **CRASHED at 04:31:22** due to Raylet termination
- Error: ActorUnavailableError - Raylet terminated unexpectedly (likely OOM)
- Note: Experiment used GPUs 0,1 instead of 6,7 (Ray GPU assignment issue)

## Attempt 6: 2026-04-11 04:32:00
- GPUs 0-7 all free (666 MiB each - base usage)
- Restarting experiment
