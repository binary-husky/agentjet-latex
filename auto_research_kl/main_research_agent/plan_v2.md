# Research Plan: KL Loss Study - Stage 2

## Task Name
`ajet_kl_study` - Study the effect of different KL loss coefficients and KL loss types on training effectiveness.

## Stage 2: KL Loss Coefficient Ablation

### Purpose
Based on Stage 1 results where `abs` performed best, Stage 2 focuses on finding the optimal KL loss coefficient for the `abs` KL loss type.

### Stage 1 Conclusions:
- `abs` (absolute difference) is the best KL loss type (pass@4: 0.2183)
- `low_var_kl` is second best (pass@4: 0.2130)
- `mse` shows least improvement (pass@4: 0.2002)

### Stage 2 Experiments:
**KL Type**: `abs` (best from Stage 1)
**Coefficients to Test**:
1. `0.0001` - Very small coefficient
2. `0.001` - Small coefficient (default is 0.001)
3. `0.01` - Medium coefficient
4. `0.1` - Large coefficient

**Fixed Settings**:
- `kl_loss_type`: abs
- `lora_rank`: 16
- Model: Qwen2___5-7B-Instruct
- n_gpus_per_node: 2
- max_time: 4 hours

### Expected Outcomes:
- Small coefficient (0.0001): May under-regularize, model drifts too much
- Medium coefficient (0.001, 0.002): Balanced regularization
- Large coefficient (0.01, 0.1): May over-regularize, slows learning

### Possible Conclusions:
- Find optimal coefficient range for `abs` KL type on GSM8K
- Identify if there's a sweet spot for KL coefficient

## Experiment Configuration

### Base YAML Template
All experiments will use:
- Model: `/mnt/data_cpfs/model_cache/modelscope/hub/Qwen/Qwen/Qwen2___5-7B-Instruct`
- Venv: `/mnt/data_cpfs/qingxu.fu/agentjet/good-luck-agentjet/.venv/bin/python`
- Dataset: GSM8K (huggingface)
- LoRA rank: 16, alpha: 16
- n_gpus_per_node: 2
- test_freq: 10
- total_epochs: 100 (or until max_time)