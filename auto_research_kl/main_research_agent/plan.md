# Research Plan: KL Loss Study

## Task Name
`ajet_kl_study` - Study the effect of different KL loss coefficients and KL loss types on training effectiveness.

## Research Background
- `actor_rollout_ref.actor.kl_loss_coef`: The coefficient of kl loss. Default is 0.001.
- `actor_rollout_ref.actor.kl_loss_type`: Support kl(k1), abs, mse(k2), low_var_kl(k3) and full. Appending "+" would apply straight through for unbiased gradient estimation.

## Research Stages

### Stage 1: Study KL Loss Types
**Purpose**: Evaluate different KL loss types to find the best performer.

**KL Types to Test**:
1. `kl` (k1) - Standard KL divergence
2. `abs` - Absolute difference
3. `mse` (k2) - Mean squared error
4. `low_var_kl` (k3) - Low variance KL (baseline from task description)
5. `kl+` - k1 with straight-through estimator
6. `mse+` - k2 with straight-through estimator
7. `low_var_kl+` - k3 with straight-through estimator

**Fixed Settings**:
- `kl_loss_coef`: 0.002 (as specified in task description)
- `lora_rank`: 16
- Model: Qwen2___5-7B-Instruct
- n_gpus_per_node: 2
- max_time: 4 hours

**Expected Outcomes**:
- Different KL types will show different convergence speeds and final performance
- "+" variants may provide unbiased gradient estimation improving performance
- `low_var_kl` is the baseline - we expect it to be competitive

**Possible Conclusions**:
- If one KL type significantly outperforms others, we select it for Stage 2
- If multiple KL types perform similarly, we may select 2-3 best for Stage 2 coefficient study

### Stage 2: Study KL Loss Coefficients (depends on Stage 1 results)
**Purpose**: Fine-tune the best KL type from Stage 1 with different coefficients.

**Coefficients to Test** (examples, will depend on Stage 1):
- 0.0001 (very small)
- 0.001 (default)
- 0.002 (current baseline)
- 0.01 (larger)
- 0.1 (much larger)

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

### First Batch (Stage 1 - KL Types)
Blueprints to be generated:
1. `blueprint_1.yaml` - kl_loss_type: kl
2. `blueprint_2.yaml` - kl_loss_type: abs
3. `blueprint_3.yaml` - kl_loss_type: mse
4. `blueprint_4.yaml` - kl_loss_type: low_var_kl

Note: The "+" variants will be tested in subsequent batches if needed.