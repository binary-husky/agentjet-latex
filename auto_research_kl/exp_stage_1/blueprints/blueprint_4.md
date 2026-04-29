# Experiment Blueprint - KL Loss Type: low_var_kl (k3)

## [exp_purpose]
- description: Evaluate low variance KL divergence (low_var_kl/k3) loss type for GRPO training on GSM8K math dataset.
- purpose: Compare low_var_kl (k3) against other KL loss types (kl, abs, mse) as the baseline from task description.
- key_difference: Using `kl_loss_type: low_var_kl` which is the low variance KL formulation (baseline).

## [exp_codebase_dir]
- description: Main experiment code path (absolute path)
- dir: /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/codebase/agentjet
- hint: you must `cd` to this directory before executing the training command

## [exp_venv_exe]
- description: Python virtual environment path (absolute path to python)
- path: /mnt/data_cpfs/qingxu.fu/agentjet/good-luck-agentjet/.venv/bin/python
- hint: you must use this python executable to run the training command, or use `source /mnt/data_cpfs/qingxu.fu/agentjet/good-luck-agentjet/.venv/bin/activate` to activate the virtual environment before running the training command

## [exp_yaml_path]
- description: Experiment configuration file path (absolute path)
- path: /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/subject_ajet_kl_study/exp_stage_1/blueprints/blueprint_4.yaml
- hint: use after --conf= in the training command

## [exp_launch_command]
- description: Training execution command
- command:
    cd /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/codebase/agentjet && \
    source /mnt/data_cpfs/qingxu.fu/agentjet/good-luck-agentjet/.venv/bin/activate && \
    export CUDA_VISIBLE_DEVICES=6,7 && \
    python -m ajet.launcher --conf /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/subject_ajet_kl_study/exp_stage_1/blueprints/blueprint_4.yaml --skip-check-avail-gpu --with-ray
- hint: Uses 2 GPUs (CUDA_VISIBLE_DEVICES=6,7). Adjust based on actual GPU allocation.

## [exp_result_dir]
- description: Result data storage path (absolute path)
- path: /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/subject_ajet_kl_study/exp_stage_1/results/kl_type_low_var_kl
- hint: this is where `ajet.trainer_common.train_print_to_markdown_file_path` and `ajet.trainer_common.val_print_to_markdown_file_path` should point to in the yaml configuration.

## [exp_max_time]
- description: Maximum runtime, or ${MaxTime}
- time: 4 hours
- note: The runtime should not exceed 4 hours. If the experiment exceeds 4 hours, it needs to be forcefully terminated.

## Other Notes

### Preparatory Work
1. Ensure the model path exists: /mnt/data_cpfs/model_cache/modelscope/hub/Qwen/Qwen/Qwen2___5-7B-Instruct
2. Ensure the GSM8K dataset is accessible
3. Ensure the output directory exists: /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/subject_ajet_kl_study/exp_stage_1/results/kl_type_low_var_kl

### Closing Work
1. After training is complete, check the evaluation results in val_print_to_markdown_file_path
2. Confirm that the finish.flag file has been generated

### Key Configuration Reference
- kl_loss_coef: 0.002 (fixed)
- kl_loss_type: low_var_kl
- lora_rank: 16
- lora_alpha: 16
- n_gpus_per_node: 2
- test_freq: 10
- execute_test: False (mandatory)
- val_before_train: True