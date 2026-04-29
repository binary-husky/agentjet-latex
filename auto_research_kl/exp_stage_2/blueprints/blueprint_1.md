# Experiment Blueprint - KL Coefficient: 0.0001 with abs

## [exp_purpose]
- description: Evaluate very small KL loss coefficient (0.0001) with abs KL type for GRPO training on GSM8K.
- purpose: Test if a very small KL coefficient allows the model to learn faster but potentially with less regularization.
- key_difference: Using `kl_loss_coef: 0.0001` with `kl_loss_type: abs` (best from Stage 1).

## [exp_codebase_dir]
- description: Main experiment code path (absolute path)
- dir: /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/codebase/agentjet
- hint: you must `cd` to this directory before executing the training command

## [exp_venv_exe]
- description: Python virtual environment path (absolute path to python)
- path: /mnt/data_cpfs/qingxu.fu/agentjet/good-luck-agentjet/.venv/bin/python
- hint: you must use this python executable to run the training command

## [exp_yaml_path]
- description: Experiment configuration file path (absolute path)
- path: /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/subject_ajet_kl_study/exp_stage_2/blueprints/blueprint_1.yaml
- hint: use after --conf= in the training command

## [exp_launch_command]
- description: Training execution command
- command:
    cd /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/codebase/agentjet && \
    source /mnt/data_cpfs/qingxu.fu/agentjet/good-luck-agentjet/.venv/bin/activate && \
    export CUDA_VISIBLE_DEVICES=6,7 && \
    python -m ajet.launcher --conf /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/subject_ajet_kl_study/exp_stage_2/blueprints/blueprint_1.yaml --skip-check-avail-gpu --with-ray
- hint: Uses 2 GPUs (CUDA_VISIBLE_DEVICES=6,7).

## [exp_result_dir]
- description: Result data storage path (absolute path)
- path: /mnt/data_cpfs/qingxu.fu/rl_auto_research_v2/subject_ajet_kl_study/exp_stage_2/results/abs_coef_0_0001
- hint: this is where `ajet.trainer_common.train_print_to_markdown_file_path` and `ajet.trainer_common.val_print_to_markdown_file_path` should point to in the yaml configuration.

## [exp_max_time]
- description: Maximum runtime
- time: 4 hours
- note: The runtime should not exceed 4 hours.

## Other Notes

### Key Configuration Reference
- kl_loss_coef: 0.0001
- kl_loss_type: abs
- lora_rank: 16
- lora_alpha: 16
- n_gpus_per_node: 2
- test_freq: 10
- execute_test: False
- val_before_train: True