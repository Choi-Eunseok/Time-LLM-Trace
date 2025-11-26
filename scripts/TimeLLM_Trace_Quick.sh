#!/usr/bin/env bash

model_name=TimeLLM
train_epochs=1
batch_size=8
learning_rate=0.0001
llm_layers=6
llm_model=GPT2

master_port=10097
num_process=1
d_model=16
d_ff=64

seq_len=64
label_len=12
pred_len=12

comment='QuickDebug'

# DeepSpeed toggle (default off for current environment). Set to 1 when CUDA & deepspeed are properly installed.
USE_DEEPSPEED=0
DS_FLAGS=""
if [ "$USE_DEEPSPEED" -eq 1 ]; then
  # Ensure ds_config_zero2.json exists at project root or adjust path below.
  DS_FLAGS="--use_deepspeed --ds_config ./ds_config_zero2.json"
fi

# Multi-task two-channel (regression + classification) forecasting on Trace dataset
accelerate launch --mixed_precision fp16 --num_processes $num_process --main_process_port $master_port run_main.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./dataset/trace/ \
  --data_path trace.csv \
  --model_id Trace_512_96 \
  --model $model_name \
  --data Trace \
  --features M \
  --seq_len $seq_len \
  --label_len $label_len \
  --pred_len $pred_len \
  --factor 3 \
  --stride 16 \
  --enc_in 2 \
  --dec_in 2 \
  --c_out 2 \
  --des 'Exp' \
  --itr 1 \
  --d_model $d_model \
  --d_ff $d_ff \
  --batch_size $batch_size \
  --eval_batch_size 64 \
  --learning_rate $learning_rate \
  --llm_layers $llm_layers \
  --llm_model $llm_model \
  --train_epochs $train_epochs \
  --model_comment $comment \
  --llm_dim 768 \
  --multi_task \
  --reg_col avg_usage_memory \
  --cls_col fail_in_window \
  --cls_loss_weight 1.0 \
  --trace_test_ratio 0.1 \
  --trace_val_ratio 0.1 \
  --trace_split_file ./dataset/trace/split.json \
  --trace_use_covariates false \
  --last_hour_eval \
  --last_hour_steps $pred_len \
  $DS_FLAGS \
  --debug_samples 1000

python visualize_trace_predictions.py \
  --results_dir ./results/long_term_forecast_Trace_512_96_TimeLLM_Trace_ftM_sl64_ll12_pl12_dm16_nh8_el2_dl1_df64_fc3_ebtimeF_Exp_0-QuickDebug \
  --viz_fail 10 \
  --viz_nonfail 10 \
  --threshold 0.5 \
  --hist_tail 150 \
  --save_individual