#!/usr/bin/bash

#SBATCH -J TimeLLM_Trace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH -p batch_ce_ugrad
#SBATCH -w moana-y4
#SBATCH -t 1-0
#SBATCH -o logs/slurm-%A.out

eval "$(/data/$USER/anaconda3/bin/conda shell.bash hook)"
conda activate torch311
which python

#############################################
# 1) local_datasets 준비
#############################################
echo "[*] Preparing local_datasets directory..."
mkdir -p /local_datasets/Time-LLM-Trace/trace
mkdir -p /local_datasets/Time-LLM-Trace/model_cache

# (A) Trace dataset unzip only if not exists
TRACE_CSV="/local_datasets/Time-LLM-Trace/trace/trace.csv"
TRACE_TAR="./dataset/trace/trace.csv.tar"

if [ -f "$TRACE_CSV" ]; then
    echo "[*] Trace dataset already extracted. Skipping tar extraction."
else
    echo "[*] Extracting Trace dataset tar directly to /local_datasets ..."
    tar -xvf "$TRACE_TAR" -C /local_datasets/Time-LLM-Trace/trace/
fi

# (B) GPT2 model tar unzip only if not exists
GPT2_DIR="/local_datasets/Time-LLM-Trace/model_cache/gpt2"
GPT2_TAR="./model_cache/gpt2.tar"

if [ -d "$GPT2_DIR" ]; then
    echo "[*] GPT2 model already extracted. Skipping tar extraction."
else
    echo "[*] Extracting GPT2 model tar directly to /local_datasets ..."
    tar -xvf "$GPT2_TAR" -C /local_datasets/Time-LLM-Trace/model_cache/
fi


#############################################
# 2) Time-LLM Training Config
#############################################
model_name=TimeLLM
train_epochs=15
batch_size=48
learning_rate=0.0001
llm_layers=1
llm_model=GPT2

master_port=10097
num_process=1
d_model=16
d_ff=64

seq_len=24
label_len=12
pred_len=2

comment='TraceMultiTask10'

# DeepSpeed toggle (default off for current environment). Set to 1 when CUDA & deepspeed are properly installed.
USE_DEEPSPEED=0
DS_FLAGS=""
if [ "$USE_DEEPSPEED" -eq 1 ]; then
  # Ensure ds_config_zero2.json exists at project root or adjust path below.
  DS_FLAGS="--use_deepspeed --ds_config ./ds_config_zero2.json"
fi

#############################################
# 3) Training Run
#############################################
# Multi-task two-channel (regression + classification) forecasting on Trace dataset
accelerate launch --mixed_precision fp16 --num_processes $num_process --main_process_port $master_port run_main.py \
  --num_workers 6 \
  --task_name short_term_forecast \
  --is_training 1 \
  --root_path /local_datasets/Time-LLM-Trace/trace/ \
  --data_path trace.csv \
  --model_id Trace \
  --model $model_name \
  --data Trace \
  --features M \
  --seq_len $seq_len \
  --label_len $label_len \
  --pred_len $pred_len \
  --factor 3 \
  --stride 16 \
  --enc_in 8 \
  --dec_in 8 \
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
  --last_hour_eval \
  --last_hour_steps $pred_len \
  $DS_FLAGS \
  --debug_samples 600000

#############################################
# 4) Visualization 
#############################################
python visualize_trace_predictions.py \
  --results_dir ./results/short_term_forecast_Trace_TimeLLM_Trace_ftM_sl24_ll12_pl2_dm16_nh8_el2_dl1_df64_fc3_ebtimeF_Exp_0-TraceMultiTask10 \
  --viz_fail 10 \
  --viz_nonfail 10 \
  --threshold 0.5 \
  --save_individual

exit 0
