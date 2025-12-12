#!/usr/bin/bash

#SBATCH -J eval_TimeLLM_Trace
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
DATA_NAME=Trace
ROOT_PATH=/local_datasets/Time-LLM-Trace/trace/
DATA_PATH=trace.csv
CHECKPOINT=./checkpoints/TimeLLM_Trace_TraceMultiTask2_final.pth
OUTPUT_DIR=./eval_results_trace
MODEL=TimeLLM
LLM_MODEL=GPT2
LLM_LAYERS=12
LLM_DIM=768

SEQ_LEN=6
LABEL_LEN=6
PRED_LEN=1

VIZ_K=5
BATCH_SIZE=16   # eval batch size
FREQ=5min


echo "Evaluating checkpoint: $CHECKPOINT"

python eval_checkpoint.py \
  --data "$DATA_NAME" \
  --root_path "$ROOT_PATH" \
  --data_path "$DATA_PATH" \
  --multi_task \
  --reg_col avg_usage_memory \
  --cls_col fail_in_window \
  --checkpoint "$CHECKPOINT" \
  --pred_len $PRED_LEN \
  --seq_len $SEQ_LEN \
  --label_len $LABEL_LEN \
  --model $MODEL \
  --llm_model $LLM_MODEL \
  --llm_layers $LLM_LAYERS \
  --llm_dim $LLM_DIM \
  --output_dir "$OUTPUT_DIR" \
  --viz_k $VIZ_K \
  --freq $FREQ \
  --batch_size $BATCH_SIZE

echo "Results saved under: $OUTPUT_DIR"
