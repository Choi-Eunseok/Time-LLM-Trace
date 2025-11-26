#!/usr/bin/env bash

DATA_NAME=Trace
ROOT_PATH=./dataset/trace/
DATA_PATH=trace.csv
CHECKPOINT=./checkpoints/TimeLLM_Trace_TraceMultiTask_final.pth
OUTPUT_DIR=./eval_results_trace
MODEL=TimeLLM
LLM_MODEL=GPT2
LLM_LAYERS=6
LLM_DIM=768

SEQ_LEN=256
LABEL_LEN=12
PRED_LEN=12

VIZ_K=5
BATCH_SIZE=64   # eval batch size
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
