#!/usr/bin/bash

#SBATCH -J TimeLLM_Trace_Quick
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=29G
#SBATCH -p batch_ce_ugrad
#SBATCH -w moana-y4
#SBATCH -t 1-0
#SBATCH -o logs/slurm-%A.out

TARGET="/local_datasets/Time-LLM-Trace/model_cache"

echo "[*] Cleaning model_cache directory..."

# 폴더가 존재하면 삭제
if [ -d "$TARGET" ]; then
    echo "[*] Removing: $TARGET"
    rm -rf "$TARGET"
else
    echo "[*] Directory does not exist: $TARGET"
fi

# 깨끗하게 다시 생성
echo "[*] Recreating: $TARGET"
mkdir -p "$TARGET"

echo "[*] Done! model_cache is now clean."
