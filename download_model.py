from huggingface_hub import snapshot_download

# 원하는 로컬 캐시/저장 경로(선택). 없으면 HF 캐시(~/.cache/huggingface) 사용
cache_dir = "./model_cache"

local_path = snapshot_download("huggyllama/llama-7b", cache_dir=cache_dir)
print("Downloaded to:", local_path)