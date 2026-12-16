#!/usr/bin/env bash
# Downloads the free local models used by configs/models.yaml (roles_ollama).
# Total download ~17 GB for the 16 GB-RAM setup. Needs Ollama running
# (open the Ollama app, or run `ollama serve` in another terminal).
set -euo pipefail
for m in llama3.1:8b llama3.2:3b qwen2.5:3b gemma2:2b qwen2.5:7b mistral:7b dolphin-mistral:7b; do
  echo "== pulling $m"; ollama pull "$m"
done
ollama list
