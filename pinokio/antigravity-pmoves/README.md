# Antigravity PMOVES — Local Ollama / vLLM / TensorZero & Pinokio Mesh Plugin

Mesh-portable runner and Pinokio 8 plugin launcher for `POWERFULMOVES/PMOVES-AnTiGRaViTTi-CliZeli`.

## What It Does

- **`agy-local` (`pmoves/agy_local.py`):** Runs Antigravity agents on local hardware via the official `google-antigravity` Python SDK (`LocalOpenAIAgentConfig` for **Ollama**, **vLLM**, and **TensorZero**; `LiteRTAgentConfig` for on-device `.litertlm` checkpoints).
- **Pinokio Plugin (`pinokio/antigravity-pmoves/`):** Deploys into `PINOKIO_HOME/plugin/antigravity-pmoves` on any fleet node (Linux ARM64 SPARK, Linux x86_64 5090/4090/Z890/Knuckles, Windows WSL2, Jetsons) with interactive (`run`) and unattended (`job`, `-p`) modes.
- **Zero Hardcoded Host Paths or Secrets:** All endpoints resolve from environment variables (`PMOVES_AGY_PROVIDER`, `OLLAMA_BASE_URL`, `VLLM_BASE_URL`, `TENSORZERO_BASE_URL`, `PMOVES_AGY_MODEL`, `PMOVES_NODE_ID`).

## Usage

### CLI
```bash
pip install -e ".[sdk]"

# Dry-run config inspection (no network/GPU required)
agy-local --provider ollama --model gemma4:26b --dry-run

# Verify local Ollama / vLLM / TensorZero reachability
agy-local --provider ollama --check-endpoint
agy-local --provider vllm --base-url http://localhost:8000/v1 --check-endpoint

# One-off prompt (also used by Pinokio job mode)
agy-local --provider ollama --model glm4:9b -p "Summarize README.md in 3 bullets."
```

### Python
```python
from pmoves.agy_local import resolve_runner_config

cfg = resolve_runner_config(provider="vllm", model="gemma4:26b")
print(cfg.base_url)  # http://localhost:8000/v1 (or $VLLM_BASE_URL/v1)
```

### Curl (Endpoint Readiness Check)
```bash
# Ollama OpenAI-compatible models list
curl -sS "${OLLAMA_BASE_URL:-http://localhost:11434}/v1/models"

# vLLM OpenAI-compatible models list
curl -sS "${VLLM_BASE_URL:-http://localhost:8000}/v1/models"
```

### Pinokio Deployment
Copy or symlink `pinokio/antigravity-pmoves` into `$PINOKIO_HOME/plugin/antigravity-pmoves` (or run `make -C pmoves ide-mesh-sync` from `PMOVES.AI`).
