#!/usr/bin/env bash
set -uo pipefail
U=$(whoami)
ROOT=/data/$U/dsv4-evict
export UV_CACHE_DIR=/data/$U/uv-cache XDG_CACHE_HOME=/data/$U/cache HF_HOME=/data/$U/hf
export VLLM_CACHE_ROOT=/data/$U/cache/vllm
export TORCHINDUCTOR_CACHE_DIR=/data/$U/cache/ind TRITON_CACHE_DIR=/data/$U/cache/tri
export PATH=/data/$U/bin:/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda
export TMPDIR=/tmp/tz; mkdir -p "$TMPDIR"

cd "$ROOT/vllm-src"
git fetch -q origin evict-deepseek-v4
git reset -q --hard FETCH_HEAD
echo "vLLM branch now at: $(git log --oneline -1)"
echo "deepseek_v4 refs left in quantization/__init__.py: $(grep -c deepseek_v4 vllm/model_executor/layers/quantization/__init__.py || true)"
echo "deepseek_v4 dir present: $([ -d vllm/models/deepseek_v4 ] && echo YES || echo no)"

source "$ROOT/vllm-src/.venv/bin/activate"
echo "vllm $(python -c 'import vllm;print(vllm.__version__)')  (editable: source edits are live)"

echo
echo "############ CONTROL: plugin disabled ############"
VLLM_PLUGINS="" python - <<'PY'
from vllm import ModelRegistry
a = set(ModelRegistry.get_supported_archs())
print("  DeepseekV4ForCausalLM in registry =", "DeepseekV4ForCausalLM" in a)
PY

echo
echo "############ PLUGIN ENABLED ############"
VLLM_PLUGINS=deepseek_v4 python - <<'PY'
import traceback, torch
from vllm.plugins import load_general_plugins
load_general_plugins()
from vllm import ModelRegistry

print("-- registration --")
for a in ("DeepseekV4ForCausalLM", "DSparkDraftModel", "DeepSeekV4MTPModel"):
    r = ModelRegistry.models.get(a)
    print(f"  {a:26} from={getattr(r,'module_name',None)}")

print("\n-- torch op namespaces --")
for ns in ("vllm", "vllm_deepseek_v4_plugin"):
    for op in ("fused_inv_rope_fp8_quant_kernel", "deepseek_v4_mega_moe_experts"):
        if getattr(getattr(torch.ops, ns), op, None) is not None:
            print(f"  {ns}::{op}")

print("\n-- full resolve + inspect --")
from vllm.config.model import ModelConfig
try:
    mc = ModelConfig(model="deepseek-ai/DeepSeek-V4-Flash", trust_remote_code=True,
                     skip_tokenizer_init=True, enforce_eager=True, model_impl="vllm")
    info, arch = ModelRegistry.inspect_model_cls(mc.architectures, mc)
    cls, _ = ModelRegistry.resolve_model_cls(mc.architectures, mc)
    print(f"  arch                = {arch}")
    print(f"  is_text_generation  = {info.is_text_generation_model}")
    print(f"  supports_pp         = {info.supports_pp}")
    print(f"  quantization        = {mc.quantization}")
    print(f"  SERVED BY           = {cls.__module__}.{cls.__name__}")
    assert cls.__module__.startswith("vllm_deepseek_v4_plugin"), "not the plugin!"
    print("  ==> PLUGIN SERVES THE MODEL, vLLM ships none of it")
except Exception:
    traceback.print_exc()
PY
echo
echo "=== DONE ==="
