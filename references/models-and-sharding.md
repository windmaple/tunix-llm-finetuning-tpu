# Models, Tokenizers, Sharding, and Hardware Sizing

## Contents

- [1. Supported Models](#1-supported-models): Lines 11-29
- [2. Loading Pretrained Models](#2-loading-pretrained-models): Lines 30-144
- [3. Tokenizer Setup](#3-tokenizer-setup): Lines 145-170
- [4. JAX Mesh and Sharding Recipes](#4-jax-mesh-and-sharding-recipes): Lines 171-234
- [5. HBM Sizing and Monitoring](#5-hbm-sizing-and-monitoring): Lines 235-257

## 1. Supported Models

Tunix ships native Flax NNX implementations for the following open-weight
families (and integrates with
[MaxText](https://github.com/AI-Hypercomputer/maxtext)
for large-scale optimized MoE and dense models):

| Family | Supported Sizes | Tunix Module |
| :--- | :--- | :--- |
| **Gemma / Gemma 1.1** | 2B, 7B | `tunix.models.gemma` |
| **Gemma 2** | 2B, 9B | `tunix.models.gemma` |
| **Gemma 3** | 270M, 1B, 4B, 12B, 27B | `tunix.models.gemma3` |
| **Gemma 4** | E2B, E4B, 12B, 26B-A4B (MoE), 31B (+ Vision/Audio multimodal) | `tunix.models.gemma4` |
| **Llama 3 / 3.1 / 3.2** | 1B, 3B, 8B, 70B, 405B | `tunix.models.llama3` |
| **Qwen 2.5** | 0.5B, 1.5B, 3B, 7B (+ Coder / Math) | `tunix.models.qwen2` |
| **DeepSeek-R1-Distill-Qwen** | 1.5B | `tunix.models.qwen2` |
| **Qwen 3** | 0.6B, 1.7B, 4B, 8B, 14B, 30B-A3B, 32B | `tunix.models.qwen3` |
| **Qwen 3.5** | 0.8B, 2B (native hybrid GatedDeltaNet + Flash Attn), 35B-A3B, 397B-A17B | `tunix.models.qwen3p5` |

## 2. Loading Pretrained Models

### Option A: `AutoModel.from_pretrained` (General Default)

Works for Hugging Face, Kaggle, GCS, and MaxText checkpoints:

```python
import jax
from tunix.models.automodel import AutoModel, ModelSource

mesh = jax.make_mesh(
    (1, 1),
    ("fsdp", "tp"),
    axis_types=(jax.sharding.AxisType.Auto,) * 2,
)

# Hugging Face (default)
model, local_model_path = AutoModel.from_pretrained(
    model_id="google/gemma-2-2b-it",
    mesh=mesh,
)

# GCS checkpoint
model, _ = AutoModel.from_pretrained(
    model_id="gemma2_2b_it",
    mesh=mesh,
    model_source=ModelSource.GCS,
    model_path="gs://my-bucket/gemma-2-2b-it",
)

# Kaggle (Gemma/Gemma 2 require intermediate_ckpt_dir for NNX conversion)
model, _ = AutoModel.from_pretrained(
    model_id="gemma2_2b_it",
    mesh=mesh,
    model_source=ModelSource.KAGGLE,
    model_path="google/gemma-2/flax/gemma2-2b-it",
    intermediate_ckpt_dir="/tmp/intermediate_ckpt",
)
```

### Option B: Direct Safetensors Loader (Recommended for Gemma 3)

For Gemma 3 models (`270m`, `1b`, `4b`, `12b`, `27b`), download safetensors
from Hugging Face and instantiate directly with `tunix.models.gemma3`:

```python
import json
import os
from huggingface_hub import snapshot_download
import jax
from tunix.models.gemma3 import model as gemma3_model
from tunix.models.gemma3 import params_safetensors

model_id = "google/gemma-3-1b-it"
local_model_path = snapshot_download(
    repo_id=model_id,
    ignore_patterns=["*.pth"],  # Skip PyTorch weights
)

# Pick matching ModelConfig
GEMMA3_CONFIGS = {
    "google/gemma-3-270m": gemma3_model.ModelConfig.gemma3_270m,
    "google/gemma-3-270m-it": gemma3_model.ModelConfig.gemma3_270m_it,
    "google/gemma-3-1b-pt": gemma3_model.ModelConfig.gemma3_1b_pt,
    "google/gemma-3-1b-it": gemma3_model.ModelConfig.gemma3_1b_it,
    "google/gemma-3-4b-pt": gemma3_model.ModelConfig.gemma3_4b_pt,
    "google/gemma-3-4b-it": gemma3_model.ModelConfig.gemma3_4b_it,
    "google/gemma-3-12b-pt": gemma3_model.ModelConfig.gemma3_12b_pt,
    "google/gemma-3-12b-it": gemma3_model.ModelConfig.gemma3_12b_it,
    "google/gemma-3-27b-pt": gemma3_model.ModelConfig.gemma3_27b_pt,
    "google/gemma-3-27b-it": gemma3_model.ModelConfig.gemma3_27b_it,
}
model_config = GEMMA3_CONFIGS[model_id]()

with jax.set_mesh(mesh):
  model = params_safetensors.create_model_from_safe_tensors(
      local_model_path, model_config, mesh
  )

# Collect EOS token IDs from generation_config.json
eos_tokens = []
gen_cfg_path = os.path.join(local_model_path, "generation_config.json")
if os.path.exists(gen_cfg_path):
  with open(gen_cfg_path) as f:
    raw_eos = json.load(f).get("eos_token_id", [])
    eos_tokens = [raw_eos] if isinstance(raw_eos, int) else list(raw_eos)
```

### Option C: Gemma 4 and Qwen 3.5 (Native in Tunix `0.1.8+`)

- **Gemma 4** (`tunix.models.gemma4`):
  - `ModelConfig` factories: `gemma4_e2b`, `gemma4_e2b_it`, `gemma4_e4b`,
    `gemma4_e4b_it`, `gemma4_12b`, `gemma4_12b_it`, `gemma4_26b_a4b`,
    `gemma4_31b`.
  - Supports multimodal Vision and Audio encoders, cross-layer KV sharing,
    Pallas Splash attention, `Gemma4ChatTemplateParser`,
    `params_safetensors.create_model_from_safe_tensors(...)`, and
    `params_safetensors.export_to_hf_state_dict(...)`.
  ```python
  from tunix.models.gemma4 import config as gemma4_config
  from tunix.models.gemma4 import params_safetensors as gemma4_st

  cfg = gemma4_config.ModelConfig.gemma4_e2b_it()
  with jax.set_mesh(mesh):
    model = gemma4_st.create_model_from_safe_tensors(local_model_path, cfg, mesh)
  ```
- **Qwen 3.5** (`tunix.models.qwen3p5`):
  - `ModelConfig` factories: `qwen3p5_0p8b` (`Qwen/Qwen3.5-0.8B`),
    `qwen3p5_2b` (`Qwen/Qwen3.5-2B`), `qwen3p5_35b_a3b`, `qwen3p5_397b_a17b`.
  - Uses a hybrid architecture combining chunkwise **GatedDeltaNet** linear
    attention layers and full Flash Attention layers, with sequence packing and
    native safetensors loading via
    `AutoModel.from_pretrained("Qwen/Qwen3.5-0.8B", mesh=mesh)`
    or `tunix.models.qwen3p5.params.create_model_from_safe_tensors(...)`.

## 3. Tokenizer Setup

Use `tunix.generate.tokenizer_adapter.Tokenizer`:

```python
from tunix.generate import tokenizer_adapter

# Option 1 (Recommended - works offline with local_model_path):
tokenizer = tokenizer_adapter.Tokenizer(
    tokenizer_type="huggingface",
    tokenizer_path=local_model_path,
)

# Option 2 (SentencePiece model file or GCS URI - requires gcsfs for gs://):
tokenizer = tokenizer_adapter.Tokenizer(
    tokenizer_type="sentencepiece",
    tokenizer_path="gs://gemma-data/tokenizers/tokenizer_gemma3.model",
)

if tokenizer.eos_id() not in eos_tokens:
  eos_tokens.append(tokenizer.eos_id())
```

Both options produce identical token IDs (`pad_id=0`, `eos_id=1`, `bos_id=2` for
Gemma 3), while Option 1 avoids external GCS reads.

## 4. JAX Mesh and Sharding Recipes

Tunix models shard weights along a 2D mesh with axis names `("fsdp", "tp")`.
Always create meshes with `axis_types=(jax.sharding.AxisType.Auto,) * 2` on
JAX >= 0.6 and enter `with jax.set_mesh(mesh):` during model loading, LoRA
sharding, and `PeftTrainer.train(...)`.

| Devices (`len(jax.devices())`) | Hardware Example | Suggested `("fsdp", "tp")` Mesh | Notes |
| :--- | :--- | :--- | :--- |
| 1 | TPU `v6e-1`, `v5e-1` | `(1, 1)` | Ideal for 270M–4B LoRA/QLoRA; 1B GRPO LoRA |
| 4 | TPU `v5litepod-4`, `v6e-4` | `(2, 2)` or `(1, 4)` | Use `(1, 4)` for larger models with high TP need, `(2, 2)` for balanced FSDP/TP |
| 8 | TPU `v6e-8`, `v5litepod-8` | `(2, 4)` or `(1, 8)` | Standard single-host TPU setup for 4B–27B models |
| 16+ | Multi-host TPU via Pathways/XPK | `(N // tp, tp)` (e.g. `(4, 4)`, `(8, 4)`) | See `docs/quickstart.md` Pathways section |

Dynamic helper used in `scripts/check_env.py`:

```python
import jax

def make_default_mesh(fsdp: int | None = None, tp: int | None = None):
  num_devices = len(jax.devices())
  if fsdp is not None and tp is not None:
    shape = (fsdp, tp)
  elif num_devices == 1:
    shape = (1, 1)
  elif num_devices == 2:
    shape = (1, 2)
  elif num_devices == 4:
    shape = (2, 2)
  elif num_devices % 4 == 0:
    shape = (num_devices // 4, 4)
  else:
    shape = (num_devices, 1)
  return jax.make_mesh(
      shape,
      ("fsdp", "tp"),
      axis_types=(jax.sharding.AxisType.Auto,) * 2,
  )
```

### Collocated vs. Disaggregated RL Meshes

- **Collocated (single chip or memory-constrained):** Assign the same `mesh` to
  `Role.ACTOR`, `Role.REFERENCE`, and `Role.ROLLOUT`. Execution runs
  sequentially (rollout -> logps -> train). Set `offload_to_cpu=True` in
  `ClusterConfig` if HBM is tight.
- **Disaggregated (multi-chip / high throughput):** Split `jax.devices()` into
  dedicated `rollout_mesh` and `train_mesh`:
  ```python
  import numpy as np
  from jax.sharding import Mesh
  from tunix.rl.rl_cluster import ClusterConfig, Role

  devices = jax.devices()
  split = len(devices) // 2
  rollout_mesh = Mesh(np.array(devices[:split]).reshape(split, 1), ("fsdp", "tp"))
  train_mesh = Mesh(np.array(devices[split:]).reshape(split, 1), ("fsdp", "tp"))
  role_to_mesh = {
      Role.ACTOR: train_mesh,
      Role.REFERENCE: train_mesh,
      Role.ROLLOUT: rollout_mesh,
  }
  ```

## 5. HBM Sizing and Monitoring

Use `tunix.sft.utils.show_hbm_usage()` (or inspect `device.memory_stats()`)
before and after loading models to track memory headroom:

```python
from tunix.sft.utils import show_hbm_usage

show_hbm_usage()
```

Rule-of-thumb memory budgets on TPU `v6e-1` (32 GiB HBM):

- **Gemma 3 270M:** Full SFT, LoRA, QLoRA, and GRPO all fit comfortably.
- **Gemma 3 1B:** LoRA/QLoRA SFT and GRPO LoRA (`num_generations=2`,
  `train_micro_batch_size=1`, `kv_cache_size=1280`) fit on a single `v6e-1`.
- **Gemma 3 4B+:** Use NF4 QLoRA (`weight_qtype="nf4", tile_size=128`) on
  single chip, or shard across `v6e-4` / `v6e-8`.

Measured reference from `examples/qlora_gemma.ipynb` (Gemma 3, `batch_size=64`):

- **Full weights:** ~43.26 GiB peak memory, ~1.22 s/step
- **NF4 QLoRA:** ~28.14 GiB peak memory (~35% less HBM), ~1.19 s/step
