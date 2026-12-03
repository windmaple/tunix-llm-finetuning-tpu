# LoRA, QLoRA, Checkpointing, and Merged Safetensors Export

## Contents

- [1. Applying LoRA and NF4 QLoRA via Qwix](#1-applying-lora-and-nf4-qlora-via-qwix): Lines 10-84
- [2. Orbax Checkpointing and Resumption](#2-orbax-checkpointing-and-resumption): Lines 85-114
- [3. Restoring LoRA Weights into an NNX Model](#3-restoring-lora-weights-into-an-nnx-model): Lines 115-147
- [4. Exporting Merged LoRA Weights to Hugging Face Safetensors](#4-exporting-merged-lora-weights-to-hugging-face-safetensors): Lines 148-182

## 1. Applying LoRA and NF4 QLoRA via Qwix

Tunix uses [Qwix](https://github.com/google/qwix) to inject trainable low-rank
adapters (`flax.nnx.LoRAParam`) into an `nnx.Module`.

```python
from flax import nnx
import jax
import qwix

def apply_lora(
    base_model: nnx.Module,
    mesh: jax.sharding.Mesh,
    module_path: str,
    rank: int = 16,
    alpha: float = 32.0,
    quantize: bool = False,
    tile_size: int = 128,
) -> nnx.Module:
  kwargs = dict(module_path=module_path, rank=rank, alpha=alpha)
  if quantize:
    kwargs["weight_qtype"] = "nf4"
    kwargs["tile_size"] = tile_size
  lora_provider = qwix.LoraProvider(**kwargs)

  model_input = base_model.get_model_input()
  lora_model = qwix.apply_lora_to_model(
      base_model, lora_provider, **model_input, rngs=nnx.Rngs(0)
  )

  # Re-apply sharding constraints to the newly created LoRA parameters.
  with jax.set_mesh(mesh):
    state = nnx.state(lora_model)
    pspecs = nnx.get_partition_spec(state)
    sharded_state = jax.lax.with_sharding_constraint(state, pspecs)
    nnx.update(lora_model, sharded_state)

  return lora_model
```

### Target `module_path` Regexes by Model Family

Because Tunix model families use different attribute names for attention
projections, always pick the matching regex and verify that
`nnx.state(lora_model, nnx.LoRAParam)` is non-empty:

| Model Family | Attention & MLP `module_path` Regex | Notes |
| :--- | :--- | :--- |
| **Gemma / Gemma 2 / Gemma 3 (SFT / QLoRA)** | `".*q_einsum\|.*kv_einsum\|.*gate_proj\|.*down_proj\|.*up_proj"` | Matches `examples/qlora_gemma.ipynb` |
| **Gemma / Gemma 2 / Gemma 3 (GRPO / full attn)** | `".*q_einsum\|.*kv_einsum\|.*gate_proj\|.*down_proj\|.*up_proj\|.*attn_vec_einsum"` | Matches `examples/grpo_gemma.ipynb` (also adapts output projection) |
| **Gemma 4** | `".*q_einsum\|.*kv_einsum\|.*k_einsum\|.*attn_vec_einsum\|.*gate_proj\|.*up_proj\|.*down_proj"` | Includes `k_einsum` used by Gemma 4 global attention layers (`k_eq_v_global=True`) |
| **Llama 3 / 3.1 / 3.2** | `".*q_proj\|.*k_proj\|.*v_proj\|.*o_proj\|.*gate_proj\|.*up_proj\|.*down_proj"` | Attention uses `q_proj/k_proj/v_proj/o_proj` |
| **Qwen 2.5 / Qwen 3** | `".*q_proj\|.*k_proj\|.*v_proj\|.*o_proj\|.*gate_proj\|.*up_proj\|.*down_proj"` | Attention uses `q_proj/k_proj/v_proj/o_proj` |
| **Qwen 3.5 (hybrid Attention + GatedDeltaNet)** | `".*q_proj\|.*k_proj\|.*v_proj\|.*o_proj\|.*in_proj_qkv\|.*in_proj_z\|.*out_proj\|.*gate_proj\|.*up_proj\|.*down_proj"` | Adapts both full attention (`q/k/v/o_proj`), GatedDeltaNet (`in_proj_qkv/in_proj_z/out_proj`), and MLP layers |

Quick verification check right after `apply_lora`:

```python
lora_params = nnx.state(lora_model, nnx.LoRAParam)
num_lora_leaves = len(jax.tree.leaves(lora_params))
assert num_lora_leaves > 0, (
    "No LoRA parameters were created! Check module_path regex against "
    "nnx.display(base_model)."
)
```

### Hyperparameter Guidelines

- **SFT / QLoRA:** `rank=16`, `alpha=32.0` (2x rank), `tile_size=128` for NF4.
- **GRPO Reasoning:** `rank=64`, `alpha=64.0` (1x rank) for higher reasoning
  capacity.
- **Shared Backbone in RL:** When `actor=lora_policy` and `reference=base_model`
  share the same frozen base weights (created from `base_model`), Tunix avoids
  duplicating the full base weights in HBM.

## 2. Orbax Checkpointing and Resumption

Checkpointing is built into both `PeftTrainer` and `RLLearner` (`GRPOLearner`,
`PPOLearner`). Setting `checkpoint_root_directory` automatically saves
checkpoints and resumes from the latest step on restart.

```python
from orbax import checkpoint as ocp

checkpointing_options = ocp.CheckpointManagerOptions(
    save_interval_steps=500,
    max_to_keep=4,
)
```

> [!TIP]
> Starting in Tunix `0.1.8`,
> `tunix.sft.checkpoint_options.TunixCheckpointingOptions`
> is the canonical Orbax v1 checkpoint configuration (supporting
> `FixedIntervalPolicy`, `ContinuousCheckpointingPolicy`, `LatestN`, and
> `enable_async_checkpointing=True`). `ocp.CheckpointManagerOptions` also
> remains supported for backwards compatibility.

### Checkpoint Directory Layout

- **`PeftTrainer` (SFT / DPO):**
  `<checkpoint_root_directory>/<step>/model_params`
- **`GRPOLearner` / `PPOLearner` (RL):**
  `<checkpoint_root_directory>/actor/<step>/model_params`

## 3. Restoring LoRA Weights into an NNX Model

After training finishes (or in a separate evaluation/export script), restore
only the `nnx.LoRAParam` subtree into `lora_model`:

```python
import os
from flax import nnx
import jax
from orbax import checkpoint as ocp

def restore_lora_checkpoint(lora_model: nnx.Module, ckpt_model_params_dir: str):
  abs_params = jax.tree.map(
      lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype),
      nnx.state(lora_model, nnx.LoRAParam),
  )
  checkpointer = ocp.StandardCheckpointer()
  trained_lora_params = checkpointer.restore(
      ckpt_model_params_dir, target=abs_params
  )
  nnx.update(
      lora_model,
      jax.tree.map(
          lambda a, b: b,
          nnx.state(lora_model, nnx.LoRAParam),
          trained_lora_params,
      ),
  )
```

For GRPO checkpoints, pass:
`os.path.join(ckpt_dir, "actor", str(step), "model_params")`.

## 4. Exporting Merged LoRA Weights to Hugging Face Safetensors

Merging LoRA adapters into the original base safetensors produces a standard
Hugging Face model directory (`model.safetensors`, `config.json`, tokenizer
files, `generation_config.json`) with zero inference overhead.

### Gemma 3

```python
from tunix.models.gemma3 import params as gemma3_params

gemma3_params.save_lora_merged_model_as_safetensors(
    local_model_path=local_model_path,
    output_dir="./gemma3-1b-it-merged",
    lora_model=lora_model,
    rank=RANK,
    alpha=ALPHA,
)
```

### Other Model Families (Llama 3, Qwen 2.5, Qwen 3, Gemma 2)

Check `<model_family>.params.save_lora_merged_model_as_safetensors(...)` or use
the generic saver
`tunix.models.safetensors_saver.save_lora_merged_model_as_safetensors(...)`
with the family's `state_key_transform_fn` and optional `transpose_rules`.

> [!NOTE]
> `save_lora_merged_model_as_safetensors` reads `model.safetensors` from
> `local_model_path` (single-file checkpoints like Gemma 3 270M and 1B), adds
> `(lora_a @ lora_b) * (alpha / rank)` in base dtype, writes the merged
> `model.safetensors` to `output_dir`, and copies all non-safetensors metadata
> files (`config.json`, tokenizer files, etc.). For sharded multi-file
> checkpoints (e.g. 12B/27B), check whether the model family's `params.py`
> supports sharded safetensors or export via Orbax.
