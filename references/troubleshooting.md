# Troubleshooting Tunix Fine-Tuning

## Quick Symptom -> Fix Index

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `ValueError: Total sampling steps ... must be less than the cache size` | `kv_cache_size` (or `CacheConfig.cache_size`) is smaller than prompt + generation length | Set `kv_cache_size >= max_prompt_length + max_tokens_to_generate + 256` |
| `AttributeError: module 'tunix.rl.rl_cluster' has no attribute 'RLEngine'` | Code uses `0.1.8+` name `RLEngine` on `google-tunix<=0.1.7` | Upgrade to `google-tunix>=0.1.8`, or use `RLCluster` and `GRPOLearner(rl_cluster=...)` |
| `RESOURCE_EXHAUSTED` / HBM OOM | Model weights + optimizer state + KV cache exceed chip HBM | Enable LoRA or NF4 QLoRA, lower `train_micro_batch_size`, reduce `kv_cache_size` / `max_target_length`, set `offload_to_cpu=True`, or shard across more chips |
| LoRA loss never decreases / 0 LoRA params | `module_path` regex does not match layer names | Gemma 1–3: `q_einsum`/`kv_einsum`/`attn_vec_einsum`; Gemma 4: add `k_einsum`; Llama 3 / Qwen 2.5 / Qwen 3: `q_proj`/`k_proj`/`v_proj`/`o_proj`; Qwen 3.5: add `in_proj_qkv`/`in_proj_z`/`out_proj`. Verify `len(jax.tree.leaves(nnx.state(lora_model, nnx.LoRAParam))) > 0` |
| `sglang_jax` rollout error on `0.1.8+` | `sglang_jax` rollout backend was removed in Tunix `0.1.8` | Switch `rollout_engine` to `"vanilla"`, `"vanilla_v2"`, or `"vllm"` |
| `flax` compatibility errors on `0.1.8+` | `google-tunix 0.1.8+` requires `flax>=0.12.5` | Upgrade Flax: `pip install -U "flax>=0.12.5"` |
| `TypeError` or sharding mismatch after `qwix.apply_lora_to_model` | Newly added LoRA parameters are unsharded or mesh context not active | Re-shard inside `with jax.set_mesh(mesh):` via `nnx.get_partition_spec` and `jax.lax.with_sharding_constraint` |
| First step takes 5–10+ minutes or stalls repeatedly | XLA compilation on first step, or varying prompt lengths triggering recompilations | Wait up to 5 min on step 1; keep `max_prompt_length` and batch size fixed so prompts never overflow into new padded shapes |
| `GRPOLearner` stalls during initialization with `wandb` | Known W&B init stall in notebooks/Colab or offline TPU VMs | Set `WANDB_MODE=disabled` or uninstall `wandb` and rely on TensorBoard (`MetricsLoggerOptions`) |
| `401 Unauthorized` / `GatedRepoError` downloading Gemma or Llama | Missing `HF_TOKEN` or unaccepted repository terms | Accept the license on Hugging Face, export `HF_TOKEN`, or pass `--local-files-only` if weights are already cached |
| `ModuleNotFoundError` / `gcsfs` error loading `gs://gemma-data/tokenizers/...` | Missing `gcsfs` or no GCS credentials | Either `pip install gcsfs` or use `Tokenizer(tokenizer_type="huggingface", tokenizer_path=local_model_path)` |
| Slow training or unexpected regressions | Known broken dependency versions | Avoid `jax==0.7.2` (OSS performance regression) and `transformers==4.57.2` (known Tunix PR #795 bug) |
| `flax.linen` incompatibility errors | Mixing legacy Linen modules/variables with Tunix NNX | Always use `flax.nnx` (`nnx.Module`, `nnx.state`, `nnx.update`, `nnx.LoRAParam`) |
| `ValueError: Unsupported number of TPUs` | Hardcoded mesh branch in example notebooks (`NUM_TPUS in (1, 8)`) | Compute `(fsdp, tp)` dynamically from `len(jax.devices())` (see `references/models-and-sharding.md`) |

## Detailed Fixes

### 1. Diagnosing HBM OOM on TPU

1. Print live device memory before and after model load:
   ```python
   from tunix.sft.utils import show_hbm_usage
   show_hbm_usage()
   ```
2. Apply memory levers in order:
   - Switch from Full SFT to **LoRA**, then **NF4 QLoRA** (`weight_qtype="nf4",
     tile_size=128`).
   - Lower `train_micro_batch_size` (e.g. `4 -> 2 -> 1`) and keep
     `mini_batch_size` larger for automatic gradient accumulation.
   - Lower `max_target_length` (SFT) or `max_prompt_length` /
     `max_tokens_to_generate` / `kv_cache_size` (GRPO).
   - Set `max_inflight_computations=1` in `TrainingConfig` / `RLTrainingConfig`.
   - Enable `offload_to_cpu=True` in `ClusterConfig` for collocated RL.
   - Lower `rollout_vllm_hbm_utilization` (e.g. `0.2`) if using vLLM rollout in
     collocated mode.

### 2. Fixing GRPO Reward / KL Divergence Instability

- **Symptom:** Reward stays at `0.0` or KL divergence explodes.
- **Fixes:**
  - Verify `beta` is nonzero (start with `beta=0.04`–`0.08`).
  - Keep gradient clipping enabled: `optax.clip_by_global_norm(0.1)`.
  - Use a small peak learning rate (`1e-6`–`3e-6`) with 10% linear warmup.
  - Ensure `temperature` during GRPO rollout is high enough (`0.7`–`0.9`) so the
    `G = num_generations` responses differ; if all `G` completions get identical
    rewards, group-relative advantage is zero and no learning occurs.
  - Add a smooth/partial format reward (`match_format_approximately`) alongside
    sparse exact-answer rewards so the model receives gradient signal early.

### 3. Fixing Orbax Checkpoint Restore Errors

- Ensure `trained_ckpt_path` points to the `model_params` directory:
  - SFT: `<ckpt_dir>/<step>/model_params`
  - GRPO: `<ckpt_dir>/actor/<step>/model_params`
- When restoring LoRA-only checkpoints, build `abs_params` from
  `nnx.state(lora_model, nnx.LoRAParam)` (not full `nnx.state(lora_model)`).
- Pass `target=abs_params` to `ocp.StandardCheckpointer().restore(...)`.

### 4. Fixing `AutoModel` Gaps for Gemma 3

If `AutoModel.from_pretrained("google/gemma-3-...")` raises an unsupported
model or config error on your Tunix version, load Gemma 3 directly with:

```python
from tunix.models.gemma3 import model as gemma3_model
from tunix.models.gemma3 import params_safetensors

config = gemma3_model.ModelConfig.gemma3_1b_it()
with jax.set_mesh(mesh):
  model = params_safetensors.create_model_from_safe_tensors(
      local_model_path, config, mesh
  )
```

### 5. `safetensors` Version Conflict on JAX >= 0.9

If loading or saving safetensors fails with a JAX/Flax array error on JAX >=
0.9,
pin `safetensors<0.8` (matches Tunix's `pyproject.toml`).
