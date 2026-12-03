---
name: tunix-llm-finetuning-tpu
description: >-
  Fine-tunes and post-trains open-weight LLMs (Gemma 2/3/4, Llama 3/3.1/3.2,
  Qwen 2.5/3/3.5) with Google Tunix (>= 0.1.8) on JAX and Flax NNX across Cloud
  TPUs. Covers Full SFT, LoRA and NF4 QLoRA via Qwix (PeftTrainer),
  preference alignment (DPO and ORPO via DPOTrainer), online reinforcement
  learning (GRPO, GSPO-Token, DAPO, Dr.GRPO, PPO via RLEngine and GRPOLearner,
  plus distributed RL via tunix.dist_rl), knowledge distillation,
  Grain/TFDS/Hugging Face data pipelines, Sampler evaluation, Orbax v1
  checkpointing, and merged Hugging Face safetensors export. Use when
  fine-tuning LLMs with Tunix, running LoRA/QLoRA or GRPO/DPO on Cloud TPUs,
  writing reward functions for Tunix RL, exporting merged LoRA safetensors, or
  debugging Tunix training jobs. Don't use for PyTorch/TRL or Unsloth training
  on Hugging Face Jobs, managed Vertex AI / Gemini Enterprise model tuning, or
  debugging Pathways GKE cluster infrastructure failures.
metadata:
  version: "1.0.0"
  category: AiAndMachineLearning
---

# LLM Fine-Tuning and Post-Training with Tunix

[Tunix](https://github.com/google/tunix) is Google's JAX-native post-training
library built on [Flax
NNX](https://flax.readthedocs.io/en/latest/nnx_basics.html),
Optax, Orbax, and Qwix. Use this skill to inspect the accelerator environment,
configure sharded model loading and LoRA/QLoRA, run SFT, DPO/ORPO, or GRPO
training on Cloud TPUs, evaluate with `Sampler`, and export merged Hugging
Face safetensors checkpoints.

> [!IMPORTANT]
> Always use **`flax.nnx`** with Tunix — never legacy `flax.linen`. All Tunix
> models, Qwix LoRA wrappers, Orbax checkpoint restores, and trainers operate on
> `flax.nnx.Module` and `nnx.state`.

## Skill Directory

All paths below are relative to this skill's directory (`SKILL_DIR`):

Path | Purpose
---- | -------
[scripts/check_env.py](scripts/check_env.py) | Preflight check for Python, JAX devices/HBM, Tunix/Flax/Qwix versions, auth, and recommended mesh (`--json`, `--help`)
[scripts/train_sft_qlora.py](scripts/train_sft_qlora.py) | Runnable Gemma 3 Full SFT / LoRA / NF4 QLoRA script adapted from the official `qlora_gemma.ipynb` (`--dry-run`, `--help`)
[scripts/train_grpo.py](scripts/train_grpo.py) | Runnable Gemma 3 GRPO LoRA math-reasoning script adapted from the official `grpo_gemma.ipynb` (`--dry-run`, `--help`)
[references/training-methods.md](references/training-methods.md) | SFT, LoRA/QLoRA, DPO/ORPO, GRPO/GSPO-Token/DAPO/Dr.GRPO, PPO, Distillation, Agentic RL, rollout engines, and batching config
[references/models-and-sharding.md](references/models-and-sharding.md) | Supported models, `AutoModel` vs `params_safetensors`, tokenizers, JAX meshes, collocated vs disaggregated RL, and HBM sizing
[references/lora-and-export.md](references/lora-and-export.md) | Qwix LoRA/QLoRA, per-family `module_path` regexes, sharding LoRA state, Orbax checkpointing/restore, and merged safetensors export
[references/data-and-evaluation.md](references/data-and-evaluation.md) | Grain/TFDS/HF/Kaggle datasets for SFT/DPO/GRPO, verifiable reward functions, `Sampler` evaluation, and TensorBoard/W&B metrics
[references/troubleshooting.md](references/troubleshooting.md) | Symptom -> cause -> fix tables for HBM OOM, KV cache errors, version mismatches, recompilations, and auth issues

## Prerequisites

| Requirement | Details |
| :--- | :--- |
| **Python** | Python **3.12+** in a virtualenv or conda environment |
| **Tunix + JAX** | TPU: `pip install "google-tunix[prod]>=0.1.8"` · CPU (dry-run/dev): `pip install "google-tunix>=0.1.8" "jax[cpu]"` |
| **Version guards** | Tunix `0.1.8+` requires `flax>=0.12.5` and `safetensors<0.8`; avoid `jax==0.7.2` (OSS performance regression) and `transformers==4.57.2` (known Tunix incompatibility) |
| **Model credentials** | Set `HF_TOKEN` (or run `huggingface-cli login`) for gated Hugging Face models like Gemma/Llama; set `KAGGLE_USERNAME` and `KAGGLE_KEY` for Kaggle models/datasets |
| **GCS access (optional)** | `pip install gcsfs` when loading checkpoints, datasets, or SentencePiece tokenizers from `gs://` |
| **vLLM rollout (optional)** | For high-throughput RL rollouts on TPU, install pinned `vllm` + `tpu-inference` (see [references/training-methods.md](references/training-methods.md#6-rollout-engines)) |

## Method Selection Guide

Choose the post-training method based on data availability and goal (see
[references/training-methods.md](references/training-methods.md) for full
configs and API templates):

| Method | Primary Trainer / Learner | Required Data | Best For |
| :--- | :--- | :--- | :--- |
| **Full SFT** | `PeftTrainer` | Tokenized `(input_tokens, input_mask)` via `TrainingInput` | Small models or large multi-chip TPU slices where full weight adaptation is needed |
| **LoRA / QLoRA SFT** | `PeftTrainer` + `qwix.LoraProvider` | Same `TrainingInput` as Full SFT | Default for instruction/domain adaptation on single-chip TPUs (`v6e-1`, `v5e-1`); NF4 QLoRA cuts HBM substantially |
| **DPO / ORPO** | `DPOTrainer` / `ORPOTrainer` | Preference triples `(prompts, chosen_responses, rejected_responses)` | Offline alignment to human or synthetic preferences without a reward model |
| **GRPO / GSPO-Token / DAPO / Dr.GRPO** | `GRPOLearner` / `DAPOLearner` / `DrGRPOLearner` + `RLEngine` | Prompts + extra columns for verifiable reward functions | Math, code, structured formatting, and verifiable reasoning tasks |
| **PPO** | `PPOLearner` + `RLEngine` | Prompts + reward model or reward functions + critic model | Online RL when a learned critic/value model is required |
| **Distributed RL (Multi-Host)** | `tunix.dist_rl` | Prompts + async rollout + optional `score_centering` | Multi-node Cloud TPU RL at scale with fault-tolerant worker orchestration |
| **Distillation** | `DistillationTrainer` | Teacher model + student model + tokenized inputs | Compressing a larger teacher into a smaller student via logit/feature/attention transfer |
| **Agentic RL** | `AgenticGRPOLearner` | Multi-turn TITO environments + tools + async rollout | Multi-turn tool-using agents and environment interaction |

## End-to-End Workflow

### Step 0: Verify Environment and Accelerator

Run the preflight script before downloading weights or starting a training run:

```bash
python SKILL_DIR/scripts/check_env.py
```

Confirm:

- Expected TPU devices appear (`jax.devices()` shows TPU devices, not CPU
  fallback).
- `google-tunix`, `flax`, `qwix`, `orbax-checkpoint`, and `grain` import cleanly
  without version warnings.
- `HF_TOKEN` or local Hugging Face cache is ready for gated models.
- Note the reported `RLCluster` / `RLEngine` API surface and recommended `(fsdp,
  tp)` mesh.

### Step 1: Load the Base Model on a JAX Mesh

1. Build a 2D `("fsdp", "tp")` mesh with `jax.sharding.AxisType.Auto` matching
   `len(jax.devices())` (for example `(1, 1)` on `v6e-1`, `(1, 4)` or `(2, 2)`
   on 4 chips, `(2, 4)` or `(1, 8)` on 8 chips).
2. Load the model inside `with jax.set_mesh(mesh):`:
   - **Gemma 3** (use direct safetensors loader — `AutoModel` may not cover all
     Gemma 3 variants in every release):
     ```python
     from huggingface_hub import snapshot_download
     import jax
     from tunix.models.gemma3 import model as gemma3_model
     from tunix.models.gemma3 import params_safetensors

     local_model_path = snapshot_download(
         repo_id="google/gemma-3-270m-it",
         ignore_patterns=["*.pth"],
     )
     config = gemma3_model.ModelConfig.gemma3_270m()
     mesh = jax.make_mesh(
         (1, 1),
         ("fsdp", "tp"),
         axis_types=(jax.sharding.AxisType.Auto,) * 2,
     )
     with jax.set_mesh(mesh):
       base_model = params_safetensors.create_model_from_safe_tensors(
           local_model_path, config, mesh
       )
     ```
   - **Gemma 4** (`E2B`, `E4B`, `12B`, `26B-A4B`, `31B`, multimodal
     Vision/Audio) and **Qwen 3.5** (`0.8B`, `2B` native hybrid GatedDeltaNet +
     Flash Attention; `35B-A3B`, `397B-A17B`): supported natively in Tunix
     `0.1.8+` via `tunix.models.gemma4` and `tunix.models.qwen3p5` (see
     [references/models-and-sharding.md](references/models-and-sharding.md)).
   - **Gemma 2, Llama 3/3.1/3.2, Qwen 2.5/3**: prefer
     `AutoModel.from_pretrained(model_id=..., mesh=mesh)`.
3. Load the tokenizer via `tunix.generate.tokenizer_adapter.Tokenizer`:
   - Prefer `Tokenizer(tokenizer_type="huggingface",
     tokenizer_path=local_model_path)` so it works offline from the downloaded
     model directory without requiring GCS access.
   - SentencePiece paths (`gs://gemma-data/tokenizers/tokenizer_gemma3.model`)
     are also supported when `gcsfs` and GCS access are available.
   - Read `generation_config.json` in `local_model_path` to collect all
     `eos_token_id` values (Gemma 3 uses multiple EOS tokens, e.g. `[1, 106]`).

See [references/models-and-sharding.md](references/models-and-sharding.md) for
the full model catalog and multi-chip sharding recipes.

### Step 2: Apply LoRA or NF4 QLoRA with Qwix (Recommended)

Tunix automatically detects Qwix LoRA layers (`nnx.LoRAParam`), freezes base
weights, trains only LoRA adapters, and saves lightweight LoRA-only checkpoints.

> [!WARNING]
> **Match `module_path` to the model architecture!**
> - **Gemma / Gemma 2 / Gemma 3**:
>   `".*q_einsum|.*kv_einsum|.*gate_proj|.*down_proj|.*up_proj|.*attn_vec_einsum"`
>   (or omit `attn_vec_einsum` for lighter SFT)
> - **Gemma 4**:
>   `".*q_einsum|.*kv_einsum|.*k_einsum|.*attn_vec_einsum|.*gate_proj|.*up_proj|.*down_proj"`
>   (includes `k_einsum` for `k_eq_v_global` global attention layers)
> - **Llama 3 / Qwen 2.5 / Qwen 3**:
>   `".*q_proj|.*k_proj|.*v_proj|.*o_proj|.*gate_proj|.*up_proj|.*down_proj"`
> - **Qwen 3.5 (hybrid Attention + GatedDeltaNet)**: add
>   `.*in_proj_qkv|.*in_proj_z|.*out_proj` to also adapt GatedDeltaNet blocks
>
> Always pass `rngs=nnx.Rngs(0)` to `qwix.apply_lora_to_model(...)` and re-shard
> the model state inside `with jax.set_mesh(mesh):`.

```python
from flax import nnx
import jax
import qwix

lora_provider = qwix.LoraProvider(
    module_path=".*q_einsum|.*kv_einsum|.*gate_proj|.*down_proj|.*up_proj",
    rank=16,
    alpha=32.0,
    # Uncomment both lines below for NF4 QLoRA:
    # weight_qtype="nf4",
    # tile_size=128,
)
lora_model = qwix.apply_lora_to_model(
    base_model, lora_provider, **base_model.get_model_input(), rngs=nnx.Rngs(0)
)
with jax.set_mesh(mesh):
  state = nnx.state(lora_model)
  pspecs = nnx.get_partition_spec(state)
  nnx.update(lora_model, jax.lax.with_sharding_constraint(state, pspecs))
```

See [references/lora-and-export.md](references/lora-and-export.md) for QLoRA
tuning, sharding verification, and export details.

### Step 3: Prepare and Validate the Dataset

Inspect a single batch before training so shape/key mismatches fail immediately
instead of after XLA compilation:

- **SFT (`PeftTrainer`)**: Yields `peft_trainer.TrainingInput(input_tokens=...,
  input_mask=...)` batches (integer arrays of shape `[batch, seq_len]` and
  boolean/0-1 loss masks). Pass a `gen_model_input_fn` using
  `tunix.sft.utils.build_positions_from_mask` and `make_causal_attn_mask`.
- **DPO / ORPO (`DPOTrainer`)**: Yields `dpo_trainer.DataInput(prompts=...,
  chosen_responses=..., rejected_responses=...)` (auto-tokenized by
  `DPOTrainer`) or pre-tokenized `dpo_trainer.TrainingInput`.
- **GRPO (`GRPOLearner`)**: Yields dictionaries containing `"prompts"` (list of
  formatted prompt strings) plus any extra columns (`"question"`, `"answer"`,
  etc.) forwarded as `**kwargs` to your reward functions.

See [references/data-and-evaluation.md](references/data-and-evaluation.md) for
complete Grain pipelines and reward function patterns.

### Step 4: Configure and Launch Training

#### Option A: SFT / LoRA / QLoRA (`PeftTrainer`)

Use [scripts/train_sft_qlora.py](scripts/train_sft_qlora.py) as a runnable
template (test first with `--dry-run` or `--max-steps 5`):

```python
import optax
from tunix.sft import metrics_logger, peft_trainer, utils

def gen_model_input_fn(x: peft_trainer.TrainingInput):
  pad_mask = x.input_tokens != tokenizer.pad_id()
  return {
      "input_tokens": x.input_tokens,
      "input_mask": x.input_mask,
      "positions": utils.build_positions_from_mask(pad_mask),
      "attention_mask": utils.make_causal_attn_mask(pad_mask),
  }

training_config = peft_trainer.TrainingConfig(
    eval_every_n_steps=20,
    max_steps=100,
    metrics_logging_options=metrics_logger.MetricsLoggerOptions(
        log_dir="/tmp/tunix/tensorboard/sft", flush_every_n_steps=20
    ),
    checkpoint_root_directory="/tmp/tunix/ckpts/sft",
)

trainer = peft_trainer.PeftTrainer(
    lora_model,
    optax.adamw(learning_rate=1e-3),  # Use ~1e-5 for full SFT, 1e-4..1e-3 for LoRA
    training_config,
).with_gen_model_input_fn(gen_model_input_fn)

with jax.set_mesh(mesh):
  trainer.train(train_ds, val_ds)
```

#### Option B: GRPO Online RL (`RLEngine` + `GRPOLearner`)

Use [scripts/train_grpo.py](scripts/train_grpo.py) as a runnable template (test
first with `--dry-run` or `--max-steps 2 --skip-eval`).

> [!NOTE]
> **Tunix `0.1.8+` vs. `0.1.7` API naming:** Starting in `google-tunix 0.1.8`,
> `RLEngine` and `GRPOLearner(rl_engine=..., ...)` are canonical (with
> backwards-compatible aliases `RLCluster = RLEngine` and `rl_cluster=`). On
> older `<= 0.1.7` installs, use `RLCluster` and `rl_cluster=`.

```python
import optax
from tunix.rl import rl_cluster as rl_engine_lib
from tunix.rl.grpo.grpo_learner import GRPOConfig, GRPOLearner
from tunix.rl.rollout import base_rollout

optimizer = optax.chain(
    optax.clip_by_global_norm(max_norm=0.1),
    optax.adamw(
        learning_rate=optax.schedules.warmup_cosine_decay_schedule(
            init_value=0.0,
            peak_value=3e-6,
            warmup_steps=max(1, int(0.1 * MAX_STEPS)),
            decay_steps=MAX_STEPS,
            end_value=0.0,
        ),
        b1=0.9,
        b2=0.99,
        weight_decay=0.1,
    ),
)

cluster_config = rl_engine_lib.ClusterConfig(
    role_to_mesh={
        rl_engine_lib.Role.ACTOR: mesh,
        rl_engine_lib.Role.REFERENCE: mesh,
        rl_engine_lib.Role.ROLLOUT: mesh,
    },
    rollout_engine="vanilla",
    offload_to_cpu=False,
    training_config=rl_engine_lib.RLTrainingConfig(
        actor_optimizer=optimizer,
        eval_every_n_steps=64,
        max_steps=MAX_STEPS,
        mini_batch_size=1,
        train_micro_batch_size=1,
        checkpoint_root_directory="/tmp/tunix/ckpts/grpo",
    ),
    rollout_config=base_rollout.RolloutConfig(
        max_prompt_length=256,
        max_tokens_to_generate=768,
        kv_cache_size=256 + 768 + 256,  # MUST be >= max_prompt_length + max_tokens_to_generate
        temperature=0.9,
        top_p=1.0,
        top_k=50,
        eos_tokens=eos_tokens,
    ),
)

rl_engine = rl_engine_lib.RLEngine(
    actor=lora_policy,
    reference=base_model,
    tokenizer=tokenizer,
    cluster_config=cluster_config,
)
grpo_learner = GRPOLearner(
    rl_engine=rl_engine,
    algo_config=GRPOConfig(
        num_generations=2,
        num_iterations=1,
        beta=0.08,
        epsilon=0.2,
    ),
    reward_fns=[match_format_exactly, check_answer],
)
grpo_learner.train(train_ds, val_ds)
```

### Step 5: Evaluate Before and After Training

Use `tunix.generate.sampler.Sampler` with a `CacheConfig` sized for
`max_prompt_length + max_generation_steps + buffer`:

```python
from tunix.generate import sampler as sampler_lib

sampler = sampler_lib.Sampler(
    transformer=lora_model,
    tokenizer=tokenizer,
    cache_config=sampler_lib.CacheConfig(
        cache_size=256,
        num_layers=config.num_layers,
        num_kv_heads=config.num_kv_heads,
        head_dim=config.head_dim,
    ),
)
out = sampler(
    input_strings=["Translate this into French:\nHello, my name is Morgane.\n"],
    max_generation_steps=32,
    temperature=None,  # Greedy decoding when top_p=None and top_k=1
    top_k=1,
    top_p=None,
    eos_tokens=eos_tokens,
)
print(out.text[0])
```

### Step 6: Restore LoRA Checkpoints and Export Merged Safetensors

1. Checkpoints are saved under `<ckpt_dir>/<step>/model_params` (for
   `PeftTrainer`) or `<ckpt_dir>/actor/<step>/model_params` (for `GRPOLearner`).
2. To merge LoRA adapters back into the base Hugging Face safetensors checkpoint
   for serving with vLLM, Transformers, or Ollama:
   ```python
   from tunix.models.gemma3 import params as gemma3_params

   gemma3_params.save_lora_merged_model_as_safetensors(
       local_model_path=local_model_path,
       output_dir="./gemma3-merged-safetensors",
       lora_model=lora_model,
       rank=RANK,
       alpha=ALPHA,
   )
   ```

See [references/lora-and-export.md](references/lora-and-export.md) for restoring
`nnx.LoRAParam` with `ocp.StandardCheckpointer` and exporting non-Gemma3 models.

## Running the Bundled Scripts

Both training scripts support `--help` and `--dry-run` (validates CLI arguments,
mesh math, and config without loading weights):

```bash
# 1. Inspect TPU environment, packages, and suggested mesh
python SKILL_DIR/scripts/check_env.py

# 2. Smoke-test Gemma 3 270M QLoRA SFT (5 steps)
python SKILL_DIR/scripts/train_sft_qlora.py \
  --model-id google/gemma-3-270m-it \
  --mode qlora \
  --dataset synthetic \
  --batch-size 4 \
  --max-steps 5 \
  --export-dir /tmp/tunix_test/sft_export

# 3. Smoke-test Gemma 3 1B GRPO LoRA on GSM8K (2 steps, skip full test eval)
python SKILL_DIR/scripts/train_grpo.py \
  --model-id google/gemma-3-1b-it \
  --dataset-source huggingface \
  --max-steps 2 \
  --num-generations 2 \
  --max-generation-steps 128 \
  --skip-eval \
  --export-dir /tmp/tunix_test/grpo_export
```

## Quick Troubleshooting

| Symptom | Most Likely Cause | First Fix |
| :--- | :--- | :--- |
| `ValueError: Total sampling steps ... must be less than the cache size` | `kv_cache_size` is too small | Set `kv_cache_size >= max_prompt_length + max_tokens_to_generate + 256` |
| HBM OOM during SFT or GRPO | Batch size, sequence length, or full weights exceed chip HBM | Switch to LoRA or NF4 QLoRA, lower `train_micro_batch_size`, reduce `kv_cache_size`, or enable `offload_to_cpu=True` |
| `AttributeError: module 'tunix.rl.rl_cluster' has no attribute 'RLEngine'` | Running `google-tunix<=0.1.7` | Upgrade to `google-tunix>=0.1.8`, or use `RLCluster` and `GRPOLearner(rl_cluster=...)` |
| Loss stays flat / LoRA has 0 trainable params | `module_path` regex does not match model layer names | Gemma 1–3: `q_einsum`/`kv_einsum`; Gemma 4: add `k_einsum`; Llama 3 / Qwen 2.5 / Qwen 3: `q_proj`/`k_proj`/`v_proj`/`o_proj`; Qwen 3.5: add `in_proj_qkv`/`in_proj_z`/`out_proj` |
| First step takes >10 min or repeated XLA recompiles | Variable prompt/batch shapes | Keep `max_prompt_length` fixed and ensure prompts do not exceed it |
| `401 Unauthorized` / gated repo error | Missing `HF_TOKEN` or unaccepted license | Accept model license on Hugging Face and export `HF_TOKEN` |

See [references/troubleshooting.md](references/troubleshooting.md) for the full
diagnostic catalog.
