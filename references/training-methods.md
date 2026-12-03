# Tunix Training Methods and Rollout Configuration

This reference covers all post-training algorithms in Tunix, rollout engine
selection, and hierarchical batching configuration.

## Contents

- [1. Supervised Fine-Tuning (Full SFT, LoRA, QLoRA)](#1-supervised-fine-tuning-full-sft-lora-qlora): Lines 16-66
- [2. Preference Optimization (DPO and ORPO)](#2-preference-optimization-dpo-and-orpo): Lines 67-129
- [3. Online Reinforcement Learning (GRPO, GSPO-Token, DAPO, Dr.GRPO, PPO)](#3-online-reinforcement-learning-grpo-gspo-token-dapo-drgrpo-ppo): Lines 130-183
- [4. Knowledge Distillation](#4-knowledge-distillation): Lines 184-192
- [5. Agentic RL (Multi-Turn Tool Use)](#5-agentic-rl-multi-turn-tool-use): Lines 193-200
- [6. Rollout Engines](#6-rollout-engines): Lines 201-218
- [7. RL Batching Hierarchy](#7-rl-batching-hierarchy): Lines 219-239

## 1. Supervised Fine-Tuning (Full SFT, LoRA, QLoRA)

**Trainer:** `tunix.sft.peft_trainer.PeftTrainer`
**Config:** `tunix.sft.peft_trainer.TrainingConfig`

`PeftTrainer` handles Full SFT, LoRA, and NF4 QLoRA identically. When the input
`flax.nnx.Module` contains `nnx.LoRAParam` variables (injected via Qwix),
Tunix automatically freezes base weights, optimizes only LoRA parameters, and
writes lightweight LoRA checkpoints.

```python
import jax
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
    gradient_accumulation_steps=1,
    checkpoint_root_directory="/tmp/tunix/sft_ckpts",
    metrics_logging_options=metrics_logger.MetricsLoggerOptions(
        log_dir="/tmp/tunix/tb/sft",
        flush_every_n_steps=20,
    ),
    max_inflight_computations=2,  # Limits concurrent TPU steps to avoid HBM spikes
)

trainer = peft_trainer.PeftTrainer(
    model=model,  # base_model for Full SFT, or Qwix lora_model for LoRA/QLoRA
    optimizer=optax.adamw(learning_rate=1e-4),
    training_config=training_config,
).with_gen_model_input_fn(gen_model_input_fn)

with jax.set_mesh(mesh):
  trainer.train(train_ds, eval_ds)
```

**Recommended learning rates:**

- **Full SFT:** `1e-5` to `5e-5` with cosine decay + warmup.
- **LoRA / QLoRA:** `1e-4` to `1e-3` (10x higher than full SFT).

## 2. Preference Optimization (DPO and ORPO)

**Trainers:** `tunix.sft.dpo.dpo_trainer.DPOTrainer` (and top-level
`tunix.DPOTrainer`, `tunix.ORPOTrainer`)
**Config:** `DPOTrainingConfig` / `ORPOTrainingConfig`

### DPO (Direct Preference Optimization)

Requires a policy `model` and a frozen `ref_model` (if `model` is a LoRA model,
the frozen base model can be shared as `ref_model`, or pass `ref_model=None`
when using reference-free variants).

```python
import optax
from tunix.sft.dpo import dpo_trainer

dpo_config = dpo_trainer.DPOTrainingConfig(
    algorithm="dpo",
    beta=0.1,                  # KL penalty strength
    label_smoothing=0.0,       # >0 for cDPO smoothing
    max_prompt_length=512,
    max_response_length=512,
    eval_every_n_steps=50,
    max_steps=500,
    checkpoint_root_directory="/tmp/tunix/dpo_ckpts",
)

trainer = dpo_trainer.DPOTrainer(
    model=lora_model,
    ref_model=base_model,
    optimizer=optax.adamw(learning_rate=5e-5),
    training_config=dpo_config,
    tokenizer=tokenizer,       # Required when yielding raw strings via DataInput
)

with jax.set_mesh(mesh):
  trainer.train(train_ds, eval_ds)
```

### ORPO (Odds Ratio Preference Optimization)

ORPO combines SFT and preference alignment in a single stage with **no reference
model** (`ref_model=None`), saving significant HBM:

```python
orpo_config = dpo_trainer.DPOTrainingConfig(
    algorithm="orpo",
    lambda_orpo=0.1,
    max_prompt_length=512,
    max_response_length=512,
    eval_every_n_steps=50,
    max_steps=500,
)

trainer = dpo_trainer.DPOTrainer(
    model=lora_model,
    ref_model=None,
    optimizer=optax.adamw(learning_rate=5e-5),
    training_config=orpo_config,
    tokenizer=tokenizer,
)
```

## 3. Online Reinforcement Learning (GRPO, GSPO-Token, DAPO, Dr.GRPO, PPO)

All Tunix RL algorithms follow a two-layer architecture:

1. **`RLEngine` (canonical in `google-tunix >= 0.1.8`; aliased from legacy
   `RLCluster`)**: Manages models (`actor`, `reference`, optional
   `critic`/`reward`), meshes (`role_to_mesh`), weight synchronization, and the
   rollout engine.
2. **Learner (`GRPOLearner`, `DAPOLearner`, `DrGRPOLearner`, `PPOLearner`)**:
   Implements the advantage estimator, policy loss, and training loop driven by
   `AlgorithmConfig` and `reward_fns`.

### New RL Capabilities in Tunix `0.1.8+`

- **Graduated Distributed RL (`tunix.dist_rl`)**: Production multi-host RL
  orchestration scaling across thousands of Cloud TPU chips with Raiden
  weight sync, worker fault eviction, automatic re-dispatch, and recipes for
  GSM8K, FrozenLake, and DeepSWE.
- **Zero-TIM Canonical Pallas TPU Kernels**: Bitwise-identical logprobs between
  trainer and sampler on TPU for stable on-policy RL.
- **Score Centering (`score_centering`)**: Eliminates sampler–trainer
  distribution bias in disaggregated and off-policy GRPO via top-k logprob
  gradient correction.
- **Config renames (`0.1.8`)**: `max_seq_token_per_tpu` ->
  `max_seq_tokens_per_device`; `AlgorithmConfig.reward_manager` ->
  `reward_mode` (`"reward_fn"` / `"env"`).

### GRPO and Variants

| Variant | Class / Config | Key Difference |
| :--- | :--- | :--- |
| **GRPO** | `GRPOLearner` + `GRPOConfig(loss_algo="grpo")` | Standard group-relative advantage with PPO-style clipping (`epsilon`) and KL penalty (`beta`) |
| **GSPO-Token** | `GRPOLearner` + `GRPOConfig(loss_algo="gspo-token")` | Token-level Group Sequence Policy Optimization (improved stability for long CoT) |
| **DAPO** | `DAPOLearner` + `DAPOConfig` | Decoupled asymmetric clipping + dynamic sampling |
| **Dr.GRPO** | `DrGRPOLearner` + `DrGRPOConfig` | Removes length/std normalization bias in GRPO |
| **PPO** | `PPOLearner` + `PPOConfig` | Uses a learned `critic` value model and GAE advantages |

Key `GRPOConfig` hyperparameters:

- `num_generations` (`G`): Number of completions sampled per prompt (`2` for
  small smoke tests on `v6e-1`; `4`–`16` for real math/code RL).
- `num_iterations` (`mu`): Policy update epochs per generated batch (typically
  `1`).
- `beta`: KL divergence penalty against `reference` (`0.04`–`0.08`; keep nonzero
  unless deliberately running KL-free RL to prevent policy collapse).
- `epsilon`: Clipping threshold (`0.2`).

Key optimizer tips for GRPO:

- Use small learning rates (`1e-6` to `5e-6`) with linear warmup (5%–10% of
  `max_steps`) and cosine decay to `0`.
- Always clip gradients with `optax.clip_by_global_norm(0.1)` to keep KL
  divergence stable.

## 4. Knowledge Distillation

**Trainer:** `tunix.distillation.DistillationTrainer`
Supports logit distillation (`LogitStrategy`), feature distillation
(`FeatureProjectionStrategy`, `FeaturePoolingStrategy`), and attention transfer
(`AttentionTransferStrategy`, `AttentionProjectionStrategy`). See the official
[`examples/logit_distillation.ipynb`](https://github.com/google/tunix/blob/main/examples/logit_distillation.ipynb)
for a complete Gemma teacher-to-student recipe.

## 5. Agentic RL (Multi-Turn Tool Use)

**Learners:** `AgenticGRPOLearner` / `AgenticRLLearner`
Supports multi-turn environment interactions, tool calls, asynchronous rollouts
for continuous trajectory batching, and automatic CSV trajectory logging when
`metrics_logging_options.log_dir` is set. Note: async agentic learners do not
accept `data_shuffle_seed`.

## 6. Rollout Engines

Configure `ClusterConfig(rollout_engine=...)` (note: `sglang_jax` was removed
in Tunix `0.1.8`):

| Engine | Value | When to Use | Key Config Fields in `RolloutConfig` |
| :--- | :--- | :--- | :--- |
| **Vanilla** | `"vanilla"` | Single-host TPUs (`v6e-1`, `v5e-4`), LoRA/QLoRA RL, zero extra installs | `kv_cache_size >= max_prompt_length + max_tokens_to_generate`, `eos_tokens` |
| **Vanilla v2** | `"vanilla_v2"` | Higher-throughput continuous-batching `LLMEngine` (multi-rank DP, prefix caching, async scheduling; introduced in `0.1.8`) | `max_prompt_length`, `max_tokens_to_generate`, `eos_tokens` |
| **vLLM** | `"vllm"` | Large batch sizes, disaggregated multi-chip RL, agentic RL | `rollout_vllm_model_version`, `rollout_vllm_hbm_utilization`, `rollout_vllm_tpu_backend_type="jax"`, `rollout_vllm_init_with_random_weights=True` |
| **Mock** | `mock_rollout.MockRollout` | Benchmarking or debugging trainer pipelines without model rollout overhead | `min_generation_time`, `max_generation_time`, `length_distribution` |

> [!NOTE]
> LoRA support with `rollout_engine="vllm"` is under active development in
> Tunix.
> For LoRA/QLoRA GRPO on `v6e-1` or single-host TPUs, default to
> `rollout_engine="vanilla"`.

## 7. RL Batching Hierarchy

Tunix separates RL batching into three levels to avoid HBM OOM while maximizing
throughput:

1. **Global Batch Size** (derived, not set directly):
   `dataloader_batch_size * num_generations`.
   For example, 4 prompts/batch with `num_generations=4` gives global batch size
   `16`.
2. **`mini_batch_size`** (`RLTrainingConfig`):
   Controls how many optimizer updates occur per global RL step. Global batch
   size must be divisible by `mini_batch_size` (defaults to global batch size).
3. **Component Micro-Batch Sizes** (`RLTrainingConfig`):
   - `train_micro_batch_size`: Trainer step batch size. Gradient accumulation
     steps are automatically computed as `mini_batch_size //
     train_micro_batch_size`.
   - `compute_logps_micro_batch_size`: Forward-only log-prob computation batch
     size. Typically set to **2x–4x** `train_micro_batch_size`.
   - `rollout_micro_batch_size`: Input prompt batch size to vanilla rollout.
     Typically matches `compute_logps_micro_batch_size` (or omit for async
     agentic rollout).
