# Datasets, Reward Functions, Evaluation, and Metrics

## Contents

- [1. Dataset Formats by Training Method](#1-dataset-formats-by-training-method): Lines 10-147
- [2. Writing Verifiable Reward Functions for GRPO](#2-writing-verifiable-reward-functions-for-grpo): Lines 148-175
- [3. Evaluation with `Sampler`](#3-evaluation-with-sampler): Lines 176-213
- [4. Metrics Logging (TensorBoard, W&B, Trajectory CSV)](#4-metrics-logging-tensorboard-wb-trajectory-csv): Lines 214-236

## 1. Dataset Formats by Training Method

Tunix accepts any Python iterable of batches, with
[Grain](https://github.com/google/grain)
(`grain.MapDataset` or `grain.DataLoader`) as the recommended high-throughput
input pipeline.

### A. SFT / LoRA / QLoRA (`PeftTrainer`)

Each batch must be a `tunix.sft.peft_trainer.TrainingInput`:

- `input_tokens`: `np.ndarray` of shape `[batch_size, max_seq_len]`, dtype
  `int32`
- `input_mask`: `np.ndarray` of shape `[batch_size, max_seq_len]`, dtype `bool`
  (`True` on target/completion tokens to include in loss, `False` on prompt and
  padding tokens; set `True` on all non-pad tokens for full-sequence loss).

Minimal Grain pipeline from any `(prompt, completion)` records:

```python
import grain
import numpy as np
from tunix.sft.peft_trainer import TrainingInput

def make_sft_dataset(records, tokenizer, max_seq_len, batch_size, num_epochs=1):
  pad_id = tokenizer.pad_id()
  bos_id = tokenizer.bos_id()
  eos_id = tokenizer.eos_id()

  def encode_record(row):
    prompt_ids = tokenizer.encode(row["prompt"])
    # Strip trailing EOS so the model is not trained to emit <eos> after prompt
    if prompt_ids and prompt_ids[-1] == eos_id:
      prompt_ids = prompt_ids[:-1]
    target_ids = tokenizer.encode(row["completion"])
    # Strip duplicate BOS on target and ensure EOS terminates the completion
    if target_ids and target_ids[0] == bos_id:
      target_ids = target_ids[1:]
    if not target_ids or target_ids[-1] != eos_id:
      target_ids = [*target_ids, eos_id]
    tokens = (prompt_ids + target_ids)[:max_seq_len]
    mask = ([False] * len(prompt_ids) + [True] * len(target_ids))[:max_seq_len]
    pad_len = max_seq_len - len(tokens)
    return TrainingInput(
        input_tokens=np.array(tokens + [pad_id] * pad_len, dtype=np.int32),
        input_mask=np.array(mask + [False] * pad_len, dtype=bool),
    )

  return (
      grain.MapDataset.source(records)
      .shuffle(seed=42)
      .map(encode_record)
      .batch(batch_size, drop_remainder=True)
      .repeat(num_epochs)
  )
```

For the built-in English-to-French translation demo (`mtnt/en-fr` via TFDS or
`Helsinki-NLP/opus-100` via Hugging Face):

```python
from tunix.examples.data import translation_dataset as data_lib

train_ds, val_ds = data_lib.create_datasets(
    dataset_name="mtnt/en-fr",
    global_batch_size=64,
    max_target_length=256,
    num_train_epochs=3,
    tokenizer=tokenizer,
)
```

Always pair `PeftTrainer` with `.with_gen_model_input_fn(gen_model_input_fn)`:

```python
from tunix.sft import peft_trainer, utils

def gen_model_input_fn(x: peft_trainer.TrainingInput):
  pad_mask = x.input_tokens != tokenizer.pad_id()
  return {
      "input_tokens": x.input_tokens,
      "input_mask": x.input_mask,
      "positions": utils.build_positions_from_mask(pad_mask),
      "attention_mask": utils.make_causal_attn_mask(pad_mask),
  }
```

### B. DPO / ORPO (`DPOTrainer`)

Yield `dpo_trainer.DataInput` batches when letting `DPOTrainer` tokenize:

```python
from tunix.sft.dpo import dpo_trainer

batch = dpo_trainer.DataInput(
    prompts=["Explain JAX jit in one sentence."],
    chosen_responses=["jax.jit compiles a Python function with XLA for fast TPU execution."],
    rejected_responses=["I don't know what JAX is."],
)
```

Or yield pre-tokenized `dpo_trainer.TrainingInput` (`prompt_ids` left-padded,
`chosen_ids` and `rejected_ids` right-padded).

### C. GRPO / PPO (`GRPOLearner` / `PPOLearner`)

Yield dictionaries where `"prompts"` holds the formatted prompt strings, and
any additional keys (such as `"question"` and `"answer"`) are forwarded as
keyword arguments to every reward function:

```python
import grain

TEMPLATE = """<start_of_turn>user
{system_prompt}

{question}<end_of_turn>
<start_of_turn>model
"""

dataset = (
    grain.MapDataset.source(raw_rows)
    .shuffle(seed=42)
    .map(lambda x: {
        "prompts": TEMPLATE.format(system_prompt=SYSTEM_PROMPT, question=x["question"]),
        "question": x["question"],
        "answer": x["answer"],
    })
    .batch(train_micro_batch_size)
)
```

> [!TIP]
> Match the chat template to your model family! Gemma 2/3 Instruct uses
> `<start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n`. Llama 3 and
> Qwen use their own Hugging Face chat templates
> (`tokenizer.apply_chat_template`).

## 2. Writing Verifiable Reward Functions for GRPO

Every reward function in `reward_fns=[fn1, fn2, ...]` has signature:

```python
def reward_fn(
    prompts: list[str],
    completions: list[str],
    **kwargs,  # Extra fields from dataset batch, e.g. answer=..., question=...
) -> list[float]:
```

Rules for reliable reward functions:

- Return a `list[float]` of the **exact same length as `completions`**.
- Never raise on malformed model outputs (wrap numeric parsing in `try/except`
  and return a penalty or `0.0`).
- Combine **format rewards** (exact + approximate tag matching so the model
  learns structure quickly even when initial answers are wrong) with
  **correctness rewards** (exact match + partial/numeric extraction).
- Inspect reward design in [scripts/train_grpo.py](../scripts/train_grpo.py) for
  a 4-function GSM8K reward suite (`match_format_exactly`,
  `match_format_approximately`, `check_answer`, `check_numbers`).

For weighted aggregation or custom logging across multiple reward functions,
subclass `tunix.rl.reward_manager.SequenceRewardManager` and register it with
`@tunix.rl.function_registry.register_reward_manager("name")`.

## 3. Evaluation with `Sampler`

Use `tunix.generate.sampler.Sampler` for deterministic greedy baselines and
post-training checks:

```python
from tunix.generate import sampler as sampler_lib

sampler = sampler_lib.Sampler(
    transformer=model,
    tokenizer=tokenizer,
    cache_config=sampler_lib.CacheConfig(
        cache_size=max_prompt_length + max_generation_steps + 256,
        num_layers=model_config.num_layers,
        num_kv_heads=model_config.num_kv_heads,
        head_dim=model_config.head_dim,
    ),
)

# Greedy evaluation (recommended for reproducible accuracy benchmarks)
out = sampler(
    input_strings=prompts,
    max_generation_steps=max_generation_steps,
    temperature=None,
    top_k=1,
    top_p=None,
    echo=False,
    eos_tokens=eos_tokens,
)
responses = out.text
```

Standard decoding presets from `examples/grpo_gemma.ipynb`:

- `greedy`: `{"temperature": None, "top_k": 1, "top_p": None}`
- `standard`: `{"temperature": 0.7, "top_k": 50, "top_p": 0.95}`
- `liberal`: `{"temperature": 0.85, "top_k": 2000, "top_p": 1.0}`

## 4. Metrics Logging (TensorBoard, W&B, Trajectory CSV)

Configure `tunix.sft.metrics_logger.MetricsLoggerOptions`:

```python
from tunix.sft import metrics_logger

metrics_logging_options = metrics_logger.MetricsLoggerOptions(
    log_dir="/tmp/tunix/tensorboard/run1",
    flush_every_n_steps=20,
)
```

- **TensorBoard:** Automatically receives train/eval loss, learning rate,
  perplexity, KL divergence, and per-reward-function metrics when `log_dir` is
  set (local path or `gs://` URI).
- **Weights & Biases:** If `wandb` is installed and `WANDB_API_KEY` is set,
  Tunix logs to W&B automatically. Uninstall or disable `wandb`
  (`WANDB_MODE=disabled`)
  in Colab or offline environments where W&B stalls RL cluster initialization.
- **Trajectory CSV Logging:** In agentic RL learners, setting
  `metrics_logging_options.log_dir` automatically enables
  `AsyncTrajectoryLogger` to persist prompts, completions, and rewards as CSV.
