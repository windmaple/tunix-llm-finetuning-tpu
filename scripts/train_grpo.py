#!/usr/bin/env python3
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Gemma 3 GRPO LoRA math reasoning post-training with Tunix + Flax NNX.

Adapted from
https://github.com/google/tunix/blob/main/examples/grpo_gemma.ipynb.
Uses RLEngine / rl_engine= on google-tunix >= 0.1.8 and falls back to
RLCluster / rl_cluster= on google-tunix <= 0.1.7.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import re
import shutil
from typing import Any

GEMMA3_CONFIG_MAP = {
    "google/gemma-3-270m": "gemma3_270m",
    "google/gemma-3-270m-it": "gemma3_270m_it",
    "google/gemma-3-1b-pt": "gemma3_1b_pt",
    "google/gemma-3-1b-it": "gemma3_1b_it",
    "google/gemma-3-4b-pt": "gemma3_4b_pt",
    "google/gemma-3-4b-it": "gemma3_4b_it",
    "google/gemma-3-12b-pt": "gemma3_12b_pt",
    "google/gemma-3-12b-it": "gemma3_12b_it",
}

REASONING_START = "<reasoning>"
REASONING_END = "</reasoning>"
SOLUTION_START = "<answer>"
SOLUTION_END = "</answer>"

SYSTEM_PROMPT = (
    "You are given a problem. First, think about the problem and provide your "
    f"reasoning. Place it between {REASONING_START} and {REASONING_END}. Then, "
    "provide the final answer (i.e., just one numerical value) between "
    f"{SOLUTION_START} and {SOLUTION_END}."
)

CHAT_TEMPLATE = """<start_of_turn>user
{system_prompt}

{question}<end_of_turn>
<start_of_turn>model
"""

MATCH_FORMAT = re.compile(
    rf"^[\s]{{0,}}"
    rf"{REASONING_START}.+?{REASONING_END}.*?"
    rf"{SOLUTION_START}(.+?){SOLUTION_END}"
    rf"[\s]{{0,}}$",
    flags=re.MULTILINE | re.DOTALL,
)

MATCH_NUMBERS = re.compile(
    rf"{SOLUTION_START}.*?([\d\.]{{1,}})",
    flags=re.MULTILINE | re.DOTALL,
)

SYNTHETIC_MATH_ROWS = [
    {
        "question": (
            "Janet has 3 apples and buys 4 more. How many apples does she have?"
        ),
        "answer": "3 + 4 = 7 #### 7",
    },
    {
        "question": (
            "A train travels 60 miles per hour for 2 hours. How many miles does"
            " it travel?"
        ),
        "answer": "60 * 2 = 120 #### 120",
    },
    {
        "question": (
            "Sam had 15 stickers and gave 6 to his sister. How many stickers"
            " remain?"
        ),
        "answer": "15 - 6 = 9 #### 9",
    },
    {
        "question": (
            "There are 4 boxes with 8 pencils in each box. How many pencils are"
            " there in total?"
        ),
        "answer": "4 * 8 = 32 #### 32",
    },
    {
        "question": "A book costs 12 dollars. How much do 5 books cost?",
        "answer": "12 * 5 = 60 #### 60",
    },
    {
        "question": (
            "Mia baked 24 cookies and shared them equally among 6 friends. How"
            " many cookies does each friend get?"
        ),
        "answer": "24 / 6 = 4 #### 4",
    },
    {
        "question": (
            "A garden has 9 red roses and 14 yellow roses. How many roses are"
            " in the garden?"
        ),
        "answer": "9 + 14 = 23 #### 23",
    },
    {
        "question": (
            "Tom ran 5 kilometers on Monday and 7 kilometers on Tuesday. How"
            " many kilometers did he run in total?"
        ),
        "answer": "5 + 7 = 12 #### 12",
    },
]


def extract_hash_answer(text: str) -> str | None:
  """Extracts the final numeric answer after '####' in GSM8K answers."""
  if "####" not in text:
    return None
  return text.split("####")[1].strip()


def match_format_exactly(prompts, completions, **kwargs) -> list[float]:
  """Rewards completions that match the exact <reasoning>/<answer> schema."""
  del prompts, kwargs
  return [
      0.0 if MATCH_FORMAT.search(response) is None else 3.0
      for response in completions
  ]


def match_format_approximately(prompts, completions, **kwargs) -> list[float]:
  """Scores completions by presence and count of required XML tags."""
  del prompts, kwargs
  scores = []
  for response in completions:
    score = 0.0
    score += 0.5 if response.count(REASONING_START) == 1 else -0.5
    score += 0.5 if response.find(REASONING_START) == 0 else -0.5
    score += 0.5 if response.count(REASONING_END) == 1 else -0.5
    score += 0.5 if response.count(SOLUTION_START) == 1 else -0.5
    score += 0.5 if response.count(SOLUTION_END) == 1 else -0.5
    scores.append(score)
  return scores


def check_answer(prompts, completions, answer, **kwargs) -> list[float]:
  """Scores exact and ratio-based numerical accuracy inside <answer> tags."""
  del prompts, kwargs
  extracted = [
      guess.group(1)
      if r is not None and (guess := MATCH_FORMAT.search(r)) is not None
      else None
      for r in completions
  ]
  scores = []
  for guess, true_answer in zip(extracted, answer):
    if guess is None or true_answer is None:
      scores.append(0.0)
      continue
    if guess == true_answer:
      scores.append(3.0)
    elif guess.strip() == true_answer.strip():
      scores.append(1.5)
    else:
      try:
        ratio = float(guess) / float(true_answer)
        if 0.9 <= ratio <= 1.1:
          scores.append(0.5)
        elif 0.8 <= ratio <= 1.2:
          scores.append(0.25)
        else:
          scores.append(-1.0)
      except (ValueError, ZeroDivisionError):
        scores.append(-0.5)
  return scores


def check_numbers(prompts, completions, answer, **kwargs) -> list[float]:
  """Extracts the first number after <answer> and checks numeric equality."""
  del prompts, kwargs
  extracted = [
      guess.group(1) if (guess := MATCH_NUMBERS.search(r)) is not None else None
      for r in completions
  ]
  scores = []
  for guess, true_answer in zip(extracted, answer):
    if guess is None or true_answer is None:
      scores.append(0.0)
      continue
    try:
      scores.append(
          1.5 if float(guess.strip()) == float(true_answer.strip()) else 0.0
      )
    except ValueError:
      scores.append(0.0)
  return scores


def parse_args() -> argparse.Namespace:
  """Parses CLI arguments for Gemma 3 GRPO LoRA training."""
  parser = argparse.ArgumentParser(
      description="Train Gemma 3 with Tunix GRPO LoRA on GSM8K math reasoning."
  )
  parser.add_argument(
      "--model-id",
      default="google/gemma-3-1b-it",
      choices=sorted(GEMMA3_CONFIG_MAP.keys()),
      help="Hugging Face Gemma 3 model ID.",
  )
  parser.add_argument(
      "--dataset-source",
      default="huggingface",
      choices=["huggingface", "tfds", "kaggle", "synthetic"],
      help="GSM8K data source ('synthetic' runs offline for fast smoke tests).",
  )
  parser.add_argument("--data-dir", default="/tmp/tunix_grpo/data")
  parser.add_argument("--train-micro-batch-size", type=int, default=1)
  parser.add_argument("--num-batches", type=int, default=64)
  parser.add_argument("--train-fraction", type=float, default=0.9)
  parser.add_argument("--num-epochs", type=int, default=1)
  parser.add_argument("--max-steps", type=int, default=None)
  parser.add_argument("--eval-every", type=int, default=32)
  parser.add_argument("--num-generations", type=int, default=2)
  parser.add_argument("--num-iterations", type=int, default=1)
  parser.add_argument("--beta", type=float, default=0.08)
  parser.add_argument("--epsilon", type=float, default=0.2)
  parser.add_argument("--max-prompt-length", type=int, default=256)
  parser.add_argument("--max-generation-steps", type=int, default=512)
  parser.add_argument("--temperature", type=float, default=0.9)
  parser.add_argument("--top-p", type=float, default=1.0)
  parser.add_argument("--top-k", type=int, default=50)
  parser.add_argument("--rank", type=int, default=64)
  parser.add_argument("--alpha", type=float, default=64.0)
  parser.add_argument("--lr", type=float, default=3e-6)
  parser.add_argument("--weight-decay", type=float, default=0.1)
  parser.add_argument("--max-grad-norm", type=float, default=0.1)
  parser.add_argument(
      "--module-path",
      default=(
          ".*q_einsum|.*kv_einsum|.*gate_proj|.*down_proj|.*up_proj|"
          ".*attn_vec_einsum"
      ),
  )
  parser.add_argument(
      "--mesh",
      default=None,
      help="Explicit 2D mesh shape 'fsdp,tp' (e.g. '1,1' or '1,4').",
  )
  parser.add_argument("--tokenizer-path", default=None)
  parser.add_argument("--ckpt-dir", default="/tmp/tunix_grpo/ckpts")
  parser.add_argument("--log-dir", default="/tmp/tunix_grpo/tensorboard")
  parser.add_argument("--save-interval-steps", type=int, default=500)
  parser.add_argument("--max-to-keep", type=int, default=4)
  parser.add_argument("--eval-batches", type=int, default=8)
  parser.add_argument("--skip-eval", action="store_true")
  parser.add_argument("--offload-to-cpu", action="store_true")
  parser.add_argument("--export-dir", default=None)
  parser.add_argument(
      "--overwrite",
      action="store_true",
      help="Allow overwriting a non-empty --export-dir.",
  )
  parser.add_argument("--local-files-only", action="store_true")
  parser.add_argument("--dry-run", action="store_true")
  return parser.parse_args()


def _resolve_mesh_shape(
    mesh_arg: str | None, num_devices: int
) -> tuple[int, int]:
  """Resolves a 2D (fsdp, tp) mesh shape from CLI args or device count."""
  if mesh_arg:
    parts = [int(p.strip()) for p in mesh_arg.split(",")]
    if len(parts) != 2 or parts[0] * parts[1] > num_devices:
      raise ValueError(
          f"--mesh '{mesh_arg}' invalid for {num_devices} available devices."
      )
    return (parts[0], parts[1])
  if num_devices <= 1:
    return (1, 1)
  if num_devices == 2:
    return (1, 2)
  if num_devices == 4:
    return (2, 2)
  if num_devices % 4 == 0:
    return (num_devices // 4, 4)
  return (num_devices, 1)


def _validate_export_dir(export_dir: str | None, overwrite: bool) -> None:
  """Fails fast if export_dir is unsafe or non-empty without --overwrite."""
  if not export_dir:
    return
  resolved = os.path.abspath(export_dir)
  if resolved in (
      os.path.sep,
      os.path.abspath(os.path.expanduser("~")),
      os.path.abspath(os.getcwd()),
  ):
    raise ValueError(
        f"Refusing to use {export_dir!r} ({resolved}) as --export-dir."
    )
  if os.path.exists(export_dir):
    if not os.path.isdir(export_dir):
      raise ValueError(
          f"--export-dir {export_dir!r} exists and is not a directory."
      )
    if os.listdir(export_dir) and not overwrite:
      raise FileExistsError(
          f"--export-dir {export_dir!r} already exists and is non-empty. "
          "Pass --overwrite to replace its contents."
      )


def _load_gsm8k_dataset(source: str, data_dir: str, split: str):
  """Loads and formats GSM8K prompts and answers as a Grain MapDataset."""
  import grain  # pylint: disable=import-outside-toplevel

  os.makedirs(data_dir, exist_ok=True)
  if source == "synthetic":
    data = SYNTHETIC_MATH_ROWS * 8
  elif source == "huggingface":
    import datasets  # pylint: disable=import-outside-toplevel

    data = datasets.load_dataset("openai/gsm8k", "main", split=split)
  elif source == "tfds":
    import tensorflow_datasets as tfds  # pylint: disable=import-outside-toplevel
    import tensorflow_datasets.text.gsm8k  # pylint: disable=import-outside-toplevel,unused-import

    data = tfds.data_source(
        "gsm8k",
        split=split,
        data_dir=data_dir,
        builder_kwargs={"file_format": tfds.core.FileFormat.ARRAY_RECORD},
        download=True,
    )
  elif source == "kaggle":
    import kagglehub  # pylint: disable=import-outside-toplevel

    src = pathlib.Path(
        kagglehub.dataset_download("thedevastator/grade-school-math-8k-q-a")
    )
    csv_path = src / f"main_{split}.csv"
    with open(csv_path, newline="", encoding="utf-8") as f:
      data = [
          {"question": row["question"], "answer": row["answer"]}
          for row in csv.DictReader(f)
      ]
  else:
    raise ValueError(f"Unknown dataset source: {source}")

  def _as_text(v: Any) -> str:
    return v if isinstance(v, str) else v.decode("utf-8")

  return (
      grain.MapDataset.source(data)
      .shuffle(seed=42)
      .map(
          lambda x: {
              "prompts": CHAT_TEMPLATE.format(
                  system_prompt=SYSTEM_PROMPT,
                  question=_as_text(x["question"]),
              ),
              "question": _as_text(x["question"]),
              "answer": extract_hash_answer(_as_text(x["answer"])),
          }
      )
  )


def _evaluate_greedy(
    dataset: Any,
    model: Any,
    model_config: Any,
    tokenizer: Any,
    eos_tokens: list[int],
    max_prompt_length: int,
    max_generation_steps: int,
) -> dict[str, float]:
  """Runs greedy Sampler evaluation and computes answer and format accuracy."""
  from tunix.generate import sampler as sampler_lib  # pylint: disable=import-outside-toplevel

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
  corr = 0
  corr_format = 0
  total = 0
  for batch in dataset:
    prompts = list(batch["prompts"])
    answers = list(batch["answer"])
    out = sampler(
        input_strings=prompts,
        max_generation_steps=max_generation_steps,
        temperature=None,
        top_k=1,
        top_p=None,
        echo=False,
        eos_tokens=eos_tokens,
    )
    for response, answer in zip(out.text, answers):
      total += 1
      if MATCH_FORMAT.search(response) is not None:
        corr_format += 1
      guess_match = MATCH_NUMBERS.search(response)
      if guess_match is not None and answer is not None:
        try:
          if float(guess_match.group(1).strip()) == float(answer.strip()):
            corr += 1
        except ValueError:
          pass
  return {
      "total": total,
      "accuracy_pct": (corr / total * 100.0) if total else 0.0,
      "format_accuracy_pct": (corr_format / total * 100.0) if total else 0.0,
  }


def main() -> int:
  """Executes Gemma 3 GRPO LoRA training, evaluation, and safetensors export."""
  args = parse_args()
  kv_cache_size = args.max_prompt_length + args.max_generation_steps + 256
  if args.max_steps is not None:
    max_steps = args.max_steps
  else:
    max_steps = max(
        1,
        int(
            args.num_batches
            * args.num_iterations
            * args.train_fraction
            * args.num_epochs
        ),
    )
  warmup_steps = max(1, int(0.1 * max_steps)) if max_steps > 1 else 0

  plan = {
      "model_id": args.model_id,
      "dataset_source": args.dataset_source,
      "max_steps": max_steps,
      "warmup_steps": warmup_steps,
      "num_generations": args.num_generations,
      "num_iterations": args.num_iterations,
      "beta": args.beta,
      "epsilon": args.epsilon,
      "max_prompt_length": args.max_prompt_length,
      "max_generation_steps": args.max_generation_steps,
      "kv_cache_size": kv_cache_size,
      "lora_rank": args.rank,
      "lora_alpha": args.alpha,
      "ckpt_dir": args.ckpt_dir,
      "export_dir": args.export_dir,
      "overwrite": args.overwrite,
  }
  print("GRPO execution plan:")
  print(json.dumps(plan, indent=2))
  if args.dry_run:
    print("Dry run complete; exiting before model load.")
    return 0

  _validate_export_dir(args.export_dir, args.overwrite)

  if not os.environ.get("WANDB_API_KEY"):
    os.environ.setdefault("WANDB_MODE", "disabled")

  from flax import nnx  # pylint: disable=import-outside-toplevel
  from huggingface_hub import snapshot_download  # pylint: disable=import-outside-toplevel
  import jax  # pylint: disable=import-outside-toplevel
  import optax  # pylint: disable=import-outside-toplevel
  from orbax import checkpoint as ocp  # pylint: disable=import-outside-toplevel
  import qwix  # pylint: disable=import-outside-toplevel
  from tunix.generate import tokenizer_adapter as tokenizer_lib  # pylint: disable=import-outside-toplevel
  from tunix.models.gemma3 import model as gemma3_model_lib  # pylint: disable=import-outside-toplevel
  from tunix.models.gemma3 import params as gemma3_params  # pylint: disable=import-outside-toplevel
  from tunix.models.gemma3 import params_safetensors as params_safetensors_lib  # pylint: disable=import-outside-toplevel
  from tunix.rl import rl_cluster as rl_cluster_lib  # pylint: disable=import-outside-toplevel
  from tunix.rl.grpo import grpo_learner as grpo_learner_lib  # pylint: disable=import-outside-toplevel
  from tunix.rl.rollout import base_rollout  # pylint: disable=import-outside-toplevel
  from tunix.sft import metrics_logger  # pylint: disable=import-outside-toplevel

  os.makedirs(args.ckpt_dir, exist_ok=True)
  os.makedirs(args.log_dir, exist_ok=True)

  devices = jax.devices()
  mesh_shape = _resolve_mesh_shape(args.mesh, len(devices))
  print(f"Using JAX devices={len(devices)}, mesh={mesh_shape} ('fsdp', 'tp')")
  mesh = jax.make_mesh(
      mesh_shape,
      ("fsdp", "tp"),
      axis_types=(jax.sharding.AxisType.Auto,) * 2,
  )

  # Load dataset
  full_train = _load_gsm8k_dataset(
      args.dataset_source, os.path.join(args.data_dir, "train"), "train"
  ).batch(args.train_micro_batch_size)[: args.num_batches]
  if args.train_fraction >= 1.0 or len(full_train) < 2:
    train_dataset = full_train.repeat(args.num_epochs)
    val_dataset = None
  else:
    split_idx = max(1, int(len(full_train) * args.train_fraction))
    train_dataset = full_train[:split_idx].repeat(args.num_epochs)
    val_dataset = full_train[split_idx:].repeat(args.num_epochs)

  test_dataset = _load_gsm8k_dataset(
      args.dataset_source, os.path.join(args.data_dir, "test"), "test"
  ).batch(args.train_micro_batch_size)[: args.eval_batches]

  # Load base model and tokenizer
  local_model_path = snapshot_download(
      repo_id=args.model_id,
      ignore_patterns=["*.pth"],
      local_files_only=args.local_files_only,
  )
  eos_tokens: list[int] = []
  gen_cfg_path = os.path.join(local_model_path, "generation_config.json")
  if os.path.exists(gen_cfg_path):
    with open(gen_cfg_path, encoding="utf-8") as f:
      raw_eos = json.load(f).get("eos_token_id", [])
      eos_tokens = [raw_eos] if isinstance(raw_eos, int) else list(raw_eos)

  if args.tokenizer_path:
    tokenizer = tokenizer_lib.Tokenizer(
        tokenizer_type="sentencepiece", tokenizer_path=args.tokenizer_path
    )
  else:
    tokenizer = tokenizer_lib.Tokenizer(
        tokenizer_type="huggingface", tokenizer_path=local_model_path
    )
  if tokenizer.eos_id() not in eos_tokens:
    eos_tokens.append(tokenizer.eos_id())

  model_config = getattr(
      gemma3_model_lib.ModelConfig, GEMMA3_CONFIG_MAP[args.model_id]
  )()
  with jax.set_mesh(mesh):
    ref_model = params_safetensors_lib.create_model_from_safe_tensors(
        local_model_path, model_config, mesh
    )

  # Create LoRA policy model sharing the frozen base backbone
  lora_provider = qwix.LoraProvider(
      module_path=args.module_path,
      rank=args.rank,
      alpha=args.alpha,
  )
  lora_policy = qwix.apply_lora_to_model(
      ref_model, lora_provider, **ref_model.get_model_input(), rngs=nnx.Rngs(0)
  )
  with jax.set_mesh(mesh):
    state = nnx.state(lora_policy)
    pspecs = nnx.get_partition_spec(state)
    nnx.update(lora_policy, jax.lax.with_sharding_constraint(state, pspecs))

  if not args.skip_eval:
    before = _evaluate_greedy(
        test_dataset,
        lora_policy,
        model_config,
        tokenizer,
        eos_tokens,
        args.max_prompt_length,
        args.max_generation_steps,
    )
    print(f"Pre-GRPO eval: {before}")

  # Optimizer: cosine decay with warmup + global norm gradient clipping
  if warmup_steps > 0 and max_steps > warmup_steps:
    lr_schedule = optax.schedules.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=args.lr,
        warmup_steps=warmup_steps,
        decay_steps=max_steps,
        end_value=0.0,
    )
  else:
    lr_schedule = args.lr

  optimizer = optax.adamw(
      learning_rate=lr_schedule,
      b1=0.9,
      b2=0.99,
      weight_decay=args.weight_decay,
  )
  if args.max_grad_norm is not None:
    optimizer = optax.chain(
        optax.clip_by_global_norm(max_norm=args.max_grad_norm),
        optimizer,
    )

  checkpointing_options = ocp.CheckpointManagerOptions(
      save_interval_steps=min(args.save_interval_steps, max_steps),
      max_to_keep=args.max_to_keep,
  )
  metrics_logging_options = metrics_logger.MetricsLoggerOptions(
      log_dir=args.log_dir, flush_every_n_steps=min(20, max_steps)
  )

  cluster_config = rl_cluster_lib.ClusterConfig(
      role_to_mesh={
          rl_cluster_lib.Role.ACTOR: mesh,
          rl_cluster_lib.Role.REFERENCE: mesh,
          rl_cluster_lib.Role.ROLLOUT: mesh,
      },
      rollout_engine="vanilla",
      offload_to_cpu=args.offload_to_cpu,
      training_config=rl_cluster_lib.RLTrainingConfig(
          actor_optimizer=optimizer,
          eval_every_n_steps=args.eval_every,
          max_steps=max_steps,
          mini_batch_size=args.train_micro_batch_size,
          train_micro_batch_size=args.train_micro_batch_size,
          metrics_logging_options=metrics_logging_options,
          checkpoint_root_directory=args.ckpt_dir,
          checkpointing_options=checkpointing_options,
      ),
      rollout_config=base_rollout.RolloutConfig(
          max_tokens_to_generate=args.max_generation_steps,
          max_prompt_length=args.max_prompt_length,
          kv_cache_size=kv_cache_size,
          temperature=args.temperature,
          top_p=args.top_p,
          top_k=args.top_k,
          eos_tokens=eos_tokens,
      ),
  )

  grpo_config = grpo_learner_lib.GRPOConfig(
      num_generations=args.num_generations,
      num_iterations=args.num_iterations,
      beta=args.beta,
      epsilon=args.epsilon,
  )

  rl_engine_cls = getattr(rl_cluster_lib, "RLEngine", rl_cluster_lib.RLCluster)
  rl_engine = rl_engine_cls(
      actor=lora_policy,
      reference=ref_model,
      tokenizer=tokenizer,
      cluster_config=cluster_config,
  )
  learner_kwargs: dict[str, Any] = {
      "algo_config": grpo_config,
      "reward_fns": [
          match_format_exactly,
          match_format_approximately,
          check_answer,
          check_numbers,
      ],
  }
  if hasattr(rl_cluster_lib, "RLEngine"):
    learner_kwargs["rl_engine"] = rl_engine
  else:
    learner_kwargs["rl_cluster"] = rl_engine
  grpo_learner = grpo_learner_lib.GRPOLearner(**learner_kwargs)

  print(f"Starting GRPO training for {max_steps} steps...")
  grpo_learner.train(train_dataset, val_dataset)
  print("GRPO training finished.")

  if not args.skip_eval:
    after = _evaluate_greedy(
        test_dataset,
        lora_policy,
        model_config,
        tokenizer,
        eos_tokens,
        args.max_prompt_length,
        args.max_generation_steps,
    )
    print(f"Post-GRPO eval: {after}")

  if args.export_dir:
    _validate_export_dir(args.export_dir, args.overwrite)
    if os.path.exists(args.export_dir):
      shutil.rmtree(args.export_dir)
    os.makedirs(args.export_dir, exist_ok=True)
    gemma3_params.save_lora_merged_model_as_safetensors(
        local_model_path=local_model_path,
        output_dir=args.export_dir,
        lora_model=lora_policy,
        rank=args.rank,
        alpha=args.alpha,
    )
    print(f"Exported merged GRPO safetensors to: {args.export_dir}")

  return 0


if __name__ == "__main__":
  raise SystemExit(main())
