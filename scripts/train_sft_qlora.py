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
"""Gemma 3 Full SFT, LoRA, and NF4 QLoRA fine-tuning with Tunix + Flax NNX.

Adapted from
https://github.com/google/tunix/blob/main/examples/qlora_gemma.ipynb.
"""

from __future__ import annotations

import argparse
import json
import os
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
    "google/gemma-3-27b-pt": "gemma3_27b_pt",
    "google/gemma-3-27b-it": "gemma3_27b_it",
}

DEFAULT_EVAL_PROMPTS = [
    "Translate this into French:\nHello, my name is Morgane.\n",
    "Translate this into French:\nThis dish is delicious!\n",
    "Translate this into French:\nI am a student.\n",
    "Translate this into French:\nHow's the weather today?\n",
]

SYNTHETIC_TRANSLATION_PAIRS = [
    ("Hello, my name is Morgane.", "Bonjour, je m'appelle Morgane."),
    ("This dish is delicious!", "Ce plat est délicieux !"),
    ("I am a student.", "Je suis étudiant."),
    ("How's the weather today?", "Quel temps fait-il aujourd'hui ?"),
    ("Good morning, how are you?", "Bonjour, comment allez-vous ?"),
    ("Where is the train station?", "Où est la gare ?"),
    ("Thank you very much for your help.", "Merci beaucoup pour votre aide."),
    ("I would like a cup of coffee.", "Je voudrais une tasse de café."),
    ("See you tomorrow morning.", "À demain matin."),
    ("The library closes at eight.", "La bibliothèque ferme à huit heures."),
    ("Can you speak more slowly?", "Pouvez-vous parler plus lentement ?"),
    (
        "We love learning new languages.",
        "Nous aimons apprendre de nouvelles langues.",
    ),
    ("The weather is sunny and warm.", "Le temps est ensoleillé et chaud."),
    ("Please open the window.", "Veuillez ouvrir la fenêtre."),
    ("I live near the river.", "J'habite près de la rivière."),
    ("She reads a book every evening.", "Elle lit un livre chaque soir."),
]


def parse_args() -> argparse.Namespace:
  """Parses CLI arguments for Gemma 3 SFT/LoRA/QLoRA training."""
  parser = argparse.ArgumentParser(
      description="Fine-tune Gemma 3 with Tunix (Full SFT, LoRA, or NF4 QLoRA)."
  )
  parser.add_argument(
      "--model-id",
      default="google/gemma-3-270m-it",
      choices=sorted(GEMMA3_CONFIG_MAP.keys()),
      help="Hugging Face Gemma 3 model ID.",
  )
  parser.add_argument(
      "--mode",
      default="qlora",
      choices=["full", "lora", "qlora"],
      help="Training mode: full weights, LoRA, or NF4 QLoRA.",
  )
  parser.add_argument(
      "--dataset",
      default="mtnt",
      choices=["mtnt", "hf", "synthetic"],
      help=(
          "Dataset source: 'mtnt' (TFDS mtnt/en-fr), 'hf' "
          "(Helsinki-NLP/opus-100 en-fr), or 'synthetic' (offline smoke test)."
      ),
  )
  parser.add_argument("--batch-size", type=int, default=16)
  parser.add_argument("--max-target-length", type=int, default=256)
  parser.add_argument("--max-steps", type=int, default=100)
  parser.add_argument("--eval-every", type=int, default=20)
  parser.add_argument("--num-epochs", type=int, default=3)
  parser.add_argument(
      "--lr",
      type=float,
      default=None,
      help="Learning rate (default: 1e-5 for full SFT, 1e-3 for LoRA/QLoRA).",
  )
  parser.add_argument("--rank", type=int, default=16, help="LoRA rank.")
  parser.add_argument(
      "--alpha",
      type=float,
      default=None,
      help="LoRA alpha (default: 2.0 * rank).",
  )
  parser.add_argument(
      "--tile-size", type=int, default=128, help="NF4 QLoRA tile size."
  )
  parser.add_argument(
      "--module-path",
      default=".*q_einsum|.*kv_einsum|.*gate_proj|.*down_proj|.*up_proj",
      help="Regex of NNX submodules to adapt with Qwix LoRA/QLoRA.",
  )
  parser.add_argument(
      "--mesh",
      default=None,
      help="Explicit 2D mesh shape 'fsdp,tp' (e.g. '1,1' or '2,4').",
  )
  parser.add_argument(
      "--tokenizer-path",
      default=None,
      help=(
          "Optional SentencePiece path (e.g. gs://gemma-data/tokenizers/"
          "tokenizer_gemma3.model). Defaults to Hugging Face tokenizer inside "
          "the downloaded model directory."
      ),
  )
  parser.add_argument(
      "--ckpt-dir",
      default="/tmp/tunix_sft/ckpts",
      help="Orbax checkpoint root directory.",
  )
  parser.add_argument(
      "--log-dir",
      default="/tmp/tunix_sft/tensorboard",
      help="TensorBoard metrics directory.",
  )
  parser.add_argument(
      "--export-dir",
      default=None,
      help="Optional output directory to export merged LoRA safetensors.",
  )
  parser.add_argument(
      "--overwrite",
      action="store_true",
      help="Allow overwriting a non-empty --export-dir.",
  )
  parser.add_argument(
      "--eval-before-after",
      action="store_true",
      help="Run sample generation before and after training.",
  )
  parser.add_argument(
      "--local-files-only",
      action="store_true",
      help="Load model weights strictly from local Hugging Face cache.",
  )
  parser.add_argument(
      "--dry-run",
      action="store_true",
      help="Validate configuration and print execution plan without training.",
  )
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


def _build_synthetic_datasets(
    tokenizer: Any,
    batch_size: int,
    max_seq_len: int,
    num_steps: int,
):
  """Builds offline synthetic EN-FR translation Grain datasets for smoke tests."""
  import grain  # pylint: disable=import-outside-toplevel
  import numpy as np  # pylint: disable=import-outside-toplevel
  from tunix.sft.peft_trainer import TrainingInput  # pylint: disable=import-outside-toplevel

  pad_id = tokenizer.pad_id()
  bos_id = tokenizer.bos_id()
  eos_id = tokenizer.eos_id()

  def encode_pair(pair: tuple[str, str]) -> TrainingInput:
    src, tgt = pair
    prompt = f"Translate this into French:\n{src}\n"
    prompt_ids = tokenizer.encode(prompt)
    if prompt_ids and prompt_ids[-1] == eos_id:
      prompt_ids = prompt_ids[:-1]
    target_ids = tokenizer.encode(tgt)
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

  # Ensure enough examples for at least max_steps + eval batches
  min_examples = max(
      batch_size * (num_steps + 4), len(SYNTHETIC_TRANSLATION_PAIRS)
  )
  repeats = (min_examples // len(SYNTHETIC_TRANSLATION_PAIRS)) + 1
  train_records = (SYNTHETIC_TRANSLATION_PAIRS * repeats)[:min_examples]
  eval_records = (
      SYNTHETIC_TRANSLATION_PAIRS
      * max(1, (batch_size // len(SYNTHETIC_TRANSLATION_PAIRS)) + 1)
  )[: max(batch_size * 2, len(SYNTHETIC_TRANSLATION_PAIRS))]

  train_ds = (
      grain.MapDataset.source(train_records)
      .shuffle(seed=42)
      .map(encode_pair)
      .batch(batch_size, drop_remainder=True)
  )
  eval_ds = (
      grain.MapDataset.source(eval_records)
      .map(encode_pair)
      .batch(batch_size, drop_remainder=True)
  )
  return train_ds, eval_ds


def _run_sample_generation(
    model: Any,
    model_config: Any,
    tokenizer: Any,
    eos_tokens: list[int],
    label: str,
) -> None:
  """Runs greedy Sampler generation on default evaluation prompts."""
  from tunix.generate import sampler as sampler_lib  # pylint: disable=import-outside-toplevel

  sampler = sampler_lib.Sampler(
      transformer=model,
      tokenizer=tokenizer,
      cache_config=sampler_lib.CacheConfig(
          cache_size=256,
          num_layers=model_config.num_layers,
          num_kv_heads=model_config.num_kv_heads,
          head_dim=model_config.head_dim,
      ),
  )
  out_data = sampler(
      input_strings=DEFAULT_EVAL_PROMPTS,
      max_generation_steps=20,
      temperature=None,
      top_k=1,
      top_p=None,
      eos_tokens=eos_tokens,
  )
  print(f"\n=== Sample Generation ({label}) ===")
  for prompt, output in zip(DEFAULT_EVAL_PROMPTS, out_data.text):
    print(f"Prompt: {prompt.strip()!r}")
    print(f"Output: {output.strip()!r}")


def main() -> int:
  """Executes Gemma 3 Full SFT, LoRA, or NF4 QLoRA training and export."""
  args = parse_args()
  lr = (
      args.lr
      if args.lr is not None
      else (1e-5 if args.mode == "full" else 1e-3)
  )
  alpha = args.alpha if args.alpha is not None else float(2 * args.rank)

  plan = {
      "model_id": args.model_id,
      "config_method": GEMMA3_CONFIG_MAP[args.model_id],
      "mode": args.mode,
      "dataset": args.dataset,
      "batch_size": args.batch_size,
      "max_target_length": args.max_target_length,
      "max_steps": args.max_steps,
      "eval_every": args.eval_every,
      "learning_rate": lr,
      "lora_rank": args.rank if args.mode != "full" else None,
      "lora_alpha": alpha if args.mode != "full" else None,
      "ckpt_dir": args.ckpt_dir,
      "log_dir": args.log_dir,
      "export_dir": args.export_dir,
      "overwrite": args.overwrite,
  }
  print("SFT execution plan:")
  print(json.dumps(plan, indent=2))
  if args.dry_run:
    print("Dry run complete; exiting before model load.")
    return 0

  if args.mode != "full":
    _validate_export_dir(args.export_dir, args.overwrite)

  # Disable W&B interactive prompts when no API key is configured.
  if not os.environ.get("WANDB_API_KEY"):
    os.environ.setdefault("WANDB_MODE", "disabled")

  from flax import nnx  # pylint: disable=import-outside-toplevel
  from huggingface_hub import snapshot_download  # pylint: disable=import-outside-toplevel
  import jax  # pylint: disable=import-outside-toplevel
  import optax  # pylint: disable=import-outside-toplevel
  import qwix  # pylint: disable=import-outside-toplevel
  from tunix.generate import tokenizer_adapter as tokenizer_lib  # pylint: disable=import-outside-toplevel
  from tunix.models.gemma3 import model as gemma3_model_lib  # pylint: disable=import-outside-toplevel
  from tunix.models.gemma3 import params as gemma3_params  # pylint: disable=import-outside-toplevel
  from tunix.models.gemma3 import params_safetensors as params_safetensors_lib  # pylint: disable=import-outside-toplevel
  from tunix.sft import metrics_logger  # pylint: disable=import-outside-toplevel
  from tunix.sft import peft_trainer  # pylint: disable=import-outside-toplevel
  from tunix.sft import utils  # pylint: disable=import-outside-toplevel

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

  local_model_path = snapshot_download(
      repo_id=args.model_id,
      ignore_patterns=["*.pth"],
      local_files_only=args.local_files_only,
  )
  print(f"Model directory: {local_model_path}")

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
    model = params_safetensors_lib.create_model_from_safe_tensors(
        local_model_path, model_config, mesh
    )

  if args.eval_before_after:
    _run_sample_generation(model, model_config, tokenizer, eos_tokens, "before")

  if args.mode in ("lora", "qlora"):
    lora_kwargs: dict[str, Any] = {
        "module_path": args.module_path,
        "rank": args.rank,
        "alpha": alpha,
    }
    if args.mode == "qlora":
      lora_kwargs["weight_qtype"] = "nf4"
      lora_kwargs["tile_size"] = args.tile_size
    lora_provider = qwix.LoraProvider(**lora_kwargs)
    model_input = model.get_model_input()
    model = qwix.apply_lora_to_model(
        model, lora_provider, **model_input, rngs=nnx.Rngs(0)
    )
    with jax.set_mesh(mesh):
      state = nnx.state(model)
      pspecs = nnx.get_partition_spec(state)
      nnx.update(model, jax.lax.with_sharding_constraint(state, pspecs))
    lora_leaves = jax.tree.leaves(nnx.state(model, nnx.LoRAParam))
    if not lora_leaves:
      raise RuntimeError(
          f"No LoRA parameters created with --module-path={args.module_path!r}"
      )
    print(f"Applied {args.mode.upper()} ({len(lora_leaves)} LoRA tensors).")

  if args.dataset == "synthetic":
    train_ds, val_ds = _build_synthetic_datasets(
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        max_seq_len=args.max_target_length,
        num_steps=args.max_steps,
    )
  else:
    from tunix.examples.data import translation_dataset as data_lib  # pylint: disable=import-outside-toplevel

    ds_name = (
        "mtnt/en-fr" if args.dataset == "mtnt" else "Helsinki-NLP/opus-100"
    )
    train_ds, val_ds = data_lib.create_datasets(
        dataset_name=ds_name,
        global_batch_size=args.batch_size,
        max_target_length=args.max_target_length,
        num_train_epochs=args.num_epochs,
        tokenizer=tokenizer,
    )

  def gen_model_input_fn(x: peft_trainer.TrainingInput):
    pad_mask = x.input_tokens != tokenizer.pad_id()
    return {
        "input_tokens": x.input_tokens,
        "input_mask": x.input_mask,
        "positions": utils.build_positions_from_mask(pad_mask),
        "attention_mask": utils.make_causal_attn_mask(pad_mask),
    }

  logging_options = metrics_logger.MetricsLoggerOptions(
      log_dir=args.log_dir, flush_every_n_steps=min(20, max(1, args.max_steps))
  )
  training_config = peft_trainer.TrainingConfig(
      eval_every_n_steps=args.eval_every,
      max_steps=args.max_steps,
      metrics_logging_options=logging_options,
      checkpoint_root_directory=args.ckpt_dir,
  )
  trainer = peft_trainer.PeftTrainer(
      model, optax.adamw(lr), training_config
  ).with_gen_model_input_fn(gen_model_input_fn)

  print(f"Starting {args.mode.upper()} training for {args.max_steps} steps...")
  with jax.set_mesh(mesh):
    trainer.train(train_ds, val_ds)
  print("Training finished.")

  if args.eval_before_after:
    _run_sample_generation(model, model_config, tokenizer, eos_tokens, "after")

  if args.export_dir:
    if args.mode == "full":
      print(
          "Skipping merged LoRA export in --mode=full; full weights are saved "
          f"as Orbax checkpoints in {args.ckpt_dir}."
      )
    else:
      _validate_export_dir(args.export_dir, args.overwrite)
      if os.path.exists(args.export_dir):
        shutil.rmtree(args.export_dir)
      os.makedirs(args.export_dir, exist_ok=True)
      gemma3_params.save_lora_merged_model_as_safetensors(
          local_model_path=local_model_path,
          output_dir=args.export_dir,
          lora_model=model,
          rank=args.rank,
          alpha=alpha,
      )
      print(f"Exported merged safetensors to: {args.export_dir}")

  return 0


if __name__ == "__main__":
  raise SystemExit(main())
