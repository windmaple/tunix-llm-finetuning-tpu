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
"""Preflight check for Tunix LLM fine-tuning environments on Cloud TPU."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import importlib.util
import json
import os
import sys
from typing import Any

REQUIRED_PACKAGES = [
    "google-tunix",
    "jax",
    "flax",
    "qwix",
    "optax",
    "orbax-checkpoint",
    "grain",
    "transformers",
    "datasets",
    "huggingface_hub",
    "safetensors",
]

OPTIONAL_PACKAGES = [
    "tokamax",
    "kagglehub",
    "tensorflow_datasets",
    "gcsfs",
    "vllm",
    "tpu-inference",
    "wandb",
]


def _pkg_version(dist_name: str) -> str | None:
  try:
    return importlib.metadata.version(dist_name)
  except importlib.metadata.PackageNotFoundError:
    return None


def _suggest_mesh(num_devices: int) -> tuple[int, int]:
  if num_devices <= 1:
    return (1, 1)
  if num_devices == 2:
    return (1, 2)
  if num_devices == 4:
    return (2, 2)
  if num_devices % 4 == 0:
    return (num_devices // 4, 4)
  return (num_devices, 1)


def _format_gib(num_bytes: int | None) -> str:
  if not num_bytes:
    return "n/a"
  return f"{num_bytes / (1024 ** 3):.2f} GiB"


def inspect_environment(skip_jax_init: bool = False) -> dict[str, Any]:
  """Inspects Python, JAX devices, Tunix packages, APIs, and auth status."""
  warnings: list[str] = []
  errors: list[str] = []

  py_ver = (
      f"{sys.version_info.major}.{sys.version_info.minor}."
      f"{sys.version_info.micro}"
  )
  if sys.version_info < (3, 12):
    warnings.append(
        f"Python {py_ver} detected; google-tunix requires Python >= 3.12."
    )

  required = {pkg: _pkg_version(pkg) for pkg in REQUIRED_PACKAGES}
  optional = {pkg: _pkg_version(pkg) for pkg in OPTIONAL_PACKAGES}

  for pkg, ver in required.items():
    if ver is None:
      errors.append(f"Missing required package: {pkg}")

  if required.get("jax") == "0.7.2":
    warnings.append(
        "jax==0.7.2 has a known OSS performance regression with Tunix; "
        "upgrade or downgrade jax."
    )
  if required.get("transformers") == "4.57.2":
    warnings.append(
        "transformers==4.57.2 has a known Tunix incompatibility (PR #795); "
        "use a different transformers version."
    )

  # Check Tunix RL API surface (RLEngine vs RLCluster) & 0.1.8+ features
  rl_api: dict[str, Any] = {}
  try:
    rl_cluster = importlib.import_module("tunix.rl.rl_cluster")
    rl_api["has_RLEngine"] = hasattr(rl_cluster, "RLEngine")
    rl_api["has_RLCluster"] = hasattr(rl_cluster, "RLCluster")
    rl_api["has_dist_rl"] = (
        importlib.util.find_spec("tunix.dist_rl") is not None
    )
    rl_api["has_gemma4"] = (
        importlib.util.find_spec("tunix.models.gemma4") is not None
    )
    rl_api["has_qwen3p5"] = (
        importlib.util.find_spec("tunix.models.qwen3p5") is not None
    )
    rl_api["recommended_rl_class"] = (
        "RLEngine" if rl_api["has_RLEngine"] else "RLCluster"
    )
  except Exception as exc:  # pylint: disable=broad-except
    errors.append(f"Failed to import tunix.rl.rl_cluster: {exc}")

  # Inspect JAX backend & devices
  jax_info: dict[str, Any] = {
      "backend": None,
      "num_devices": 0,
      "devices": [],
      "recommended_mesh": [1, 1],
  }
  if not skip_jax_init and required.get("jax") is not None:
    try:
      import jax  # pylint: disable=import-outside-toplevel

      devices = jax.devices()
      jax_info["backend"] = jax.default_backend()
      jax_info["num_devices"] = len(devices)
      jax_info["recommended_mesh"] = list(_suggest_mesh(len(devices)))
      for d in devices:
        mem = {}
        try:
          stats = d.memory_stats()
          if stats:
            mem = {
                "bytes_in_use": stats.get("bytes_in_use"),
                "bytes_limit": stats.get("bytes_limit"),
                "used_gib": _format_gib(stats.get("bytes_in_use")),
                "limit_gib": _format_gib(stats.get("bytes_limit")),
            }
        except Exception:  # pylint: disable=broad-except
          pass
        jax_info["devices"].append({"device": str(d), "memory": mem})
      if jax_info["backend"] == "cpu":
        warnings.append(
            "JAX default backend is CPU. Install google-tunix[prod] (jax[tpu]) "
            "for accelerated Cloud TPU training."
        )
    except Exception as exc:  # pylint: disable=broad-except
      errors.append(f"Failed to initialize JAX devices: {exc}")

  # Check credentials (never print secret values)
  hf_cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
  cached_models = []
  if os.path.isdir(hf_cache_dir):
    cached_models = sorted(
        name.replace("models--", "").replace("--", "/")
        for name in os.listdir(hf_cache_dir)
        if name.startswith("models--")
    )
  auth = {
      "hf_token_env": bool(os.environ.get("HF_TOKEN")),
      "hf_token_file": os.path.exists(
          os.path.expanduser("~/.cache/huggingface/token")
      ),
      "kaggle_env": bool(
          os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")
      ),
      "kaggle_json": os.path.exists(
          os.path.expanduser("~/.kaggle/kaggle.json")
      ),
      "wandb_api_key_env": bool(os.environ.get("WANDB_API_KEY")),
      "cached_hf_models": cached_models,
  }

  return {
      "python": py_ver,
      "executable": sys.executable,
      "required_packages": required,
      "optional_packages": optional,
      "tunix_rl_api": rl_api,
      "jax": jax_info,
      "auth": auth,
      "warnings": warnings,
      "errors": errors,
      "ready": len(errors) == 0,
  }


def _print_human(report: dict[str, Any]) -> None:
  """Prints a human-readable summary of the environment preflight report."""
  print("=== Tunix Environment Preflight ===")
  print(f"Python:     {report['python']} ({report['executable']})")
  jax_info = report["jax"]
  print(
      f"JAX:        backend={jax_info['backend']}, "
      f"devices={jax_info['num_devices']}, "
      f"recommended_mesh={tuple(jax_info['recommended_mesh'])} ('fsdp', 'tp')"
  )
  for dev in jax_info["devices"]:
    mem = dev["memory"]
    if mem:
      print(
          f"  - {dev['device']}: {mem.get('used_gib')} / {mem.get('limit_gib')}"
      )
    else:
      print(f"  - {dev['device']}")

  print("\nRequired packages:")
  for pkg, ver in report["required_packages"].items():
    status = ver if ver else "MISSING"
    print(f"  {pkg:<20} {status}")

  print("\nOptional packages:")
  for pkg, ver in report["optional_packages"].items():
    status = ver if ver else "not installed"
    print(f"  {pkg:<20} {status}")

  rl_api = report["tunix_rl_api"]
  if rl_api:
    print(
        f"\nTunix API: RLEngine={rl_api.get('has_RLEngine')}, "
        f"RLCluster={rl_api.get('has_RLCluster')}, "
        f"dist_rl={rl_api.get('has_dist_rl')}, "
        f"gemma4={rl_api.get('has_gemma4')}, "
        f"qwen3p5={rl_api.get('has_qwen3p5')} "
        f"(recommended RL class: {rl_api.get('recommended_rl_class')})"
    )

  auth = report["auth"]
  print(
      "\nCredentials: "
      f"HF_TOKEN={auth['hf_token_env'] or auth['hf_token_file']}, "
      f"Kaggle={auth['kaggle_env'] or auth['kaggle_json']}, "
      f"W&B={auth['wandb_api_key_env']}"
  )
  if auth["cached_hf_models"]:
    print(f"Cached HF models: {', '.join(auth['cached_hf_models'])}")

  if report["warnings"]:
    print("\nWarnings:")
    for w in report["warnings"]:
      print(f"  [WARN] {w}")
  if report["errors"]:
    print("\nErrors:")
    for e in report["errors"]:
      print(f"  [ERROR] {e}")

  print(f"\nStatus: {'READY' if report['ready'] else 'NOT READY'}")


def main() -> int:
  """Runs the Tunix preflight environment check CLI."""
  parser = argparse.ArgumentParser(
      description="Preflight check for Tunix LLM fine-tuning environments."
  )
  parser.add_argument(
      "--json",
      action="store_true",
      help="Emit machine-readable JSON instead of human-readable output.",
  )
  parser.add_argument(
      "--skip-jax-init",
      action="store_true",
      help="Skip initializing JAX devices (fast static package check).",
  )
  args = parser.parse_args()

  report = inspect_environment(skip_jax_init=args.skip_jax_init)
  if args.json:
    print(json.dumps(report, indent=2))
  else:
    _print_human(report)
  return 0 if report["ready"] else 1


if __name__ == "__main__":
  raise SystemExit(main())
