# Tunix LLM Fine-Tuning & Post-Training Skill for Cloud TPU

An [Agent Skill](https://agentskills.io) that equips AI coding agents with verified workflows, reference guides, and runnable scripts for fine-tuning and post-training open-weight LLMs with [Google Tunix](https://github.com/google/tunix) (`>= 0.1.8`) on **JAX**, **Flax NNX**, and **Google Cloud TPUs**.

## What This Skill Covers

- **Training Methods:** Full SFT, LoRA, and NF4 QLoRA (`PeftTrainer` + Qwix), Preference Alignment (`DPOTrainer` / `ORPOTrainer`), Online RL (`GRPOLearner`, `GSPO-Token`, `DAPOLearner`, `DrGRPOLearner`, `PPOLearner` via `RLEngine`), Distributed Multi-Host RL (`tunix.dist_rl`), Knowledge Distillation, and Agentic RL.
- **Supported Model Families:** Gemma / Gemma 2 / Gemma 3 (`270M`–`27B`), Gemma 4 (`E2B`–`31B`, `26B-A4B`), Llama 3 / 3.1 / 3.2, Qwen 2.5 / 3, and Qwen 3.5 (native hybrid GatedDeltaNet + Flash Attention).
- **TPU Sharding & Memory Optimization:** 2D `("fsdp", "tp")` JAX meshes, collocated vs. disaggregated RL meshes, per-family Qwix LoRA `module_path` regexes, HBM sizing, and `show_hbm_usage()`.
- **Data, Evaluation & Export:** Grain / Hugging Face / TFDS / Kaggle pipelines, verifiable GRPO reward functions, greedy `Sampler` evaluation, Orbax checkpoint save/restore, and merged Hugging Face `safetensors` export.
- **Troubleshooting:** Quick symptom-to-fix catalog for KV cache sizing, HBM OOM, version incompatibilities (`jax==0.7.2`, `transformers==4.57.2`, `flax>=0.12.5`, `safetensors<0.8`), XLA recompiles, and `wandb` init stalls.

## Repository Structure

```text
.
├── SKILL.md                          # Core skill instructions and end-to-end workflow
├── README.md                         # Overview, installation, and quick start
├── references/
│   ├── training-methods.md           # SFT, DPO/ORPO, GRPO/DAPO/Dr.GRPO/PPO, Distillation, Rollouts
│   ├── models-and-sharding.md        # Model catalog, AutoModel vs safetensors, JAX meshes, HBM sizing
│   ├── lora-and-export.md            # Qwix LoRA/QLoRA regexes, Orbax restore, merged safetensors export
│   ├── data-and-evaluation.md        # Grain datasets, verifiable rewards, Sampler eval, TensorBoard/W&B
│   └── troubleshooting.md            # Common errors and concrete fixes
└── scripts/
    ├── check_env.py                  # Preflight check for TPU devices, packages, APIs, and mesh
    ├── train_sft_qlora.py            # Runnable Gemma 3 Full SFT / LoRA / NF4 QLoRA script
    └── train_grpo.py                 # Runnable Gemma 3 GRPO LoRA math-reasoning script
```

## Installation

### Using `skills` CLI

```bash
npx skills add windmaple/tunix-llm-finetuning-tpu
```

### Manual Installation

Clone this repository directly into your agent's skills directory:

- **Antigravity:** `~/.gemini/skills/tunix-llm-finetuning-tpu`
- **Claude Code:** `~/.claude/skills/tunix-llm-finetuning-tpu`
- **Project-local (standard Agent Skills path):** `.agents/skills/tunix-llm-finetuning-tpu`

```bash
git clone https://github.com/windmaple/tunix-llm-finetuning-tpu.git ~/.gemini/skills/tunix-llm-finetuning-tpu
```

## Prerequisites (TPU VM)

- **Python:** `3.12+`
- **Tunix + JAX on Cloud TPU:**
  ```bash
  pip install "google-tunix[prod]>=0.1.8"
  ```
- **Model access:** Export `HF_TOKEN` (or run `huggingface-cli login`) for gated Hugging Face models such as Gemma or Llama.

## Example Prompts

Once installed, try asking your coding agent:

- *"Check my Cloud TPU environment and fine-tune `google/gemma-3-270m-it` with NF4 QLoRA using Tunix, then export merged safetensors."*
- *"Write a Tunix 0.1.8 GRPO script for `google/gemma-3-1b-it` with custom JSON-validity reward functions and Orbax LoRA checkpoint restore."*
- *"Configure disaggregated RL meshes on a `v6e-8` TPU for GRPO with Qwen 3.5 0.8B and the right Qwix LoRA `module_path` regex."*
- *"Help me debug `ValueError: Total sampling steps ... must be less than the cache size` and HBM OOM in my Tunix GRPO run."*

## License

Apache 2.0 — see the license header in the bundled scripts.
