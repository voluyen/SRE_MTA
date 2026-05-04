# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

SRA (Span Representation Alignment) is a knowledge distillation framework that transfers knowledge from large LLMs to smaller ones across heterogeneous tokenizers. The core idea is span-level alignment: map token spans between teacher and student using LCS, pool hidden states with attention weights, then compute span-level MSE/cosine and geometric losses.

Supported teacher→student pairs:
- Mistral-7B → TinyLlama-1.1B
- Qwen1.5-1.8B → GPT-2 (0.1B or 0.4B)

## Environment Setup

```bash
pip install -r requirements.txt
```

Requires Python ≥ 3.9, PyTorch ≥ 2.6 with CUDA.

## Running Training

Each script takes a random seed as its only argument:

```bash
bash scripts/mistral_tinyllama.sh 42
bash scripts/qwen1.5_gpt2_0.1B.sh 42
bash scripts/qwen1.5_gpt2_0.4B.sh 42
```

Logs and checkpoints are written to `outputs/<student>/seed-<seed>/train.log`. Replace `<hf_token>` in each script with a valid Hugging Face token before running.

Direct invocation (useful for debugging without log redirection):

```bash
python run_distill_llm.py --train_data data/dolly/train.jsonl --val_data data/dolly/valid.jsonl \
  --teacher_model VoCuc/Mistral7B_Dolly_SFT --teacher_tokenizer mistralai/Mistral-7B-v0.1 \
  --student_model TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T \
  --student_tokenizer TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T \
  --teacher_model_type mistral --student_model_type tinyllama \
  --output_dir outputs/debug --seed 42 --hf_token <token>
```

Standalone evaluation:

```bash
python run_eval_llm.py --student_model <checkpoint_path> --test_data data/vicuna/valid.jsonl ...
```

## Architecture

### Training pipeline (`run_distill_llm.py` → `llm_train.py`)

`run_distill_llm.py` parses arguments, loads teacher and student models, constructs the dataset and collator, then hands off to the `Trainer` in `llm_train.py`. The trainer computes a composite loss each step.

### Loss components (`llm_train.py`, `loss.py`)

| Component | Flag | Weight |
|---|---|---|
| Hard label (CE) | always on | `hard_label_loss_weight` (default 0.5) |
| Span MSE/cosine | `--span_loss True` | `--w_span_loss` (default 2.0) |
| Soft label (KL on logits) | `--der_loss` | separate weight |
| Geometric (orthogonal) | `--orthogonal True` | fixed |
| Entropy-weighted span (MTA) | `--entropy_weight True` | via span weights |

### Teacher models (`teacher_llm.py`)

Three wrappers — `Teacher`, `TeacherQwen`, `TeacherMistral7B` — selected by `--teacher_model_type`. Each captures intermediate hidden states and attention outputs at the layers specified by `--teacher_layer_mapping`.

### Student models (`student.py`)

`LLMModel` / `StudentCausalModel` wraps the student. LoRA is applied when `--use_lora True`. Layers to fine-tune are controlled by `--n_encoder_finetuned`.

### Cross-tokenizer span alignment (`span_utils.py`, `utils.py`)

LCS finds common word-piece substrings between teacher and student tokenizations. Spans are pooled with attention weights from both models. `--split_layer_mapping` controls which layer indices divide the span segments.

### Data (`data_utils.py`)

Each `.jsonl` record has `instruction`, `prompt`, `input`, `output` fields. The collator handles dual-tokenizer batching (teacher tokens + student tokens in the same batch).

## Key Arguments (`arguments.py`)

- `--teacher_layer_mapping` / `--student_layer_mapping`: layer indices to extract hidden states from (must have equal length)
- `--split_layer_mapping`: three indices `[start, mid, end]` that define span segment boundaries
- `--teacher_embedding_dimension`: teacher hidden size (4096 for Mistral, 3584 for Qwen1.5-1.8B)
- `--span_weight_pooling`: use attention-weighted pooling for span representations
- `--span_loss_weight`: weight spans by token importance
- `--entropy_weight`: enable MTA entropy-based weighting
- `--use_lora` / `--lora_rank` / `--lora_dropout`: LoRA config for student fine-tuning
- `--grad_accum_steps`: gradient accumulation (use 4 for Mistral→TinyLlama, 1 for GPT-2)

## Data Directory

```
data/
  dolly/      train.jsonl, valid.jsonl, dev.jsonl  (training + in-domain eval)
  vicuna/     valid.jsonl                           (out-of-domain eval)
  dialog/     valid.jsonl                           (out-of-domain eval)
  self-inst/  valid.jsonl
  sinst/      valid.jsonl
```

Evaluation uses ROUGE-L scoring via `evaluator.py`.
