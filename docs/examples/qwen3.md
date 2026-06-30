# Qwen3 LLM Training Guide

This guide uses Qwen3 as the reference dense LLM path in VeOmni. It covers pretraining, SFT, and mixed PT+SFT training with the unified text data pipeline.

## Environment

New model development targets transformers v5 and FSDP2:

```shell
uv sync --extra gpu --extra audio --dev
source .venv/bin/activate
```

The examples below use the 1.7B configs under `configs/text/qwen3/1.7b/`. They can be scaled to larger Qwen3 models by replacing `model.config_path`, `model.model_path`, and batch-size settings.

## Data Contract

Qwen3 text training uses `data_type: mixed_text` and `chat_template: mixed_chatml`. This lets one trainer consume both:

- `plaintext`: text pretraining records, usually a single `text` field.
- `conversation`: supervised chat records converted by the text preprocessor into ChatML-style supervised examples.

Multi-source YAML files define the source-level semantics explicitly. For example:

```yaml
sources:
  - /path/to/fineweb
  - /path/to/tulu-sft
names:
  - fineweb
  - tulu_sft
preprocess:
  - plaintext
  - conversation
text_keys:
  - text
  - messages
domains:
  - web
  - sft
```

`names` is used for source-level metrics and sampling statistics. `domains` is used for domain-level loss and perplexity logging.

## Pretraining

The scratch PT example uses FineWeb/FineWiki-style plaintext data:

```shell
bash shells/text/qwen3_1p7b/pretrain.sh
```

Main config:

```text
configs/text/qwen3/1.7b/fineweb_finewiki_scratch.yaml
```

> **Note.** VeOmni's runtime `CheckpointTensorConverter` folds the per-expert
> HF safetensor keys into VeOmni's fused expert layout at load time, so the
> stock HF checkpoint can be passed directly to training — no offline merge
> step is required. `scripts/moe_ckpt_merge/moe_merge.py` is deprecated but
> may still be useful as a one-time optimization for very large checkpoints
> (e.g. Qwen3-235B) to amortize per-load stacking cost. See
> `docs/transformers_v5/transformers_v5_moe_weight_loading.md` for details.

Useful smoke-run overrides:

```shell
CUDA_VISIBLE_DEVICES=0,1,2,3 NPROC_PER_NODE=4 \
  shells/text/qwen3_1p7b/pretrain.sh \
  --train.max_steps 1 \
  --train.global_batch_size 4 \
  --train.micro_batch_size 1 \
  --train.wandb.enable false \
  --data.max_seq_len 256 \
  --data.dataloader.num_workers 1
```

## SFT

The SFT example uses conversation data:

```shell
bash shells/text/qwen3_1p7b/sft.sh

# Minimal direct launch example:
bash train.sh tasks/train_text.py configs/text/qwen3.yaml \
    --model.model_path ./Qwen3-30B-A3B-Instruct-2507 \
    --model.ops_implementation.moe_implementation fused_triton \
    --data.train_path ./tulu-first2000.parquet \
    --train.accelerator.fsdp_config.fsdp_mode fsdp2 \
    --train.init_device meta \
    --train.global_batch_size 16
```

Main config:

```text
configs/text/qwen3/1.7b/tulu_sft.yaml
```

If an SFT dataset is stored in OpenAI `messages` format, keep that conversion offline instead of adding dataset-specific logic to the runtime transform. A small conversion utility is available:

```shell
python scripts/data/convert_openai_messages_to_sharegpt.py \
  --input-train /path/to/openai/train \
  --input-eval /path/to/openai/eval \
  --output-dir /path/to/sharegpt-output \
  --num-proc 4
```

The resulting records use ShareGPT-style `conversations` turns:

```json
{
  "conversations": [
    {"from": "human", "value": "Write a short summary."},
    {"from": "gpt", "value": "Here is a short summary."}
  ],
  "domain": "sft"
}
```

## Mixed PT + SFT

The mixed recipe combines plaintext PT sources and conversation SFT sources in one weighted multi-source run:

```shell
bash shells/text/qwen3_1p7b/mix_pt_sft.sh
```

Main config:

```text
configs/text/qwen3/1.7b/pt_sft.yaml
```

Use source/domain metrics to confirm the intended mixture:

- `source_loss/*`: loss, ppl, and token count per configured `names` entry.
- `domain_loss/*`: loss, ppl, and token count per configured `domains` entry.
- `data/*`: average sequence length and consumed token counters.
- `perf/*`: MFU and throughput.

## Key Config Fields

- `data.data_type: mixed_text`: selects the text transform that can handle plaintext, conversation, and mixed multi-source data.
- `data.chat_template: mixed_chatml`: applies ChatML-style formatting and label masking.
- `data.multisource_datasets_type: veomni_weighted_multisource`: enables weighted multi-source sampling.
- `train.accelerator.fsdp_config.fsdp_mode: fsdp2`: uses the primary FSDP2 path.
- `train.log_train_source_loss_steps` and `train.log_train_domain_loss_steps`: control source/domain loss logging.
