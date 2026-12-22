# Text-to-SQL with low-rank attention adapters

Can a small causal language model improve SQL execution accuracy by adapting only its attention projections? The 300-step run increased validation accuracy from **36.0% to 82.7%**. A separate 600-step model selected on validation scored **82.7% on 300 held-out questions**.

Based on a coursework exercise.

**My contribution.** I implemented answer masking, gradient accumulation, generation and scoring logic, designed comparisons of rank, target layers and duration, and analyzed errors. The portfolio version keeps the masking, optimization step and decoding work. It replaces the shared training infrastructure and evaluator with a new runner, explicit adapters and read-only database checks.

## Historical evidence

| Qwen2.5-0.5B configuration | Steps | Tuned weights | Validation, first 150 | Test, 300 |
|---|---:|---:|---:|---:|
| Base | 0 | 0 | 54/150 | — |
| lora_main | 300 | 2,162,688 | 124/150 | — |
| qlora_main | 300 | 2,162,688 | 121/150 | — |
| attn_r16_600 | 600 | 2,162,688 | 127/150 | 248/300 |
| all_r16_600 | 600 | 8,798,208 | 126/150 | — |
| all_r8_600 | 600 | 4,399,104 | 126/150 | — |

The [base model](https://huggingface.co/Qwen/Qwen2.5-0.5B) has 24 layers. For rank 16, the query and output projections each contribute 16 × (896 + 896) weights per layer. Key and value each contribute 16 × (896 + 128). This gives 2,162,688 trainable weights. Both attention-only LoRA runs used alpha 32, dropout 0.05 and an effective batch of 16.

The original experiment selected among the main run and three 600-step runs. One validation question separated the top two scores. No base-model test result is available. Counts are reconstructed from saved aggregate rates and sample sizes. The historical evaluator compared sorted outputs on two generated SQLite databases, so it ignored order and could accept accidentally equivalent answers. Per-question outputs and the original snapshots are unavailable for an independent replay.

## Run locally

Tested with Python 3.11. Create a fresh environment from this directory.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python evidence.py
```

This command verifies the aggregate table and run metadata. The tests also exercise an optimizer step and greedy decoding with a tiny, randomly initialized Qwen architecture. This checks code paths only.

## New training protocol

The separate runner compares the two full-precision, attention-only LoRA schedules. It trains on 6,000 examples before length filtering, uses the first 150 of 300 validation questions and evaluates the selected adapter on the 300 test questions once per invocation. It refuses existing output directories, records input digests, and does not reuse cached scores.

Use authorized, prepared `train.jsonl`, `validation.jsonl` and `test.jsonl` files in `data/`. Each line needs `context`, `question` and `answer`. Each evaluation row also needs `databases`, a nonempty list of relative paths to compatible populated SQLite snapshots. Use trusted snapshots only. Split by exact stripped schema text before sampling. The runner rejects overlapping schema strings.

```bash
python experiment.py data "$MODEL_COMMIT" runs/attention
```

Set MODEL_COMMIT to an immutable 40-character revision of the base model. Full training needs a model download and substantial compute. The input [SQL Create Context](https://huggingface.co/datasets/b-mc2/sql-create-context) release supplies schemas and queries without populated snapshots. Obtain or prepare snapshots separately. No records, weights or databases are bundled. Check the source terms for [Spider](https://yale-lily.github.io/spider) and [WikiSQL](https://github.com/salesforce/WikiSQL).

The new evaluator restricts SQL operations, enforces limits and compares row multiplicity, column counts and explicit ordering. It reports invalid references separately and counts invalid predictions as misses. The SQL function allowlist and simple ORDER BY detection have limitations. This protocol can produce different scores. Full model training and rescoring remain unverified.
