"""Two independent attention-only LoRA fits with validation selection."""

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import torch
from evaluate import score
from torch import nn

MODEL = "Qwen/Qwen2.5-0.5B"
RUNS = {"lora_main": (300, 16, 1), "attn_r16_600": (600, 8, 2)}


def format_prompt(ex):
    return (
        f"### Schema:\n{ex['context']}\n\n### Question:\n{ex['question']}\n\n### SQL:\n"
    )


class Adapter(nn.Module):
    def __init__(self, base, rank=16):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)
        self.drop = nn.Dropout(0.05)
        self.scale = 32 / rank

    def forward(self, x):
        return self.base(x) + self.scale * self.up(self.down(self.drop(x.float()))).to(
            x.dtype
        )


def attach(model):
    model.requires_grad_(False)
    for layer in model.model.layers:
        for key in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            setattr(layer.self_attn, key, Adapter(getattr(layer.self_attn, key)))
    return sum((p.numel() for p in model.parameters() if p.requires_grad))


def pad(rows, pad_id):

    def stack(key, fill):
        return nn.utils.rnn.pad_sequence(
            [torch.tensor(r[key]) for r in rows], batch_first=True, padding_value=fill
        )

    labels = stack("labels", -100)
    lengths = torch.tensor([len(r["input_ids"]) for r in rows])
    return {
        "input_ids": stack("input_ids", pad_id),
        "labels": labels,
        "attention_mask": (
            torch.arange(labels.shape[1])[None, :] < lengths[:, None]
        ).long(),
    }


def check_schemas(rows, seen):
    schemas = {r["context"].strip() for r in rows}
    if not all(schemas) or seen & schemas:
        raise ValueError("Empty schema or cross-split overlap")
    seen.update(schemas)


def load_data(folder):
    data = {}
    seen = set()
    for split, n in [("train", 6000), ("validation", 300), ("test", 300)]:
        rows = [
            json.loads(s) for s in (folder / f"{split}.jsonl").read_text().splitlines()
        ]
        if len(rows) != n:
            raise ValueError(f"Expected {n} {split} rows")
        check_schemas(rows, seen)
        if split != "train":
            for r in rows:
                r["databases"] = [
                    str((folder / f).resolve(strict=True)) for f in r["databases"]
                ]
        data[split] = rows
    return data


def train(model, tok, examples, config):
    steps, size, accum = config
    features = [
        x for row in examples if (x := build_example(tok, row, 320)) is not None
    ]
    if not features:
        raise ValueError("No examples within token budget")
    order = []
    while len(order) < steps * size * accum:
        order.extend(random.sample(range(len(features)), len(features)))
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=0.0002, weight_decay=0
    )
    warmup = int(steps * 0.05)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda k: (
            k / warmup
            if k < warmup
            else (1 + math.cos(math.pi * (k - warmup) / (steps - warmup))) / 2
        ),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    model.train()
    for step in range(steps):
        base = step * size * accum
        batches = [
            pad([features[i] for i in order[j : j + size]], tok.pad_token_id)
            for j in range(base, base + size * accum, size)
        ]
        train_step(model, batches, optimizer, scaler, 1.0)
        schedule.step()


def evaluate(model, tok, rows):
    return score(rows, [g["text"] for g in generate_sql(model, tok, rows)])


def experiment(folder, revision, out):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if len(revision) != 40 or any((c not in "0123456789abcdef" for c in revision)):
        raise ValueError("Supply an immutable model commit")
    data = load_data(folder)
    manifest = {
        "model": MODEL,
        "revision": revision,
        "runs": RUNS,
        "seed": 0,
        "torch": str(torch.__version__),
    }
    files = {Path(p) for r in data["validation"] + data["test"] for p in r["databases"]}
    files.update(folder.glob("*.jsonl"))
    files.update(Path(__file__).parent.glob("*.py"))
    manifest["inputs"] = sorted(
        (hashlib.sha256(p.read_bytes()).hexdigest() for p in files)
    )
    out.mkdir(parents=True, exist_ok=False)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL, revision=revision)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    def fresh():
        return AutoModelForCausalLM.from_pretrained(
            MODEL, revision=revision, dtype=torch.float32
        )

    val = data["validation"][:150]
    results = {"base": {"validation": evaluate(fresh().to(device), tok, val)}}
    for name, config in RUNS.items():
        torch.manual_seed(0)
        random.seed(0)
        model = fresh()
        count = attach(model)
        if count != 2162688:
            raise ValueError("Unexpected adapter count")
        train(model.to(device), tok, data["train"], config)
        results[name] = {
            "trainable": count,
            "steps": config[0],
            "validation": evaluate(model, tok, val),
        }
        torch.save(
            {
                k: p.detach().cpu()
                for k, p in model.named_parameters()
                if p.requires_grad
            },
            out / f"{name}.pt",
        )
        del model
    if any((r["validation"]["invalid_gold"] for r in results.values())):
        raise ValueError("Repair invalid validation references before selecting a run")
    winner = max(RUNS, key=lambda k: results[k]["validation"]["execution_accuracy"])
    model = fresh()
    attach(model)
    weights = torch.load(out / f"{winner}.pt", weights_only=True, map_location="cpu")
    if set(weights) != {k for k, p in model.named_parameters() if p.requires_grad}:
        raise ValueError("Adapter mismatch")
    model.load_state_dict(weights, strict=False)
    results[winner]["test"] = evaluate(model.to(device), tok, data["test"])
    (out / "scores.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


def build_example(tok, ex, max_len):
    prompt = tok(format_prompt(ex), add_special_tokens=False)["input_ids"]
    answer = tok(ex["answer"], add_special_tokens=False)["input_ids"] + [
        tok.eos_token_id
    ]
    if len(prompt) + len(answer) > max_len:
        return None
    return {"input_ids": prompt + answer, "labels": [-100] * len(prompt) + answer}


def train_step(model, micro_batches, opt, scaler, max_grad_norm):
    n = len(micro_batches)
    if not n:
        raise ValueError("Expected at least one micro-batch")
    device = next(model.parameters()).device
    opt.zero_grad(set_to_none=True)
    mean_loss = torch.zeros((), device=device)
    for batch in micro_batches:
        batch = {k: v.to(device) for k, v in batch.items()}
        loss = model(**batch).loss / n
        mean_loss += loss.detach()
        scaler.scale(loss).backward()
    scaler.unscale_(opt)
    limit = max_grad_norm if max_grad_norm and max_grad_norm > 0 else float("inf")
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), limit)
    scaler.step(opt)
    scaler.update()
    return (mean_loss.item(), grad_norm.item())


@torch.no_grad()
def generate_sql(
    model, tok, examples, prompt_fn=format_prompt, max_new_tokens=128, batch_size=16
):
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    device = next(model.parameters()).device
    original_side, was_training = (tok.padding_side, model.training)
    results = []
    try:
        model.eval()
        tok.padding_side = "left"
        for i in range(0, len(examples), batch_size):
            prompts = [prompt_fn(ex) for ex in examples[i : i + batch_size]]
            enc = tok(
                prompts, padding=True, add_special_tokens=False, return_tensors="pt"
            )
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            output = model.generate(
                input_ids=ids,
                attention_mask=mask,
                do_sample=False,
                num_beams=1,
                max_new_tokens=max_new_tokens,
                use_cache=True,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            for seq in output[:, ids.size(1) :].tolist():
                stopped = tok.eos_token_id in seq
                if stopped:
                    seq = seq[: seq.index(tok.eos_token_id)]
                results.append(
                    {
                        "text": tok.decode(seq, skip_special_tokens=True),
                        "n_new_tokens": len(seq),
                        "stopped": stopped,
                    }
                )
    finally:
        tok.padding_side = original_side
        model.train(was_training)
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("revision")
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    experiment(args.folder, args.revision, args.out)
