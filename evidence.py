"""Verify saved aggregate evidence independently of model downloads."""

import json
from pathlib import Path


def attention_parameters(rank, layers=24, hidden=896, kv=128):
    return layers * rank * (2 * (hidden + hidden) + 2 * (hidden + kv))


def verify(records):
    expected = {
        "base": (0, 0, 54),
        "lora_main": (300, attention_parameters(16), 124),
        "qlora_main": (300, attention_parameters(16), 121),
        "attn_r16_600": (600, attention_parameters(16), 127),
        "all_r16_600": (600, 8798208, 126),
        "all_r8_600": (600, 4399104, 126),
    }
    if set(records) != set(expected):
        raise ValueError("Run set mismatch")
    for name, (steps, params, hits) in expected.items():
        row = records[name]
        if (row["steps"], row["trainable"], row["validation"]) != (
            steps,
            params,
            [hits, 150],
        ):
            raise ValueError(f"Check validation evidence for {name}")
        if name != "base":
            targets = ["q_proj", "k_proj", "v_proj", "o_proj"]
            if name.startswith("all_"):
                targets.extend(["gate_proj", "up_proj", "down_proj"])
            rank = 8 if name == "all_r8_600" else 16
            mode = "qlora" if name == "qlora_main" else "lora"
            batch, accum = (16, 1) if steps == 300 else (8, 2)
            if (
                row["rank"],
                row["alpha"],
                row["mode"],
                row["targets"],
                row["batch"],
                row["accumulation"],
            ) != (rank, rank * 2, mode, targets, batch, accum):
                raise ValueError("Configuration mismatch")
        if ("test" in row) != (name == "attn_r16_600"):
            raise ValueError("Unexpected test split")
    candidates = ["lora_main", "attn_r16_600", "all_r16_600", "all_r8_600"]
    best = max(candidates, key=lambda n: records[n]["validation"][0])
    if best != "attn_r16_600" or records[best]["test"] != [248, 300]:
        raise ValueError("Selection or held-out evidence mismatch")
    return best


def read():
    return json.loads(Path(__file__).with_name("historical.json").read_text())


if __name__ == "__main__":
    rows = read()
    winner = verify(rows)
    print("Historical aggregate evidence only")
    for name, r in rows.items():
        for split in ("validation", "test"):
            if split in r:
                hits, n = r[split]
                print(
                    f"{name:18} {r['steps']:3} steps  {r['trainable']:9,} tuned  {split:10} {hits}/{n} ({hits / n:.1%})"
                )
    print("Selected on validation:", winner)
