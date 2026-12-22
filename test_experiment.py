import copy
import sqlite3

import pytest
import torch
from evaluate import query, score
from evidence import attention_parameters, read, verify
from experiment import attach, build_example, generate_sql, pad, train_step


def test_saved():
    assert attention_parameters(16) == 2162688
    assert verify(read()) == "attn_r16_600"


def test_reject_mislabel():
    rows = copy.deepcopy(read())
    rows["lora_main"]["test"] = rows["attn_r16_600"].pop("test")
    with pytest.raises(ValueError):
        verify(rows)


def test_sql(tmp_path):
    path = tmp_path / "sample.sqlite"
    with sqlite3.connect(path) as db:
        db.execute("create table t(x)")
    answer = "select 1 union all select 2 order by 1"
    rows = [{"answer": answer, "databases": [path]}] * 3 + [
        {"answer": "bad", "databases": [path]}
    ]
    result = score(
        rows, [answer, "select 2 union all select 1", "delete from t", "select 1"]
    )
    assert result["correct"] == 1 and result["invalid_gold"] == 1
    assert result["evaluated"] == 3 and result["invalid_prediction"] == 1
    with pytest.raises(sqlite3.Error):
        query(path, "drop table t")


def test_multiset_and_width(tmp_path):
    path = tmp_path / "sample.sqlite"
    sqlite3.connect(path).close()

    def ex(answer):
        return {"answer": answer, "databases": [path]}

    r = score(
        [ex("select 1 union all select 1"), ex("select 1 where 0")],
        ["select 1", "select 1,2 where 0"],
    )
    assert r["correct"] == 0


class Codec:
    eos_token_id = pad_token_id = 2
    padding_side = "right"

    def __call__(self, text, **kwargs):
        if isinstance(text, list):
            return {
                "input_ids": torch.tensor([[4, 5]] * len(text)),
                "attention_mask": torch.ones(len(text), 2, dtype=torch.long),
            }
        return {"input_ids": [3, 4]}

    def decode(self, seq, **kwargs):
        return str(seq)


def test_mask():
    item = {"context": "", "question": "", "answer": ""}
    assert build_example(Codec(), item, 4) is None
    a = build_example(Codec(), item, 5)
    b = pad([a, {"input_ids": [2], "labels": [2]}], 2)
    assert b["labels"].tolist() == [[-100, -100, 3, 4, 2], [2, -100, -100, -100, -100]]
    assert b["attention_mask"][1].tolist() == [1, 0, 0, 0, 0]


def test_tiny_architecture():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            eos_token_id=2,
            pad_token_id=2,
        )
    )
    assert attach(model) == attention_parameters(16, 1, 32, 16)
    batch = pad([{"input_ids": [3, 4, 5], "labels": [-100, 4, 5]}], 2)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.01)
    loss, norm = train_step(
        model, [batch, batch], opt, torch.amp.GradScaler("cuda", enabled=False), 1.0
    )
    assert loss > 0 and norm > 0
    tok = Codec()
    assert (
        len(
            generate_sql(
                model, tok, [{"context": "", "question": ""}], max_new_tokens=2
            )
        )
        == 1
    )
    assert tok.padding_side == "right" and model.training


def test_wrong_configuration():
    rows = read()
    rows["attn_r16_600"]["rank"] = 8
    with pytest.raises(ValueError):
        verify(rows)


def test_schema_overlap():
    from experiment import check_schemas

    with pytest.raises(ValueError):
        check_schemas([{"context": " table "}], {"table"})
