#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Official JointSchemaHead goldens (requests 1, 3, 5) and the head tensor contract.

Writes tests/fixtures/head/<id>.safetensors and tests/fixtures/head-tensors.json.
The head runs in float32, eval mode, single thread, deterministic algorithms.
Inputs: the real spans and ids from tokens.json; a seeded synthetic hidden matrix
[T][2048] (standard normal) and seeded synthetic output-embedding rows (normal x 0.02,
one generator per token id, seeded SEED + token id) for the ids inside option spans.

Tensors per file: hidden [T,2048]; row_ids [U] int64 (sorted unique ids inside option
spans); rows [U,2048]; lexical.<q> [options,2048] per-option mean of rows; logits.<q>
[options]; q = zero-padded question index. Usage: head_goldens.py [--out DIR]
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
import sys

import torch
from safetensors.torch import save_file

from common import FIXTURES, HEAD_DIR, SEED, dump_json, load_json, load_official, out_dir

GOLDEN_IDS = ["readme-invoice", "noul-custom", "score-5"]


def tensor_contract() -> list[dict]:
    with open(HEAD_DIR / "joint_head.safetensors", "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return [{"name": k, "shape": header[k]["shape"], "dtype": header[k]["dtype"]} for k in sorted(header)]


def main() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = out_dir(sys.argv)
    q8 = Path(sys.argv[sys.argv.index("--q8") + 1]) if "--q8" in sys.argv else None
    base = out if "--out" in sys.argv and not q8 else FIXTURES
    jsm, _ = load_official()
    from safetensors.torch import load_file

    cfg = json.loads((HEAD_DIR / "joint_head_config.json").read_text())
    head = jsm.JointSchemaHead(**cfg)
    head.load_state_dict(load_file(str((q8 or HEAD_DIR) / "joint_head.safetensors")), strict=True)
    head = head.to(dtype=torch.float32).eval()

    if not q8:
        dump_json(out / "head-tensors.json", {
            "config": cfg,
            "tensors": tensor_contract(),
        })

    tokens = {r["id"]: r for r in load_json(base / "tokens.json")["records"]}
    hidden_size = cfg["hidden_size"]
    for rid in GOLDEN_IDS:
        rec = tokens[rid]
        ids = rec["input_ids"]
        T = len(ids)
        questions = tuple(
            jsm.EncodedQuestion(
                question_id=q["id"], question_type=q["type_id"],
                question_span=tuple(q["question_span"]),
                option_spans=tuple(tuple(s) for s in q["option_spans"]),
                option_ids=tuple(q["option_ids"]))
            for q in rec["questions"])
        record = jsm.EncodedRecord(input_ids=tuple(ids), questions=questions, record_id=rid)

        span_ids = sorted({ids[i] for q in questions for (s, e) in q.option_spans for i in range(s, e)})
        rows = torch.stack([
            torch.randn(hidden_size, generator=torch.Generator().manual_seed(SEED + t), dtype=torch.float32) * 0.02
            for t in span_ids])
        remap = {t: i for i, t in enumerate(span_ids)}
        # The head only reads input_ids inside option spans, so compact ids index the compact table.
        compact = torch.tensor([[remap.get(t, 0) for t in ids]], dtype=torch.long)
        hidden = torch.randn(T, hidden_size, generator=torch.Generator().manual_seed(SEED), dtype=torch.float32)
        with torch.inference_mode():
            logits = head(hidden.unsqueeze(0), compact, torch.ones(1, T, dtype=torch.long), [record], rows)[0]
        tensors = {"hidden": hidden.contiguous(), "row_ids": torch.tensor(span_ids, dtype=torch.int64),
                   "rows": rows.contiguous()}
        for qi, (q, lg) in enumerate(zip(questions, logits)):
            lexical = torch.stack([rows[compact[0, s:e]].mean(dim=0) for (s, e) in q.option_spans])
            tensors[f"lexical.{qi:02d}"] = lexical.contiguous()
            tensors[f"logits.{qi:02d}"] = lg.detach().float().contiguous()
        if q8:
            existing = load_file(str(FIXTURES / "head" / f"{rid}.safetensors"))
            for key, value in tensors.items():
                if not key.startswith("logits.") and not torch.equal(value, existing[key]):
                    raise ValueError(f"{rid}: {key} differs from the original test input")
            tensors = {k: v for k, v in tensors.items() if k.startswith("logits.")}
        path = out / ("head-q8" if q8 else "head") / f"{rid}.safetensors"
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(path), metadata={"info": json.dumps({"record": rid, "seed": SEED, "tokens": T}, sort_keys=True)})
        print("wrote", path, path.stat().st_size, "bytes")
        assert path.stat().st_size < 4 * 1024 * 1024, "golden over 4 MB"


if __name__ == "__main__":
    main()
