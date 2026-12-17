#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""G2: the official joint head (PyTorch, CPU, float32) on a device-captured hidden state.

For every request directory in --dump that holds hidden.f32 (written by
`clef2_parity --dump-hidden`) this runs the OFFICIAL JointSchemaHead on that hidden
matrix, with the real lm_head rows of the option-span tokens read from the release
file, and compares its logits with the device logits in <dump>/<id>/logits.json.
Exit 0 when the largest absolute logit difference is within --threshold (default 2e-3).

    head_on_dump.py --dump DIR [--tokens tests/fixtures/tokens.json]
                    [--release DIR_WITH_SHARDS] [--threshold 2e-3]

Environment: CLEF2_HEAD_DIR (official head file set; see common.py) and CLEF2_MODEL_DIR
(release with lm_head.weight; --release overrides). Writes <dump>/g2.json.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
import os
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIXTURES, HEAD_DIR, load_json, load_official  # noqa: E402


@lru_cache(maxsize=1)
def q8_output(path: Path):
    import gguf
    reader = gguf.GGUFReader(path)
    return next(t for t in reader.tensors if t.name == "output.weight")


def lm_head_rows(release: Path, token_ids: list[int]) -> torch.Tensor:
    if (release / "clef2-q8.gguf").is_file():
        import gguf
        t = q8_output(release / "clef2-q8.gguf")
        return torch.from_numpy(gguf.dequantize(t.data[token_ids], t.tensor_type))
    index = json.loads((release / "model.safetensors.index.json").read_text())
    shard = release / index["weight_map"]["lm_head.weight"]
    with safe_open(str(shard), framework="pt") as f:
        piece = f.get_slice("lm_head.weight")
        rows = [piece[i:i + 1] for i in token_ids]
    return torch.cat(rows, dim=0).to(torch.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True, type=Path)
    ap.add_argument("--tokens", type=Path, default=FIXTURES / "tokens.json")
    ap.add_argument("--release", type=Path, default=Path(os.environ.get("CLEF2_MODEL_DIR", "")))
    ap.add_argument("--threshold", type=float, default=2e-3)
    args = ap.parse_args()
    q8 = (args.release / "clef2-q8.gguf").is_file()
    if not q8 and not (args.release / "model.safetensors.index.json").is_file():
        print("head_on_dump: --release (or CLEF2_MODEL_DIR) must hold model.safetensors.index.json", file=sys.stderr)
        return 2

    torch.set_num_threads(4)
    jsm, _ = load_official()
    cfg = json.loads((HEAD_DIR / "joint_head_config.json").read_text())
    head = jsm.JointSchemaHead(**cfg)
    head.load_state_dict(load_file(str((args.release if q8 else HEAD_DIR) / "joint_head.safetensors")), strict=True)
    head = head.to(dtype=torch.float32).eval()
    hidden_size = cfg["hidden_size"]

    records = {r["id"]: r for r in load_json(args.tokens)["records"]}
    results = []
    worst = 0.0
    for directory in sorted(p for p in args.dump.iterdir() if (p / "hidden.f32").is_file()):
        rid = directory.name
        rec = records[rid]
        ids = rec["input_ids"]
        hidden = torch.from_file(str(directory / "hidden.f32"), shared=False, size=len(ids) * hidden_size,
                                 dtype=torch.float32).reshape(len(ids), hidden_size)
        questions = tuple(
            jsm.EncodedQuestion(
                question_id=q["id"], question_type=q["type_id"],
                question_span=tuple(q["question_span"]),
                option_spans=tuple(tuple(s) for s in q["option_spans"]),
                option_ids=tuple(q["option_ids"]))
            for q in rec["questions"])
        record = jsm.EncodedRecord(input_ids=tuple(ids), questions=questions, record_id=rid)
        span_ids = sorted({ids[i] for q in questions for (s, e) in q.option_spans for i in range(s, e)})
        rows = lm_head_rows(args.release, span_ids)
        remap = {t: i for i, t in enumerate(span_ids)}
        compact = torch.tensor([[remap.get(t, 0) for t in ids]], dtype=torch.long)
        with torch.inference_mode():
            ref = head(hidden.unsqueeze(0), compact, torch.ones(1, len(ids), dtype=torch.long), [record], rows)[0]
        device = json.loads((directory / "logits.json").read_text())["questions"]
        if len(device) != len(ref) or not device:
            raise ValueError(f"{rid}: missing or extra questions")
        diffs = []
        for q, r in zip(device, ref):
            d = torch.tensor(q["logits"], dtype=torch.float32)
            if d.shape != r.shape or not torch.isfinite(d).all() or not torch.isfinite(r).all():
                raise ValueError(f"{rid}: invalid logits")
            diffs.append(float((d - r.float()).abs().max()))
        req_max = max(diffs) if diffs else 0.0
        worst = max(worst, req_max)
        results.append({"id": rid, "tokens": len(ids), "max_abs_logit_diff": req_max, "per_question": diffs})
        print(f"{rid}: max abs logit diff {req_max:.3e} over {len(diffs)} questions")

    passed = bool(results) and worst <= args.threshold
    (args.dump / "g2.json").write_text(json.dumps(
        {"threshold": args.threshold, "max_abs_logit_diff": worst, "pass": passed, "requests": results},
        indent=1) + "\n")
    print(f"G2 {'pass' if passed else 'FAIL'}: worst {worst:.3e} (threshold {args.threshold:g})")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
