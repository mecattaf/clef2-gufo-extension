#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Write tests/fixtures/answers.json: seeded logits, official softmax and systemone_answer.

Logits are float32 normal(0, 2) from one torch.Generator seeded 20261213, drawn
request by request, question by question. Usage: answers.py [--out DIR]
"""
from __future__ import annotations

import sys

import torch

from common import FIXTURES, SEED, dump_json, load_json, load_official, out_dir


def main() -> None:
    out = out_dir(sys.argv)
    base = out if "--out" in sys.argv else FIXTURES
    jsm, _ = load_official()
    requests = load_json(base / "requests.json")
    tokens = {r["id"]: r for r in load_json(base / "tokens.json")["records"]}
    generator = torch.Generator().manual_seed(SEED)
    result = []
    for request in requests:
        record = tokens[request["id"]]
        questions = request["questions"]
        per_question = []
        answers = {}
        for q in record["questions"]:
            n = len(q["option_ids"])
            logits = (torch.randn(n, generator=generator, dtype=torch.float32) * 2.0)
            probs = dict(zip(q["option_ids"], logits.float().softmax(-1).tolist()))
            per_question.append({"id": q["id"], "option_ids": q["option_ids"],
                                 "logits": logits.tolist(), "probabilities": probs})
            answers[q["id"]] = jsm.systemone_answer(questions[q["id"]], probs)
        result.append({
            "id": request["id"],
            "questions": per_question,
            "response": {
                "model": request["model"],
                "answers": answers,
                "usage": {"input_tokens": record["token_count"], "output_tokens": 0},
            },
        })
    dump_json(out / "answers.json", {"seed": SEED, "records": result})
    print("wrote", out / "answers.json")


if __name__ == "__main__":
    main()
