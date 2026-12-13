#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Write tests/fixtures/tokens.json from the OFFICIAL tokenizer and encode_record.

Needs CLEF2_HEAD_DIR (the head file set). Usage: tokens.py [--out DIR]
"""
from __future__ import annotations

import sys

from common import FIXTURES, dump_json, load_json, load_official, out_dir


def main() -> None:
    out = out_dir(sys.argv)
    jsm, tokenizer = load_official()
    requests = load_json(FIXTURES / "requests.json" if "--out" not in sys.argv else out / "requests.json")
    result = []
    for request in requests:
        encoded = jsm.encode_record(tokenizer, request, processor=None)
        questions = []
        for eq in encoded.questions:
            spec = request["questions"][eq.question_id]
            instructions = spec.get("instructions")
            if instructions is None or instructions == "":
                instructions = eq.question_id
            options = []
            for (option_id, description), span in zip(jsm.question_options(spec), eq.option_spans):
                semantics = {"option_id": option_id}
                if description is not None:
                    semantics["description"] = description
                options.append({"id": option_id, "span": list(span), "semantics": jsm.render(semantics)})
            questions.append({
                "id": eq.question_id,
                "type": spec["type"],
                "type_id": eq.question_type,
                "question_span": list(eq.question_span),
                "instructions_render": jsm.render(instructions),
                "option_spans": [list(s) for s in eq.option_spans],
                "option_ids": list(eq.option_ids),
                "options": options,
            })
        result.append({
            "id": request["id"],
            "record_id": encoded.record_id,
            "token_count": len(encoded.input_ids),
            "state_render": jsm.render(request["state"]),
            "input_ids": list(encoded.input_ids),
            "questions": questions,
        })
    dump_json(out / "tokens.json", {
        "pad_token_id": tokenizer.pad_token_id,
        "system_prompt": jsm.SYSTEM_PROMPT,
        "records": result,
    })
    print("wrote", out / "tokens.json", [r["token_count"] for r in result])


if __name__ == "__main__":
    main()
