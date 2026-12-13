# SPDX-License-Identifier: MIT
"""G3 and G4 of clef2_parity, recomputed offline from saved outputs.

    python -I tools/parity/gate_offline.py --device OUT --reference REF [--field logits|logits_f32_head]
                                           [--margin 0.10] [--max-prob-diff 0.05] [--mean-prob-diff 0.015]
                                           [--json result.json]

OUT is a clef2_parity output directory (OUT/<id>/logits.json, optionally OUT/<id>/hidden.f32);
REF is a reference directory in the same layout (REF/<id>/logits.json, optionally REF/<id>/hidden.f32),
for example a Stage B capture in either arithmetic. Only requests present in both are compared.
The arithmetic is clef2_parity's: float32 softmax of each side's logits, the reference's top-2 margin
decides whether a question counts for the argmax check, and the max and mean absolute probability
differences run over every option of every question. G4 (mean and minimum per-position cosine of the
final hidden states) is computed when both sides have hidden.f32. Needs numpy only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def softmax32(values) -> np.ndarray:
    x = np.asarray(values, dtype=np.float32)
    e = np.exp(x - x.max(), dtype=np.float32)
    return e / e.sum(dtype=np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", required=True, type=Path)
    ap.add_argument("--reference", required=True, type=Path)
    ap.add_argument("--field", default="logits", choices=["logits", "logits_f32_head"])
    ap.add_argument("--margin", type=float, default=0.10)
    ap.add_argument("--max-prob-diff", type=float, default=0.05)
    ap.add_argument("--mean-prob-diff", type=float, default=0.015)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    table, diffs, cosines = [], [], []
    counted = agree = 0
    requests = sorted(p.parent.name for p in args.device.glob("*/logits.json")
                      if (args.reference / p.parent.name / "logits.json").is_file())
    for rid in requests:
        dev = json.loads((args.device / rid / "logits.json").read_text())["questions"]
        ref = json.loads((args.reference / rid / "logits.json").read_text())["questions"]
        if len(dev) != len(ref):
            print(f"{rid}: question count differs", file=sys.stderr)
            return 2
        for d, r in zip(dev, ref):
            if d["id"] != r["id"] or d["option_ids"] != r["option_ids"]:
                print(f"{rid}: question or option order differs at {d['id']}", file=sys.stderr)
                return 2
            pd, pr = softmax32(d["logits"]), softmax32(r[args.field])
            top = np.sort(pr)[::-1]
            margin = float(top[0] - top[1]) if top.size > 1 else 1.0
            same = int(np.argmax(pd)) == int(np.argmax(pr))
            if margin >= args.margin:
                counted += 1
                agree += same
            q = np.abs(pd.astype(np.float64) - pr.astype(np.float64))
            diffs.extend(q.tolist())
            table.append({"request": rid, "question": d["id"], "reference_margin": margin,
                          "argmax_agrees": same, "max_abs_prob_diff": float(q.max())})
        hd, hr = args.device / rid / "hidden.f32", args.reference / rid / "hidden.f32"
        if hd.is_file() and hr.is_file():
            a = np.fromfile(hd, dtype="<f4").reshape(-1, 2048).astype(np.float64)
            b = np.fromfile(hr, dtype="<f4").reshape(-1, 2048).astype(np.float64)
            if a.shape == b.shape:
                cosines.extend(((a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)).tolist())
    max_diff = max(diffs) if diffs else 0.0
    mean_diff = sum(diffs) / len(diffs) if diffs else 0.0
    result = {
        "reference": str(args.reference.name), "field": args.field, "requests": requests,
        "questions": len(table), "questions_with_margin": counted, "argmax_agree": agree,
        "max_abs_prob_diff": max_diff, "mean_abs_prob_diff": mean_diff,
        "pass": bool(table) and agree == counted and max_diff <= args.max_prob_diff and mean_diff <= args.mean_prob_diff,
        "thresholds": {"margin": args.margin, "max_abs_prob_diff": args.max_prob_diff,
                       "mean_abs_prob_diff": args.mean_prob_diff},
        "G4": {"positions": len(cosines), "cosine_mean": float(np.mean(cosines)) if cosines else None,
               "cosine_min": float(np.min(cosines)) if cosines else None},
        "table": table,
    }
    if args.json:
        args.json.write_text(json.dumps(result, indent=1) + "\n")
    print(f"G3 vs {args.reference.name} ({args.field}): {'pass' if result['pass'] else 'FAIL'} "
          f"({agree}/{counted} argmax, max {max_diff:.4f}, mean {mean_diff:.4f}) over {len(table)} questions "
          f"in {len(requests)} requests; G4 cosine mean {result['G4']['cosine_mean']}")
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
