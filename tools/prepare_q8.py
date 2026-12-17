#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Prepare ggml-org's pinned Clef-2 Q8_0 for Gufo. Never edits the input."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import tempfile

import gguf
import numpy as np
from safetensors.numpy import save_file

REVISION = "0f829642292033e265c970c513f618e83ae95078"
DIGEST = "3756a398ae34d146d9df70631ede04be2f16b26cc57d6d2f6b6cec7b936221f0"
SIZE = 49120338272
SUPPORT = {"config.json", "joint_head_config.json", "tiktoken.model", "tokenizer_config.json", "LICENSE"}


def copy_checked(source, dest, size, digest):
    if source.stat().st_size != size:
        raise ValueError(f"{source}: expected {size} bytes")
    h = hashlib.sha256()
    with source.open("rb") as src, dest.open("xb") as dst:
        while block := src.read(8 << 20):
            h.update(block)
            dst.write(block)
    if h.hexdigest() != digest:
        raise ValueError(f"{source}: SHA-256 mismatch")


def export_head(reader):
    """Reverse the converter's names, split projections and folded scales."""
    tensors = {t.name: t for t in reader.tensors}
    result = {}

    def read(name):
        t = tensors.pop(name)
        return gguf.dequantize(t.data, t.tensor_type).astype(np.float32, copy=False)

    def layer(dst, src, bias=True):
        for suffix in (".weight", ".bias") if bias else (".weight",):
            result[dst + suffix] = read(src + suffix)

    def attention(dst, src):
        for kind in ("weight", "bias"):
            result[dst + ".in_proj_" + kind] = np.concatenate(
                [read(f"{src}_{s}.{kind}") for s in "qkv"], axis=0)
        layer(dst + ".out_proj", src + "_o")

    for name in ("field_norm", "hidden_norm", "option_norm", "option_summary_norm"):
        layer(name, "decision." + name)
    for name in ("global", "memory", "option_context", "option_lexical", "option_question", "question"):
        layer(name + "_projection", "decision.proj_" + name, False)
    layer("type_embedding", "token_types", False)
    layer("residual_scorer.0", "decision.scorer")
    layer("residual_scorer.3", "decision.scorer_out")
    # GGUF squeezes the scalar scorer's leading dimension.
    result["residual_scorer.3.weight"] = result["residual_scorer.3.weight"].reshape(1, -1)
    prior, joint, gate = read("decision.scales")
    for key, value in (("prior_logit_scale", np.log(prior)),
                       ("joint_logit_scale", np.log(joint)),
                       ("residual_gate", np.log(gate / (1 - gate)))):
        result[key] = np.asarray(value, dtype=np.float32)
    for i in range(6):
        src = f"dec.blk.{i}."
        if i < 2:
            dst = f"evidence_layers.{i}."
            attention(dst + "attention", src + "cross_attn")
            names = {"query_norm": "cross_attn_norm", "memory_norm": "cross_attn_norm_kv",
                     "feedforward_norm": "ffn_norm", "feedforward.0": "ffn_up",
                     "feedforward.3": "ffn_down"}
        else:
            dst = f"layers.{i - 2}."
            attention(dst + "self_attn", src + "attn")
            attention(dst + "multihead_attn", src + "cross_attn")
            names = {"norm1": "attn_norm", "norm2": "cross_attn_norm", "norm3": "ffn_norm",
                     "linear1": "ffn_up", "linear2": "ffn_down"}
        for target, key in names.items():
            layer(dst + target, src + key)
    if any(k.startswith(("dec.", "decision.")) for k in tensors):
        raise ValueError("unconsumed decision tensor")
    return result


def trunk_header(reader):
    """Gufo's native Qwen4 reader needs qwen4exp keys. Preserve all tensor offsets."""
    def string(data):
        return struct.pack("<Q", len(data)) + data

    fields = [v for k, v in reader.fields.items() if not k.startswith("GGUF.")]
    end = reader.tensors[0].field.offset
    header = reader.data[:end].tobytes()
    out = bytearray(header[:24])
    # Discard the unused chat template. Clef-2 uses the official ranked tokenizer.
    for i, field in enumerate(fields):
        key = field.name
        if key == "tokenizer.chat_template":
            continue
        after = fields[i + 1].offset if i + 1 < len(fields) else end
        raw = header[field.offset:after]
        if key == "general.architecture":
            raw = string(key.encode()) + struct.pack("<I", 8) + string(b"qwen4exp")
        elif key.startswith("clef2."):
            raw = string(("qwen4exp." + key[6:]).encode()) + raw[8 + len(key):]
        out.extend(raw)
    # A description occupies the freed space so the tensor directory never moves.
    out.extend(string(b"general.description") + struct.pack("<I", 8))
    size = end - len(out) - 8
    note = b"Clef-2 Q8_0 trunk for Gufo. Requires the decision extension."
    if size < len(note):
        raise ValueError("insufficient space for Qwen4 metadata")
    out.extend(string(note.ljust(size)))
    return out


def prepare(source, support, output):
    if output.exists():
        raise FileExistsError(output)
    lock = json.loads((Path(__file__).resolve().parents[1] / "models.lock.json").read_text())
    files = {f["path"]: f for f in lock["models"]["clef-2"]["weights"]["files"]}
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp)
        for name in sorted(SUPPORT):
            copy_checked(support / name, root / name, files[name]["size"], files[name]["sha256"])
        path = root / "clef2-q8.gguf"
        copy_checked(source, path, SIZE, DIGEST)
        reader = gguf.GGUFReader(path)
        save_file(export_head(reader), root / "joint_head.safetensors")
        header = trunk_header(reader)
        with path.open("r+b") as f:
            f.write(header)
        check = gguf.GGUFReader(path)
        if (check.fields["general.architecture"].contents() != "qwen4exp"
                or check.data_offset != reader.data_offset):
            raise ValueError("invalid trunk header")
        root.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, epilog=f"ggml-org/Clef-2-GGUF at {REVISION}")
    parser.add_argument("gguf", type=Path)
    parser.add_argument("support", type=Path, help="directory with the pinned Cloudflare tokenizer and configs")
    parser.add_argument("output", type=Path, help="new directory on a volume with 50 GB free")
    args = parser.parse_args()
    prepare(args.gguf, args.support, args.output)
