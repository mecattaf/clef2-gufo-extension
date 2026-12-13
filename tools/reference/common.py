# SPDX-License-Identifier: MIT
"""Shared helpers for the Clef-2 reference scripts.

The official Cloudflare files (tokenization_qwen4.py, encoding_qwen4.py,
joint_schema_model.py, tiktoken.model, joint_head.safetensors) are loaded
unmodified from CLEF2_HEAD_DIR. Nothing from that directory is copied into
this repository.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
import types
from pathlib import Path

SEED = 20261213
REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "tests" / "fixtures"
HEAD_DIR = Path(os.environ.get("CLEF2_HEAD_DIR", "clef2-head-files"))


def out_dir(argv: list[str]) -> Path:
    """`--out DIR` redirects outputs (used by the reproducibility check)."""
    if "--out" in argv:
        return Path(argv[argv.index("--out") + 1])
    return FIXTURES


def dump_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=1) + "\n"
    path.write_bytes(text.encode("utf-8"))


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_official():
    """Return (jsm, tokenizer): the official joint_schema_model module and Qwen4Tokenizer."""
    pkg = types.ModuleType("clef2_official")
    pkg.__path__ = [str(HEAD_DIR)]
    sys.modules["clef2_official"] = pkg
    tk = importlib.import_module("clef2_official.tokenization_qwen4")
    sys.path.insert(0, str(HEAD_DIR))
    jsm = importlib.import_module("joint_schema_model")
    tokenizer = tk.Qwen4Tokenizer.from_pretrained(str(HEAD_DIR))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return jsm, tokenizer
