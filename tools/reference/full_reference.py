#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Stage B reference: Cloudflare's Clef-2 code on the unmodified BF16 release, on the CPU.

Runs unmodified, from the release snapshot (--model-dir): joint_schema_model.py
(encode_record, collate_records, JointSchemaHead, ClefModel, systemone, systemone_answer)
and the tokenizer (tokenization_qwen4.py, encoding_qwen4.py). The backbone is transformers'
Qwen4MoeForConditionalGeneration (needs transformers >= 5.26; the release config names
5.26.0.dev0), loaded as load_release_model loads it (dtype=bfloat16, attn_implementation='sdpa',
use_kernels=False, the same completeness check, use_cache off, the head built from
joint_head_config.json and cast to BF16), except for the device map and the storage of the
n-gram table. Everything stays on the CPU:

- disk-offloaded (accelerate reads a module's tensors from the ORIGINAL safetensors right
  before the module runs and drops them right after; nothing is re-saved): every child of
  every decoder layer except the PLE block, and the vision tower (never run for text);
- on the CPU as loaded (memory-mapped release tensors): the PLE block of layer 1, the
  token embedding, rotary embedding, the final hyper-connection mixer (the output norm)
  and lm_head;
- the n-gram table: --ngram mapped (default) keeps its 128 release shards memory-mapped and
  looks rows up shard by shard (install_mapped_ngram: same values, no 38 GiB copy);
  --ngram resident lets transformers' converter concatenate them into one 38 GiB tensor.

Requests go through the official `systemone()` (so through ClefModel.forward, which sends
text requests through backbone.model.language_model). Forward hooks capture
`last_hidden_state` and the head logits on the way.

Arithmetic:
- bf16-autocast (default, the official policy): torch.autocast('cpu', dtype=torch.bfloat16)
  around systemone(), i.e. around the backbone and the head. ClefModel.forward's own CUDA
  autocast is disabled on the CPU by its own condition; the CPU autocast replaces it.
- f32: float32 compute over the same BF16 weights. Disk-offloaded modules get float32 meta
  parameters, so accelerate widens each BF16 tensor when it loads it; resident modules are
  widened in memory, except the n-gram table, which stays BF16 and whose lookup output is
  cast to float32 (an embedding lookup is exact, so this equals a float32 table). Head in
  float32. Chosen automatically when the BF16 run raises an unsupported-op error or yields a
  non-finite value; then every request is rerun so that all outputs share one arithmetic.
The reference is never quantized.

Also recorded per question: `logits_f32_head`, the official head in float32 (BF16 weights
widened exactly) on the captured hidden state widened to float32, with the lm_head rows of the
option tokens widened to float32. That is the head the device runs, so it separates head
precision from trunk differences in the parity gate.

Outputs (--out): <id>/{input_ids.json, hidden.f32, logits.json, probabilities.json,
answer.json}, manifest.json, and fixtures/reference/{<id>.json, manifest.json} for the
repository. hidden.f32 is raw little-endian float32 [T][2048] (the layout tools/parity reads).
--smoke-layers N is a plumbing test only (first N layers, no PLE): its outputs are not a
reference and its manifest says so.

Run with `python -I` and --site pointing at the transformers overlay (see README.md).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import os
import platform
import resource
import sys
import threading
import time
import types
from pathlib import Path

DEFAULT_ORDER = ["readme-invoice", "readme-checkout", "noul-custom", "choice-unicode-12", "score-5",
                 "mixed-ten", "nested-json", "long-text"]
REQUIRED = ["readme-invoice", "readme-checkout", "noul-custom", "choice-unicode-12", "score-5", "mixed-ten"]
REVISION = "0fe0dd34811ce7402715d7f37ea48ae3147394df"
OFFICIAL_FILES = ["joint_schema_model.py", "tokenization_qwen4.py", "encoding_qwen4.py", "config.json",
                  "joint_head_config.json", "joint_head.safetensors", "tiktoken.model", "tokenizer_config.json",
                  "model.safetensors.index.json"]


def log(*args) -> None:
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def dump_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(value, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))


def dir_bytes(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_blocks * 512
            except OSError:
                pass
    return total


class MemorySampler(threading.Thread):
    """Samples this process (RSS, anonymous and file-backed parts) and its cgroup every 0.5 s."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.peak = {"rss_mib": 0, "rss_anon_mib": 0, "rss_file_mib": 0, "cgroup_current_mib": 0}
        self.cgroup = None
        try:
            for line in open("/proc/self/cgroup"):
                if line.startswith("0::"):
                    candidate = Path("/sys/fs/cgroup") / line.strip()[3:].lstrip("/")
                    if (candidate / "memory.current").exists():
                        self.cgroup = candidate
        except OSError:
            pass
        self.running = True

    def sample(self) -> dict:
        now = {}
        try:
            for line in open("/proc/self/status"):
                key = {"VmRSS": "rss_mib", "RssAnon": "rss_anon_mib", "RssFile": "rss_file_mib"}.get(line.split(":")[0])
                if key:
                    now[key] = int(line.split()[1]) // 1024
        except OSError:
            pass
        if self.cgroup is not None:
            try:
                now["cgroup_current_mib"] = int((self.cgroup / "memory.current").read_text()) // (1 << 20)
            except (OSError, ValueError):
                pass
        for key, value in now.items():
            self.peak[key] = max(self.peak.get(key, 0), value)
        return now

    def run(self) -> None:
        while self.running:
            self.sample()
            time.sleep(0.5)

    def report(self) -> dict:
        out = dict(self.peak)
        out["ru_maxrss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
        if self.cgroup is not None:
            for name in ("memory.peak", "memory.max"):
                try:
                    text = (self.cgroup / name).read_text().strip()
                    out[f"cgroup_{name.split('.')[1]}_mib"] = text if text == "max" else int(text) // (1 << 20)
                except (OSError, ValueError):
                    pass
            out["cgroup"] = str(self.cgroup)
        return out


def load_official(model_dir: Path):
    """The release's joint_schema_model module and its Qwen4Tokenizer, loaded from the files as they are."""
    spec = importlib.util.spec_from_file_location("clef2_release_jsm", model_dir / "joint_schema_model.py")
    jsm = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = jsm
    spec.loader.exec_module(jsm)
    pkg = types.ModuleType("clef2_release")
    pkg.__path__ = [str(model_dir)]
    sys.modules["clef2_release"] = pkg
    tk = importlib.import_module("clef2_release.tokenization_qwen4")
    tokenizer = tk.Qwen4Tokenizer.from_pretrained(str(model_dir))
    if tokenizer.pad_token_id is None:  # as load_release_model does for its processor's tokenizer
        tokenizer.pad_token = tokenizer.eos_token
    return jsm, tokenizer


def check_encoding(jsm, tokenizer, request: dict, golden: dict):
    encoded = jsm.encode_record(tokenizer, request, processor=None)
    problems = []
    if list(encoded.input_ids) != golden["input_ids"]:
        first = next((i for i, (a, b) in enumerate(zip(encoded.input_ids, golden["input_ids"])) if a != b),
                     min(len(encoded.input_ids), len(golden["input_ids"])))
        problems.append(f"input_ids differ from tokens.json at position {first} "
                        f"(lengths {len(encoded.input_ids)} vs {len(golden['input_ids'])})")
    for eq, gq in zip(encoded.questions, golden["questions"]):
        if (eq.question_id != gq["id"] or list(eq.question_span) != gq["question_span"]
                or [list(s) for s in eq.option_spans] != gq["option_spans"]
                or list(eq.option_ids) != gq["option_ids"] or eq.question_type != gq["type_id"]):
            problems.append(f"question {eq.question_id}: spans, ids or type differ from tokens.json")
    if len(encoded.questions) != len(golden["questions"]):
        problems.append("question count differs from tokens.json")
    return encoded, problems


def head_golden_check(jsm, model_dir: Path, fixtures: Path, torch) -> dict:
    """The release head in float32 on the Stage A synthetic inputs must reproduce tests/fixtures/head."""
    from safetensors.torch import load_file

    cfg = json.loads((model_dir / "joint_head_config.json").read_text())
    head = jsm.JointSchemaHead(**cfg)
    head.load_state_dict(load_file(str(model_dir / "joint_head.safetensors")), strict=True)
    head = head.to(dtype=torch.float32).eval()
    tokens = {r["id"]: r for r in json.loads((fixtures / "tokens.json").read_text())["records"]}
    result = {}
    for path in sorted((fixtures / "head").glob("*.safetensors")):
        rid = path.stem
        golden = load_file(str(path))
        rec = tokens[rid]
        ids = rec["input_ids"]
        questions = tuple(jsm.EncodedQuestion(
            question_id=q["id"], question_type=q["type_id"], question_span=tuple(q["question_span"]),
            option_spans=tuple(tuple(s) for s in q["option_spans"]), option_ids=tuple(q["option_ids"]))
            for q in rec["questions"])
        record = jsm.EncodedRecord(input_ids=tuple(ids), questions=questions, record_id=rid)
        remap = {int(t): i for i, t in enumerate(golden["row_ids"].tolist())}
        compact = torch.tensor([[remap.get(t, 0) for t in ids]], dtype=torch.long)
        with torch.inference_mode():
            logits = head(golden["hidden"].unsqueeze(0), compact, torch.ones(1, len(ids), dtype=torch.long),
                          [record], golden["rows"])[0]
        diff = max(float((lg.float() - golden[f"logits.{qi:02d}"]).abs().max()) for qi, lg in enumerate(logits))
        result[rid] = diff
    return {"max_abs_logit_diff": result, "pass": bool(result) and max(result.values()) <= 1e-4}


def build_device_map(skeleton) -> tuple[dict, list[str]]:
    """CPU-resident: embeddings, rotary, final mixer, lm_head, the PLE block. Disk: everything else."""
    lm = skeleton.model.language_model
    device_map = {}
    for name, _ in lm.named_children():
        if name == "layers":
            continue
        device_map[f"model.language_model.{name}"] = "cpu"
    for index, layer in enumerate(lm.layers):
        if len(list(layer.named_parameters(recurse=False))) or len(list(layer.named_buffers(recurse=False))):
            raise RuntimeError(f"layer {index} has direct tensors; the device map assumes it has none")
        for child, _ in layer.named_children():
            device_map[f"model.language_model.layers.{index}.{child}"] = "cpu" if child == "ple" else "disk"
    for name, _ in skeleton.model.named_children():
        if name != "language_model":
            device_map[f"model.{name}"] = "disk"
    for name, _ in skeleton.named_children():
        if name != "model":
            device_map[name] = "cpu"
    keys = list(dict(skeleton.named_parameters(remove_duplicate=False))) + \
        list(dict(skeleton.named_buffers(remove_duplicate=False)))
    uncovered = [k for k in keys if not any(k == p or k.startswith(p + ".") for p in device_map)]
    return device_map, uncovered


def install_mapped_ngram(torch) -> dict:
    """Keep the n-gram table as its 128 release shards, memory-mapped, instead of one concatenated copy.

    transformers 5.26 builds `ngram_embedding.weight` with a Concatenate converter over
    `ngram_embedding.shard_{0..127}.weight` in `dot_natural_key` order, which is numeric
    (checked below on the real key names), into one 38 GiB anonymous tensor. Here the
    converter is dropped and the table module is replaced, at construction, by one that holds
    the shards as they are in the release files (loaded as memory-mapped tensors, no copy) and
    looks row i up as row i % R of shard i // R, R = rows per shard. An embedding lookup copies
    rows, so the result equals the concatenated table's bit for bit. Everything else in the
    model class is untouched.
    """
    from transformers import conversion_mapping as cm
    from transformers.core_model_loading import WeightConverter, dot_natural_key
    from transformers.models.qwen4_moe import modeling_qwen4_moe as mq

    prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
    names = [f"{prefix}shard_{k}.weight" for k in range(128)]
    order_is_numeric = sorted(reversed(names), key=dot_natural_key) == names
    if not order_is_numeric:
        raise RuntimeError("transformers does not order the n-gram shards numerically; the mapped table would differ")
    cm.get_checkpoint_conversion_mapping("qwen4_moe_text")  # builds the registry
    removed = []
    for key, transforms in list((cm._checkpoint_conversion_mapping_cache or {}).items()):
        if not transforms:
            continue
        kept = [t for t in transforms if not (isinstance(t, WeightConverter) and any(
            "ngram_embedding.shard_" in str(p) for p in getattr(t, "source_patterns", [])))]
        if len(kept) != len(transforms):
            cm.register_checkpoint_conversion_mapping(key, kept, overwrite=True)
            removed.append(key)
    if not removed:
        raise RuntimeError("no n-gram Concatenate converter found to replace")

    class MappedShardTable(torch.nn.Module):
        def __init__(self, parts: int, rows: int, dim: int) -> None:
            super().__init__()
            self.parts, self.rows, self.dim = parts, rows, dim
            for k in range(parts):
                setattr(self, f"shard_{k}", torch.nn.Embedding(rows, dim))

        @property
        def weight(self):  # Qwen4MoeTextNGramEmbedding.forward reads .weight.device
            return self.shard_0.weight

        def forward(self, ids):
            flat = ids.reshape(-1)
            part = torch.div(flat, self.rows, rounding_mode="floor")
            local = flat - part * self.rows
            out = torch.empty((flat.numel(), self.dim), dtype=self.shard_0.weight.dtype, device=flat.device)
            for k in part.unique().tolist():
                if not 0 <= k < self.parts:
                    raise IndexError(f"n-gram id outside the table (part {k})")
                sel = (part == k).nonzero().squeeze(1)
                out[sel] = getattr(self, f"shard_{k}").weight[local[sel]]
            return out.reshape(*ids.shape, self.dim)

    original_init = mq.Qwen4MoeTextNGramEmbedding.__init__

    def init(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        rows, dim = self.ngram_embedding.num_embeddings, self.ngram_embedding.embedding_dim
        parts = config.split_ngram_parts
        if rows % parts:
            raise RuntimeError(f"{rows} n-gram rows do not split into {parts} equal shards")
        self.ngram_embedding = MappedShardTable(parts, rows // parts, dim)

    mq.Qwen4MoeTextNGramEmbedding.__init__ = init
    return {"mode": "mapped", "shard_order_numeric": order_is_numeric, "converter_removed_from": removed}


def is_ngram_table(name: str) -> bool:
    return ".ple_embedding.ngram_embedding." in f".{name}" and name.endswith("weight")


def to_float32(model, torch) -> dict:
    """Float32 compute over the BF16 weights (see the module docstring). Returns what was changed."""
    changed = {"meta_params": 0, "resident_params_widened": 0, "kept_bf16": []}
    for module_name, module in model.named_modules():
        for name, param in list(module._parameters.items()):
            if param is None or not param.is_floating_point() or param.dtype == torch.float32:
                continue
            full = f"{module_name}.{name}" if module_name else name
            if is_ngram_table(full):
                changed["kept_bf16"].append(full)
                continue
            if param.device.type == "meta":
                module._parameters[name] = torch.nn.Parameter(
                    torch.empty(param.shape, dtype=torch.float32, device="meta"), requires_grad=False)
                changed["meta_params"] += 1
            else:
                module._parameters[name] = torch.nn.Parameter(param.detach().float(), requires_grad=False)
                changed["resident_params_widened"] += 1
        for name, buf in list(module._buffers.items()):
            if buf is not None and buf.is_floating_point() and buf.dtype != torch.float32 and buf.device.type != "meta":
                module._buffers[name] = buf.float()
    for module_name, module in model.named_modules():
        if module_name.endswith(".ple_embedding.ngram_embedding"):
            module.register_forward_hook(lambda _m, _i, out: out.float())
    return changed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--fixtures", required=True, type=Path, help="tests/fixtures of the repository")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--offload", required=True, type=Path, help="accelerate offload folder (must stay nearly empty)")
    ap.add_argument("--site", type=Path, help="directory prepended to sys.path (the transformers overlay)")
    ap.add_argument("--requests", default=",".join(DEFAULT_ORDER), help="ids in run order")
    ap.add_argument("--required", default=",".join(REQUIRED), help="ids run regardless of the time budget")
    ap.add_argument("--budget-seconds", type=float, default=2400.0,
                    help="no optional request starts if it would end after this many seconds from start")
    ap.add_argument("--arithmetic", choices=["bf16-autocast", "f32"], default="bf16-autocast")
    ap.add_argument("--no-fallback", action="store_true")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--offload-limit-mib", type=int, default=1024)
    ap.add_argument("--smoke-layers", type=int, default=0, help="plumbing test only: first N layers, no PLE")
    ap.add_argument("--smoke-keep-ple", action="store_true", help="plumbing test keeps the PLE block of layer 1")
    ap.add_argument("--ngram", choices=["mapped", "resident"], default="mapped",
                    help="mapped: the 128 release shards memory-mapped (see install_mapped_ngram); "
                         "resident: transformers' own 38 GiB concatenated copy")
    ap.add_argument("--revision", default=REVISION)
    args = ap.parse_args()

    t_start = time.time()
    if args.site:
        sys.path.insert(0, str(args.site))
    import torch
    import transformers
    import accelerate
    import safetensors
    from transformers import AutoConfig, Qwen4MoeForConditionalGeneration

    torch.set_num_threads(args.threads)
    sampler = MemorySampler()
    sampler.start()
    args.out.mkdir(parents=True, exist_ok=True)
    args.offload.mkdir(parents=True, exist_ok=True)
    smoke = args.smoke_layers > 0

    versions = {"python": platform.python_version(), "torch": torch.__version__,
                "transformers": transformers.__version__, "transformers_file": transformers.__file__,
                "accelerate": accelerate.__version__, "safetensors": safetensors.__version__}
    for mod in ("tokenizers", "tiktoken", "numpy", "huggingface_hub"):
        try:
            versions[mod] = importlib.import_module(mod).__version__
        except Exception as error:  # noqa: BLE001
            versions[mod] = f"unavailable: {error}"
    cpu = "unknown"
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except (OSError, StopIteration):
        pass
    log("versions", json.dumps(versions))

    manifest = {
        "kind": "clef2 stage B reference" if not smoke else "PLUMBING SMOKE TEST, NOT A REFERENCE",
        "smoke_layers": args.smoke_layers, "release": "Cloudflare/clef-2", "revision": args.revision,
        "model_dir": str(args.model_dir), "versions": versions, "cpu": cpu, "threads": args.threads,
        "official_files_sha256": {n: sha256_file(args.model_dir / n) for n in OFFICIAL_FILES
                                  if (args.model_dir / n).exists()},
        "complete": False, "requests": {}, "skipped": {}, "events": [],
    }
    manifest["arithmetic"] = args.arithmetic

    def write_manifest() -> None:
        manifest["wall_seconds"] = round(time.time() - t_start, 1)
        manifest["memory_peak"] = sampler.report()
        manifest["offload_folder_mib"] = round(dir_bytes(args.offload) / (1 << 20), 1)
        dump_json(args.out / "manifest.json", manifest)

    # 1. Official code and tokenizer; input ids against the Stage A goldens before any backbone work.
    jsm, tokenizer = load_official(args.model_dir)
    requests = {r["id"]: r for r in json.loads((args.fixtures / "requests.json").read_text())}
    goldens = {r["id"]: r for r in json.loads((args.fixtures / "tokens.json").read_text())["records"]}
    order = [r for r in args.requests.split(",") if r]
    required = set(r for r in args.required.split(",") if r)
    encoded_by_id = {}
    for rid in order:
        encoded, problems = check_encoding(jsm, tokenizer, requests[rid], goldens[rid])
        if problems:
            log("ENCODING MISMATCH", rid, problems)
            manifest["events"].append({"encoding_mismatch": rid, "problems": problems})
            write_manifest()
            return 3
        encoded_by_id[rid] = encoded
    manifest["input_ids_equal_tokens_json"] = {rid: True for rid in order}
    log("input ids equal tokens.json for", order)

    # 2. Plumbing of the head: the release head reproduces the Stage A head goldens.
    manifest["head_golden_check"] = head_golden_check(jsm, args.model_dir, args.fixtures, torch)
    log("head golden check", manifest["head_golden_check"])
    if not manifest["head_golden_check"]["pass"]:
        write_manifest()
        return 4

    # 3. Backbone, as load_release_model loads it, but with the CPU/disk device map.
    config = AutoConfig.from_pretrained(str(args.model_dir), local_files_only=True)
    if not isinstance(config, Qwen4MoeForConditionalGeneration.config_class):
        raise RuntimeError(f"config class {type(config)} is not the release model's")
    if smoke:
        tc = config.text_config
        tc.num_hidden_layers = args.smoke_layers
        tc.layer_types = tc.layer_types[: args.smoke_layers]
        if not args.smoke_keep_ple:
            tc.ple_layer_ids = []
    manifest["ngram"] = install_mapped_ngram(torch) if args.ngram == "mapped" else {"mode": "resident"}
    log("n-gram table:", manifest["ngram"])
    with torch.device("meta"):
        skeleton = Qwen4MoeForConditionalGeneration(config)
    device_map, uncovered = build_device_map(skeleton)
    del skeleton
    if uncovered:
        raise RuntimeError(f"device map misses {len(uncovered)} tensors, e.g. {uncovered[:5]}")
    manifest["device_map_summary"] = {
        "cpu": sorted(k for k, v in device_map.items() if v == "cpu"),
        "disk_entries": sum(1 for v in device_map.values() if v == "disk"),
    }
    t_load = time.time()
    log("loading backbone;", manifest["device_map_summary"])
    backbone, loading_info = Qwen4MoeForConditionalGeneration.from_pretrained(
        str(args.model_dir), config=config, dtype=torch.bfloat16, device_map=device_map,
        offload_folder=str(args.offload), attn_implementation="sdpa", use_kernels=False,
        output_loading_info=True, local_files_only=True)
    manifest["load_seconds"] = round(time.time() - t_load, 1)
    info = {k: sorted(map(str, v)) if isinstance(v, (set, list, tuple)) else str(v) for k, v in loading_info.items()}
    # load_release_model raises on any missing, mismatched or unexpected key. Keys the model class itself
    # declares ignorable (the MTP block, `_keys_to_ignore_on_load_unexpected`) are recorded, not fatal, in case
    # this transformers release reports them where the 5.26.0.dev0 build Cloudflare used did not.
    import re as _re
    ignorable = [_re.compile(p) for p in (getattr(backbone, "_keys_to_ignore_on_load_unexpected", None) or [])]
    unexpected = [k for k in map(str, loading_info.get("unexpected_keys") or [])
                  if not any(p.search(k) for p in ignorable)]
    manifest["unexpected_keys_ignorable_by_class"] = len(loading_info.get("unexpected_keys") or []) - len(unexpected)
    incomplete = bool(unexpected) or any(loading_info.get(key) for key in ("missing_keys", "mismatched_keys", "error_msgs"))
    manifest["loading_info"] = {k: (v[:20] + [f"... {len(v)} in all"] if isinstance(v, list) and len(v) > 20 else v)
                                for k, v in info.items()}
    log("loaded in", manifest["load_seconds"], "s; incomplete =", incomplete)
    if incomplete and not smoke:
        log("Incomplete Clef v2 backbone (load_release_model would raise):", manifest["loading_info"])
        write_manifest()
        return 5
    offload_mib = dir_bytes(args.offload) / (1 << 20)
    if offload_mib > args.offload_limit_mib:
        manifest["events"].append({"offload_folder_too_large_mib": offload_mib})
        log("offload folder holds", offload_mib, "MiB: weights were copied; fix the device map")
        write_manifest()
        return 6
    placement = {}
    for name, param in backbone.named_parameters():
        key = (str(param.device), str(param.dtype).removeprefix("torch."))
        placement[" ".join(key)] = placement.get(" ".join(key), 0) + param.numel()
    manifest["parameter_placement_numel"] = placement
    ngram = [p for n, p in backbone.named_parameters() if is_ngram_table(n)]
    if (not smoke or args.smoke_keep_ple) and (
            len(ngram) != (128 if args.ngram == "mapped" else 1)
            or any(p.device.type != "cpu" or p.dtype != torch.bfloat16 for p in ngram)):
        raise RuntimeError("the n-gram table is not on the CPU in BF16 as expected")
    manifest["ngram"]["rows"] = sum(int(p.shape[0]) for p in ngram)
    manifest["memory_after_load"] = sampler.sample()
    backbone.config.use_cache = False
    head_config = json.loads((args.model_dir / "joint_head_config.json").read_text())
    if head_config["hidden_size"] != backbone.config.text_config.hidden_size:
        raise ValueError("Joint schema head hidden size does not match the backbone")
    from safetensors.torch import load_file

    def make_head(dtype):
        head = jsm.JointSchemaHead(**head_config)
        head.load_state_dict(load_file(str(args.model_dir / "joint_head.safetensors")), strict=True)
        return head.to(device="cpu", dtype=dtype)

    model = jsm.ClefModel(backbone, make_head(torch.bfloat16)).eval().requires_grad_(False)
    head32 = make_head(torch.float32).eval().requires_grad_(False)
    processor = types.SimpleNamespace(tokenizer=tokenizer)

    captured = {}
    encoder = backbone.model.language_model
    encoder.register_forward_hook(lambda _m, _i, out: captured.__setitem__("hidden", out.last_hidden_state.detach()))
    model.head.register_forward_hook(lambda _m, _i, out: captured.__setitem__("logits", [t.detach() for t in out[0]]))

    arithmetic = args.arithmetic
    if arithmetic == "f32":
        manifest["f32_conversion"] = to_float32(model, torch)
    write_manifest()

    def f32_head_logits(encoded, hidden32):
        span_ids = sorted({encoded.input_ids[i] for q in encoded.questions for (s, e) in q.option_spans
                           for i in range(s, e)})
        rows = backbone.get_output_embeddings().weight[torch.tensor(span_ids)].float()
        remap = {t: i for i, t in enumerate(span_ids)}
        compact = torch.tensor([[remap.get(t, 0) for t in encoded.input_ids]], dtype=torch.long)
        with torch.inference_mode():
            out = head32(hidden32.unsqueeze(0), compact, torch.ones(1, hidden32.shape[0], dtype=torch.long),
                         [encoded], rows)[0]
        return [t.float().tolist() for t in out]

    def run_one(rid: str) -> dict:
        request = requests[rid]
        encoded = encoded_by_id[rid]
        captured.clear()
        t0 = time.time()
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=(arithmetic == "bf16-autocast")):
            response = jsm.systemone(model, processor, request)
        seconds = time.time() - t0
        hidden = captured["hidden"][0].float().contiguous()
        logits = [t.float() for t in captured["logits"]]
        if list(hidden.shape) != [len(encoded.input_ids), head_config["hidden_size"]]:
            raise RuntimeError(f"hidden shape {list(hidden.shape)} for {len(encoded.input_ids)} tokens")
        finite = bool(torch.isfinite(hidden).all()) and all(bool(torch.isfinite(t).all()) for t in logits)
        return {"request": request, "encoded": encoded, "response": response, "hidden": hidden,
                "logits": logits, "seconds": seconds, "finite": finite,
                "hidden_dtype": str(captured["hidden"].dtype).removeprefix("torch.")}

    def write_outputs(rid: str, r: dict) -> dict:
        d = args.out / rid
        d.mkdir(parents=True, exist_ok=True)
        encoded = r["encoded"]
        hidden = r["hidden"]
        dump_json(d / "input_ids.json", list(encoded.input_ids))
        hidden.numpy().astype("<f4").tofile(d / "hidden.f32")
        f32_head = f32_head_logits(encoded, hidden)
        questions, probabilities = [], []
        for q, lg, lg32 in zip(encoded.questions, r["logits"], f32_head):
            probs = lg.softmax(-1)
            if not bool(torch.isfinite(probs).all()) or abs(float(probs.sum()) - 1.0) > 1e-5:
                raise RuntimeError(f"{rid}/{q.question_id}: probabilities not finite or not summing to 1")
            questions.append({"id": q.question_id, "option_ids": list(q.option_ids), "logits": lg.tolist(),
                              "logits_f32_head": lg32})
            probabilities.append({"id": q.question_id, "option_ids": list(q.option_ids),
                                  "probabilities": dict(zip(q.option_ids, probs.tolist())),
                                  "sum": float(probs.double().sum())})
        common = {"id": rid, "arithmetic": arithmetic, "tokens": len(encoded.input_ids)}
        dump_json(d / "logits.json", {**common, "questions": questions})
        dump_json(d / "probabilities.json", {**common, "questions": probabilities})
        dump_json(d / "answer.json", r["response"])
        files = {name: sha256_file(d / name) for name in
                 ("input_ids.json", "hidden.f32", "logits.json", "probabilities.json", "answer.json")}
        norms = hidden.norm(dim=-1)
        entry = {
            "tokens": len(encoded.input_ids), "questions": len(encoded.questions), "seconds": round(r["seconds"], 2),
            "seconds_per_token": round(r["seconds"] / len(encoded.input_ids), 4),
            "hidden_dtype_in_model": r["hidden_dtype"], "hidden_shape": list(hidden.shape),
            "hidden_row_norm": {"mean": float(norms.mean()), "min": float(norms.min()), "max": float(norms.max())},
            "hidden_max_abs": float(hidden.abs().max()),
            "max_abs_logit_diff_bf16_head_vs_f32_head": max(
                max(abs(a - b) for a, b in zip(q["logits"], q["logits_f32_head"])) for q in questions),
            "files_sha256": files,
        }
        fixture = {**common, "revision": args.revision, "hidden_shape": list(hidden.shape),
                   "hidden_f32_sha256": files["hidden.f32"], "input_ids_sha256": files["input_ids.json"],
                   "questions": [{**q, "probabilities": p["probabilities"]} for q, p in zip(questions, probabilities)],
                   "response": r["response"]}
        dump_json(args.out / "fixtures" / "reference" / f"{rid}.json", fixture)
        return entry

    # 4. Requests, one at a time as systemone() serves them; the model is loaded once.
    done_times = []  # (seconds, tokens)
    index = 0
    while index < len(order):
        rid = order[index]
        tokens = len(encoded_by_id[rid].input_ids)
        if rid not in required and done_times:
            estimate = max(s * max(1.0, tokens / t) for s, t in done_times)
            if time.time() - t_start + estimate > args.budget_seconds:
                manifest["skipped"][rid] = f"time budget: estimated {estimate:.0f} s would pass {args.budget_seconds:.0f} s"
                log("skip", rid, manifest["skipped"][rid])
                index += 1
                continue
        log("request", rid, tokens, "tokens, arithmetic", arithmetic)
        try:
            result = run_one(rid)
            problem = None if result["finite"] else "non-finite hidden state or logits"
        except RuntimeError as error:
            if arithmetic != "bf16-autocast" or "BFloat16" not in str(error):
                raise
            result, problem = None, f"RuntimeError: {error}"
        if problem is not None:
            manifest["events"].append({"request": rid, "arithmetic": arithmetic, "problem": problem})
            log("problem under", arithmetic, ":", problem)
            if arithmetic == "f32" or args.no_fallback:
                write_manifest()
                return 7
            arithmetic = "f32"
            manifest["arithmetic"] = "f32"
            manifest["f32_conversion"] = to_float32(model, torch)
            manifest["requests"] = {}
            done_times = []
            index = 0
            log("switched to float32 compute over the BF16 weights; rerunning every request")
            write_manifest()
            continue
        manifest["requests"][rid] = write_outputs(rid, result)
        done_times.append((result["seconds"], tokens))
        log("done", rid, f"{result['seconds']:.1f} s", "mem", sampler.sample())
        offload_mib = dir_bytes(args.offload) / (1 << 20)
        if offload_mib > args.offload_limit_mib:
            manifest["events"].append({"offload_folder_too_large_mib": offload_mib})
            write_manifest()
            return 6
        write_manifest()
        index += 1

    manifest["complete"] = True
    manifest["order"] = [rid for rid in order if rid in manifest["requests"]]
    manifest["arithmetic_note"] = (
        "bf16-autocast: BF16 weights, torch.autocast('cpu', bfloat16) around the official systemone() "
        "(backbone and head, head cast to BF16 as load_release_model does). CPU autocast op lists differ from "
        "CUDA's, so this is the official policy on a different device, not Cloudflare's CUDA numerics."
        if arithmetic == "bf16-autocast" else
        "f32: float32 compute over the BF16 release weights (disk modules widened on load, resident modules "
        "widened in memory, n-gram table BF16 with its lookup cast to float32), head float32, no autocast.")
    write_manifest()
    sampler.running = False
    repo_manifest = {k: manifest[k] for k in ("kind", "release", "revision", "arithmetic", "arithmetic_note",
                                              "versions", "cpu", "threads", "official_files_sha256", "order",
                                              "skipped", "events", "load_seconds", "wall_seconds", "memory_peak",
                                              "offload_folder_mib", "head_golden_check", "smoke_layers")}
    repo_manifest["versions"] = {k: v for k, v in manifest["versions"].items() if k != "transformers_file"}
    repo_manifest["memory_peak"] = {k: v for k, v in manifest["memory_peak"].items() if k != "cgroup"}
    repo_manifest["requests"] = {rid: {k: v for k, v in e.items()} for rid, e in manifest["requests"].items()}
    repo_manifest["hidden_states"] = "kept with the run outputs, not in the repository (raw float32 [T][2048])"
    dump_json(args.out / "fixtures" / "reference" / "manifest.json", repo_manifest)
    log("complete:", len(manifest["requests"]), "requests,", round(time.time() - t_start), "s; peak", manifest["memory_peak"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
