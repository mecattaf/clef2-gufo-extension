# Clef-2 for Gufo

A [Gufo](https://github.com/gufo-org/gufo) extension that runs Cloudflare's
[Clef-2](https://huggingface.co/Cloudflare/clef-2) decision model on the GPU of AMD Strix Halo
(gfx1151) and serves it through Gufo's decision API (`gufo decide`, `gufo serve decision`,
`POST /v1/systemone`).

Clef-2 reads a JSON state and a set of typed questions (Choice, Noul, Score) and returns one
answer per question with probabilities. The trunk is a fine-tuned Qwen4 mixture-of-experts model;
a 109-million-parameter joint schema head scores the options of every question at once.

This is an independent port. It is not made, endorsed or supported by Cloudflare, the Qwen team or
the Gufo project.

> **0.2.2 declares Gufo extension API 0.3.113 or later.** Later 0.3 Gufo revisions
> accept it. It was last built and tested on Gufo commit
> `4b866ba6c57a04895e23dd10a449fb7618edc2fb` with HIP and hipBLAS.
> The [Qwen4 engine bindings](docs/HEADERS.md) now use Gufo's experimental
> family header. For API 0.3.111 use [0.2.0](https://github.com/mecattaf/clef2-gufo-extension/tree/v0.2.0).
>
> **Earlier GPU results** come from 0.1.0 on Gufo 0.41.0 (gfx1151).
> All 22 high-margin answers matched the reference. The mean probability
> difference was 0.014. The maximum was 0.125, above the 0.05 limit.
> See [the measurements](docs/QUALITY.md). The [Q8 build](docs/Q8.md) uses the same quality checks.

## Weights

The default path uses the official release files (`Cloudflare/clef-2`, revision `0fe0dd34811ce7402715d7f37ea48ae3147394df`,
Apache-2.0) as published. At load, the trunk's
routed-expert and mixer matrices are quantized to Q8_0 and the dense projections to F16 by the Gufo
engine; the n-gram embedding table stays BF16 on disk and is read row by row; the joint head runs in
float32. The pinned [weight licence](https://huggingface.co/Cloudflare/clef-2/blob/0fe0dd34811ce7402715d7f37ea48ae3147394df/LICENSE)
has CRLF line endings and fills the Apache 2.0 appendix copyright field with
`2026 Alibaba Cloud`. The pinned file list and SHA-256 sums are in `models.lock.json`.

For a smaller download, follow the [Q8_0 instructions](docs/Q8.md). This option
uses a 49.12 GB GGUF and the original tokenizer. It needs one preparation step.
The two weight formats have separate quality measurements.

## Install

```sh
gufo extension install https://github.com/mecattaf/clef2-gufo-extension@v0.2.2 --yes
gufo model install clef-2
```

The extension builds a HIP module on install. The model install downloads about 114 GB from Hugging
Face (resumable, pinned by revision and SHA-256).

## Use

```sh
gufo decide --model <model-directory> --request request.json
gufo serve decision --model <model-directory> --served-model-name clef-2 --served-model-name Cloudflare/clef-2
```

`<model-directory>` is the directory `gufo model install` reports for `clef-2` or the prepared Q8 directory. The server answers a
request whose `model` is one of its served names: the official request body says `Cloudflare/clef-2`,
so serve that name too (the option is repeatable), or send `"model": "clef-2"`. Options:
`--clef2-context N` (longest prompt in tokens, default 16384, the official limit) and
`--clef2-max-state-tokens N`.

Request (`request.json`, also sent as the body of `POST /v1/systemone`):

```json
{
  "model": "Cloudflare/clef-2",
  "state": {
    "invoice": {
      "vendor": "Acme",
      "total": 1250.0,
      "currency": "USD",
      "status": "overdue"
    }
  },
  "questions": {
    "status": {
      "type": "choice",
      "instructions": "What is the invoice status?",
      "criteria": {
        "paid": "Invoice is paid.",
        "overdue": "Invoice is past due.",
        "draft": "Not sent."
      }
    },
    "large": {
      "type": "noul",
      "instructions": "Is the total above 1000 USD?"
    }
  }
}
```

Response:

```json
{
  "model": "Cloudflare/clef-2",
  "answers": {
    "status": {
      "type": "choice",
      "choice": "overdue",
      "confidence": 0.998,
      "probabilities": {
        "paid": 0.0012,
        "overdue": 0.998,
        "draft": 0.0008
      }
    },
    "large": {
      "type": "noul",
      "noul": 0.9985
    }
  },
  "usage": {
    "input_tokens": 260,
    "output_tokens": 0
  }
}
```

Request and response follow Clef-2's own `systemone()` format, key order and number spelling included.
A choice answer carries `choice`, `confidence` and `probabilities`; a noul answer carries one number;
a score answer carries `score` (the expected value), `confidence`, `legend` and `probabilities`. Invalid requests come back as an error
for that request; nothing is answered partially.

## Limits

- Text only. Images and video are rejected with an error: the vision tower is not loaded.
- **One decode pass per input token.** Gufo 0.41.0 has no hook for the final hidden state of every prompt
  position, so the trunk is run one token per pass and the hidden row is taken from the output head's input.
  Measured: 27 ms per input token (about 37 tokens per second), so the 260-token README request answers in
  7.3 s and a 1,523-token request in 41 s; a 16,384-token prompt would take about 7.5 minutes (not run).
- One request at a time per process.
- Memory (measured): 42.3 GB of GPU memory (GTT) and 1.8 GB of process memory once loaded; 66 GB at the peak
  of the load (28.3 GB of host staging while the GPU copy fills). Loading takes about 37 to 62 s from local NVMe.
  Nothing else large may be resident in the 128 GB of shared memory while it loads.
- No CPU provider. The extension registers a HIP provider only.
- No speculative decoding, no multi-token prediction, no batching.

## Build requirements

ROCm HIP and hipBLAS (imported targets `hip::host` and `roc::hipblas`) and the Gufo SDK that provides the
Qwen4 engine's public family headers (`gufo/ext/families/qwen/models/flash_next/`, listed in
[docs/HEADERS.md](docs/HEADERS.md)); `extension.cmake` checks for them at configure time and says so if they
are missing. The trunk depends on the host module `qwen4_35b_a3b`.

## Licences

MIT for this extension's own code (`LICENSE`). Third-party material and credits: `NOTICE`,
`THIRD_PARTY_NOTICES.md`, `LICENSES/`.
