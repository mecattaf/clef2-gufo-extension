# Device run of 2026-12-13 (kit job `clef2-all-20261213T034121Z`)

One lane acquisition on AMD Strix Halo (Radeon 8060S, gfx1151, 128 GB unified memory), Linux 7.4.0-rc6,
Gufo 0.41.0 (`06aea4c`, extension API 0.3.76), the extension built from this tree and installed as a module
into an empty store, the official `Cloudflare/clef-2` files at revision
`0fe0dd34811ce7402715d7f37ea48ae3147394df` on local NVMe. Admitted 03:43:20Z, ended 03:47:30Z (4 min 10 s
of device time). Paths are written as `<model-dir>`, `<store>`, `<checkout>` and `<kit-out>`.

Three steps, each its own process that loads the model once (`steps.txt`):

| Step | Command | Files | Result |
| --- | --- | --- | --- |
| smoke | `gufo decide --model <model-dir> --clef2-context 16384 --request smoke/request.json` | `smoke/` | rc 0, 69.4 s including load; answer in `smoke/response.json` |
| parity | `clef2_parity --model <model-dir> --fixtures tests/fixtures/requests.json --tokens tests/fixtures/tokens.json --reference <ref> --out ... --dump-hidden --context 16384`, then `tools/reference/head_on_dump.py --dump ...` | `parity/` | G1 pass, G2 pass, G3 argmax and mean pass, G3 max missed (rc 1); see `parity/metrics.json` and `parity/g2.json` |
| serve | `gufo serve decision --model <model-dir> --clef2-context 16384 --served-model-name clef-2`, one `POST /v1/systemone` | `serve/` | loaded in 36.9 s and listened; the POST returned 404 `model_not_found` because the request names `Cloudflare/clef-2` and only `clef-2` was served (fixed in the README by serving both names) |

Files:

- `job.log`, `status.json`, `steps.txt`, `kernel.txt` (no amdgpu reset, ring timeout or page fault), `overlap`
  (a CPU-only job of another project ran beside the parity and serve steps; none ran during the smoke step).
- `mem.tsv`: the kit's 1 s samples: unix time, GTT bytes used, VRAM bytes used, MemAvailable KiB.
- `*/rss.tsv`: the payload's 2 s samples: MemAvailable KiB, the process's RSS KiB, GTT bytes.
- `smoke/decide.err`: `clef2: tokens=260 trunk=7.182s head=0.095s` and the host's `Decision: 7288.71 ms`.
- `parity/requests/<id>/{logits.json,answers.json}`: device logits, probabilities and response bodies for the
  8 fixtures. The device hidden states (`hidden.f32`, 33 MB) are not committed.
- `parity/metrics.json`: G1, G3 (against the reference's BF16-head `logits`), `G3_f32_head` (the same comparison
  against the reference's float32-head `logits_f32_head`, reported only), G4, and per-request timings.

The reference (`<ref>`) is the Stage B CPU capture described in docs/QUALITY.md section 1
(`tests/fixtures/reference/`).
