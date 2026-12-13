# Recipes: stage, build, run the Clef-2 kit payloads, file

Development-only (names hosts and paths; the filer leaves this file and STATUS.md and `tools/kit/` out of the
published commit). Everything below was run as written unless a line says "not run".

```sh
W=/var/tmp/extension-tests; K=$W/gpu-kit; REPO=clef2-gufo-extension
EXT=$W/$REPO; B=$EXT.build; SOURCE_WT=/tmp/extension-work/wt/$REPO
FLEET="remote-exec compute-host --cwd $W --"
```

Check `$K/STOP` before every step of more than a minute. If it exists, follow NIGHT-RULES "The reboot".

## 1. Stage and check the release

```sh
ssh compute-host "test ! -e $K/STOP && df -h /nix | tail -1"     # needs >= 40 GB free
rsync -a --delete --exclude .git/ $SOURCE_WT/ compute-host:$EXT/
ssh compute-host bash $EXT/tools/kit/check-release.sh /opt/models/weights/gufoext-clef-2   # expect: OK: 50 files
```

Measured 2026-12-13: `OK: 50 files` (113,870,203,964 bytes). On compute-host `/opt/models/weights/gufoext-clef-2` is a link to
local disk; it does not resolve on the storage host.

## 2. Build (compile only)

```sh
W2="flock -w 3600 $W/locks/build.lock systemd-run --user --scope -q -p MemoryMax=32G -p MemorySwapMax=0 -- nice -n 10 nix develop $W/sdk/checked-profile --command"
$FLEET $W2 bash $W/sdk/bin/intree.sh configure $EXT $B
$FLEET $W2 env JOBS=24 bash $W/sdk/bin/intree.sh build $EXT $B
```

Measured: fresh build dir, configure plus build of every manifest target 76 s (ccache 70% warm), scope
`memory.peak` 6.7 GB. The parity tool is `$B/extensions/build/clef2/build/clef2_parity`.

CPU tests (never over 16 GiB, no GPU visible; `CLEF2_MODEL_DIR` is read from the environment):

```sh
$FLEET flock -w 3600 $W/locks/ref.lock systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 -- nice -n 10 \
  nix develop $W/sdk/checked-profile --command runtime-test -- \
  env HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
  CLEF2_MODEL_DIR=/opt/models/weights/gufoext-clef-2 CLEF2_FIXTURES=$EXT/tests/fixtures \
  ctest --test-dir $B -R '^clef2\.' -LE 'gpu|hip|npu' --output-on-failure
```

Install the module into a fresh store (compile only; run before the device jobs, outside the device lane):

```sh
$FLEET flock -w 3600 $W/locks/build.lock systemd-run --user --scope -q -p MemoryMax=32G -p MemorySwapMax=0 -- nice -n 10 \
  runtime-test -- bash $EXT/tools/kit/install-module.sh
```

Measured: `Installed clef2 0.1.0 (... sha256 20ba386c7633)`. The device payloads read the store from `$EXT.modules`.

## 3. models.lock.json

Already generated (40 files, 113.87 GB, sizes equal the staged release). To regenerate or check:

```sh
env -u HF_TOKEN HF_HOME=$(mktemp -d) python3 $W/sdk/gufo-src/tools/models/lock.py $SOURCE_WT      # needs the network (the storage host)
python3 $W/sdk/gufo-src/tools/models/lock.py --check $SOURCE_WT                                     # offline
```

## 4. Device jobs (one GPU lane job at a time; background them and wait for the completion notice)

Common launch (exit 75 or 76: lane busy or production loaded a model; retry in a few minutes). Warm the weights
first so the job does not hold the GPU while it reads: `cat /opt/models/weights/gufoext-clef-2/model-*.safetensors > /dev/null`.

```sh
RT="runtime-test --allow-gpu /dev/dri/renderD128 --"
JOB() { $FLEET $RT env WAIT=3600 CLEF2_MODEL_DIR=/opt/models/weights/gufoext-clef-2 CLEF2_SRC=$EXT \
        bash --noprofile --norc $K/gpu_job.sh "$1" $EXT/tools/kit/$1.sh "$2" "$3"; }
JOB clef2-load-smoke 1800 90
JOB clef2-parity     3000 90
JOB clef2-serve      1500 90
```

| Step | Payload | Need | Max seconds | Writes into the kit output directory |
| --- | --- | --- | --- | --- |
| clef2-load-smoke | `tools/kit/clef2-load-smoke.sh` | 90 GiB | 1800 | `response.json`, `timing.txt` (seconds, peak RSS), `rss.tsv`, `decide.err`, `diagnose-extensions.json` |
| clef2-parity | `tools/kit/clef2-parity.sh` | 90 GiB | 3000 | `metrics.json` (G1, G3, G4), `g2.json`, `parity/<id>/{logits.json,answers.json,hidden.f32}`, `parity.log`, `g2.log` |
| clef2-serve | `tools/kit/clef2-serve.sh` | 90 GiB | 1500 | `request.json`, `response.json`, `http-code.txt`, `timing.txt`, `ready.txt`, `serve.log` |
| clef2-reference (only if `data/clef2-ref/manifest.json` is missing) | `tools/kit/clef2-reference.sh` (cpu lane) | 64 GiB | 2700 | `reference.log`, `manifest.json` |

The reference exists (8 requests, 23 questions, `$W/data/clef2-ref`): skip that row. If it must be rerun, use
`env LANE=cpu` in place of `$RT` and no `--allow-gpu`. Never run payloads other than through the kit.

Payloads read, through `tools/kit/common.sh`: `CLEF2_MODEL_DIR`, `CLEF2_SRC` (default `$EXT`), `CLEF2_BUILD`
(`$EXT.build`), `CLEF2_STORE` (`$EXT.modules`), `CLEF2_REF` (`$W/data/clef2-ref`), `CLEF2_PY`. Each needs the full
release; they exit 3 with `not-ready.txt` if it is incomplete (measured: exit 3 on the head-only directory).

The ctests labelled `gpu` (`clef2.gpu.smoke`, `clef2.trunk_load`, `clef2.gpu.head`) are not payloads; the three
payloads above are the evidence set. Binaries for a one-off run are in `$B/extensions/build/clef2/build/`
(`clef2_trunk_load_test` is the first thing to run if `clef2-load-smoke` fails, to separate a load fault from a
runner fault). Not run.

## 5. After the device jobs

Write the measured numbers into docs/QUALITY.md section 4 and STATUS.md, commit, push. Then file:

1. Scrub: `python3 tools/dev/lint_release.py` must print `0 finding(s)`. The history names internal paths (see
   STATUS.md), so publish from a fresh single commit of the release set: everything tracked except `STATUS.md`,
   `RECIPES.md`, `tools/kit/`, `tools/dev/` (the lint's DEV_ONLY list), plus the measured tables copied into QUALITY.
2. Tag `v0.1.0`, make the repo public, compute the digest on a clean clone, add `extensions/clef2.json` to the
   registry fork with the four fields (base_model `Clef-2`, quantization `["Q8_0"]`, drafting `[]`, image_input
   `false`) and licence `MIT AND Apache-2.0`, regenerate `index.json`, run `tools/registry.py check` and
   `verify clef2`, install by URL into an empty store, open one PR from the fork.
3. The PR body states: text only; images and video not run; one decode pass per input token; the reference is a
   CPU capture of the official code; the gates, the numbers and what was not run.
