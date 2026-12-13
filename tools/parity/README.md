# clef2_parity

Runs the fixture requests through the provider's own runner on the GPU and
compares with the CPU reference. Hardware round only; nothing here runs in the
coding round.

    clef2_parity --model DIR --fixtures tests/fixtures/requests.json \
                 --tokens tests/fixtures/tokens.json --reference REF --out OUT \
                 [--dump-hidden] [--context 16384] [--margin 0.10] \
                 [--max-prob-diff 0.05] [--mean-prob-diff 0.015]

Without `--model` it exits 77 (skipped).

Reference layout (`REF`): per request `REF/<id>/logits.json` with
`{"questions":[{"id","option_ids","logits":[...]}]}` (one record of
`tests/fixtures/answers.json`), and optionally `REF/<id>/hidden.f32`
(raw little-endian float32, `[tokens][2048]`, final-normed hidden states).
`REF/answers.json` in the fixture shape is accepted when a request has no
directory. Requests without a reference are run and checked for G1 only.

Output (`OUT`): `OUT/<id>/{logits.json, answers.json[, hidden.f32]}` and
`OUT/metrics.json`:

- G1: input ids and question/option spans equal `tokens.json` (exact).
- G3: argmax agreement on questions whose reference top-2 probability margin
  is at least `--margin`, plus max and mean absolute probability difference,
  with a per-question table.
- G4 (reported only): mean and minimum per-position cosine of the device hidden
  states against `REF/<id>/hidden.f32`.

Exit status: 0 when G1 holds and (if `--reference` was given) G3 holds; 1 when a
gate fails; 2 on a setup error.

G2 (the head alone): run the official head on the dumped hidden states,

    CLEF2_HEAD_DIR=<head file set> CLEF2_MODEL_DIR=<release> \
      python -I tools/reference/head_on_dump.py --dump OUT

which compares with `OUT/<id>/logits.json` (threshold 2e-3) and writes `OUT/g2.json`.
