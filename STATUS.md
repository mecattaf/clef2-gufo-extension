# Status

Scaffold only: interface headers with stubs that return "not implemented".

- Configure and build (both targets, HIP enabled) against the Gufo 0.41.0 in-tree build: green.
  `gufo_clef2` and `gufo_clef2_hip` link the host exports `gufo::qwen4_35b_a3b` and
  `gufo::qwen4_35b_a3b_hip` without error at configure and at link.
- No tests are registered yet; the per-area files `cmake/tests_*.cmake` are empty.
- Not run: everything on a device.

## Trunk: hidden-state capture decision (clef2-trunk, read from Gufo v0.41.0 @06aea4c source)

Decision: keep the planned route. The weight source gives the output head (`lm_head`) a
`format_state`; the executor then calls our `Stages::Linear` for it, and `LinearInput::x` is the
row the head reads: `s_.mixed`, the output of the model-level hyper-connection mixer `hc_head`,
which "doubles as the output norm" (weights.hpp:150). That is the post-final-norm hidden state.

What the source shows [read]:
- `Executor::Dense` hands a tensor with `format_state` to `StageLinear` (rocm/executor_layers.cpp:144-148);
  `StageLinear` calls `stages_->Linear` (rocm/executor.cpp:1014-1020).
- After the last layer, a pass runs `HcMix(hc_head, ...)` then `Dense(output, s_.mixed, s_.logits, n_logits)`
  (rocm/executor_passes.cpp:832-840).
- Without an MTP or DFlash2 drafter `max_logit_rows` is 1 (engine.cpp:301-306), so every pass reaches the
  head on exactly one row, its last. There is no public all-rows path in v0.41.0.
- `Session::Evaluate` feeds one token per pass (engine.cpp:1224-1241). One `Evaluate` per input id
  therefore yields the hidden row of every position.
- `DraftHead` is called only when an MTP block is loaded (engine.cpp:224-232). MTP stays off, so it keeps
  its default (empty head).
- Decode passes replay as HIP graphs (rocm/executor_passes.cpp:302-304). The stage therefore copies `x` into
  one fixed scratch row (graph-safe), and `Trunk::Run` copies that row into row t of its [T][2048] matrix
  after each `Evaluate`. It also zeroes `out` (the unused logits) so the logits stay deterministic.

Cost: one decode pass per input token (about 17.5 ms per token on this host [assumed from the host's
note]). Fallbacks (DraftHead dummy, kReduceOutputs) are not needed.
