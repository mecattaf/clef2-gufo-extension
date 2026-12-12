# Status

Scaffold only: interface headers with stubs that return "not implemented".

- Configure and build (both targets, HIP enabled) against the Gufo 0.41.0 in-tree build: green.
  `gufo_clef2` and `gufo_clef2_hip` link the host exports `gufo::qwen4_35b_a3b` and
  `gufo::qwen4_35b_a3b_hip` without error at configure and at link.
- No tests are registered yet; the per-area files `cmake/tests_*.cmake` are empty.
- Not run: everything on a device.
