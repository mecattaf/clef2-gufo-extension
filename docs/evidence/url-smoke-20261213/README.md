# Install by URL and device smoke of the tagged commit (kit job `clef2-url-smoke-20261213T040136Z`)

Recorded after the release commit `08fa09cb54ae7773e562aa190ea5de4f77d4ea24` (tag `v0.1.0`), so it is not part of
that commit; the registry pull request states it.

- `install.log`: `gufo extension install https://github.com/mecattaf/clef2-gufo-extension@08fa09cb54ae7773e562aa190ea5de4f77d4ea24 --yes`
  into an empty store with the Gufo 0.41.0 SDK: rc 0, 9 s (warm compiler cache); the only warning is Gufo's
  not-yet-validated notice. The module built is `815964f7…c8388c.so`, the same file name as the module of the device
  run in `docs/evidence/device-20261213/`.
- Through that module on the GPU (admitted 04:16:41Z, ended 04:18:43Z, rc 0, no kernel-log fault):
  `gufo decide` on `request.json`: `decide.json` (`overdue` 0.9977, `large` 0.9985), 59.4 s with the load;
  `gufo serve decision --served-model-name clef-2 --served-model-name Cloudflare/clef-2`: ready in 53.1 s,
  `POST /v1/systemone` with `request.json` 200 in 8.2 s (`response.json`); the server writes the primary served name
  into the response's `model`.
- `overlap`: a CPU-only job of another project ran beside (30.8 ms per token in this step).
