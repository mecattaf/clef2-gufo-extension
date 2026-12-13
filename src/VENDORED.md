# Vendored files

Copied from `mecattaf/reax-gufo-extension` at tag v0.1.0
(`ca57f0234a06433d8f9029a5e4dfdf949860f450`), licence MIT (the donor's own LICENSE,
Copyright (c) 2026 mecattaf; the REAX Engine licence it relies on is
`LICENSES/reax-engine.txt`).

| File | Change |
| --- | --- |
| `json_python.cpp` | namespace `reax` -> `clef2`; includes the new `json_python.hpp` (declares `Value`, `PythonJson`, `PythonDescribe`) instead of `core.hpp` |
| `common/q8_quantize.{cpp,hpp}` | namespace `reax::common` -> `clef2::common` |
| `common/safetensors_files.{cpp,hpp}` | namespace `reax::common` -> `clef2::common`; error prefix and one comment |
