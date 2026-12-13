#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Release lint for the Clef-2 extension tree (stdlib only, offline).

    python3 tools/dev/lint_release.py            check the tree, exit 1 on any finding
    python3 tools/dev/lint_release.py --headers  print the docs/HEADERS.md tables

Checks, over git-tracked files (or every file when the tree is not a git checkout):
  * banned constructs in the shipped code (src/, cmake/, extension.cmake, extension.json):
    network, process launching, execute_process, FetchContent/ExternalProject, environment access;
  * includes of gufo/ext/internal/ or of host src/ paths;
  * prebuilt binaries (by suffix and by ELF/PE/Mach-O magic);
  * model ids owned by another extension;
  * CPU provider declarations in extension.json;
  * internal host names, home or scratch paths, people's names and journal paths anywhere in the tree;
  * an SPDX line on every source file.
Development-only files (DEV_ONLY) are skipped: they are not part of a release.
CLEF2_MODEL_DIR and getenv are allowed only under tests/ and tools/.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Development-only files: host-specific notes and payloads. The filer leaves them out of the published commit
# (see RELEASING.md); the lint checks the release set, which is everything tracked except these.
DEV_ONLY = ("STATUS.md", "RECIPES.md", "tools/kit/", "tools/dev/")
TEST_AREA = ("tests/", "tools/", "cmake/clef2_tests.cmake", "cmake/tests_")
SHIPPED = ("src/", "cmake/", "extension.cmake", "extension.json")
CODE_SUFFIX = {".cpp", ".hpp", ".h", ".hip", ".cu", ".cmake", ".py", ".sh"}
BINARY_SUFFIX = {".so", ".a", ".o", ".obj", ".dll", ".dylib", ".exe", ".bin", ".pyc", ".whl", ".gguf"}
MAGIC = (b"\x7fELF", b"MZ", b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe")

BANNED_CODE = [
    (r"\b(socket|getaddrinfo|gethostbyname|libcurl|curl_easy\w*|WinHttp\w*)\b", "network"),
    (r"https?://", "url in shipped code"),
    (r"\b(popen|system|fork|vfork|execv\w*|execl\w*|execp\w*|posix_spawn\w*|CreateProcess\w*)\s*\(", "process launching"),
    (r"std::system|\bsubprocess\b", "process launching"),
    (r"\b(execute_process|FetchContent\w*|ExternalProject\w*|file\s*\(\s*DOWNLOAD)\b", "build-time fetch or process"),
    (r"\b(getenv|secure_getenv|_wgetenv|environ|putenv|setenv)\b|\$ENV\{", "environment access"),
    (r"CLEF2_MODEL_DIR", "test variable outside tests/ and tools/"),
]
INCLUDE_BAD = re.compile(r'#\s*include\s*[<"]([^>"]+)[>"]')
OTHER_EXTENSIONS = re.compile(r'"(reax[\w.-]*|REAX[\w.-]*|qwen4_35b_a3b[\w-]*|pplx[\w-]*|d3-ultra|embedding-gemma[\w-]*)"')
# Written as fragments so that this file does not match itself.
INTERNAL = [re.escape(a + b) for a, b in [
    ("stri", "x(?!\\s+halo)"), ("/ho", "me/"), ("/tm", "p/"), ("/var/", "tmp"), ("/mn", "t/"), ("fleet", "-exec"), ("llama", "-swap"),
    ("gpu", "-kit"), ("journ", "al/"), ("/no", "tes/"), ("dotf", "iles"), ("To", "m\\b"), ("night", "-"), ("supervis", "or"),
    ("rawa", "-care"), ("N" "AS\\b", ""), ("ger", "mano"),
]]
INTERNAL_RE = re.compile("|".join(INTERNAL), re.I)
# Files that may mention these on purpose: none. (The lint script lists its own patterns as fragments.)

HEADER_RE = re.compile(r'#\s*include\s*<(gufo/ext/(?:experimental|families)/[^>]+)>')


def tracked():
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, check=True).stdout
        names = [n for n in out.decode().split("\0") if n]
    except Exception:
        names = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file() and ".git/" not in str(p)]
    return sorted(n for n in names if (ROOT / n).is_file() and not n.startswith(DEV_ONLY))


def strip_comments(text, suffix):
    if suffix in (".cpp", ".hpp", ".h", ".hip", ".cu"):
        text = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)
        text = re.sub(r"//[^\n]*", "", text)
    elif suffix in (".cmake", ".sh", ".py"):
        text = re.sub(r"(?m)^\s*#.*$", "", text)
    return text


def headers():
    found = {}
    for name in tracked():
        p = ROOT / name
        if p.suffix not in {".cpp", ".hpp", ".h", ".hip"} or "tests/" == name[:6] and False:
            continue
        for m in HEADER_RE.finditer(p.read_text(errors="replace")):
            found.setdefault(m.group(1), []).append(name)
    return found


def main():
    if "--headers" in sys.argv:
        print("| Header | Included by |\n| --- | --- |")
        for h, files in sorted(headers().items()):
            print("| `%s` | %s |" % (h, ", ".join("`%s`" % f for f in sorted(files))))
        return 0
    findings = []
    for name in tracked():
        p = ROOT / name
        data = p.read_bytes()
        if p.suffix in BINARY_SUFFIX or data[:4] in MAGIC or data[:2] == b"MZ":
            findings.append((name, 0, "prebuilt binary"))
            continue
        if b"\0" in data[:4096]:
            continue  # safetensors goldens and other data
        text = data.decode("utf-8", errors="replace")
        shipped = name.startswith(SHIPPED)
        for no, line in enumerate(text.splitlines(), 1):
            if INTERNAL_RE.search(line):
                findings.append((name, no, "internal name or path: " + INTERNAL_RE.search(line).group(0)))
        if p.suffix in CODE_SUFFIX and not name.startswith(("tests/fixtures/",)) and "SPDX-License-Identifier" not in text[:600]:
            findings.append((name, 1, "no SPDX line"))
        if p.suffix in {".cpp", ".hpp", ".h", ".hip"}:
            for no, line in enumerate(text.splitlines(), 1):
                m = INCLUDE_BAD.search(line)
                if m and (m.group(1).startswith("gufo/ext/internal") or m.group(1).startswith("src/") or "/src/" in m.group(1)):
                    findings.append((name, no, "private or host-path include: " + m.group(1)))
        if shipped:
            body = strip_comments(text, p.suffix) if p.suffix != ".json" else text
            for no, line in enumerate(body.splitlines(), 1):
                for pat, why in BANNED_CODE:
                    if why.startswith("test variable") and name.startswith(TEST_AREA):
                        continue
                    if re.search(pat, line):
                        findings.append((name, no, why + ": " + line.strip()[:80]))
            if p.suffix == ".json" or name == "extension.cmake":
                for no, line in enumerate(text.splitlines(), 1):
                    m = OTHER_EXTENSIONS.search(line)
                    if m and m.group(1) != "qwen4_35b_a3b":
                        findings.append((name, no, "model id of another extension: " + m.group(1)))
    manifest = json.loads((ROOT / "extension.json").read_text())
    for prov in manifest.get("providers", []):
        if not prov.get("serving", {}).get("hip") or any(k for k in prov.get("serving", {}) if k.lower() in ("cpu", "host")):
            findings.append(("extension.json", 0, "provider %s is not HIP-only" % prov.get("id")))
    for model in manifest.get("models", []):
        if "cpu" in json.dumps(model).lower():
            findings.append(("extension.json", 0, "model %s mentions cpu" % model.get("id")))
    for f in findings:
        print("%s:%d: %s" % f)
    print("lint: %d finding(s)" % len(findings))
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
