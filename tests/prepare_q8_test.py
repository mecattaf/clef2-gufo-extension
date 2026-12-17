# SPDX-License-Identifier: MIT
"""Run with python tests/prepare_q8_test.py in the Q8 preparation environment."""
import hashlib
from pathlib import Path
import runpy
import tempfile
import unittest

tools = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/prepare_q8.py"))


class PreparationTests(unittest.TestCase):
    def test_digest_and_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "source"
            src.write_bytes(b"test")
            digest = hashlib.sha256(b"test").hexdigest()
            with self.assertRaisesRegex(ValueError, "expected 5 bytes"):
                tools["copy_checked"](src, Path(tmp) / "short", 5, digest)
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                tools["copy_checked"](src, Path(tmp) / "invalid", 4, "0" * 64)
            dest = Path(tmp) / "correct"
            tools["copy_checked"](src, dest, 4, digest)
            self.assertEqual(dest.read_bytes(), b"test")

    def test_never_replace_existing_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileExistsError):
                tools["prepare"](root / "unused", root, root)

    def test_corrupt_support_does_not_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "LICENSE").write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "expected"):
                tools["prepare"](root / "unused", root, root / "new")
            self.assertEqual(list(root.iterdir()), [root / "LICENSE"])


if __name__ == "__main__":
    unittest.main()
