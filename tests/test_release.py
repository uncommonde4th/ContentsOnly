"""Offline checks for tag and native release asset validation."""
import hashlib
import tempfile
import unittest
from pathlib import Path

from tools.release import allowed_source, check_version, prepare


class ReleaseTests(unittest.TestCase):
    def test_exact_version_and_prerelease(self):
        for suffix in ("", "a2", "b1", "rc10"):
            version = "0.4.0" + suffix
            self.assertEqual(check_version(version, "v" + version), bool(suffix))
        for tag in ("0.4.0", "v0.4.1", "v0.4.0a2", "v0.4.0+local"):
            with self.assertRaises(ValueError):
                check_version("0.4.0", tag)
        for version in ("0.4", "0.4.0-rc1", "0.4.0\nother=value", "0.04.0"):
            with self.assertRaises(ValueError):
                check_version(version, "v" + version)

    def test_source_archive(self):
        for name in ("models/model.pt", "src/weights.onnx", "docs/page.jpg",
                     "session.db", ".private/notes.md", "data/labels.txt"):
            self.assertFalse(allowed_source(b"100644 blob sha\t" + name.encode()))
        self.assertFalse(allowed_source(b"120000 blob sha\tsrc/link.py"))
        self.assertTrue(allowed_source(b"100644 blob sha\tsrc/contentsonly/api.py"))


class NativeAssetTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / "release"
        self.archives = []
        for platform, extension in (("linux", ".tar.gz"), ("windows", ".zip")):
            folder = self.root / f"ContentsOnly-{platform}-x86_64-runtime-only"
            folder.mkdir()
            path = folder / f"ContentsOnly-1.2.3-{platform}-x86_64{extension}"
            path.write_bytes(platform.encode())
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            (folder / (path.name + ".sha256")).write_text(f"{digest}  {path.name}\n")
            self.archives.append(path)

    def test_only_native_assets(self):
        (self.root / "python-wheel").mkdir()
        prepare("1.2.3", self.root, self.output)
        self.assertEqual({p.name for p in self.output.iterdir()},
                         {"SHA256SUMS", *(p.name for p in self.archives)})
        for path in self.archives:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertIn(f"{digest}  {path.name}\n", (self.output / "SHA256SUMS").read_text())

    def test_mismatch_and_tampering(self):
        with self.assertRaises(ValueError):
            prepare("1.2.4", self.root, self.output)
        self.archives[1].write_bytes(b"changed")
        with self.assertRaises(ValueError):
            prepare("1.2.3", self.root, self.output)
        self.assertFalse(self.output.exists())

    def test_extra_file(self):
        (self.archives[0].parent / "weights.onnx").touch()
        with self.assertRaises(ValueError):
            prepare("1.2.3", self.root, self.output)
        self.assertFalse(self.output.exists())
