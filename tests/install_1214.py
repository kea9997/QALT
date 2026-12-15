"""Offline installer tests with a tiny stand-in release."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import install_1214 as assets


class Installer(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()
        self.archive = self.root / "fixture.zip"
        self.files = {name: name.encode() for name in assets.FILES}
        with zipfile.ZipFile(self.archive, "w") as bundle:
            for name, data in self.files.items():
                bundle.writestr(name, data)
            bundle.writestr("../unlisted", b"ignored")
        specs = {name: (len(data), hashlib.sha256(data).hexdigest())
                 for name, data in self.files.items()}
        pins = patch.multiple(assets, FILES=specs, ZIP_SIZE=self.archive.stat().st_size,
                              ZIP_SHA256=assets.digest(self.archive))
        pins.start()
        self.addCleanup(pins.stop)

    def test_install_restore_and_offline_recheck(self):
        with patch.object(assets, "download") as fetch:
            with self.assertRaises(ValueError):
                assets.install(self.root, verify=True)
            assets.install(self.root, self.archive)
            self.assertFalse((self.root / "unlisted").exists())
            assets.install(self.root)
            assets.install(self.root, verify=True)
            fetch.assert_not_called()
            (self.root / "eagle/shortlist_1214.i32").unlink()
            fetch.side_effect = lambda dest: dest.write_bytes(self.archive.read_bytes())
            assets.install(self.root)
            fetch.assert_called_once()
        for name, data in self.files.items():
            self.assertEqual((self.root / name).read_bytes(), data)

    def test_conflict_preserves_files_before_downloading(self):
        path = self.root / "models/hot_experts_general.bin"
        path.parent.mkdir()
        path.write_bytes(b"custom")
        with patch.object(assets, "download") as fetch, self.assertRaises(ValueError):
            assets.install(self.root)
        fetch.assert_not_called()
        self.assertEqual(path.read_bytes(), b"custom")
        self.assertFalse((self.root / "eagle").exists())

    def test_bad_archive_and_bad_member_leave_no_assets(self):
        with patch.object(assets, "ZIP_SHA256", "0" * 64), self.assertRaises(ValueError):
            assets.install(self.root, self.archive)
        assets.FILES["models/hot_experts_general.bin"] = (1, "0" * 64)
        with self.assertRaises(ValueError):
            assets.install(self.root, self.archive)
        self.assertEqual(list(self.root.iterdir()), [self.archive])


if __name__ == "__main__":
    unittest.main()
