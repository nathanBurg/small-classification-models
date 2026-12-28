"""Offline regression tests for the release installer."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import unittest

INSTALL = Path(__file__).resolve().with_name("install.sh")
TARGET = "x86_64-unknown-linux-gnu"
ARCHIVE = f"scm-1.2.3-{TARGET}.tar.gz"
PAYLOAD = b"fixture binary\n"
URL = "https://release.invalid"


class InstallerTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.prefix = self.work / "prefix"
        self.log = self.work / "requests"
        self.env = dict(os.environ, SCM_TARGET=TARGET, SCM_VERSION="1.2.3",
                        PATH=f"{self.work}:{os.environ['PATH']}", TMPDIR=tmp.name)
        curl = self.work / "curl"
        curl.write_text("""#!/usr/bin/env python3
import json, shutil, sys
from pathlib import Path
args = sys.argv[1:]
with open("requests", "a") as log:
    print(json.dumps(args), file=log)
shutil.copyfile(Path(args[-1]).name, args[args.index("--output") + 1])
""")
        curl.chmod(0o755)

    def archive(self, extra=None):
        path = self.work / ARCHIVE
        with tarfile.open(path, "w:gz") as archive:
            scm = tarfile.TarInfo("scm")
            scm.size = len(PAYLOAD)
            archive.addfile(scm, io.BytesIO(PAYLOAD))
            if extra is not None:
                archive.addfile(extra)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        (self.work / "SHA256SUMS").write_text(f"{digest}  {ARCHIVE}\n")

    def install(self, source):
        return subprocess.run([INSTALL, "--source", source, "--prefix", self.prefix],
                              cwd=self.work, env=self.env, capture_output=True, text=True)

    def test_reject_http_before_download(self):
        result = self.install("http://release.invalid")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("refusing http URL", result.stderr)
        self.assertFalse(self.log.exists())
        self.assertFalse(self.prefix.exists())

    def test_https_install(self):
        self.archive()
        result = self.install(URL)
        self.assertEqual(result.returncode, 0, result.stderr)
        requests = [json.loads(line) for line in self.log.read_text().splitlines()]
        self.assertEqual([args[-1] for args in requests], [f"{URL}/SHA256SUMS", f"{URL}/{ARCHIVE}"])
        for args in requests:
            self.assertEqual(args[args.index("--proto") + 1], "=https")
            self.assertEqual(args[args.index("--proto-redir") + 1], "=https")
            self.assertIn("--tlsv1.2", args)
        installed = self.prefix / "scm"
        self.assertEqual(installed.read_bytes(), PAYLOAD)
        self.assertTrue(os.access(installed, os.X_OK))

    def test_reject_unsafe_members(self):
        for name, kind, error in [
            ("../outside", tarfile.REGTYPE, "escapes the archive"),
            ("symlink", tarfile.SYMTYPE, "not a regular file"),
            ("hardlink", tarfile.LNKTYPE, "not a regular file"),
        ]:
            with self.subTest(name=name):
                extra = tarfile.TarInfo(name)
                extra.type = kind
                if kind in (tarfile.SYMTYPE, tarfile.LNKTYPE):
                    extra.linkname = "scm"
                self.archive(extra)
                result = self.install(self.work)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(error, result.stderr)
                self.assertFalse(self.prefix.exists())


if __name__ == "__main__":
    unittest.main()
