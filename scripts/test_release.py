import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import release


class ReleaseTest(unittest.TestCase):
    def test_bad_tag(self):
        with self.assertRaises(ValueError):
            release.check("v999.0.0")

    def test_private_files(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.crate"
            for name in (".agents/reference", "examples/skills/test/SKILL.md", "AGENTS.md"):
                with tarfile.open(path, "w") as archive:
                    archive.addfile(tarfile.TarInfo(name))
                with self.assertRaises(ValueError):
                    release.inspect_archive(path)

    @patch.dict(os.environ, {}, clear=True)
    def test_local_publish_refused(self):
        with self.assertRaises(RuntimeError):
            release.publish("v1.0.0", [], "")

    @patch.dict(os.environ, dict(CI_PROJECT_PATH=release.PROJECT, CI_COMMIT_TAG="v1.0.0",
                CI_COMMIT_REF_PROTECTED="true", CI_PIPELINE_SOURCE="push",
                CI_ENVIRONMENT_NAME="release", CRATES_IO_ID_TOKEN="jwt", CI_JOB_TOKEN="job"))
    @patch("release.subprocess.run")
    @patch("release.request")
    def test_publish_order(self, request, run):
        request.side_effect = [None, None, {"token": "short"}, None, {}]
        release.publish("v1.0.0", [("tati-macros", "1.0.0"), ("tati", "1.0.0")], "notes")
        self.assertEqual([call.args[0][-1] for call in run.call_args_list], ["tati-macros", "tati"])
        self.assertEqual(request.call_args.args[1]["description"], "notes")

    def test_empty_section_before_previous_release(self):
        manifest = Path("Cargo.toml").read_text()
        version = release.tomllib.loads(manifest)["package"]["version"]
        changelog = f"# Changelog\n## {version}\n## old\nPrevious notes"
        with patch.object(Path, "read_text", side_effect=[manifest, manifest, changelog]):
            with self.assertRaisesRegex(ValueError, "Missing changelog"):
                release.check(f"v{version}")

    @patch.dict(os.environ, dict(CI_PROJECT_PATH=release.PROJECT, CI_COMMIT_TAG="v1.0.0",
                CI_COMMIT_REF_PROTECTED="true", CI_PIPELINE_SOURCE="push",
                CI_ENVIRONMENT_NAME="release", CRATES_IO_ID_TOKEN="jwt", CI_JOB_TOKEN="job"))
    @patch("release.subprocess.run")
    @patch("release.request")
    def test_retry_after_macro_publication(self, request, run):
        checksum = release.hashlib.sha256(b"same").hexdigest()
        existing = {"version": {"checksum": checksum, "yanked": False}}
        request.side_effect = [existing, None, {"token": "short"}, None, {}]
        with patch.object(Path, "read_bytes", return_value=b"same"):
            release.publish("v1.0.0", [("tati-macros", "1.0.0"), ("tati", "1.0.0")], "notes")
        run.assert_called_once()
        self.assertEqual(run.call_args.args[0][-1], "tati")
