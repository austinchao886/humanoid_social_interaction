"""Pick new or committed videos and figures to share."""
import os
from pathlib import Path
import tempfile
import unittest

from automation.scripts.media import committed_media, new_media


class MediaTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)

    def tearDown(self):
        self.folder.cleanup()

    def write(self, relative, stamp, size=10):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * size)
        os.utime(path, (stamp, stamp))
        return path

    def test_new_media_is_newest_first_and_skips_old_large_git_and_other_files(self):
        old = self.write("evaluation/outputs/old.mp4", 100)
        newer = self.write("evaluation/outputs/t1/video.mp4", 300)
        figure = self.write("evaluation/outputs/t1/plot.png", 250)
        self.write("evaluation/outputs/t1/trial.json", 300)
        self.write(".git/objects/x.png", 300)
        self.write("big.mp4", 300, size=50)

        found = new_media(self.root, since=200, max_bytes=20)

        self.assertEqual(found, [newer, figure])
        self.assertNotIn(old, found)

    def test_committed_media_follows_changed_paths(self):
        video = self.write("evaluation/experiments/a/run.mp4", 1)
        self.write("evaluation/experiments/a/README.md", 1)

        found = committed_media(self.root, ["evaluation/experiments/a/README.md",
                                            "evaluation/experiments/a/run.mp4", "missing.png"])

        self.assertEqual(found, [video])


if __name__ == "__main__":
    unittest.main()
