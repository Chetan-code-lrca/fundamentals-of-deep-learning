from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "course_content" / "tutorials" / "data")
)
from dataset_cache import ensure_dataset_available


class DatasetCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.dataset_root = self.root / "kaggle-cache" / "dataset" / "versions" / "1"
        self.source = self.dataset_root / "PennyClassification"
        self.source.mkdir(parents=True)
        (self.source / "train.txt").write_text("training data", encoding="utf-8")
        (self.dataset_root / "metadata.json").write_text("{}", encoding="utf-8")
        self.destination = self.root / "project" / "data" / "PennyClassification"

    def tearDown(self):
        self.temp.cleanup()

    def test_copies_only_requested_subdirectory_and_preserves_kaggle_cache(self):
        calls = []
        result = ensure_dataset_available(
            "owner/dataset",
            "PennyClassification",
            self.destination,
            downloader=lambda name: calls.append(name) or self.dataset_root,
        )
        self.assertEqual(result, self.destination)
        self.assertEqual(calls, ["owner/dataset"])
        copied_file = (self.destination / "train.txt").read_text(encoding="utf-8")
        self.assertEqual(copied_file, "training data")
        self.assertTrue(self.source.is_dir())
        self.assertTrue((self.dataset_root / "metadata.json").is_file())

    def test_reuses_non_empty_destination_without_downloading(self):
        self.destination.mkdir(parents=True)
        marker = self.destination / "keep.txt"
        marker.write_text("existing", encoding="utf-8")
        result = ensure_dataset_available(
            "owner/dataset",
            "PennyClassification",
            self.destination,
            downloader=lambda _: self.fail("downloader must not be called"),
        )
        self.assertEqual(result, self.destination)
        self.assertEqual(marker.read_text(encoding="utf-8"), "existing")

    def test_populates_an_existing_empty_destination(self):
        self.destination.mkdir(parents=True)
        result = ensure_dataset_available(
            "owner/dataset",
            "PennyClassification",
            self.destination,
            downloader=lambda _: self.dataset_root,
        )
        self.assertEqual(result, self.destination)
        self.assertTrue((self.destination / "train.txt").is_file())

    def test_missing_subdirectory_raises_without_creating_destination(self):
        with self.assertRaises(FileNotFoundError):
            ensure_dataset_available(
                "owner/dataset",
                "missing",
                self.destination,
                downloader=lambda _: self.dataset_root,
            )
        self.assertFalse(self.destination.exists())

    def test_rejects_path_traversal(self):
        outside = self.root / "outside"
        outside.mkdir()
        with self.assertRaises(ValueError):
            ensure_dataset_available(
                "owner/dataset",
                "../outside",
                self.destination,
                downloader=lambda _: self.dataset_root,
            )

    def test_rejects_absolute_source_subdirectory(self):
        with self.assertRaises(ValueError):
            ensure_dataset_available(
                "owner/dataset",
                self.source,
                self.destination,
                downloader=lambda _: self.dataset_root,
            )

    def test_rejects_destination_inside_downloaded_source(self):
        nested_destination = self.source / "copy"
        with self.assertRaises(ValueError):
            ensure_dataset_available(
                "owner/dataset",
                "PennyClassification",
                nested_destination,
                downloader=lambda _: self.dataset_root,
            )
        self.assertFalse(nested_destination.exists())

    def test_failed_copy_does_not_publish_a_partial_destination(self):
        with patch("dataset_cache.shutil.copytree", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                ensure_dataset_available(
                    "owner/dataset",
                    "PennyClassification",
                    self.destination,
                    downloader=lambda _: self.dataset_root,
                )
        self.assertFalse(self.destination.exists())
        self.assertTrue(self.source.is_dir())

    def test_rejects_file_as_destination_before_downloading(self):
        self.destination.parent.mkdir(parents=True)
        self.destination.write_text("not a directory", encoding="utf-8")
        with self.assertRaises(NotADirectoryError):
            ensure_dataset_available(
                "owner/dataset",
                "PennyClassification",
                self.destination,
                downloader=lambda _: self.fail("downloader must not be called"),
            )


if __name__ == "__main__":
    unittest.main()
