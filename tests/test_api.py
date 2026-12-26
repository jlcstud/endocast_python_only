import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk

import endocast


class PublicApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.inputs = self.root / "inputs"
        self.inputs.mkdir()
        for name in ("b.nrrd", "a.nrrd"):
            (self.inputs / name).touch()
        self.image = sitk.GetImageFromArray(np.ones((4, 4, 4), dtype=np.uint8))

    def test_single_file_and_glob_write_masks_in_sorted_order(self):
        with patch("endocast._pre_one", return_value=self.image) as producer:
            outputs = endocast.endocast_pre_cropped(
                str(self.inputs / "*.nrrd"), output_dir=str(self.root / "out"))
            self.assertEqual([Path(x).name for x in outputs], ["a_endocast.nrrd", "b_endocast.nrrd"])
            self.assertEqual(producer.call_count, 2)
            self.assertTrue(all(sitk.ReadImage(x).GetSize() == (4, 4, 4) for x in outputs))
            single = endocast.endocast_pre_cropped(
                str(self.inputs / "a.nrrd"), output_dir=str(self.root / "single"))
            self.assertEqual(len(single), 1)

    def test_missing_and_existing_output_raise_before_processing(self):
        with self.assertRaises(FileNotFoundError):
            endocast.endocast_pre_cropped(str(self.inputs / "missing*.nrrd"))
        output = self.root / "out"
        output.mkdir()
        (output / "b_endocast.nrrd").touch()
        with patch("endocast._pre_one") as producer:
            with self.assertRaises(FileExistsError):
                endocast.endocast_pre_cropped(str(self.inputs / "*.nrrd"), output_dir=str(output))
            producer.assert_not_called()
        self.assertFalse((output / "a_endocast.nrrd").exists())

    def test_uncropped_passes_validated_parameters(self):
        with patch("endocast._uncropped_one", return_value=self.image) as producer:
            result = endocast.endocast_not_cropped(
                str(self.inputs / "a.nrrd"), output_dir=str(self.root / "out"),
                crop_margin=0.15, center_iterations=2)
            self.assertEqual(len(result), 1)
            self.assertEqual(producer.call_args.kwargs["crop_margin"], 0.15)
            self.assertEqual(producer.call_args.kwargs["center_iterations"], 2)
            self.assertEqual(producer.call_args.kwargs["opening_radius"], 32)

    def test_default_outputs_are_separate_and_relative_to_working_directory(self):
        source = str(self.inputs / "a.nrrd")
        previous = Path.cwd()
        try:
            os.chdir(self.root)
            with patch("endocast._pre_one", return_value=self.image), \
                    patch("endocast._uncropped_one", return_value=self.image):
                pre = endocast.endocast_pre_cropped(source)
                auto = endocast.endocast_not_cropped(source)
            self.assertEqual(pre, ["endocast_masks/cropped/a_endocast.nrrd"])
            self.assertEqual(auto, ["endocast_masks/uncropped/a_endocast.nrrd"])
            self.assertTrue(all(Path(path).is_file() for path in pre + auto))
        finally:
            os.chdir(previous)

    def test_duplicate_output_names_fail_before_processing(self):
        other = self.root / "other"
        other.mkdir()
        (other / "a.nrrd").touch()
        with patch("endocast._pre_one") as producer:
            with self.assertRaisesRegex(ValueError, "duplicate output"):
                endocast.endocast_pre_cropped(str(self.root / "*" / "a.nrrd"),
                                               output_dir=str(self.root / "out"))
            producer.assert_not_called()

    def test_invalid_parameters_rejected(self):
        path = str(self.inputs / "a.nrrd")
        for kwargs in ({"fit_factor": 0}, {"center_iterations": -1},
                       {"ellipsoid_precision": 1.1}, {"crop_margin": float("nan")},
                       {"visibility_max_rays": 27}, {"opening_radius": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                endocast.endocast_not_cropped(path, **kwargs)


if __name__ == "__main__":
    unittest.main()
