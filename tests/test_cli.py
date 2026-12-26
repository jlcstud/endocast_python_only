import contextlib
import io
import unittest
from unittest.mock import patch

import endocast_not_cropped
import endocast_pre_cropped


class CommandLineTests(unittest.TestCase):
    def test_pre_cropped_forwards_options_and_defaults(self):
        with patch.object(endocast_pre_cropped, "endocast_pre_cropped", autospec=True) as function:
            endocast_pre_cropped.main(["/ct/*.nrrd", "--voxel-size-mm", "0.4", "--opening-radius", "3"])
        function.assert_called_once_with(paths="/ct/*.nrrd", output_dir="endocast_masks/cropped",
                                         voxel_size_mm=0.4, opening_radius=3, visibility_max_rays=8)

    def test_uncropped_forwards_options_and_defaults(self):
        with patch.object(endocast_not_cropped, "endocast_not_cropped", autospec=True) as function:
            endocast_not_cropped.main(["scan.nrrd", "--output-dir", "custom", "--crop-margin", "0.15",
                                       "--center-iterations", "2"])
        function.assert_called_once_with(paths="scan.nrrd", output_dir="custom", voxel_size_mm=0.2,
                                         visibility_scale=1.5, visibility_max_rays=8, fit_factor=16,
                                         radius_scale=0.8, ellipsoid_precision=0.9, crop_margin=0.15,
                                         opening_radius=32, center_iterations=2)

    def test_help_shows_defaults(self):
        for module, default_dir in ((endocast_pre_cropped, "endocast_masks/cropped"),
                                    (endocast_not_cropped, "endocast_masks/uncropped")):
            with self.subTest(module=module.__name__), contextlib.redirect_stdout(io.StringIO()) as output:
                with self.assertRaises(SystemExit) as exception:
                    module.main(["--help"])
                self.assertEqual(exception.exception.code, 0)
                self.assertIn(default_dir, output.getvalue())


if __name__ == "__main__":
    unittest.main()
