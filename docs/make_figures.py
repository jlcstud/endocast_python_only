"""Generate documentation illustrations from actual intermediate CT slices."""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from endocast._pipelines import _pre_one, _uncropped_one


class Illustration:
    def __init__(self):
        self.panels = []

    def __call__(self, name, mask, grid, background, details):
        z_indices = np.flatnonzero(np.any(mask, axis=(1, 2)))
        if not len(z_indices):
            raise ValueError(f"{name}: no foreground available for illustration")
        z = (int(round(details["center_zyx"][0])) if name == "ellipsoid_crop"
             else int((z_indices[0] + z_indices[-1]) // 2))
        target = sitk.RegionOfInterest(grid, [grid.GetSize()[0], grid.GetSize()[1], 1], [0, 0, z])
        image = sitk.Resample(background, target, sitk.Transform(3, sitk.sitkIdentity),
                              sitk.sitkLinear, 0, sitk.sitkFloat32)
        gray = sitk.GetArrayFromImage(image)[0]
        self.panels.append((name, gray, mask[z].copy(), z, details))

    def save(self, output, columns):
        rows = (len(self.panels) + columns - 1) // columns
        fig, axes = plt.subplots(rows, columns, figsize=(5 * columns, 4.7 * rows), squeeze=False)
        titles = {"bone": "1. Bone threshold", "visibility": "2. Visibility candidates",
                  "run_sum": "3. Run-sum filter", "ellipsoid_crop": "4. Ellipsoid and crop",
                  "component": "5. Largest component", "opening": "Morphological opening",
                  "result": "Final expanded mask"}
        for axis, (name, gray, mask, z, details) in zip(axes.flat, self.panels):
            lo, hi = np.percentile(gray, (1, 99.5))
            if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                raise ValueError(f"{name}: invalid CT intensity window")
            axis.imshow(gray, cmap="gray", origin="lower", vmin=lo, vmax=hi)
            overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
            overlay[mask] = (1, 0.18, 0.55, 0.56) if name == "bone" else (0.05, 0.9, 0.62, 0.55)
            axis.imshow(overlay, origin="lower", interpolation="nearest")
            if name == "ellipsoid_crop":
                center, radii = details["center_zyx"], details["axes_zyx"]
                start, stop = details["start_zyx"], details["stop_zyx"]
                axis.add_patch(patches.Ellipse((center[2], center[1]), 2 * radii[2], 2 * radii[1],
                                              fill=False, color="#ffcd00", linewidth=2))
                axis.add_patch(patches.Rectangle((start[2], start[1]), stop[2] - start[2], stop[1] - start[1],
                                                 fill=False, edgecolor="#168cff", linewidth=2))
                axis.plot(center[2], center[1], "+", color="#ffcd00", markersize=10, markeredgewidth=2)
            axis.set_title(f"{titles[name]} | axial z={z}")
            axis.set_axis_off()
        for axis in list(axes.flat)[len(self.panels):]:
            axis.set_axis_off()
        fig.suptitle("CT (gray); bone (magenta); candidate/output mask (green)\n"
                     "Yellow: fitted ellipsoid and center; blue: automatic crop", fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(output, dpi=140)
        plt.close(fig)
        print(f"Saved {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pre-ct", type=Path, required=True)
    parser.add_argument("--uncropped-ct", type=Path, required=True)
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent / "figures"
    pre = Illustration()
    _pre_one(args.pre_ct, voxel_size_mm=0.3, opening_radius=7, visibility_max_rays=8, observer=pre)
    pre.save(folder / "pre_cropped_steps.png", columns=3)
    auto = Illustration()
    _uncropped_one(args.uncropped_ct, voxel_size_mm=0.2, visibility_scale=1.5,
                   visibility_max_rays=8, fit_factor=16, radius_scale=0.8,
                   ellipsoid_precision=0.9, crop_margin=0.1, opening_radius=32,
                   center_iterations=3, observer=auto)
    auto.save(folder / "uncropped_steps.png", columns=4)


if __name__ == "__main__":
    main()
