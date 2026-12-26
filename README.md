This code finds the endocast region in CT scans without requiring 3D Slicer,
while aiming to match the original 3D Slicer pipeline and run much faster.
Typical processing times in our tests were approximately 10 seconds for a
pre-cropped volume and 30 seconds for an uncropped volume; times depend on the
input and hardware.

![Example endocast mask overlaid on three axial CT slices](docs/figures/M11-1528_ds2_uncropped_axial.png)

# Setup

Create a Python 3.12 conda environment and install the runtime dependencies:

```bash
conda create -n endocast python=3.12 pip
conda activate endocast
python -m pip install -r requirements.txt
```

Run these commands from this repository's directory.

# Extract an endocast

Both methods take a **CT image**, not an already-segmented mask. A single
file or a Python glob pattern can be passed as the first argument, `paths`.
Files must be 3D scalar images supported by SimpleITK (including NRRD).

## From a terminal

Run these commands from the repository directory:

```bash
# A CT that has already been cropped:
python endocast_pre_cropped.py "/data/cropped/skull.nrrd"

# A complete, uncropped scan:
python endocast_not_cropped.py "/data/scans/skull.nrrd"

# Multiple scans and a custom destination:
python endocast_not_cropped.py "/data/scans/*.nrrd" --output-dir "/data/masks"
```

Quote paths containing spaces and glob patterns so the script receives the
complete path or pattern. The default destinations are
`endocast_masks/cropped/` and `endocast_masks/uncropped/`, respectively,
relative to the current working directory. Each saved path is printed.
Use `--help` to see the available options and defaults:

```bash
python endocast_pre_cropped.py --help
python endocast_not_cropped.py --help
```

For example, override the automatic crop margin and opening radius with
`--crop-margin 0.15 --opening-radius 32`. Command-line option names use
hyphens; the equivalent Python keywords use underscores.

## From Python

```python
from endocast import endocast_pre_cropped, endocast_not_cropped

# The skull/endocast region has already been cropped.
# Saves endocast_masks/cropped/skull_endocast.nrrd.
outputs = endocast_pre_cropped("/data/cropped/skull.nrrd", output_dir="endocast_masks/cropped")

# A complete, uncropped scan.
# Saves endocast_masks/uncropped/skull_endocast.nrrd.
outputs = endocast_not_cropped("/data/scans/skull.nrrd", output_dir="endocast_masks/uncropped")

# Process every matching file, sequentially:
outputs = endocast_not_cropped("/data/scans/*.nrrd", output_dir="endocast_masks/uncropped")
print(outputs)
```

Each call returns a list of output paths in sorted input order. Each output is a
compressed binary NRRD named `<input-stem>_endocast.nrrd`. The default output
directories are `endocast_masks/cropped/` for pre-cropped inputs and
`endocast_masks/uncropped/` for uncropped inputs, both relative to the current
working directory. The examples above show these defaults explicitly; omit
`output_dir` to use them, or set it to a different directory. The mask
preserves the physical origin, spacing and direction of its processing
grid; the automatically cropped output does **not** have the same extent as the
input. Use image geometry when overlaying it on the original CT.

No matches, invalid parameters, existing output files, and processing failures
raise exceptions and cause the command-line scripts to exit with an error.
Outputs are checked for name conflicts before processing.
If a later input fails, earlier results remain on disk. Existing files are
never intentionally overwritten. Avoid including the output directory in the
input glob.

## Parameters

All parameters after `paths` are keyword-only. Defaults reproduce the
previously evaluated pipelines.

| Parameter | Pre-cropped | Uncropped | Purpose |
|---|---:|---:|---|
| `output_dir` | `"endocast_masks/cropped"` | `"endocast_masks/uncropped"` | Destination directory |
| `voxel_size_mm` | `0.3` | `0.2` | Isotropic output/working-grid spacing |
| `visibility_max_rays` | `8` | `8` | Maximum escaping rays out of 26 |
| `opening_radius` | `7` | `32` | Morphological opening radius, working-grid voxels |
| `visibility_scale` | — | `1.5` | Coarse visibility spacing divided by working spacing |
| `fit_factor` | — | `16` | Block-averaging factor for ellipsoid fitting |
| `radius_scale` | — | `0.8` | Scale for the PCA radius estimate |
| `ellipsoid_precision` | — | `0.9` | Minimum fraction of fitted ellipsoid in the intermediate mask |
| `crop_margin` | — | `0.1` | Extra space on each face, as a fraction of ellipsoid full axis length |
| `center_iterations` | — | `3` | Maximum center-refinement updates |

```python
outputs = endocast_not_cropped(
    "/data/scans/*.nrrd",
    output_dir="/data/masks",
    crop_margin=0.10,
    opening_radius=32,
)
```

See [HOW_IT_WORKS.md](HOW_IT_WORKS.md) for the processing steps, illustrations,
parameter effects and limitations. These estimates should be visually checked;
they are not validated for clinical use.
