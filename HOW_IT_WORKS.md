# How the endocast extraction works

The two functions estimate the inside of a skull from its CT intensities.
They use fixed image-processing rules, not a learned model. They share most
operations but intentionally differ in their thresholds, morphology and
working-grid spacings. The pre-cropped function expects the input CT to
already contain a reasonably tight crop; the uncropped function has to locate
the skull and then remove distracting connected anatomy.

The figures below show actual intermediate axial slices from the same
M11-1508 scan, using the default parameters. Magenta shows estimated bone;
green shows the current candidate mask. The yellow ellipse and cross show the
fitted ellipsoid's central axial section and center, and blue shows the
rectangular automatic crop. **Each panel uses the central occupied slice of
its own stage** (except the ellipse panel, which uses the fitted center), so
the displayed z indices and fields of view can differ. These are intermediate
estimates, not ground-truth annotations.

## Pre-cropped CT

![Pre-cropped pipeline stages](docs/figures/pre_cropped_steps.png)

1. **Intensity and geometry.** Find the mean and 99.8th percentile of the
   input CT intensities. Use `0.8 * mean + 0.2 * percentile` as the bone
   threshold. Rescale intensity linearly to 0–4000 and convert the threshold
   to the same range. Resample to an isotropic 0.3 mm grid by default.
2. **Bone and visibility.** Apply grayscale morphological closing with a
   radius-3 voxel ball and threshold the result to get a bone mask. For every
   voxel, trace 26 grid-aligned directions and count how many reach the image
   boundary without hitting bone. A non-bone voxel with at most 8 escaping
   rays is a candidate for an enclosed region.
3. **Directional run-sum.** For each candidate, add the lengths of its
   contiguous candidate runs in the 26 directions. Broad enclosed regions
   generally have higher scores than thin or exposed structures. Compute a
   150-bin score histogram and choose its lowest-count bin between the 5th
   and 15th score percentiles; if no bin center lies in that interval, use the
   10th percentile. Retain scores at or above the chosen threshold.
4. **Opening.** Apply a spherical morphological opening of radius 7 working
   voxels. Unlike the uncropped pipeline, this pipeline does not select a
   largest component.
5. **Expansion.** Form a barrier from the bone mask plus regions where the
   Gaussian-smoothed visibility-ray count (sigma 3 voxels) is at least 9.
   Dilate the barrier by 5 voxels. Three times, remove the barrier from the
   current mask and dilate with a ball of radius 7, 5, then 3 voxels.
   Finish with a radius-2 dilation. The binary result is saved on the working
   grid.

## Uncropped CT

![Uncropped pipeline stages](docs/figures/uncropped_steps.png)

1. **Rough crop.** Average-downsample the source CT by 4 in each dimension,
   threshold estimated bone, and find the 1st and 99th percentiles of its
   per-axis voxel distribution. Convert these bounds to source coordinates
   and add a 3% margin. This is a conservative crop of the bony region; it is
   not the final endocast crop.
2. **Bone, visibility and run-sum.** Rescale intensities and resample the rough
   crop to 0.2 mm isotropic by default. Estimate bone and 26-ray visibility as
   above, but on a grid 1.5 times coarser (0.3 mm at the defaults); resample
   the candidate mask back to the working grid using nearest neighbors.
   Compute its 26-direction run-sum. Smooth the 150-bin histogram (Gaussian
   sigma 0.9 bins), penalize valleys outside the 10th–30th percentiles, and
   pick the lowest penalized local minimum in the first half of the histogram.
   This is a different valley selection from the pre-cropped function.
3. **Sphere seed.** Average the resulting binary mask in 16 × 16 × 16 blocks,
   retaining occupancy fractions. Compute a weighted covariance/PCA of
   occupied blocks. Approximate semi-axes as `sqrt(5 * eigenvalue)` and take
   the average of the two shortest times 0.8 as the sphere radius. FFT
   convolution finds the coarse-grid center with maximum overlap between
   that fixed-radius sphere and the intermediate mask.
4. **Refine the ellipsoid.** At the current center, test axis-aligned
   semi-axes from 70% to 130% of the sphere radius, in 5% increments. Select
   the largest candidate whose intersection divided by ellipsoid volume is
   at least 90%, first on the coarse mask and then verified at full working
   resolution. This *precision* uses the intermediate run-sum mask as its
   reference, not a ground-truth endocast. Ellipsoid voxels outside the image
   count against precision. For equal volumes, prefer higher full-resolution
   precision.
5. **Refine the center.** Convolve the coarse occupancy with the selected
   ellipsoid and move the center to the location with maximum overlap. Refit
   the axes and repeat for at most three center updates, stopping on a
   repeated center or an infeasible refit. Keep the largest valid fit seen.
   The search is discrete and alternating, not a guarantee of the globally
   optimal ellipsoid; an initial infeasible fit raises an error.
6. **Crop and clean.** Convert the ellipsoid to an axis-aligned bounding
   box, enlarge each face by 10% of the corresponding *full* ellipsoid axis
   length, and clip to the rough-crop bounds. Within it, select the largest
   26-connected component. Apply a radius-32 spherical opening using a
   distance transform, then keep the largest 26-connected component again.
7. **Expand and save.** Construct the bone/visibility barrier and apply the
   same expansion sequence as in the pre-cropped pipeline. Visibility is
   evaluated with a halo around the crop before Gaussian smoothing. The
   output mask retains the physical origin, spacing and direction of the
   cropped working grid.

## Hyperparameters and trade-offs

All parameters are keyword-only except `paths`. Defaults and quick examples
are in [README.md](README.md).

| Parameter | Detailed effect |
|---|---|
| `output_dir` | Destination of the output NRRDs; it does not influence segmentation. |
| `voxel_size_mm` | Output/working-grid voxel spacing. Smaller values preserve more detail but can greatly increase memory and runtime. All radii specified in working voxels also change physical size with this value. |
| `visibility_max_rays` | A non-bone voxel is initially accepted when no more than this many of its 26 rays escape. Higher values admit more open regions, including potentially unwanted exterior; lower values are stricter and may lose endocast near gaps in bone. |
| `opening_radius` | Spherical opening radius in working-grid voxels. Larger values remove thicker bridges and small components but can erase real thin anatomy; smaller values preserve detail but may keep attachments. The defaults are 7 at 0.3 mm pre-cropped and 32 at 0.2 mm uncropped. Zero disables opening. |
| `visibility_scale` | Uncropped only: coarse visibility spacing is working spacing multiplied by this value. Larger factors reduce computation and detail; changing it changes the physical size of the fixed radius-3 closing kernel used for this stage. |
| `fit_factor` | Uncropped only: block side length, in working voxels, for average occupancy used by PCA and convolution. Larger values are faster and use less memory but quantize center and shape more coarsely. |
| `radius_scale` | Uncropped only: multiplies the initial PCA radius. Every tested ellipsoid semi-axis is restricted to 0.7–1.3 times this radius. A small value can exclude genuine extremities; too large a value can make the precision constraint infeasible or admit unwanted regions. |
| `ellipsoid_precision` | Uncropped only: required overlap fraction with the intermediate mask. Higher values tend to restrict the fit or make it infeasible; lower values allow more surrounding background. This is **not** precision against manually labelled truth. Coarse and full-resolution checks both have to pass. |
| `crop_margin` | Uncropped only: added on each face as a fraction of the full ellipsoid axis length. For example, 0.1 adds `0.2 * semi_axis` per face. More margin reduces clipping but can include attachments, affecting component selection and runtime. |
| `center_iterations` | Uncropped only: maximum number of center-update steps after the initial sphere fit. More may improve the local fit at extra cost, but repeated centers stop the search early. Zero keeps the initial center. |

Fixed constants—including percentile thresholds, morphological expansion
radii, PCA axis search bounds and histogram settings—are intentionally not
exposed by the public API.

## Verification and limitations

The uncropped default matches the joint-center experiment evaluated on 35
volumes: mean pre–auto 1−IoU was approximately 0.027, with two cases above
0.05. These comparisons used pre-cropped pipeline masks as a reference, not
manual ground truth; the 35 include cases used to tune the method. These
results are not an independent generalization estimate. Strong opening,
rough-crop clipping, bone gaps, unusual anatomy, CT intensity differences,
and structures connected to the endocast can all cause errors. Visually
inspect results; the methods are not validated for clinical use.

To regenerate these illustrations, install Matplotlib separately
(`python -m pip install matplotlib==3.10.7`) and run:

```bash
python docs/make_figures.py --pre-ct /path/to/cropped-ct.nrrd \
  --uncropped-ct /path/to/uncropped-ct.nrrd
```

This requires both source CTs; it writes the two PNG files in `docs/figures/`.
Matplotlib is not needed to run the public extraction functions.
