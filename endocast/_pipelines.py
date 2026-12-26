"""Internal single-volume pipelines and batch handling."""

from __future__ import annotations

import glob
import math
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi

from . import _processing as p


def _read_ct(path: Path) -> sitk.Image:
    image = sitk.ReadImage(str(path))
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1 or min(image.GetSize()) < 4:
        raise ValueError(f"{path}: expected a scalar 3D CT image with at least four voxels per axis")
    return image


def _emit(observer, name, mask, grid, background, **details):
    if observer is not None:
        observer(name, mask, grid, background, details)


def _pre_one(path, *, voxel_size_mm, opening_radius, visibility_max_rays, observer=None):
    started = time.perf_counter()
    config = {"rescale_min": 0.0, "rescale_max": 4000.0,
              "iso_voxel_size": voxel_size_mm, "spacing_scale": 1.0, "min_threshold": 1200.0}
    source = _read_ct(path)
    _, _, _, threshold = p._bone_threshold(source, config)
    rescaled = sitk.RescaleIntensity(source, 0.0, 4000.0)
    image = p._resample_to_spacing(rescaled, (voxel_size_mm,) * 3, center=False)
    del rescaled
    closing = sitk.GrayscaleMorphologicalClosingImageFilter()
    closing.SetKernelRadius((3, 3, 3))
    closing.SetKernelType(sitk.sitkBall)
    closing.SetSafeBorder(True)
    bone = sitk.GetArrayFromImage(closing.Execute(image)) >= threshold
    _emit(observer, "bone", bone, image, image)
    visibility = p.visibility_26(bone)
    mask = (visibility <= np.float32(visibility_max_rays / 26)) & ~bone
    _emit(observer, "visibility", mask, image, image)
    visibility_counts = np.rint(visibility * 26).astype(np.float32)
    del visibility, bone
    scores = p._directional_run_sum(mask)
    mask_scores = scores[mask]
    if not mask_scores.size:
        raise ValueError("Visibility mask is empty")
    counts, edges = np.histogram(mask_scores, bins=150)
    lower, middle, upper = np.percentile(mask_scores, (5, 10, 15), overwrite_input=True)
    valley, _ = p._histogram_valley(counts, edges, float(lower), float(upper), float(middle))
    filtered = mask & (scores >= valley)
    _emit(observer, "run_sum", filtered, image, image)
    del scores, mask, mask_scores
    filtered = p._opening_ball(filtered, opening_radius)
    _emit(observer, "opening", filtered, image, image)
    bone = p._original_bone_mask(source, image, config)
    del source
    bone |= ndi.gaussian_filter(visibility_counts, sigma=3.0) >= 9
    del visibility_counts
    filtered = p._dilate_ball(p._expand_mask(filtered, bone), 2)
    if not filtered.any():
        raise ValueError(f"{path}: endocast mask is empty")
    _emit(observer, "result", filtered, image, image)
    result = sitk.GetImageFromArray(filtered.astype(np.uint8))
    result.CopyInformation(image)
    print(f"Processed {path.name} in {time.perf_counter() - started:.1f}s", flush=True)
    return result


def _uncropped_one(path, *, voxel_size_mm, visibility_scale, visibility_max_rays,
                   fit_factor, radius_scale, ellipsoid_precision, crop_margin,
                   opening_radius, center_iterations, observer=None):
    started = time.perf_counter()
    config = {"rescale_min": 0.0, "rescale_max": 4000.0, "iso_voxel_size": voxel_size_mm,
              "spacing_scale": visibility_scale, "min_threshold": 1200.0}
    original = _read_ct(path)
    coarse = sitk.BinShrink(original, [4, 4, 4])
    rough_config = dict(config, iso_voxel_size=0.0, spacing_scale=1.0)
    rough_bone = p._original_bone_mask(coarse, coarse, rough_config)
    rough_start, rough_stop = p._rough_bounds(rough_bone, original.GetSize())
    del coarse, rough_bone
    source = p._roi(original, rough_start, rough_stop)
    del original
    _, _, _, threshold = p._bone_threshold(source, config)
    rescaled = sitk.RescaleIntensity(source, 0.0, 4000.0)
    image = p._resample_to_spacing(rescaled, (voxel_size_mm,) * 3, center=False)
    del rescaled, source
    spacing = tuple(s * visibility_scale for s in image.GetSpacing())
    coarse = image if visibility_scale == 1 else p._resample_to_spacing(image, spacing, center=True)
    closing = sitk.GrayscaleMorphologicalClosingImageFilter()
    closing.SetKernelRadius((3, 3, 3))
    closing.SetKernelType(sitk.sitkBall)
    closing.SetSafeBorder(True)
    closed = closing.Execute(coarse)
    bone = sitk.GetArrayFromImage(closed) >= threshold
    del closed
    _emit(observer, "bone", bone, coarse, image)
    visibility = p.visibility_26(bone)
    inside = (visibility <= np.float32(visibility_max_rays / 26)) & ~bone
    _emit(observer, "visibility", inside, coarse, image)
    counts = np.rint(visibility * 26).astype(np.uint8)
    del visibility
    bone_image = sitk.GetImageFromArray(bone.astype(np.uint8))
    bone_image.CopyInformation(coarse)
    counts_image = sitk.GetImageFromArray(counts)
    counts_image.CopyInformation(coarse)
    inside_image = sitk.GetImageFromArray(inside.astype(np.uint8))
    inside_image.CopyInformation(coarse)
    del bone, counts, inside
    mask_image = p._resample_label(inside_image, image) if not p._same_grid(inside_image, image) else inside_image
    del inside_image
    mask = sitk.GetArrayFromImage(mask_image) > 0
    del mask_image
    if not mask.any():
        raise ValueError("Visibility mask is empty")
    scores = p._directional_run_sum(mask)
    mask_scores = scores[mask]
    histogram, edges = np.histogram(mask_scores, bins=150)
    index, _, _, _ = p._biased_histogram_valley(histogram, edges)
    threshold = float((edges[index] + edges[index + 1]) / 2)
    filtered = mask & (scores >= threshold)
    _emit(observer, "run_sum", filtered, image, image)
    del scores, mask, mask_scores
    _, _, fit = p._ellipsoid_crop(filtered, image.GetSpacing(), factor=fit_factor,
                                   min_precision=ellipsoid_precision, radius_scale=radius_scale,
                                   center_iterations=center_iterations)
    center = np.asarray(fit["ellipsoid_center_working_zyx"])
    axes = np.asarray(fit["ellipsoid_semiaxes_mm_zyx"])
    half_width = (1 + 2 * crop_margin) * axes / np.asarray(image.GetSpacing()[::-1])
    start_zyx = np.maximum(0, np.floor(center - half_width).astype(int))
    stop_zyx = np.minimum(filtered.shape, np.ceil(center + half_width + 1).astype(int))
    _emit(observer, "ellipsoid_crop", filtered, image, image,
          center_zyx=center, axes_zyx=axes / np.asarray(image.GetSpacing()[::-1]),
          start_zyx=start_zyx, stop_zyx=stop_zyx)
    crop_start, crop_stop = start_zyx[::-1], stop_zyx[::-1]
    cropped = filtered[tuple(slice(a, b) for a, b in zip(start_zyx, stop_zyx))]
    selected, _ = p._keep_largest_component(cropped)
    del cropped, filtered
    work_image = p._roi(image, crop_start, crop_stop)
    _emit(observer, "component", selected, work_image, image)
    selected = p._opening_ball_maurer(selected, opening_radius)
    selected, _ = p._keep_largest_component(selected)
    _emit(observer, "opening", selected, work_image, image)
    bone_crop = sitk.GetArrayFromImage(p._resample_label(bone_image, work_image)) > 0
    halo_start = np.maximum(0, crop_start - 12)
    halo_stop = np.minimum(image.GetSize(), crop_stop + 12)
    halo_image = p._roi(image, halo_start, halo_stop)
    visibility_crop = sitk.GetArrayFromImage(p._resample_label(counts_image, halo_image, 26)).astype(np.float32)
    high_visibility = ndi.gaussian_filter(visibility_crop, sigma=3.0) >= 9
    inner_start = (crop_start - halo_start)[::-1]
    inner_stop = inner_start + (crop_stop - crop_start)[::-1]
    inner = tuple(slice(a, b) for a, b in zip(inner_start, inner_stop))
    bone_crop |= high_visibility[inner]
    del visibility_crop, high_visibility
    selected = p._dilate_ball(p._expand_mask(selected, bone_crop), 2)
    if not selected.any():
        raise ValueError(f"{path}: endocast mask is empty")
    _emit(observer, "result", selected, work_image, image)
    output = sitk.GetImageFromArray(selected.astype(np.uint8))
    output.CopyInformation(work_image)
    print(f"Processed {path.name} in {time.perf_counter() - started:.1f}s", flush=True)
    return output


def _batch(paths: str, output_dir: str, pipeline, options: dict) -> list[str]:
    if not isinstance(paths, str) or not paths:
        raise ValueError("paths must be a nonempty string")
    literal = Path(paths).expanduser()
    matches = [literal] if literal.is_file() else [Path(s) for s in sorted(glob.glob(str(literal)))]
    if not matches:
        raise FileNotFoundError(f"No input files match {paths!r}")
    if any(not path.is_file() for path in matches):
        raise ValueError(f"Every match must be a file: {paths!r}")
    folder = Path(output_dir).expanduser()
    outputs = [folder / f"{path.stem}_endocast.nrrd" for path in matches]
    if len({path.resolve() for path in outputs}) != len(outputs):
        raise ValueError("Input names would produce duplicate output names")
    for source, output in zip(matches, outputs):
        if source.resolve() == output.resolve():
            raise ValueError(f"Output would overwrite input: {source}")
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite: {output}")
    folder.mkdir(parents=True, exist_ok=True)
    results = []
    for source, output in zip(matches, outputs):
        print(f"Processing {source}", flush=True)
        image = pipeline(source, **options)
        sitk.WriteImage(image, str(output), useCompression=True)
        results.append(str(output))
        print(f"Saved {output}", flush=True)
    return results


def _validate(voxel_size_mm, opening_radius, visibility_max_rays):
    if not math.isfinite(voxel_size_mm) or voxel_size_mm <= 0:
        raise ValueError("voxel_size_mm must be positive and finite")
    if not isinstance(opening_radius, int) or isinstance(opening_radius, bool) or opening_radius < 0:
        raise ValueError("opening_radius must be a non-negative integer")
    if not isinstance(visibility_max_rays, int) or isinstance(visibility_max_rays, bool) or not 0 <= visibility_max_rays <= 26:
        raise ValueError("visibility_max_rays must be an integer from 0 to 26")
