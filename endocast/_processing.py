"""Internal image-processing primitives for endocast extraction."""

from __future__ import annotations

import math
import time
from itertools import product

import cv2
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from scipy.signal import fftconvolve, find_peaks


def _resample_to_spacing(
    image: sitk.Image,
    spacing_xyz: tuple[float, float, float],
    *,
    center: bool,
) -> sitk.Image:
    old_size = np.asarray(image.GetSize(), dtype=np.int64)
    old_spacing = np.asarray(image.GetSpacing(), dtype=np.float64)
    new_spacing = np.asarray(spacing_xyz, dtype=np.float64)
    new_size = np.maximum(1, np.round(old_size * old_spacing / new_spacing).astype(int))

    if center:
        center_point = np.asarray(
            image.TransformContinuousIndexToPhysicalPoint(tuple((old_size - 1) / 2))
        )
        direction = np.asarray(image.GetDirection(), dtype=np.float64).reshape(3, 3)
        half_extent = direction @ (((new_size - 1) * new_spacing) / 2)
        origin = tuple(center_point - half_extent)
    else:
        origin = image.GetOrigin()

    return sitk.Resample(
        image,
        [int(value) for value in new_size],
        sitk.Transform(3, sitk.sitkIdentity),
        sitk.sitkLinear,
        origin,
        tuple(float(value) for value in new_spacing),
        image.GetDirection(),
        0.0,
        image.GetPixelID(),
    )


def _same_grid(first: sitk.Image, second: sitk.Image) -> bool:
    return (
        first.GetSize() == second.GetSize()
        and np.allclose(first.GetOrigin(), second.GetOrigin(), atol=1e-5)
        and np.allclose(first.GetSpacing(), second.GetSpacing(), atol=1e-6)
        and np.allclose(first.GetDirection(), second.GetDirection(), atol=1e-6)
    )


def _bone_threshold(source: sitk.Image, config: dict[str, float]) -> tuple[float, float, float, float]:
    intensities = sitk.GetArrayFromImage(source)
    mean = float(np.mean(intensities, dtype=np.float64))
    minimum = float(np.min(intensities))
    maximum = float(np.max(intensities))
    quantile = float(np.percentile(intensities, 99.8, overwrite_input=True))
    threshold = 0.8 * mean + 0.2 * quantile
    if not all(math.isfinite(value) for value in (mean, minimum, maximum, quantile, threshold)):
        raise ValueError("Image intensities must be finite")
    if minimum == maximum:
        rescaled_threshold = config["rescale_min"]
    else:
        rescaled_threshold = (config["rescale_min"] + (threshold - minimum)
                              * (config["rescale_max"] - config["rescale_min"]) / (maximum - minimum))
    return mean, quantile, threshold, rescaled_threshold


def _original_bone_mask(source: sitk.Image, target: sitk.Image, config: dict[str, float],
                        *, allow_different_target: bool = False) -> np.ndarray:
    _, _, _, threshold = _bone_threshold(source, config)
    rescaled = sitk.RescaleIntensity(source, config["rescale_min"], config["rescale_max"])
    iso_size = config["iso_voxel_size"]
    riif = (_resample_to_spacing(rescaled, (iso_size,) * 3, center=False)
            if iso_size > 0 else rescaled)
    if not allow_different_target and not _same_grid(riif, target):
        raise ValueError("Input image and mask output grid differ")
    spacing = tuple(value * config["spacing_scale"] for value in riif.GetSpacing())
    coarse = riif if config["spacing_scale"] == 1.0 else _resample_to_spacing(riif, spacing, center=True)
    closing = sitk.GrayscaleMorphologicalClosingImageFilter()
    closing.SetKernelRadius((3, 3, 3))
    closing.SetKernelType(sitk.sitkBall)
    closing.SetSafeBorder(True)
    bone_image = sitk.Cast(closing.Execute(coarse) >= threshold, sitk.sitkUInt8)
    aligned = (bone_image if _same_grid(bone_image, target) else
               sitk.Resample(bone_image, target, sitk.Transform(3, sitk.sitkIdentity),
                             sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8))
    return sitk.GetArrayFromImage(aligned) > 0


def visibility_26(solid: np.ndarray) -> np.ndarray:
    """Return the fraction of 26 grid-aligned rays escaping from each voxel."""
    solid = np.asarray(solid, dtype=bool)
    if solid.ndim != 3:
        raise ValueError("Visibility input must be a 3D array")
    count = np.zeros(solid.shape, dtype=np.uint8)

    for direction in product((-1, 0, 1), repeat=3):
        if direction == (0, 0, 0):
            continue

        axis = next(i for i, step in enumerate(direction) if step)
        step = direction[axis]
        planes = np.moveaxis(solid, axis, 0)
        counts = np.moveaxis(count, axis, 0)
        lateral = [d for i, d in enumerate(direction) if i != axis]
        dst = tuple(slice(max(0, -d), n - max(0, d))
                    for n, d in zip(planes.shape[1:], lateral))
        src = tuple(slice(max(0, d), n - max(0, -d))
                    for n, d in zip(planes.shape[1:], lateral))

        blocked = np.zeros(planes.shape[1:], dtype=bool)
        order = (range(len(planes) - 1, -1, -1) if step > 0
                 else range(len(planes)))
        for k in order:
            current = planes[k].copy()
            current[dst] |= blocked[src]
            counts[k] += ~current
            blocked = current

    return count.astype(np.float32) / 26


def _directional_run_sum(mask: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 3:
        raise ValueError("Mask must be a 3D array")
    if weights is None:
        score_type = np.uint32
        max_weight = 1
    else:
        weights = np.asarray(weights)
        if weights.shape != mask.shape or weights.dtype.kind != "u":
            raise ValueError("Weights must be a matching unsigned integer array")
        score_type = np.uint64
        max_weight = int(weights.max())
    if max_weight * max(mask.shape) * 26 > np.iinfo(score_type).max:
        raise ValueError("Mask dimensions and weights exceed score capacity")

    scores = np.zeros(mask.shape, dtype=score_type)
    for direction in product((-1, 0, 1), repeat=3):
        if direction == (0, 0, 0):
            continue

        axis = next(index for index, step in enumerate(direction) if step)
        planes = np.moveaxis(mask, axis, 0)
        weight_planes = np.moveaxis(weights, axis, 0) if weights is not None else None
        score_planes = np.moveaxis(scores, axis, 0)
        lateral = [step for index, step in enumerate(direction) if index != axis]
        destination = tuple(
            slice(max(0, -step), size - max(0, step))
            for size, step in zip(planes.shape[1:], lateral)
        )
        source = tuple(
            slice(max(0, step), size - max(0, -step))
            for size, step in zip(planes.shape[1:], lateral)
        )
        previous = np.zeros(planes.shape[1:], dtype=score_type)
        order = (range(len(planes) - 1, -1, -1) if direction[axis] > 0
                 else range(len(planes)))
        for index in order:
            if weight_planes is None:
                current = planes[index].astype(score_type)
            else:
                current = weight_planes[index].astype(score_type)
                current *= planes[index]
            current[destination] += previous[source] * planes[index][destination]
            score_planes[index] += current
            previous = current
    return scores


def _histogram_valley(
    counts: np.ndarray, edges: np.ndarray, lower: float, upper: float, fallback: float
) -> tuple[float, int | None]:
    if len(edges) != len(counts) + 1:
        raise ValueError("Histogram edges must have one more element than counts")
    if not all(math.isfinite(value) for value in (lower, upper, fallback)) or lower > upper:
        raise ValueError("Percentile bounds must be finite and ordered")
    centers = (edges[:-1] + edges[1:]) / 2
    candidates = np.flatnonzero((centers >= lower) & (centers <= upper))
    if not candidates.size:
        return fallback, None
    smallest_count = counts[candidates].min()
    tied = candidates[counts[candidates] == smallest_count]
    index = int(tied[np.argmin(np.abs(centers[tied] - fallback))])
    return float(centers[index]), index


def _dilate_ball(mask: np.ndarray, radius: float) -> np.ndarray:
    if not math.isfinite(radius) or radius < 0:
        raise ValueError("Dilation radius must be non-negative and finite")
    planes = np.asarray(mask, dtype=np.uint8)
    result = np.zeros_like(planes)
    extent = math.floor(radius)
    coordinates = np.arange(-extent, extent + 1)
    for distance in range(extent + 1):
        kernel = (coordinates[:, None] ** 2 + coordinates[None, :] ** 2
                  + distance ** 2 <= radius ** 2).astype(np.uint8)
        for index in range(len(planes)):
            if index >= distance or index + distance < len(planes):
                plane = cv2.dilate(planes[index], kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
                if index >= distance:
                    result[index - distance] |= plane
                if distance and index + distance < len(planes):
                    result[index + distance] |= plane
    return result.astype(bool)


def _opening_ball(mask: np.ndarray, radius: int) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    if radius < 0:
        raise ValueError("Opening radius must be non-negative")
    if radius == 0:
        return mask.copy()
    padded = np.pad(mask, radius, constant_values=False)
    eroded = ~_dilate_ball(~padded, radius)[radius:-radius, radius:-radius, radius:-radius]
    return _dilate_ball(eroded, radius)


def _expand_mask(mask: np.ndarray, bone: np.ndarray) -> np.ndarray:
    if mask.ndim != 3 or mask.shape != bone.shape:
        raise ValueError("Mask and bone must have the same 3D shape")
    current = np.asarray(mask, dtype=bool).copy()
    started = time.perf_counter()
    expanded_bone = _dilate_ball(bone, 5)
    print(f"Bone dilation (OpenCV, radius 5 voxels): {time.perf_counter() - started:.3f}s", flush=True)
    for iteration, radius in enumerate((7, 5, 3), start=1):
        started = time.perf_counter()
        previous_count = int(current.sum())
        current = _dilate_ball(current & ~expanded_bone, radius)
        print(f"Expansion {iteration}/3 (radius {radius}): {int(current.sum())} voxels (change {int(current.sum()) - previous_count:+d}); {time.perf_counter() - started:.3f}s", flush=True)
    return current


def _opening_ball_maurer(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius < 0:
        raise ValueError("Opening radius must be non-negative")
    mask = np.asarray(mask, dtype=bool)
    if radius == 0:
        return mask.copy()
    distance_filter = sitk.SignedMaurerDistanceMapImageFilter()
    distance_filter.SetInsideIsPositive(False)
    distance_filter.SetSquaredDistance(True)
    distance_filter.SetUseImageSpacing(False)
    distance_filter.SetNumberOfThreads(4)
    distance_filter.SetNumberOfWorkUnits(4)
    padded = np.pad(mask, 1, constant_values=False)
    distance = distance_filter.Execute(sitk.GetImageFromArray((~padded).astype(np.uint8)))
    eroded = sitk.GetArrayFromImage(distance)[1:-1, 1:-1, 1:-1] > radius ** 2
    if not eroded.any():
        return eroded
    distance = distance_filter.Execute(sitk.GetImageFromArray(eroded.astype(np.uint8)))
    return sitk.GetArrayFromImage(distance) <= radius ** 2


def _biased_histogram_valley(counts: np.ndarray, edges: np.ndarray) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Find a smoothed, quantile-biased local minimum among the first 50% of scores."""
    counts = np.asarray(counts)
    edges = np.asarray(edges)
    if (counts.ndim != 1 or len(counts) < 3 or edges.shape != (len(counts) + 1,)
            or not np.all(np.isfinite(counts)) or np.any(counts < 0)
            or not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0)):
        raise ValueError("Invalid run-sum histogram")
    total = float(np.sum(counts, dtype=np.float64))
    if total <= 0:
        raise ValueError("Cannot threshold an empty histogram")
    quantiles = (np.cumsum(counts, dtype=np.float64) - 0.5 * counts) / total
    smoothed = ndi.gaussian_filter1d(counts.astype(np.float64), sigma=0.9, truncate=2.3)
    penalty = np.interp(quantiles, [0, 0.1, 0.3, 0.5, 1], [1, 0, 0, 1, 1])
    objective = smoothed + smoothed.max() * penalty
    minima, _ = find_peaks(-objective)
    candidates = minima[(quantiles[minima] > 0) & (quantiles[minima] <= 0.5)]
    if not candidates.size:
        raise ValueError("No local minimum found in the first 50% of the run-sum histogram")
    index = int(candidates[np.argmin(objective[candidates])])
    return index, quantiles, smoothed, objective


def _rough_bounds(bone: np.ndarray, source_size_xyz: tuple[int, ...], factor: int = 4) -> tuple[np.ndarray, np.ndarray]:
    if bone.ndim != 3 or not bone.any():
        raise ValueError("Downsampled bone mask is empty or not 3D")
    starts, stops = [], []
    for axis in range(3):
        counts = bone.sum(axis=tuple(i for i in range(3) if i != axis), dtype=np.int64)
        cumulative = np.cumsum(counts)
        first = int(np.searchsorted(cumulative, cumulative[-1] * 0.01, side="left"))
        last = int(np.searchsorted(cumulative, cumulative[-1] * 0.99, side="left"))
        start, stop = first * factor, min((last + 1) * factor, source_size_xyz[2 - axis])
        margin = math.ceil((stop - start) * 0.03)
        starts.append(max(0, start - margin))
        stops.append(min(source_size_xyz[2 - axis], stop + margin))
    return np.array(starts[::-1]), np.array(stops[::-1])


def _keep_largest_component(mask: np.ndarray) -> tuple[np.ndarray, list[int]]:
    labels, count = ndi.label(mask, structure=ndi.generate_binary_structure(3, 3))
    if count == 0:
        raise ValueError("No component remains after opening")
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    largest = int(np.argmax(sizes))
    component_sizes = sorted((int(n) for n in sizes[1:] if n), reverse=True)
    return labels == largest, component_sizes


def _full_resolution_precision(mask: np.ndarray, center: np.ndarray,
                               axes: np.ndarray, spacing_zyx: np.ndarray) -> float:
    """Measure ellipsoid overlap against the working mask, including out-of-bounds voxels."""
    radii = axes / spacing_zyx
    lower = np.ceil(center - radii).astype(int)
    upper = np.floor(center + radii).astype(int) + 1
    ys = np.arange(lower[1], upper[1])
    xs = np.arange(lower[2], upper[2])
    transverse = ((ys[:, None] - center[1]) / radii[1]) ** 2 + (
        (xs[None, :] - center[2]) / radii[2]) ** 2
    y0, y1 = max(0, lower[1]), min(mask.shape[1], upper[1])
    x0, x1 = max(0, lower[2]), min(mask.shape[2], upper[2])
    overlap = total = 0
    for z in range(lower[0], upper[0]):
        plane = transverse + ((z - center[0]) / radii[0]) ** 2 <= 1
        total += int(np.count_nonzero(plane))
        if 0 <= z < mask.shape[0] and y1 > y0 and x1 > x0:
            section = plane[y0 - lower[1]:y1 - lower[1], x0 - lower[2]:x1 - lower[2]]
            overlap += int(np.count_nonzero(mask[z, y0:y1, x0:x1] & section))
    if not total:
        raise ValueError("Ellipsoid has no working-grid voxels")
    return overlap / total


class NoFeasibleEllipsoid(ValueError):
    pass


def _ellipsoid_crop(mask: np.ndarray, spacing_xyz: tuple[float, ...], factor: int = 16,
                    min_precision: float = 0.9, radius_scale: float = 1.0,
                    center_iterations: int = 3) -> tuple[np.ndarray, np.ndarray, dict]:
    """Estimate a PCA radius and fit on block-averaged occupancy."""
    if mask.ndim != 3 or not mask.any() or factor < 1:
        raise ValueError("Expected a nonempty 3D mask and a positive downsampling factor")
    if not 0 < min_precision <= 1:
        raise ValueError("Minimum precision must be in (0, 1]")
    if not math.isfinite(radius_scale) or radius_scale <= 0:
        raise ValueError("Radius scale must be positive and finite")
    if center_iterations < 0:
        raise ValueError("Center iterations must be non-negative")
    spacing = np.asarray(spacing_xyz[::-1], dtype=float) * factor
    if not np.all(np.isfinite(spacing)) or np.any(spacing <= 0):
        raise ValueError("Invalid working-grid spacing")
    started = time.perf_counter()
    occupancy = mask
    for axis in range(3):
        occupancy = np.add.reduceat(occupancy, np.arange(0, occupancy.shape[axis], factor),
                                    axis=axis, dtype=np.float32)
    occupancy /= float(factor ** 3)

    occupied_indices = np.nonzero(occupancy)
    positions = np.column_stack(occupied_indices).astype(np.float64) * spacing
    weights = occupancy[occupied_indices].astype(np.float64)
    mean = np.average(positions, axis=0, weights=weights)
    centered = positions - mean
    covariance = (centered * weights[:, None]).T @ centered / weights.sum()
    covariance += np.diag(spacing ** 2 / 12)
    pca_axes = np.sqrt(5 * np.linalg.eigvalsh(covariance))
    radius_mm = float(np.mean(pca_axes[:2]) * radius_scale)
    if not math.isfinite(radius_mm) or radius_mm <= 0:
        raise ValueError("PCA produced an invalid sphere radius")

    max_extent = np.ceil(radius_mm * 1.3 / spacing).astype(int)
    coords = np.ogrid[tuple(slice(-n, n + 1) for n in max_extent)]
    distances = [(coord * step) ** 2 for coord, step in zip(coords, spacing)]
    sphere = sum(distances) <= radius_mm ** 2
    if not sphere.any():
        raise ValueError("Reference sphere is smaller than the fitting grid")
    overlap = fftconvolve(occupancy, sphere.astype(np.float32), mode="same")
    center = np.unravel_index(int(np.argmax(overlap)), occupancy.shape)
    sphere_center_work = np.asarray(center) * factor + (factor - 1) / 2
    sphere_precision = float(overlap[center] / np.count_nonzero(sphere))

    padded = np.pad(occupancy, [(int(n), int(n)) for n in max_extent])
    scales = np.linspace(0.7, 1.3, 13)
    candidates = sorted(product(scales, repeat=3), key=lambda values: math.prod(values), reverse=True)
    # Alternate maximizing axes at a fixed center and overlap at fixed axes.
    best = None
    visited = set()
    for iteration in range(center_iterations + 1):
        if center in visited:
            break
        visited.add(center)
        window = padded[tuple(slice(c, c + 2 * n + 1) for c, n in zip(center, max_extent))]
        center_work = np.asarray(center) * factor + (factor - 1) / 2
        selected = None
        for factors in candidates:
            volume = math.prod(factors)
            if selected is not None and volume < selected[0] - 1e-12:
                break
            axes = radius_mm * np.asarray(factors)
            ellipsoid = sum(distance / (axis * axis) for distance, axis in zip(distances, axes)) <= 1
            precision = float(window[ellipsoid].sum(dtype=np.float64) / np.count_nonzero(ellipsoid))
            if precision >= min_precision:
                full_precision = _full_resolution_precision(
                    mask, center_work, axes, np.asarray(spacing_xyz[::-1]))
                if full_precision >= min_precision and (selected is None or full_precision > selected[1]):
                    selected = (volume, full_precision, precision, axes, center_work.copy())
        if selected is None:
            break
        if best is None or selected[0] > best[0] + 1e-12 or (
                abs(selected[0] - best[0]) <= 1e-12 and selected[1] > best[1]):
            best = selected
        if iteration == center_iterations:
            break
        axes = selected[3]
        ellipsoid = sum(distance / (axis * axis) for distance, axis in zip(distances, axes)) <= 1
        overlap = fftconvolve(occupancy, ellipsoid.astype(np.float32), mode="same")
        center = np.unravel_index(int(np.argmax(overlap)), occupancy.shape)
    if best is None:
        raise NoFeasibleEllipsoid(f"No ellipsoid meets the {min_precision:.0%} precision requirement")
    best_volume, best_precision, best_coarse_precision, chosen, center_work = best

    half_width = 1.2 * chosen / np.asarray(spacing_xyz[::-1])
    requested_start = np.floor(center_work - half_width).astype(int)
    requested_stop = np.ceil(center_work + half_width + 1).astype(int)
    start = np.maximum(0, requested_start)
    stop = np.minimum(mask.shape, requested_stop)
    elapsed = time.perf_counter() - started
    metrics = {
        "downsample_factor": factor,
        "pca_semiaxes_mm_short_to_long": pca_axes.tolist(),
        "estimated_sphere_radius_mm": radius_mm,
        "pca_radius_scale": radius_scale,
        "sphere_center_working_zyx": sphere_center_work.tolist(),
        "ellipsoid_center_working_zyx": center_work.tolist(),
        "center_iterations_evaluated": len(visited),
        "sphere_precision_estimate": sphere_precision,
        "ellipsoid_semiaxes_mm_zyx": chosen.tolist(),
        "ellipsoid_precision_estimate": best_coarse_precision,
        "ellipsoid_precision_full_resolution": best_precision,
        "ellipsoid_min_precision": min_precision,
        "ellipsoid_grid_scale_step": 0.05,
        "margin_clipped_at_rough_bounds_zyx": [
            {"lower": bool(a < 0), "upper": bool(b > n)}
            for a, b, n in zip(requested_start, requested_stop, mask.shape)
        ],
        "ellipsoid_fit_seconds": elapsed,
    }
    return start[::-1], stop[::-1], metrics


def _roi(image: sitk.Image, start_xyz: np.ndarray, stop_xyz: np.ndarray) -> sitk.Image:
    return sitk.RegionOfInterest(image, [int(n) for n in stop_xyz - start_xyz],
                                 [int(n) for n in start_xyz])


def _resample_label(image: sitk.Image, target: sitk.Image, outside: int = 0) -> sitk.Image:
    return sitk.Resample(image, target, sitk.Transform(3, sitk.sitkIdentity),
                         sitk.sitkNearestNeighbor, outside, sitk.sitkUInt8)
