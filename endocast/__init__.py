"""Endocast extraction from cropped or uncropped CT volumes."""

import math

from ._pipelines import _batch, _pre_one, _uncropped_one, _validate

__all__ = ["endocast_pre_cropped", "endocast_not_cropped"]


def endocast_pre_cropped(paths: str, *, output_dir: str = "endocast_masks/cropped",
                         voxel_size_mm: float = 0.3, opening_radius: int = 7,
                         visibility_max_rays: int = 8) -> list[str]:
    """Extract masks from one CT file or a glob of already-cropped CT files."""
    _validate(voxel_size_mm, opening_radius, visibility_max_rays)
    return _batch(paths, output_dir, _pre_one, {
        "voxel_size_mm": voxel_size_mm, "opening_radius": opening_radius,
        "visibility_max_rays": visibility_max_rays,
    })


def endocast_not_cropped(paths: str, *, output_dir: str = "endocast_masks/uncropped",
                         voxel_size_mm: float = 0.2, visibility_scale: float = 1.5,
                         visibility_max_rays: int = 8, fit_factor: int = 16,
                         radius_scale: float = 0.8, ellipsoid_precision: float = 0.9,
                         crop_margin: float = 0.1, opening_radius: int = 32,
                         center_iterations: int = 3) -> list[str]:
    """Automatically crop and extract masks from one CT file or a glob of CT files."""
    _validate(voxel_size_mm, opening_radius, visibility_max_rays)
    if not math.isfinite(visibility_scale) or visibility_scale <= 0:
        raise ValueError("visibility_scale must be positive and finite")
    if not isinstance(fit_factor, int) or isinstance(fit_factor, bool) or fit_factor < 1:
        raise ValueError("fit_factor must be a positive integer")
    if not math.isfinite(radius_scale) or radius_scale <= 0:
        raise ValueError("radius_scale must be positive and finite")
    if not math.isfinite(ellipsoid_precision) or not 0 < ellipsoid_precision <= 1:
        raise ValueError("ellipsoid_precision must be in (0, 1]")
    if not math.isfinite(crop_margin) or crop_margin < 0:
        raise ValueError("crop_margin must be non-negative and finite")
    if not isinstance(center_iterations, int) or isinstance(center_iterations, bool) or center_iterations < 0:
        raise ValueError("center_iterations must be a non-negative integer")
    return _batch(paths, output_dir, _uncropped_one, {
        "voxel_size_mm": voxel_size_mm, "visibility_scale": visibility_scale,
        "visibility_max_rays": visibility_max_rays, "fit_factor": fit_factor,
        "radius_scale": radius_scale, "ellipsoid_precision": ellipsoid_precision,
        "crop_margin": crop_margin, "opening_radius": opening_radius,
        "center_iterations": center_iterations,
    })
