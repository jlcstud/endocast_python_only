"""Command-line entry point for uncropped CT volumes."""

import argparse
import inspect

from endocast import endocast_not_cropped


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parameters = inspect.signature(endocast_not_cropped).parameters
    parser.set_defaults(**{name: param.default for name, param in parameters.items()
                           if param.kind == inspect.Parameter.KEYWORD_ONLY})
    parser.add_argument("paths", help="CT file or quoted glob pattern")
    parser.add_argument("--output-dir", help="Output directory")
    parser.add_argument("--voxel-size-mm", type=float, help="Working voxel spacing in mm")
    parser.add_argument("--visibility-scale", type=float, help="Visibility spacing / working spacing")
    parser.add_argument("--visibility-max-rays", type=int, help="Maximum escaping rays out of 26")
    parser.add_argument("--fit-factor", type=int, help="Block-averaging factor for ellipsoid fitting")
    parser.add_argument("--radius-scale", type=float, help="Multiplier for the PCA sphere radius")
    parser.add_argument("--ellipsoid-precision", type=float, help="Minimum ellipsoid overlap fraction")
    parser.add_argument("--crop-margin", type=float, help="Extra space per face / full ellipsoid axis")
    parser.add_argument("--opening-radius", type=int, help="Opening radius in working voxels")
    parser.add_argument("--center-iterations", type=int, help="Maximum ellipsoid center updates")
    endocast_not_cropped(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
