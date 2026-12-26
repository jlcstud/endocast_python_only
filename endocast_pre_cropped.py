"""Command-line entry point for already-cropped CT volumes."""

import argparse
import inspect

from endocast import endocast_pre_cropped


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parameters = inspect.signature(endocast_pre_cropped).parameters
    parser.set_defaults(**{name: param.default for name, param in parameters.items()
                           if param.kind == inspect.Parameter.KEYWORD_ONLY})
    parser.add_argument("paths", help="CT file or quoted glob pattern")
    parser.add_argument("--output-dir", help="Output directory")
    parser.add_argument("--voxel-size-mm", type=float, help="Working voxel spacing in mm")
    parser.add_argument("--opening-radius", type=int, help="Opening radius in working voxels")
    parser.add_argument("--visibility-max-rays", type=int, help="Maximum escaping rays out of 26")
    endocast_pre_cropped(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
