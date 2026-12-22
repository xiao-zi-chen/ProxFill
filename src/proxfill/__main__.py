"""Process one organized XYZ array without loading a segmentation model."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np

from .core import TAU_DEFAULT, proxfill


def main(argv=None):
    p = argparse.ArgumentParser(prog="proxfill", description=__doc__)
    p.add_argument("input", type=Path, help="finite XYZ .npy with Z <= 0 for missing pixels")
    p.add_argument("output", type=Path, help="new XYZ .npy, preserving dtype and layout")
    p.add_argument("--layout", choices=("CHW", "HWC"), default="CHW", help="input and output layout (default CHW)")
    p.add_argument("--tau", type=float, default=TAU_DEFAULT, help="nonnegative pixel radius (default 8, inf allowed)")
    p.add_argument("--mask", type=Path, help="optional new Boolean .npy marking copied pixels")
    args = p.parse_args(argv)
    paths = [args.input, args.output] + ([args.mask] if args.mask else [])
    if any(f.suffix.lower() != ".npy" for f in paths):
        p.error("use a .npy file for each path")
    try:
        if args.mask and args.output.resolve() == args.mask.resolve():
            p.error("mask and output paths must differ")
        with args.input.open("rb") as src:
            xyz = np.load(src, allow_pickle=False)
            if not isinstance(xyz, np.ndarray):
                xyz.close()
                p.error("expected a single .npy array")
        if args.layout == "HWC":
            if xyz.ndim != 3 or xyz.shape[2] != 3:
                p.error("HWC input must have shape (height, width, 3)")
            xyz = np.moveaxis(xyz, 2, 0)
        filled = proxfill(xyz, args.tau)
        missing = xyz[2] <= 0
        changed = missing & (filled[2] > 0)
        output = np.moveaxis(filled, 0, 2) if args.layout == "HWC" else filled
        created = []
        try:
            with ExitStack() as stack:
                def save(path, arr):
                    stream = stack.enter_context(path.open("xb"))
                    created.append(path)
                    np.save(stream, arr, allow_pickle=False)

                save(args.output, output)
                if args.mask:
                    save(args.mask, changed)
        except BaseException:
            # Only remove files this invocation created exclusively.
            for path in created:
                path.unlink(missing_ok=True)
            raise
    except (EOFError, OSError, ValueError) as exc:
        p.error(str(exc))
    print(json.dumps(dict(pixels=int(missing.size), invalid=int(missing.sum()),
                          copied=int(changed.sum()), remaining=int(missing.sum()-changed.sum()))))


if __name__ == "__main__":
    main()
