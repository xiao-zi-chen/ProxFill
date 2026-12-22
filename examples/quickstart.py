"""Inspect which XYZ values move in a single scan line. No data download."""
import numpy as np

from proxfill import proxfill


def main():
    # Only the two end pixels have valid measurements.
    xyz = np.zeros((3, 1, 7), dtype=np.float32)
    xyz[:, 0, 0] = (-0.6, 0.2, 1.0)
    xyz[:, 0, -1] = (0.9, 0.4, 2.0)
    print("Native Z     ", xyz[2, 0])
    out = proxfill(xyz, tau=2)
    print("ProxFill Z   ", out[2, 0])
    print("Copied XYZ   ", out[:, 0, 1])
    print("Unbounded Z  ", proxfill(xyz, tau=np.inf)[2, 0])
    np.testing.assert_array_equal(out[2, 0], [1, 1, 1, 0, 2, 2, 2])
    np.testing.assert_array_equal(out[:, 0, 1], xyz[:, 0, 0])
    np.testing.assert_array_equal(xyz[2, 0], [1, 0, 0, 0, 0, 0, 2])


if __name__ == "__main__":
    main()
