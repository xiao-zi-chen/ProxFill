"""Minimal python-pcl compatibility reader for organized binary PCD files.

UCN/MSMFormer only call ``pcl.load(path).to_array()`` for OCID/OSD XYZ.  This
small shim avoids an unmaintained python-pcl build while preserving that API.
It supports the standard binary PCD schema used by both benchmarks.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


_TYPE_MAP = {
    ("F", 4): "<f4",
    ("F", 8): "<f8",
    ("U", 1): "u1",
    ("U", 2): "<u2",
    ("U", 4): "<u4",
    ("I", 1): "i1",
    ("I", 2): "<i2",
    ("I", 4): "<i4",
}


@dataclass
class _Cloud:
    xyz: np.ndarray

    def to_array(self) -> np.ndarray:
        return self.xyz


def load(path: str | Path) -> _Cloud:
    path = Path(path)
    header = {}
    with path.open("rb") as handle:
        while True:
            line = handle.readline()
            if not line:
                raise ValueError(f"PCD has no DATA line: {path}")
            decoded = line.decode("ascii", errors="strict").strip()
            if not decoded or decoded.startswith("#"):
                continue
            key, *values = decoded.split()
            header[key.upper()] = values
            if key.upper() == "DATA":
                if values != ["binary"]:
                    raise ValueError(f"Only binary PCD is supported, got {values}: {path}")
                offset = handle.tell()
                break

    fields = header["FIELDS"]
    sizes = [int(x) for x in header["SIZE"]]
    types = header["TYPE"]
    counts = [int(x) for x in header.get("COUNT", ["1"] * len(fields))]
    points = int(header.get("POINTS", [str(int(header["WIDTH"][0]) * int(header["HEIGHT"][0]))])[0])
    dtype_fields = []
    for name, size, kind, count in zip(fields, sizes, types, counts):
        dtype = _TYPE_MAP[(kind, size)]
        dtype_fields.append((name, dtype) if count == 1 else (name, dtype, (count,)))
    dtype = np.dtype(dtype_fields)
    records = np.memmap(path, mode="r", dtype=dtype, offset=offset, shape=(points,))
    try:
        xyz = np.column_stack((records["x"], records["y"], records["z"])).astype(np.float32, copy=False)
    except ValueError as exc:
        raise ValueError(f"PCD lacks x/y/z fields: {path}") from exc
    return _Cloud(np.asarray(xyz))
