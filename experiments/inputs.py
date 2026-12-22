"""Load benchmark frames in their documented order. Only original compressed files are trusted."""
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import pcl
from proxfill.corruption import build_shape_bank

ROOT = Path(__file__).resolve().parents[1]
SPLITS = json.loads((ROOT / "experiments/splits.json").read_text(encoding="utf-8"))
OSD = Path(os.environ.get("OSD_ROOT", ROOT / "data/osd"))
OCID = Path(os.environ.get("OCID_ROOT", ROOT / "data/OCID-dataset"))


def verify(path, expected):
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing. See docs/inference.md")
    if expected and hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Input SHA-256 mismatch for {path}")


def paths(item):
    stem = item["path"]
    if "/" not in stem:
        return (OSD / "pcd" / f"{stem}.pcd", OSD / "image_color" / f"{stem}.png",
                OSD / "annotation" / f"{stem}.png")
    return (OCID / stem.replace("/rgb/", "/pcd/").replace(".png", ".pcd"),
            OCID / stem, OCID / stem.replace("/rgb/", "/label/"))


def cloud(item):
    pcd, _, _ = paths(item)
    verify(pcd, item.get("pcd"))
    a = pcl.load(pcd).to_array()
    a[np.isnan(a)] = 0
    if not np.isfinite(a).all():
        raise ValueError(f"Unexpected nonfinite values in {pcd}")
    return a.reshape(480, 640, 3).transpose(2, 0, 1).copy()


def load(item):
    _, rgb, mask = paths(item)
    verify(rgb, item.get("rgb"))
    verify(mask, item.get("label"))
    bgr = cv2.imdecode(np.frombuffer(rgb.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    with Image.open(mask) as image:
        labels = np.array(image)
    if bgr is None or bgr.shape != (480, 640, 3) or labels.shape != bgr.shape[:2]:
        raise ValueError(f"Unexpected RGB or label shape at {rgb}")
    if "/" in item["path"]:
        labels[labels == 1] = 0
        if "/table/" in item["path"]:
            labels[labels == 2] = 0
    _, inverse = np.unique(labels, return_inverse=True)
    return bgr, cloud(item), inverse.reshape(labels.shape)


def prepare(dataset, source):
    if dataset == "ocid1570":
        index = ROOT / "evidence/original/results/ocid_path_index.json"
        names = json.loads(index.read_text(encoding="utf-8"))["paths"]
        targets = [{"index": i, "path": n.removeprefix("OCID-dataset/")}
                   for i, n in enumerate(names) if i >= 820]
        if len(targets) != 1570 or any(t["path"].startswith("ARID10/") for t in targets):
            raise ValueError("Invalid held-out OCID split")
    else:
        targets = SPLITS[dataset]
    if source == "arid10":
        sources = SPLITS["arid10"]
    elif source == "osd-learn" and dataset == "osd":
        sources = [t for t in targets if t["path"].startswith("learn")]
        targets = [t for t in targets if t["path"].startswith("test")]
    elif source == "same":
        sources = targets
    else:
        raise ValueError("The osd-learn bank requires OSD targets")
    lookup = {item["path"]: i for i, item in enumerate(sources)}
    if source != "same" and any(t["path"] in lookup for t in targets):
        raise ValueError("Unexpected overlap between sources and targets")
    # Only the sign of depth is used. Release each cloud before loading the next.
    bank = build_shape_bank((cloud(item)[2] > 0).astype(np.float32) for item in sources)
    if not bank[0]:
        raise ValueError("Shape bank is empty")
    return bank, lookup, targets
