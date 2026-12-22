"""MADE: a measurement-aware depth front-end for frozen RGB-D UOIS backbones.

Both OCID and OSD are loaded through `pcloud[np.isnan(pcloud)] = 0`
(`ucn/lib/datasets/{ocid,osd}_object.py:109/97`). The PCD format marks a pixel with no depth
return as NaN; that line turns it into (0,0,0), a perfectly valid coordinate at the camera
centre. UCN and MSMFormer are trained on complete rendered depth, so 11-24% of every real
test frame is a geometric outlier they read as real surface.

This module learns to repair that, with two hard constraints:

  * **measured points are never modified.** The output is
    `validity * measured + (1 - validity) * predicted`, so the network can only fill, never
    overwrite a real return. Any gain is therefore attributable to hole handling alone.
  * **the repair is supervised in the backbone's own feature space**, not in depth space.
    What matters is not that the filled geometry is metrically right, but that the frozen
    depth encoder responds to it as it would to a complete scene.

Nearest-valid fill is the zero-parameter special case (residual = 0), which is exactly the
ablation the learned version has to beat -- it is already worth +2.41 Obj-F on UCN and +5.16
on MSMFormer, and it costs -1.13 F@75 on OCID, so a fixed rule is demonstrably not optimal.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn


# --------------------------------------------------------------------------- geometry
def nearest_fill_np(xyz):
    """(3,H,W) organized point cloud -> holes replaced by the nearest valid point's XYZ.

    Also returns the distance to that point, which is the natural confidence signal: a pixel
    one step from a real return is far better supported than one in the middle of a large
    dropout, and the distance transform computes it for free.
    """
    invalid = xyz[2] <= 0
    distance = np.zeros(invalid.shape, np.float32)
    if not invalid.any() or invalid.all():
        return xyz.copy(), distance, invalid
    dist, idx = cv2.distanceTransformWithLabels(invalid.astype(np.uint8), cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(~invalid)
    lut = np.zeros(int(idx.max()) + 1, dtype=np.int64)
    lut[idx[~invalid]] = np.arange(ys.size)
    src = lut[idx[invalid]]
    filled = xyz.copy()
    for channel in range(3):
        filled[channel][invalid] = xyz[channel][ys[src], xs[src]]
    distance[invalid] = dist[invalid]
    return filled, distance, invalid


def frontend_inputs(xyz, rgb=None):
    """Assemble the front-end's input stack from a raw organized point cloud.

    Channels: filled XYZ (3) | validity (1) | log1p distance-to-nearest-valid (1) | RGB (3).
    """
    filled, distance, invalid = nearest_fill_np(xyz)
    validity = (~invalid).astype(np.float32)[None]
    scale = max(float(np.abs(filled[2]).max()), 1e-6)
    stack = [filled / scale, validity, np.log1p(distance)[None] / 5.0]
    if rgb is not None:
        stack.append(np.asarray(rgb, dtype=np.float32).reshape(3, *validity.shape[1:]))
    else:
        stack.append(np.zeros((3, *validity.shape[1:]), np.float32))
    return np.concatenate(stack, axis=0).astype(np.float32), filled, validity[0], scale


# --------------------------------------------------------------------------- model
class MADE(nn.Module):
    """Small dilated CNN predicting a correction to the nearest-fill, plus a confidence.

    Dilation rather than downsampling: real dropouts reach ~100 px across (OCID hole radius
    p95), so the receptive field has to span them, but the correction is a dense per-pixel
    quantity and pooling would blur the object boundaries this is meant to preserve.
    """

    def __init__(self, in_channels=8, width=48, dilations=(1, 2, 4, 8, 16, 1)):
        super().__init__()
        layers, channels = [], in_channels
        for dilation in dilations:
            layers += [nn.Conv2d(channels, width, 3, padding=dilation, dilation=dilation),
                       nn.GroupNorm(8, width), nn.GELU()]
            channels = width
        self.trunk = nn.Sequential(*layers)
        self.residual = nn.Conv2d(width, 3, 1)
        self.confidence = nn.Conv2d(width, 1, 1)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)      # start exactly at nearest-fill

    def forward(self, stack, filled, validity, scale):
        """stack (B,8,H,W); filled (B,3,H,W) metric; validity (B,1,H,W); scale (B,1,1,1)."""
        feature = self.trunk(stack)
        corrected = filled + self.residual(feature) * scale
        # measured returns pass through untouched -- the model may only fill
        output = validity * filled + (1.0 - validity) * corrected
        return output, torch.sigmoid(self.confidence(feature))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
