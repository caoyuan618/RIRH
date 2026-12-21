"""Torchvision inference operators for VinVL without the legacy CUDA extension.

The supplied R-152-C4 detector uses standard NMS and ROIAlign. Deformable
operators and custom training backward kernels still require the native build.
"""

import math

import torch
from torchvision.ops import nms as torchvision_nms
from torchvision.ops import roi_align


def nms(boxes, scores, threshold):
    """Preserve native inclusive xyxy coordinates, threshold rules, and index order."""
    continuous_boxes = boxes.clone()
    continuous_boxes[:, 2:] += 1
    threshold = torch.tensor(threshold, dtype=torch.float32, device="cpu").item()
    if not boxes.is_cuda:
        threshold = math.nextafter(threshold, -math.inf)
    keep = torchvision_nms(continuous_boxes, scores, threshold)
    return keep.sort().values


def roi_align_forward(features, boxes, spatial_scale, height, width, sampling_ratio):
    """Native ROIAlign uses unshifted coordinates and clamps ROI sizes to one."""
    return roi_align(features, boxes, (height, width), spatial_scale, sampling_ratio, aligned=False)


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    raise NotImplementedError(f"Native maskrcnn operator {name!r} is unavailable; only the standard VinVL inference configuration is supported")
