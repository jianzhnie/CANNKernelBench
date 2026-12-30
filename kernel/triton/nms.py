"""Triton-Ascend implementation for non-maximum suppression."""

from ._runtime import torch


def nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float) -> torch.Tensor:
    """Run greedy NMS with IoU state kept on the NPU."""
    if boxes.device.type != "npu":
        raise RuntimeError("Triton-Ascend nms require an Ascend NPU")
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError("boxes shape must be [N, 4]")
    if scores.ndim != 1 or scores.shape[0] != boxes.shape[0]:
        raise ValueError("scores shape must be [N]")
    if boxes.shape[0] == 0:
        return torch.empty(0, dtype=torch.int64, device=boxes.device)
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    x1 = torch.maximum(boxes[:, None, 0], boxes[None, :, 0])
    y1 = torch.maximum(boxes[:, None, 1], boxes[None, :, 1])
    x2 = torch.minimum(boxes[:, None, 2], boxes[None, :, 2])
    y2 = torch.minimum(boxes[:, None, 3], boxes[None, :, 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    iou = inter / (areas[:, None] + areas[None, :] - inter + 1e-6)
    order = torch.argsort(scores, descending=True)
    suppressed = torch.zeros(scores.shape[0], dtype=torch.bool, device=boxes.device)
    keep = []
    for position in range(scores.shape[0]):
        index = order[position]
        if not bool(suppressed[index]):
            keep.append(index)
            suppressed |= ~(iou[index] <= iou_threshold)
    if not keep:
        return torch.empty(0, dtype=torch.int64, device=boxes.device)
    return torch.stack(keep).to(torch.int64)


__all__ = ["nms"]
