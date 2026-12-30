"""Triton kernel for score-ordered non-maximum suppression."""

from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def nms_kernel(
        boxes_ptr,
        scores_ptr,
        suppressed_ptr,
        keep_ptr,
        count,
        chunk_count,
        iou_threshold,
        CHUNK_SIZE: tl.constexpr,
    ):
        offsets = tl.arange(0, CHUNK_SIZE)
        for chunk in tl.range(0, chunk_count):
            chunk_offsets = chunk * CHUNK_SIZE + offsets
            active = chunk_offsets < count
            tl.store(suppressed_ptr + chunk_offsets, 0, mask=active)
            tl.store(keep_ptr + chunk_offsets, 0, mask=active)

        # The dynamic loop avoids unrolling all 4096 iterations. Every iteration
        # scans bounded chunks and updates suppression state in global memory.
        for _ in tl.range(0, count):
            best_score = -float("inf")
            has_available = False
            for chunk in tl.range(0, chunk_count):
                chunk_offsets = chunk * CHUNK_SIZE + offsets
                active = chunk_offsets < count
                previous_suppressed = tl.load(
                    suppressed_ptr + chunk_offsets, mask=active, other=1
                ).to(tl.int1)
                available = active & ~previous_suppressed
                scores = tl.load(
                    scores_ptr + chunk_offsets, mask=active, other=-float("inf")
                ).to(tl.float32)
                local_best = tl.max(tl.where(available, scores, -float("inf")), axis=0)
                best_score = tl.maximum(best_score, local_best)
                has_available = has_available | (
                    tl.sum(available.to(tl.int32), axis=0) > 0
                )

            # ``torch.sort(descending=True)`` used by the reference keeps the
            # lower input index first for tied scores.  Select the minimum
            # matching index across chunks to preserve that deterministic
            # tie-break instead of the previous highest-index choice.
            selected_index = count
            for chunk in tl.range(0, chunk_count):
                chunk_offsets = chunk * CHUNK_SIZE + offsets
                active = chunk_offsets < count
                previous_suppressed = tl.load(
                    suppressed_ptr + chunk_offsets, mask=active, other=1
                ).to(tl.int1)
                available = active & ~previous_suppressed
                scores = tl.load(
                    scores_ptr + chunk_offsets, mask=active, other=-float("inf")
                ).to(tl.float32)
                selected = available & (scores == best_score)
                selected_offset = tl.min(tl.where(selected, chunk_offsets, count), axis=0)
                selected_index = tl.minimum(selected_index, selected_offset)

            if has_available:
                selected_base = selected_index * 4
                selected_x1 = tl.load(boxes_ptr + selected_base).to(tl.float32)
                selected_y1 = tl.load(boxes_ptr + selected_base + 1).to(tl.float32)
                selected_x2 = tl.load(boxes_ptr + selected_base + 2).to(tl.float32)
                selected_y2 = tl.load(boxes_ptr + selected_base + 3).to(tl.float32)
                selected_area = (selected_x2 - selected_x1) * (selected_y2 - selected_y1)

                for chunk in tl.range(0, chunk_count):
                    chunk_offsets = chunk * CHUNK_SIZE + offsets
                    active = chunk_offsets < count
                    previous_suppressed = tl.load(
                        suppressed_ptr + chunk_offsets, mask=active, other=1
                    ).to(tl.int1)
                    available = active & ~previous_suppressed
                    box_offsets = chunk_offsets * 4
                    x1 = tl.load(
                        boxes_ptr + box_offsets, mask=active, other=0.0
                    ).to(tl.float32)
                    y1 = tl.load(
                        boxes_ptr + box_offsets + 1, mask=active, other=0.0
                    ).to(tl.float32)
                    x2 = tl.load(
                        boxes_ptr + box_offsets + 2, mask=active, other=0.0
                    ).to(tl.float32)
                    y2 = tl.load(
                        boxes_ptr + box_offsets + 3, mask=active, other=0.0
                    ).to(tl.float32)
                    areas = (x2 - x1) * (y2 - y1)
                    intersection_x1 = tl.maximum(x1, selected_x1)
                    intersection_y1 = tl.maximum(y1, selected_y1)
                    intersection_x2 = tl.minimum(x2, selected_x2)
                    intersection_y2 = tl.minimum(y2, selected_y2)
                    intersection = tl.maximum(intersection_x2 - intersection_x1, 0.0)
                    intersection *= tl.maximum(intersection_y2 - intersection_y1, 0.0)
                    denominator = areas + selected_area - intersection + 1.0e-6
                    iou = intersection / denominator
                    suppress_now = available & (
                        (chunk_offsets == selected_index) | (iou > iou_threshold)
                    )
                    tl.store(
                        suppressed_ptr + chunk_offsets,
                        (previous_suppressed | suppress_now).to(tl.int32),
                        mask=active,
                    )
                tl.store(keep_ptr + selected_index, 1)


__all__ = ["nms_kernel"]
