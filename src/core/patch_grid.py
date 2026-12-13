"""Sliding-window grid of the YOLO tile detector (no torch/ultralytics imports)."""


def padded_size(size, patch, step):
    """Image side after zero padding, so that the last window is a full patch."""
    return size if (size - patch) % step == 0 else size - size % step + patch


def patch_origins(size, patch, step):
    """Window start positions along one axis: full patches only, covering [0, size).

    Until 2026-12-13 the worker used range(0, padded_size, step). On a 2048 px tile
    (patch 512, step 384) that added a window at 1920, only 128 px wide and already
    covered by the one at 1536. YOLO finds far too many somas in such narrow windows,
    so every tile had a dense strip along its right and bottom edge.
    """
    return range(0, max(padded_size(size, patch, step) - patch, 0) + 1, step)
