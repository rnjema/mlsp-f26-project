"""Compatibility exports for codec inference."""

from vcrvq.motion import motion_predict, reconstruct_from_motion
from vcrvq.quantization import nearest_codewords

__all__ = ["motion_predict", "reconstruct_from_motion", "nearest_codewords"]
