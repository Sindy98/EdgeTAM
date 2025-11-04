"""
EdgeTAM API Library
A simple API for EdgeTAM video object tracking with add_points and propagate_next_frame functions.
"""

from edgetam_api.api import (
    build_model_predictor,
    add_points,
    propagate_next_frame,
)

__version__ = "1.0.0"
__all__ = [
    "build_model_predictor",
    "add_points",
    "propagate_next_frame",
]

