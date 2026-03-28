"""
ComfyUI-PulseOfMotion Node Package
==================================

This package contains the node implementations for the Pulse-of-Motion
Visual Chronometer model integration with ComfyUI.
"""

import torch
from typing import Dict, Any, List
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Import model architecture
from .model import (
    VisualChronometerModel,
    create_visual_chronometer,
)

# Import nodes
from .loader_node import PulseOfMotionModelLoader
from .detector_node import PhyFPSDetector


# Node class mappings for ComfyUI
NODE_CLASS_MAPPINGS = {
    "PulseOfMotionModelLoader": PulseOfMotionModelLoader,
    "PhyFPSDetector": PhyFPSDetector,
}

# Display names for the UI
NODE_DISPLAY_NAME_MAPPINGS = {
    "PulseOfMotionModelLoader": "Pulse-of-Motion Model Loader",
    "PhyFPSDetector": "PhyFPS Detector",
}

__all__ = [
    # Models
    "VisualChronometerModel",
    "create_visual_chronometer",
    # Nodes
    "PulseOfMotionModelLoader",
    "PhyFPSDetector",
    # Mappings
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
]
