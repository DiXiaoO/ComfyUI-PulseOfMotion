"""
ComfyUI-PulseOfMotion
=====================

ComfyUI custom nodes for the Pulse-of-Motion (Visual Chronometer) model.

This package provides nodes for:
1. Loading the Visual Chronometer model
2. Detecting Physical FPS (PhyFPS) from video frames

Paper: "The Pulse of Motion: Measuring Physical Frame Rate from Visual Dynamics"
GitHub: https://github.com/taco-group/Pulse-of-Motion

Installation:
-------------
1. Clone this repository into your ComfyUI/custom_nodes/ directory
2. Install dependencies: pip install -r requirements.txt
3. Download model weights from HuggingFace or GitHub releases
4. Place models in: ComfyUI/models/visual_chronometer/

Usage:
------
1. Add the "Pulse-of-Motion Model Loader" node to your workflow
2. Select a model from the dropdown
3. Connect to the "PhyFPS Detector" node
4. Feed video frames (as image batch) to the detector
5. The detector will output the Physical FPS

Version: 2.0.0
Author: ComfyUI-PulseOfMotion
License: MIT
"""

import os
import sys
import logging
from pathlib import Path

# Configure logging
logger = logging.getLogger(__name__)

# Version info
__version__ = "2.0.0"
__author__ = "ComfyUI-PulseOfMotion"
__description__ = "ComfyUI nodes for Pulse-of-Motion Visual Chronometer"

# Add the current directory to path for imports
current_dir = Path(__file__).parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

# Import nodes
try:
    from .nodes import (
        NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS,
        PulseOfMotionModelLoader,
        PhyFPSDetector,
    )
    
    __all__ = [
        "NODE_CLASS_MAPPINGS",
        "NODE_DISPLAY_NAME_MAPPINGS",
        "PulseOfMotionModelLoader",
        "PhyFPSDetector",
        "__version__",
        "__author__",
        "__description__",
    ]
    
    logger.info(f"ComfyUI-PulseOfMotion v{__version__} loaded successfully")
    
except ImportError as e:
    logger.error(f"Failed to import nodes: {e}")
    
    # Provide empty mappings on failure
    NODE_CLASS_MAPPINGS = {}
    NODE_DISPLAY_NAME_MAPPINGS = {}
    __all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]


def setup_model_directory():
    """
    Set up the model directory structure.
    This is called when the extension is loaded.
    """
    try:
        import folder_paths
        
        # Register the visual_chronometer folder
        models_base = Path(folder_paths.models_dir)
        visual_chronometer_dir = models_base / "visual_chronometer"
        visual_chronometer_dir.mkdir(parents=True, exist_ok=True)
        
        # Add to folder_paths
        if "visual_chronometer" not in folder_paths.folder_names_and_paths:
            folder_paths.add_model_folder_path(
                "visual_chronometer",
                str(visual_chronometer_dir)
            )
        
        logger.info(f"Model directory registered: {visual_chronometer_dir}")
        
        # Check for models (including .ckpt)
        extensions = ['.pt', '.pth', '.safetensors', '.bin', '.ckpt']
        models = []
        for ext in extensions:
            models.extend(visual_chronometer_dir.glob(f"*{ext}"))
        
        if models:
            logger.info(f"Found {len(models)} model(s) in directory")
            for m in models:
                logger.info(f"  - {m.name}")
        else:
            logger.warning(
                "No models found. Download from: "
                "https://huggingface.co/xiangbog/Visual_Chronometer"
            )
            
    except Exception as e:
        logger.error(f"Failed to setup model directory: {e}")


# Run setup when module is loaded
setup_model_directory()


# Web directory for custom frontend (optional)
WEB_DIRECTORY = None
