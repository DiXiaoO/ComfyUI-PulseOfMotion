"""
Utility Functions for ComfyUI-PulseOfMotion
===========================================

This module provides utility functions for:
- Model directory management
- Device detection
- Frame preprocessing
"""

import os
import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
import logging

logger = logging.getLogger(__name__)

# Try to import ComfyUI utilities
try:
    import folder_paths
    COMFYUI_AVAILABLE = True
except ImportError:
    COMFYUI_AVAILABLE = False
    logger.warning("ComfyUI folder_paths not available, using default paths")


# ============================================================================
# Directory Management
# ============================================================================

def get_model_directory() -> Path:
    """
    Get the directory where Visual Chronometer models are stored.

    In ComfyUI, this is typically: ComfyUI/models/visual_chronometer/

    Returns:
        Path object for the model directory
    """
    if COMFYUI_AVAILABLE:
        try:
            paths = folder_paths.get_folder_paths("visual_chronometer")
            if paths:
                return Path(paths[0])
        except (AttributeError, KeyError):
            pass

        try:
            models_dir = Path(folder_paths.models_dir) / "visual_chronometer"
            models_dir.mkdir(parents=True, exist_ok=True)
            return models_dir
        except AttributeError:
            pass

    models_dir = Path("./models/visual_chronometer")
    models_dir.mkdir(parents=True, exist_ok=True)
    return models_dir


def ensure_model_directory() -> Path:
    """
    Ensure the model directory exists and is registered with ComfyUI.

    Returns:
        Path object for the model directory
    """
    model_dir = get_model_directory()
    model_dir.mkdir(parents=True, exist_ok=True)

    if COMFYUI_AVAILABLE:
        try:
            if "visual_chronometer" not in getattr(folder_paths, 'folder_names_and_paths', {}):
                folder_paths.add_model_folder_path("visual_chronometer", str(model_dir))
                logger.info(f"Registered model directory: {model_dir}")
        except Exception as e:
            logger.warning(f"Could not register model directory: {e}")

    return model_dir


def list_available_models() -> List[str]:
    """
    List all available model files in the model directory.

    Supports: .pt, .pth, .safetensors, .bin, .ckpt

    Returns:
        Sorted list of model filenames
    """
    model_dir = ensure_model_directory()
    models = []

    extensions = ['.pt', '.pth', '.safetensors', '.bin', '.ckpt']

    for ext in extensions:
        models.extend([f.name for f in model_dir.glob(f"*{ext}")])

    return sorted(models)


# ============================================================================
# Device Management
# ============================================================================

def get_device(device_choice: str = "auto") -> str:
    """
    Determine the appropriate device based on choice.

    Args:
        device_choice: One of "auto", "cuda", or "cpu"

    Returns:
        Device string
    """
    if device_choice == "auto":
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"
    elif device_choice == "cuda":
        if torch.cuda.is_available():
            return "cuda"
        else:
            logger.warning("CUDA requested but not available, falling back to CPU")
            return "cpu"
    else:
        return "cpu"


def get_device_info() -> Dict[str, Any]:
    """
    Get information about available devices.

    Returns:
        Dictionary with device information
    """
    info = {
        "cpu": True,
        "cuda": torch.cuda.is_available(),
        "mps": hasattr(torch.backends, 'mps') and torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False,
    }

    if info["cuda"]:
        info["cuda_device_name"] = torch.cuda.get_device_name(0)
        info["cuda_device_count"] = torch.cuda.device_count()
        info["cuda_memory_total"] = torch.cuda.get_device_properties(0).total_memory

    return info


# ============================================================================
# Frame Processing
# ============================================================================

def preprocess_frames(
    frames: torch.Tensor,
    target_size: Tuple[int, int] = (216, 216),
    frame_count: int = 30,
    normalize: bool = True,
) -> torch.Tensor:
    """
    Preprocess video frames for the Visual Chronometer model.

    Handles various input formats and normalizes frames appropriately.
    The Visual Chronometer model expects:
    - Shape: (B, C, T, H, W) where C=3, T=30, H=W=216
    - Normalization: [-1, 1] range (using x / 127.5 - 1.0)

    Args:
        frames: Input tensor in various formats
        target_size: Target spatial size (H, W), default (216, 216)
        frame_count: Number of frames to sample/pad to, default 30
        normalize: Whether to normalize to [-1, 1]

    Returns:
        Preprocessed tensor of shape (B, C, T, H, W) in [-1, 1] range
    """
    original_shape = frames.shape

    # Single frame: (H, W, C) -> (1, H, W, C)
    if frames.dim() == 3:
        frames = frames.unsqueeze(0)

    # (T, H, W, C) -> (1, T, H, W, C)
    if frames.dim() == 4:
        frames = frames.unsqueeze(0)

    if frames.dim() != 5:
        raise ValueError(f"Unexpected frame dimensions: {original_shape}")

    B, D1, D2, D3, D4 = frames.shape

    # Detect format
    if D1 in [1, 3, 4]:  # Likely (B, C, T, H, W)
        if D1 == 3 or D1 == 4:
            C, T, H, W = D1, D2, D3, D4
        else:
            frames = frames.squeeze(1).unsqueeze(1)
            B, C, T, H, W = frames.shape
    else:  # Likely (B, T, H, W, C)
        frames = frames.permute(0, 4, 1, 2, 3)
        B, C, T, H, W = frames.shape

    # Sample or pad frames
    if T > frame_count:
        indices = torch.linspace(0, T - 1, frame_count).long()
        indices = indices.to(frames.device)
        frames = frames[:, :, indices]
    elif T < frame_count:
        if T > 0:
            last_frame = frames[:, :, -1:].expand(-1, -1, frame_count - T, -1, -1)
            frames = torch.cat([frames, last_frame], dim=2)
        else:
            frames = torch.zeros(B, C, frame_count, H, W, device=frames.device, dtype=frames.dtype)

    T = frame_count

    # Resize frames
    frames = frames.reshape(B * C * T, H, W)
    frames = F.interpolate(
        frames.unsqueeze(1) if C == 1 else frames.reshape(B * T, C, H, W),
        size=target_size,
        mode='bilinear',
        align_corners=False
    )

    if C == 1:
        frames = frames.squeeze(1).reshape(B, C, T, target_size[0], target_size[1])
    else:
        frames = frames.reshape(B, C, T, target_size[0], target_size[1])

    # Normalize to [-1, 1] range
    if normalize:
        if frames.dtype == torch.uint8:
            frames = frames.float() / 127.5 - 1.0
        elif frames.max() <= 1.5 and frames.min() >= -0.5:
            frames = frames * 2.0 - 1.0
        elif frames.max() > 1.5:
            frames = frames / 127.5 - 1.0

    return frames


# ============================================================================
# Memory Management
# ============================================================================

def clear_gpu_memory():
    """Clear GPU memory cache."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        logger.debug("GPU memory cache cleared")


def get_memory_usage() -> Dict[str, float]:
    """
    Get current memory usage statistics.

    Returns:
        Dictionary with memory stats in GB
    """
    stats = {
        "cpu_percent": 0.0,
        "gpu_allocated_gb": 0.0,
        "gpu_reserved_gb": 0.0,
    }

    try:
        import psutil
        stats["cpu_percent"] = psutil.virtual_memory().percent / 100.0
    except ImportError:
        pass

    if torch.cuda.is_available():
        stats["gpu_allocated_gb"] = torch.cuda.memory_allocated() / 1024**3
        stats["gpu_reserved_gb"] = torch.cuda.memory_reserved() / 1024**3

    return stats


# Exports
__all__ = [
    "get_model_directory",
    "ensure_model_directory",
    "list_available_models",
    "get_device",
    "get_device_info",
    "preprocess_frames",
    "clear_gpu_memory",
    "get_memory_usage",
]
