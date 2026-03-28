"""
PhyFPS Detector Node
====================

This module provides the ComfyUI node for detecting Physical FPS (PhyFPS)
from video frames using the Visual Chronometer model.
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, Any, List
import logging

logger = logging.getLogger(__name__)

# Try ComfyUI imports
try:
    import folder_paths
    COMFYUI_AVAILABLE = True
except ImportError:
    COMFYUI_AVAILABLE = False


class PhyFPSDetector:
    """
    ComfyUI Node: Detect Physical FPS from Video Frames

    This node takes a batch of images representing video frames and uses
    the Visual Chronometer model to predict the Physical FPS (PhyFPS) -
    the true temporal scale implied by the visual motion dynamics.

    The model uses:
    - 30 frames per clip (fixed)
    - 216x216 resolution (fixed)
    - Sliding window with configurable stride

    Inputs:
        - model: Model info from PulseOfMotionModelLoader
        - images: Batch of images (B, H, W, C)
        - stride: Sliding window stride (default: 4)

    Outputs:
        - phyfps: Predicted Physical FPS value (float)
        - info: Detailed information string
    """

    # Node metadata - simplified outputs
    RETURN_TYPES = ("FLOAT", "STRING")
    RETURN_NAMES = ("phyfps", "info")
    FUNCTION = "detect_phyfps"
    CATEGORY = "PulseOfMotion"
    DESCRIPTION = "Detect Physical FPS from video frames"
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        """Define input types for this node."""
        return {
            "required": {
                "model": (
                    "PULSE_OF_MOTION_MODEL",
                    {
                        "tooltip": "Model info from Pulse-of-Motion Model Loader node"
                    }
                ),
                "images": (
                    "IMAGE",
                    {
                        "tooltip": "Batch of images representing video frames (B, H, W, C)"
                    }
                ),
                "stride": (
                    "INT",
                    {
                        "default": 4,
                        "min": 1,
                        "step": 1,
                        "tooltip": "Sliding window stride - how many frames to shift between clips"
                    }
                ),
            },
        }

    def detect_phyfps(
        self,
        model: Dict[str, Any],
        images: torch.Tensor,
        stride: int = 4,
    ) -> Tuple[float, str]:
        """
        Detect Physical FPS from video frames.

        Args:
            model: Model info dictionary from loader
            images: Batch of images (B, H, W, C)
            stride: Sliding window stride (default: 4)

        Returns:
            Tuple of (phyfps, info_string)
        """
        try:
            # Validate inputs
            self._validate_inputs(model, images)

            # Get model and device
            visual_model = model["model"]
            device = model["device"]

            # Fixed parameters from original implementation
            clip_length = 30  # Fixed - model expects 30 frames
            resolution = 216  # Fixed - model expects 216x216

            batch_size = images.shape[0]

            # Ensure minimum frames
            if batch_size < clip_length:
                images = self._pad_frames(images, clip_length)
                batch_size = clip_length

            # Calculate number of segments
            num_segments = max(1, (batch_size - clip_length) // stride + 1)

            logger.info(f"Processing {batch_size} frames in {num_segments} segments (stride={stride})")

            # Create progress reporter
            progress = self._create_progress_reporter(num_segments)

            # Process segments
            predictions = []
            segment_info = []

            visual_model.eval()

            # Use inference mode for memory efficiency
            with torch.inference_mode():
                for i in range(num_segments):
                    # Get segment frames
                    start_idx = i * stride
                    end_idx = start_idx + clip_length

                    if end_idx > batch_size:
                        break

                    segment_frames = images[start_idx:end_idx]

                    # Preprocess frames
                    processed = self._preprocess_segment(segment_frames, device)

                    # Predict PhyFPS (model outputs log(FPS))
                    pred_log_fps = visual_model(processed)
                    pred_fps = float(torch.exp(pred_log_fps).item())

                    # Store prediction
                    predictions.append(pred_fps)
                    segment_info.append({
                        "start_frame": start_idx,
                        "end_frame": end_idx - 1,
                        "mid_frame": start_idx + clip_length // 2,
                        "phyfps": pred_fps,
                    })

                    # Clear GPU memory
                    del processed, pred_log_fps
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                    # Update progress
                    progress.update(1, f"Processing segment {i + 1}/{num_segments}")

            # Calculate average PhyFPS
            if predictions:
                avg_phyfps = float(np.mean(predictions))
            else:
                avg_phyfps = 30.0  # Default fallback

            # Create info string
            info = self._format_info(
                predictions=predictions,
                segment_info=segment_info,
                avg_phyfps=avg_phyfps,
                batch_size=batch_size,
                stride=stride,
            )

            logger.info(f"PhyFPS detection complete: {avg_phyfps:.2f} FPS")

            return (avg_phyfps, info)

        except Exception as e:
            logger.error(f"PhyFPS detection failed: {str(e)}")
            raise RuntimeError(f"PhyFPS detection failed: {str(e)}")

    def _validate_inputs(
        self,
        model: Dict[str, Any],
        images: torch.Tensor,
    ):
        """Validate all inputs."""
        if model is None or "model" not in model:
            raise ValueError(
                "Invalid model input. Please connect a Pulse-of-Motion Model Loader."
            )

        if images is None or images.numel() == 0:
            raise ValueError("No images provided. Please load video frames first.")

        if images.dim() < 3:
            raise ValueError(
                f"Invalid image dimensions: {images.shape}. "
                f"Expected at least 3 dimensions (B, H, W, C)."
            )

    def _pad_frames(self, frames: torch.Tensor, target_count: int) -> torch.Tensor:
        """Pad frames to reach target count by repeating last frame."""
        current_count = frames.shape[0]
        if current_count >= target_count:
            return frames

        last_frame = frames[-1:]
        padding = last_frame.expand(target_count - current_count, -1, -1, -1)
        return torch.cat([frames, padding], dim=0)

    def _preprocess_segment(
        self,
        frames: torch.Tensor,
        device: str,
    ) -> torch.Tensor:
        """
        Preprocess a segment of frames for the Visual Chronometer model.

        Fixed parameters:
        - 30 frames per clip
        - 216x216 resolution
        - Normalized to [-1, 1] range
        """
        # frames: [T, H, W, C] in [0, 1] range
        clip_length = 30
        resolution = 216

        # Ensure we have exactly 30 frames
        if frames.shape[0] < clip_length:
            frames = self._pad_frames(frames, clip_length)
        elif frames.shape[0] > clip_length:
            # Sample uniformly
            indices = torch.linspace(0, frames.shape[0] - 1, clip_length).long()
            frames = frames[indices]

        # Resize to 216x216
        # frames: [T, H, W, C] -> [T, C, H, W] for interpolation
        frames = frames.permute(0, 3, 1, 2)  # [T, C, H, W]
        frames = F.interpolate(
            frames,
            size=(resolution, resolution),
            mode='bilinear',
            align_corners=False
        )

        # Normalize to [-1, 1] range
        frames = frames * 2.0 - 1.0

        # Reshape to [1, C, T, H, W] for model
        frames = frames.permute(1, 0, 2, 3)  # [C, T, H, W]
        frames = frames.unsqueeze(0)  # [1, C, T, H, W]

        # Move to device
        frames = frames.to(device=device, dtype=torch.float32)

        return frames

    def _create_progress_reporter(self, total_steps: int):
        """Create a progress reporter instance."""
        try:
            from comfy.utils import ProgressBar
            pbar = ProgressBar(total_steps)

            class ComfyProgress:
                def __init__(self, pbar, total):
                    self.pbar = pbar
                    self.total = total
                    self.current = 0

                def update(self, steps: int, msg: str = ""):
                    for _ in range(steps):
                        self.pbar.update(1)
                    self.current += steps
                    if msg:
                        logger.info(msg)

            return ComfyProgress(pbar, total_steps)

        except ImportError:
            class LogProgress:
                def __init__(self, total):
                    self.total = total
                    self.current = 0

                def update(self, steps: int, msg: str = ""):
                    self.current += steps
                    if msg:
                        logger.info(f"[{self.current}/{self.total}] {msg}")

            return LogProgress(total_steps)

    def _format_info(
        self,
        predictions: List[float],
        segment_info: List[Dict],
        avg_phyfps: float,
        batch_size: int,
        stride: int,
    ) -> str:
        """Format the info string output."""
        lines = [
            "=" * 60,
            "Physical FPS Detection Results",
            "=" * 60,
            f"Total Frames:    {batch_size}",
            f"Segments:        {len(predictions)}",
            f"Stride:          {stride}",
            f"Average PhyFPS:  {avg_phyfps:.2f}",
            "",
            "-" * 60,
            "Segment Predictions:",
            "-" * 60,
            f"  {'Seg':>4}  {'Frames':>12}  {'Mid':>6}  {'PhyFPS':>8}",
            f"  {'-'*4}  {'-'*12}  {'-'*6}  {'-'*8}",
        ]

        for i, (pred, seg) in enumerate(zip(predictions, segment_info)):
            lines.append(
                f"  {i:>4}  {seg['start_frame']:>5}-{seg['end_frame']:<6}  "
                f"{seg['mid_frame']:>6}  {pred:>8.1f}"
            )

        # Statistics
        if predictions:
            preds = np.array(predictions)
            lines.extend([
                "",
                "-" * 60,
                "Statistics:",
                "-" * 60,
                f"  Mean:    {np.mean(preds):.2f} FPS",
                f"  Median:  {np.median(preds):.2f} FPS",
                f"  Std:     {np.std(preds):.2f} FPS",
                f"  Min:     {np.min(preds):.2f} FPS",
                f"  Max:     {np.max(preds):.2f} FPS",
            ])

        lines.append("=" * 60)

        return "\n".join(lines)


# Export node class
__all__ = ["PhyFPSDetector"]
