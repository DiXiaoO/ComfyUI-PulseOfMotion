"""
Pulse-of-Motion Model Loader Node
=================================

This module provides the ComfyUI node for loading the Visual Chronometer
model for Physical FPS detection.
"""

import os
import torch
from pathlib import Path
from typing import Dict, Tuple, Any, List
import logging
import time

logger = logging.getLogger(__name__)

# Try ComfyUI imports
try:
    import folder_paths
    COMFYUI_AVAILABLE = True
except ImportError:
    COMFYUI_AVAILABLE = False
    logger.warning("ComfyUI not detected, running in standalone mode")


class PulseOfMotionModelLoader:
    """
    ComfyUI Node: Load Pulse-of-Motion Visual Chronometer Model

    This node loads the Visual Chronometer model weights and prepares
    the model for inference. Models should be placed in:

        ComfyUI/models/visual_chronometer/

    The model predicts Physical Frames Per Second (PhyFPS) from video
    frame sequences, determining the true temporal scale implied by
    visual motion dynamics.

    Inputs:
        - model_name: Name of the model file (dropdown selection)
        - device: Device to load the model on (auto/cuda/cpu)

    Outputs:
        - model: Model info dictionary for use with PhyFPS Detector
    """

    # Node metadata
    RETURN_TYPES = ("PULSE_OF_MOTION_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_model"
    CATEGORY = "PulseOfMotion"
    DESCRIPTION = "Load the Visual Chronometer model for PhyFPS detection"
    OUTPUT_NODE = False

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        """
        Define the input types for this node.

        Returns:
            Dictionary specifying all input parameters
        """
        # Get available models
        models = cls._get_available_models()

        if not models:
            models = ["[No models found - download from GitHub]"]
            default_model = models[0]
        else:
            default_model = models[0]

        return {
            "required": {
                "model_name": (
                    models,
                    {
                        "default": default_model,
                        "tooltip": "Select a Visual Chronometer model from the models/visual_chronometer directory"
                    }
                ),
                "device": (
                    ["auto", "cuda", "cpu"],
                    {
                        "default": "auto",
                        "tooltip": "Select device: 'auto' chooses best available (CUDA > MPS > CPU)"
                    }
                ),
            },
        }

    @classmethod
    def _get_available_models(cls) -> List[str]:
        """
        Get list of available model files.

        Returns:
            Sorted list of model filenames
        """
        models = []

        if COMFYUI_AVAILABLE:
            try:
                # Try to get model directory from ComfyUI
                model_dir = Path(folder_paths.get_folder_paths("visual_chronometer")[0])
            except (IndexError, KeyError, AttributeError):
                # Fallback
                model_dir = Path(folder_paths.models_dir) / "visual_chronometer"
        else:
            model_dir = Path("./models/visual_chronometer")

        # Create directory if it doesn't exist
        model_dir.mkdir(parents=True, exist_ok=True)

        # Find model files
        extensions = ['.pt', '.pth', '.safetensors', '.bin', '.ckpt']
        for ext in extensions:
            models.extend([f.name for f in model_dir.glob(f"*{ext}")])

        return sorted(models)

    @classmethod
    def _get_device(cls, device_choice: str) -> str:
        """Determine the appropriate device."""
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
                logger.warning("CUDA requested but not available, using CPU")
                return "cpu"
        else:
            return "cpu"

    def load_model(
        self,
        model_name: str,
        device: str,
    ) -> Tuple[Dict[str, Any]]:
        """
        Load the Visual Chronometer model.

        Args:
            model_name: Name of the model file
            device: Device to load on (auto/cuda/cpu)

        Returns:
            Tuple containing model info dictionary
        """
        try:
            # Validate model selection
            if "No models found" in model_name:
                raise ValueError(
                    "No models found!\n\n"
                    "Please download a model from:\n"
                    "https://github.com/taco-group/Pulse-of-Motion/releases\n\n"
                    "And place it in:\n"
                    "ComfyUI/models/visual_chronometer/"
                )

            # Determine device
            target_device = self._get_device(device)
            logger.info(f"Loading model on device: {target_device}")

            # Get model path
            if COMFYUI_AVAILABLE:
                try:
                    model_dir = Path(folder_paths.get_folder_paths("visual_chronometer")[0])
                except (IndexError, KeyError):
                    model_dir = Path(folder_paths.models_dir) / "visual_chronometer"
            else:
                model_dir = Path("./models/visual_chronometer")

            model_path = model_dir / model_name

            if not model_path.exists():
                raise FileNotFoundError(
                    f"Model file not found: {model_path}\n"
                    f"Please ensure the model is in: {model_dir}"
                )

            # Import model utilities
            from .model import create_visual_chronometer

            # Load fresh model
            model = self._load_model_weights(
                model_path=model_path,
                device=target_device,
            )

            # Get model info
            num_params = sum(p.numel() for p in model.parameters())
            logger.info(f"Model loaded: {model_name} ({num_params:,} parameters)")

            # Create output dictionary - minimal info for caching
            model_info = {
                "model": model,
                "device": target_device,
                "model_path": str(model_path),
                "model_name": model_name,
                "num_parameters": num_params,
                "loaded_at": time.time(),
            }

            return (model_info,)

        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            raise RuntimeError(f"Failed to load Pulse-of-Motion model:\n{str(e)}")

    def _load_model_weights(
        self,
        model_path: Path,
        device: str,
    ) -> torch.nn.Module:
        """Load model weights from file."""
        from .model import create_visual_chronometer

        # Create model - Visual Chronometer uses fixed config
        model = create_visual_chronometer(
            model_type="vc_common",
            frame_count=30,
        )

        # Load weights
        logger.info(f"Loading weights from: {model_path}")

        if model_path.suffix == '.safetensors':
            try:
                from safetensors.torch import load_file
                state_dict = load_file(str(model_path))
            except ImportError:
                raise ImportError(
                    "safetensors library required for .safetensors files\n"
                    "Install with: pip install safetensors"
                )
        else:
            # .ckpt files from PyTorch Lightning may contain OmegaConf
            state_dict = torch.load(
                model_path,
                map_location='cpu',
                weights_only=False,
            )

        # Handle checkpoint formats
        if 'state_dict' in state_dict:
            state_dict = state_dict['state_dict']
        elif 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']
        elif 'model' in state_dict:
            state_dict = state_dict['model']

        # Remap keys: vae.encoder.* -> encoder.*, vae.quant_conv.* -> quant_conv.*
        remapped_state_dict = {}
        for key, value in state_dict.items():
            new_key = key
            if key.startswith('vae.encoder.'):
                new_key = key.replace('vae.encoder.', 'encoder.')
            elif key.startswith('vae.quant_conv.'):
                new_key = key.replace('vae.quant_conv.', 'quant_conv.')
            elif key.startswith('vae.'):
                continue
            remapped_state_dict[new_key] = value

        # Load state dict
        missing, unexpected = model.load_state_dict(remapped_state_dict, strict=False)

        if missing:
            logger.warning(f"Missing keys ({len(missing)}): {missing[:3]}...")
        if unexpected:
            logger.warning(f"Unexpected keys ({len(unexpected)}): {unexpected[:3]}...")

        # Move to device (float32 only - model trained in float32)
        model = model.to(device=device, dtype=torch.float32)
        model.eval()

        # Log memory usage
        if torch.cuda.is_available() and device == "cuda":
            mem_allocated = torch.cuda.memory_allocated() / 1024**3
            logger.info(f"Model loaded on {device}. GPU memory: {mem_allocated:.2f}GB")

        return model


# Export node class
__all__ = ["PulseOfMotionModelLoader"]
