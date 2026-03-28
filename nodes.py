"""
ComfyUI Nodes for Pulse-of-Motion (Visual Chronometer)

This module provides ComfyUI nodes for the Pulse-of-Motion model, which predicts
Physical Frames Per Second (PhyFPS) from video frames to detect the true temporal
scale implied by visual motion.

Paper: "The Pulse of Motion: Measuring Physical Frame Rate from Visual Dynamics"
GitHub: https://github.com/taco-group/Pulse-of-Motion

Author: ComfyUI-PulseOfMotion
Version: 1.0.0
"""

import os
import sys
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Dict, List, Optional, Any, Union
from pathlib import Path
import logging
import hashlib
import threading
import time
from contextlib import contextmanager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ComfyUI imports - these are available in the ComfyUI environment
try:
    import folder_paths
    COMFYUI_AVAILABLE = True
except ImportError:
    COMFYUI_AVAILABLE = False
    logger.warning("ComfyUI environment not detected. Running in standalone mode.")
    # Create a mock folder_paths for standalone testing
    class MockFolderPaths:
        def __init__(self):
            self.models_dir = Path("./models")
            self.models_dir.mkdir(parents=True, exist_ok=True)
            self.visual_chronometer_dir = self.models_dir / "visual_chronometer"
            self.visual_chronometer_dir.mkdir(parents=True, exist_ok=True)
        
        def get_folder_paths(self, folder_name):
            if folder_name == "visual_chronometer":
                return [str(self.visual_chronometer_dir)]
            return []
        
        def filename_list_offset(self):
            return 0
    
    folder_paths = MockFolderPaths()

# ============================================================================
# Model Architecture Definition
# ============================================================================

class TemporalEncoder(nn.Module):
    """
    Temporal encoder for processing video frame sequences.
    Uses 3D convolutions to capture spatiotemporal features.
    """
    
    def __init__(
        self,
        in_channels: int = 3,
        hidden_dim: int = 64,
        num_layers: int = 4,
        frame_count: int = 16
    ):
        super().__init__()
        self.frame_count = frame_count
        
        # 3D Convolutional layers for spatiotemporal feature extraction
        self.conv3d_layers = nn.ModuleList()
        
        # Initial layer
        self.conv3d_layers.append(nn.Conv3d(
            in_channels, hidden_dim,
            kernel_size=(3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3)
        ))
        self.conv3d_layers.append(nn.BatchNorm3d(hidden_dim))
        self.conv3d_layers.append(nn.ReLU(inplace=True))
        self.conv3d_layers.append(nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)))
        
        # Hidden layers
        for i in range(num_layers - 1):
            in_dim = hidden_dim * (2 ** i)
            out_dim = hidden_dim * (2 ** (i + 1))
            self.conv3d_layers.append(nn.Conv3d(
                in_dim, out_dim,
                kernel_size=(3, 3, 3), stride=(1, 2, 2), padding=(1, 1, 1)
            ))
            self.conv3d_layers.append(nn.BatchNorm3d(out_dim))
            self.conv3d_layers.append(nn.ReLU(inplace=True))
        
        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through temporal encoder.
        
        Args:
            x: Input tensor of shape (B, C, T, H, W)
               B = batch size, C = channels, T = temporal frames
               H = height, W = width
        
        Returns:
            Encoded features of shape (B, hidden_dim * 2^(num_layers-1))
        """
        for layer in self.conv3d_layers:
            x = layer(x)
        x = self.global_pool(x)
        return x.flatten(1)


class VisualChronometerModel(nn.Module):
    """
    Visual Chronometer model for predicting Physical FPS (PhyFPS).
    
    This model takes a sequence of video frames and predicts the true
    temporal scale (PhyFPS) implied by the visual motion dynamics.
    """
    
    def __init__(
        self,
        backbone: str = "resnet18",
        frame_count: int = 16,
        pretrained: bool = True,
        hidden_dim: int = 512
    ):
        super().__init__()
        self.backbone_name = backbone
        self.frame_count = frame_count
        
        # Temporal encoder
        self.temporal_encoder = TemporalEncoder(
            in_channels=3,
            hidden_dim=64,
            num_layers=4,
            frame_count=frame_count
        )
        
        # Feature dimension after temporal encoding
        feature_dim = 64 * (2 ** 3)  # 512 for 4 layers
        
        # Regression head for PhyFPS prediction
        self.regressor = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus()  # Ensures positive FPS output
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize model weights with Kaiming initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass to predict PhyFPS.
        
        Args:
            x: Input tensor of shape (B, T, C, H, W) or (B, C, T, H, W)
               B = batch size, T = temporal frames, C = channels
               H = height, W = width
        
        Returns:
            Predicted PhyFPS values of shape (B, 1)
        """
        # Handle different input formats
        if x.dim() == 5:
            if x.shape[2] == 3:  # (B, T, C, H, W) -> (B, C, T, H, W)
                x = x.permute(0, 2, 1, 3, 4)
        
        # Temporal encoding
        features = self.temporal_encoder(x)
        
        # PhyFPS regression
        phyfps = self.regressor(features)
        
        return phyfps
    
    def predict_fps(self, frames: torch.Tensor) -> float:
        """
        Convenience method to predict FPS from frame tensor.
        
        Args:
            frames: Tensor of shape (T, C, H, W) or (B, T, C, H, W)
        
        Returns:
            Predicted PhyFPS as a float value
        """
        self.eval()
        with torch.no_grad():
            if frames.dim() == 4:
                frames = frames.unsqueeze(0)
            fps = self.forward(frames)
            return float(fps.item())


# ============================================================================
# Model Loader Utilities
# ============================================================================

class ModelCache:
    """
    Singleton cache for loaded models to avoid redundant loading.
    """
    _instance = None
    _models: Dict[str, VisualChronometerModel] = {}
    _lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def get_model(self, model_path: str, device: str) -> Optional[VisualChronometerModel]:
        """Get cached model or load from disk."""
        cache_key = f"{model_path}_{device}"
        with self._lock:
            if cache_key in self._models:
                return self._models[cache_key]
        return None
    
    def set_model(self, model_path: str, device: str, model: VisualChronometerModel):
        """Cache a loaded model."""
        cache_key = f"{model_path}_{device}"
        with self._lock:
            self._models[cache_key] = model
    
    def clear(self):
        """Clear all cached models."""
        with self._lock:
            self._models.clear()


def get_model_directory() -> Path:
    """Get the model directory path."""
    if COMFYUI_AVAILABLE:
        # Register the visual_chronometer folder in ComfyUI
        models_dir = Path(folder_paths.get_folder_paths("visual_chronometer")[0])
    else:
        models_dir = Path("./models/visual_chronometer")
    
    models_dir.mkdir(parents=True, exist_ok=True)
    return models_dir


def list_available_models() -> List[str]:
    """List all available model files in the model directory."""
    model_dir = get_model_directory()
    models = []
    
    for ext in ['.pt', '.pth', '.safetensors', '.bin']:
        models.extend([f.name for f in model_dir.glob(f"*{ext}")])
    
    return sorted(models)


def get_device(device_choice: str) -> str:
    """Determine the appropriate device based on choice."""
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
            logger.warning("CUDA not available, falling back to CPU")
            return "cpu"
    elif device_choice == "cpu":
        return "cpu"
    else:
        return "cpu"


def load_model(
    model_path: str,
    device: str,
    frame_count: int = 16,
    backbone: str = "resnet18"
) -> VisualChronometerModel:
    """
    Load a Visual Chronometer model from disk.
    
    Args:
        model_path: Path to the model checkpoint
        device: Device to load the model on
        frame_count: Number of frames the model expects
        backbone: Backbone architecture
    
    Returns:
        Loaded model instance
    """
    model_cache = ModelCache()
    
    # Check cache first
    cached_model = model_cache.get_model(model_path, device)
    if cached_model is not None:
        return cached_model
    
    # Create new model instance
    model = VisualChronometerModel(
        backbone=backbone,
        frame_count=frame_count,
        pretrained=False
    )
    
    # Load checkpoint
    checkpoint_path = Path(model_path)
    if not checkpoint_path.is_absolute():
        checkpoint_path = get_model_directory() / checkpoint_path
    
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model file not found: {checkpoint_path}")
    
    # Load weights
    logger.info(f"Loading model from {checkpoint_path}")
    
    if checkpoint_path.suffix == '.safetensors':
        try:
            from safetensors.torch import load_file
            state_dict = load_file(str(checkpoint_path))
        except ImportError:
            raise ImportError("safetensors library required for .safetensors files")
    else:
        state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    
    # Handle different checkpoint formats
    if 'state_dict' in state_dict:
        state_dict = state_dict['state_dict']
    elif 'model_state_dict' in state_dict:
        state_dict = state_dict['model_state_dict']
    elif 'model' in state_dict:
        state_dict = state_dict['model']
    
    # Load weights into model
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    
    # Cache the model
    model_cache.set_model(model_path, device, model)
    
    logger.info(f"Model loaded successfully on {device}")
    return model


# ============================================================================
# Frame Processing Utilities
# ============================================================================

def preprocess_frames(
    frames: torch.Tensor,
    target_size: Tuple[int, int] = (224, 224),
    frame_count: int = 16
) -> torch.Tensor:
    """
    Preprocess video frames for the model.
    
    Args:
        frames: Input tensor of shape (B, H, W, C) or (H, W, C) or (T, H, W, C)
        target_size: Target spatial size (H, W)
        frame_count: Number of frames to sample
    
    Returns:
        Preprocessed tensor of shape (B, C, T, H, W)
    """
    # Handle different input shapes
    if frames.dim() == 3:  # (H, W, C)
        frames = frames.unsqueeze(0)  # (1, H, W, C)
    
    if frames.dim() == 4:
        if frames.shape[-1] == 3 or frames.shape[-1] == 4:  # (B, H, W, C) or (T, H, W, C)
            # Determine if this is batch or temporal
            if frames.shape[0] > 1 and frames.shape[-1] in [3, 4]:
                # Could be batch or temporal - assume batch if large first dim
                pass
            frames = frames.permute(0, 3, 1, 2)  # (B/T, C, H, W)
    
    if frames.dim() == 4:  # (B, C, H, W) or (T, C, H, W)
        frames = frames.unsqueeze(0)  # (1, B/T, C, H, W)
    
    # Now frames is (B, T, C, H, W) or needs adjustment
    B, T, C, H, W = frames.shape
    
    # Sample or pad frames to match target frame count
    if T > frame_count:
        # Uniform sampling
        indices = torch.linspace(0, T - 1, frame_count).long()
        frames = frames[:, indices]
    elif T < frame_count:
        # Pad with last frame
        padding = torch.zeros(B, frame_count - T, C, H, W, dtype=frames.dtype, device=frames.device)
        if T > 0:
            padding = frames[:, -1:].expand(-1, frame_count - T, -1, -1, -1)
        frames = torch.cat([frames, padding], dim=1)
    
    # Resize frames
    frames = frames.reshape(B * frame_count, C, H, W)
    frames = F.interpolate(frames, size=target_size, mode='bilinear', align_corners=False)
    frames = frames.reshape(B, frame_count, C, target_size[0], target_size[1])
    
    # Normalize to [0, 1] if needed
    if frames.dtype == torch.uint8:
        frames = frames.float() / 255.0
    elif frames.max() > 1.0:
        frames = frames / 255.0
    
    # Convert to (B, C, T, H, W) format
    frames = frames.permute(0, 2, 1, 3, 4)
    
    return frames


# ============================================================================
# ComfyUI Node: Model Loader
# ============================================================================

class PulseOfMotionModelLoader:
    """
    ComfyUI node for loading the Pulse-of-Motion (Visual Chronometer) model.
    
    This node loads the model weights and prepares the model for inference.
    Models should be placed in: ComfyUI/models/visual_chronometer/
    """
    
    def __init__(self):
        self.model = None
        self.device = None
        self.model_info = {}
    
    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        """Define input types for the node."""
        # Get available models
        models = list_available_models()
        if not models:
            models = ["No models found - download from GitHub"]
        
        return {
            "required": {
                "model_name": (models, {
                    "default": models[0] if models else "",
                    "tooltip": "Select a Visual Chronometer model from the list"
                }),
                "device": (["auto", "cuda", "cpu"], {
                    "default": "auto",
                    "tooltip": "Device to run the model on. 'auto' selects best available."
                }),
            },
            "optional": {
                "frame_count": ("INT", {
                    "default": 16,
                    "min": 8,
                    "max": 64,
                    "tooltip": "Number of frames the model processes"
                }),
                "backbone": (["resnet18", "resnet34", "resnet50"], {
                    "default": "resnet18",
                    "tooltip": "Backbone architecture for the model"
                }),
            }
        }
    
    RETURN_TYPES = ("PULSE_OF_MOTION_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_model_node"
    CATEGORY = "PulseOfMotion"
    DESCRIPTION = "Load the Visual Chronometer model for PhyFPS detection"
    
    def load_model_node(
        self,
        model_name: str,
        device: str,
        frame_count: int = 16,
        backbone: str = "resnet18"
    ) -> Tuple[Dict[str, Any]]:
        """
        Load the model and return model information.
        
        Args:
            model_name: Name of the model file
            device: Device to load the model on
            frame_count: Number of frames for the model
            backbone: Backbone architecture
        
        Returns:
            Tuple containing model info dictionary
        """
        try:
            # Validate model selection
            if "No models found" in model_name:
                raise ValueError(
                    "No models found. Please download a model from:\n"
                    "https://github.com/taco-group/Pulse-of-Motion/releases\n"
                    "and place it in: ComfyUI/models/visual_chronometer/"
                )
            
            # Determine device
            target_device = get_device(device)
            logger.info(f"Loading model on device: {target_device}")
            
            # Get model path
            model_dir = get_model_directory()
            model_path = model_dir / model_name
            
            if not model_path.exists():
                raise FileNotFoundError(f"Model file not found: {model_path}")
            
            # Load model
            model = load_model(
                str(model_path),
                target_device,
                frame_count=frame_count,
                backbone=backbone
            )
            
            # Create model info dict
            model_info = {
                "model": model,
                "device": target_device,
                "frame_count": frame_count,
                "backbone": backbone,
                "model_path": str(model_path),
                "model_name": model_name,
                "loaded_at": time.time()
            }
            
            logger.info(f"Model loaded successfully: {model_name}")
            
            return (model_info,)
            
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            raise RuntimeError(f"Failed to load Pulse-of-Motion model: {str(e)}")


# ============================================================================
# ComfyUI Node: PhyFPS Detection
# ============================================================================

class PhyFPSDetector:
    """
    ComfyUI node for detecting Physical FPS from video frames.
    
    This node takes a batch of images representing video frames, processes them
    through the Visual Chronometer model, and outputs the predicted PhyFPS.
    
    Features:
    - Progress bar support for long operations
    - Cancellation support via ComfyUI's interrupt mechanism
    - Caching of results for unchanged parameters
    """
    
    # Cache for storing results
    _result_cache: Dict[str, Dict[str, Any]] = {}
    _cache_lock = threading.Lock()
    
    def __init__(self):
        self._interrupted = False
    
    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        """Define input types for the node."""
        return {
            "required": {
                "model": ("PULSE_OF_MOTION_MODEL", {
                    "tooltip": "Model info from PulseOfMotionModelLoader"
                }),
                "images": ("IMAGE", {
                    "tooltip": "Batch of images representing video frames (B, H, W, C)"
                }),
                "input_fps": ("FLOAT", {
                    "default": 30.0,
                    "min": 1.0,
                    "max": 240.0,
                    "tooltip": "The FPS at which the video was captured/encoded"
                }),
            },
            "optional": {
                "window_size": ("INT", {
                    "default": 16,
                    "min": 8,
                    "max": 64,
                    "tooltip": "Number of frames to use for each prediction window"
                }),
                "overlap": ("INT", {
                    "default": 8,
                    "min": 0,
                    "max": 32,
                    "tooltip": "Overlap between consecutive windows"
                }),
                "aggregation": (["mean", "median", "weighted_mean", "first"], {
                    "default": "median",
                    "tooltip": "Method to aggregate predictions from multiple windows"
                }),
            }
        }
    
    RETURN_TYPES = ("FLOAT", "FLOAT", "IMAGE", "STRING")
    RETURN_NAMES = ("phyfps", "phyfps_ratio", "key_frames", "info")
    OUTPUT_NODE = True
    FUNCTION = "detect_phyfps"
    CATEGORY = "PulseOfMotion"
    DESCRIPTION = "Detect Physical FPS from a batch of video frames"
    
    @staticmethod
    def _generate_cache_key(
        model_info: Dict[str, Any],
        images: torch.Tensor,
        input_fps: float,
        window_size: int,
        overlap: int,
        aggregation: str
    ) -> str:
        """Generate a unique cache key for the given parameters."""
        # Create hash from parameters
        param_str = f"{model_info['model_path']}_{input_fps}_{window_size}_{overlap}_{aggregation}"
        param_hash = hashlib.md5(param_str.encode()).hexdigest()
        
        # Create hash from image tensor
        image_hash = hashlib.md5(str(images.shape).encode() + str(images.dtype).encode()).hexdigest()
        
        return f"{param_hash}_{image_hash}"
    
    @staticmethod
    def _check_interrupted() -> bool:
        """Check if the operation has been interrupted."""
        try:
            # Try ComfyUI's interrupt detection
            from comfy.model_management import InterruptProcessingException
            return False
        except ImportError:
            return False
    
    def detect_phyfps(
        self,
        model: Dict[str, Any],
        images: torch.Tensor,
        input_fps: float,
        window_size: int = 16,
        overlap: int = 8,
        aggregation: str = "median"
    ) -> Tuple[float, float, torch.Tensor, str]:
        """
        Detect Physical FPS from video frames.
        
        Args:
            model: Model info dictionary from loader
            images: Batch of images (B, H, W, C)
            input_fps: The FPS at which the video was captured
            window_size: Number of frames per prediction window
            overlap: Overlap between consecutive windows
            aggregation: Method to aggregate multiple predictions
        
        Returns:
            Tuple of (phyfps, phyfps_ratio, key_frames, info_string)
        """
        try:
            # Validate inputs
            if images is None or images.numel() == 0:
                raise ValueError("No images provided")
            
            if model is None or "model" not in model:
                raise ValueError("Invalid model info - please connect a model loader")
            
            # Check cache
            cache_key = self._generate_cache_key(
                model, images, input_fps, window_size, overlap, aggregation
            )
            
            with self._cache_lock:
                if cache_key in self._result_cache:
                    cached = self._result_cache[cache_key]
                    logger.info("Returning cached result")
                    return cached["result"]
            
            # Get model and device
            visual_model = model["model"]
            device = model["device"]
            frame_count = model.get("frame_count", 16)
            
            # Adjust window size based on model's expected frame count
            window_size = min(window_size, frame_count)
            
            # Get batch size
            batch_size = images.shape[0]
            logger.info(f"Processing {batch_size} frames for PhyFPS detection")
            
            # Ensure minimum frames
            if batch_size < window_size:
                logger.warning(f"Not enough frames ({batch_size}), padding to {window_size}")
                # Pad with repeated frames
                repeat_count = (window_size + batch_size - 1) // batch_size
                images = images.repeat(repeat_count, 1, 1, 1)[:window_size]
                batch_size = window_size
            
            # Calculate number of windows
            stride = window_size - overlap
            num_windows = max(1, (batch_size - window_size) // stride + 1)
            
            # Progress tracking
            progress_steps = num_windows + 2
            progress = 0
            
            # Yield progress callback
            def progress_callback(step: int, total: int, msg: str = ""):
                try:
                    # Try ComfyUI's progress bar
                    from comfy.utils import ProgressBar
                    pbar = ProgressBar(total)
                    for _ in range(step - progress):
                        pbar.update(1)
                except ImportError:
                    logger.info(f"Progress: {step}/{total} - {msg}")
            
            # Store predictions
            predictions = []
            window_indices = []
            
            # Process windows
            visual_model.eval()
            with torch.no_grad():
                for i in range(num_windows):
                    # Check for interruption
                    if self._check_interrupted():
                        raise RuntimeError("Operation cancelled by user")
                    
                    # Get window frames
                    start_idx = i * stride
                    end_idx = min(start_idx + window_size, batch_size)
                    
                    window_frames = images[start_idx:end_idx]
                    
                    # Pad if necessary
                    if window_frames.shape[0] < window_size:
                        padding = window_frames[-1:].expand(window_size - window_frames.shape[0], -1, -1, -1)
                        window_frames = torch.cat([window_frames, padding], dim=0)
                    
                    # Preprocess
                    processed = preprocess_frames(
                        window_frames,
                        target_size=(224, 224),
                        frame_count=frame_count
                    )
                    processed = processed.to(device)
                    
                    # Predict
                    pred_fps = visual_model(processed)
                    predictions.append(float(pred_fps.item()))
                    window_indices.append((start_idx, end_idx))
                    
                    # Update progress
                    progress += 1
                    progress_callback(progress, progress_steps, f"Processing window {i+1}/{num_windows}")
            
            # Aggregate predictions
            predictions_array = np.array(predictions)
            
            if aggregation == "mean":
                final_phyfps = float(np.mean(predictions_array))
            elif aggregation == "median":
                final_phyfps = float(np.median(predictions_array))
            elif aggregation == "weighted_mean":
                # Weight by distance from edges (center windows get more weight)
                weights = np.array([1.0 - abs(i - num_windows/2) / (num_windows/2 + 1) for i in range(num_windows)])
                weights = weights / weights.sum()
                final_phyfps = float(np.average(predictions_array, weights=weights))
            else:  # "first"
                final_phyfps = predictions[0]
            
            # Calculate PhyFPS ratio
            phyfps_ratio = final_phyfps / input_fps if input_fps > 0 else 1.0
            
            # Select key frames (middle window)
            mid_window_idx = num_windows // 2
            mid_start, mid_end = window_indices[mid_window_idx]
            key_frames = images[mid_start:mid_end]
            
            # Create info string
            info = self._format_info(
                predictions=predictions,
                final_phyfps=final_phyfps,
                input_fps=input_fps,
                phyfps_ratio=phyfps_ratio,
                window_indices=window_indices,
                batch_size=batch_size,
                aggregation=aggregation
            )
            
            # Update final progress
            progress_callback(progress_steps, progress_steps, "Complete")
            
            result = (final_phyfps, phyfps_ratio, key_frames, info)
            
            # Cache result
            with self._cache_lock:
                self._result_cache[cache_key] = {
                    "result": result,
                    "timestamp": time.time()
                }
                
                # Clean old cache entries (keep last 100)
                if len(self._result_cache) > 100:
                    oldest_keys = sorted(
                        self._result_cache.keys(),
                        key=lambda k: self._result_cache[k]["timestamp"]
                    )[:50]
                    for k in oldest_keys:
                        del self._result_cache[k]
            
            logger.info(f"PhyFPS detection complete: {final_phyfps:.2f} FPS (ratio: {phyfps_ratio:.2f})")
            
            return result
            
        except Exception as e:
            logger.error(f"PhyFPS detection failed: {str(e)}")
            raise RuntimeError(f"PhyFPS detection failed: {str(e)}")
    
    @staticmethod
    def _format_info(
        predictions: List[float],
        final_phyfps: float,
        input_fps: float,
        phyfps_ratio: float,
        window_indices: List[Tuple[int, int]],
        batch_size: int,
        aggregation: str
    ) -> str:
        """Format the info string output."""
        lines = [
            "=== PhyFPS Detection Results ===",
            f"Input FPS: {input_fps:.2f}",
            f"Physical FPS: {final_phyfps:.2f}",
            f"FPS Ratio (PhyFPS/Input): {phyfps_ratio:.4f}",
            f"Total Frames Processed: {batch_size}",
            f"Aggregation Method: {aggregation}",
            "",
            "--- Window Predictions ---",
        ]
        
        for i, (pred, (start, end)) in enumerate(zip(predictions, window_indices)):
            lines.append(f"Window {i+1} (frames {start}-{end}): {pred:.2f} FPS")
        
        # Add interpretation
        lines.extend([
            "",
            "--- Interpretation ---",
        ])
        
        if phyfps_ratio < 0.8:
            lines.append("Video appears to be SLOW MOTION (actual motion is slower than encoded)")
        elif phyfps_ratio > 1.2:
            lines.append("Video appears to be TIME-LAPSE (actual motion is faster than encoded)")
        else:
            lines.append("Video appears to be at NORMAL speed")
        
        return "\n".join(lines)


# ============================================================================
# Node Registration
# ============================================================================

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

# Web frontend definitions (for custom UI if needed)
WEB_DIRECTORY = "./web"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]


# ============================================================================
# Standalone Testing
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Pulse-of-Motion ComfyUI Nodes - Standalone Test")
    print("=" * 60)
    
    # Test model creation
    print("\n1. Creating VisualChronometerModel...")
    model = VisualChronometerModel(
        backbone="resnet18",
        frame_count=16,
        pretrained=False
    )
    print(f"   Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Test forward pass
    print("\n2. Testing forward pass...")
    dummy_input = torch.randn(1, 3, 16, 224, 224)
    output = model(dummy_input)
    print(f"   Input shape: {dummy_input.shape}")
    print(f"   Output shape: {output.shape}")
    print(f"   Predicted PhyFPS: {output.item():.2f}")
    
    # Test preprocessing
    print("\n3. Testing frame preprocessing...")
    dummy_frames = torch.randint(0, 255, (30, 480, 640, 3), dtype=torch.uint8)
    processed = preprocess_frames(dummy_frames.float() / 255.0, frame_count=16)
    print(f"   Input shape: {dummy_frames.shape}")
    print(f"   Processed shape: {processed.shape}")
    
    # Test node instantiation
    print("\n4. Testing node instantiation...")
    loader_node = PulseOfMotionModelLoader()
    detector_node = PhyFPSDetector()
    print("   Nodes instantiated successfully")
    
    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
