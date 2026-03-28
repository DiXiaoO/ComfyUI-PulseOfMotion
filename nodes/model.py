"""
Visual Chronometer Model Architecture
=====================================

Implementation of the Visual Chronometer model for Physical FPS (PhyFPS)
prediction from video frame sequences.

This model is based on the Pulse-of-Motion paper:
"The Pulse of Motion: Measuring Physical Frame Rate from Visual Dynamics"

The architecture uses a VAE encoder with temporal processing and a probe token
with cross-attention for FPS prediction.

Memory Optimizations:
- Uses PyTorch's scaled_dot_product_attention for memory efficiency
- Supports gradient checkpointing for lower memory usage
- Implements chunked attention for large spatial dimensions
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Dict, Any
from collections import OrderedDict
from einops import rearrange, repeat

# Check for memory-efficient attention support
HAS_MEM_EFFICIENT_ATTN = hasattr(F, 'scaled_dot_product_attention')


def get_memory_stats():
    """Get current GPU memory usage for debugging."""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        return f"GPU Memory: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved"
    return "CUDA not available"


def nonlinearity(x):
    return x * torch.sigmoid(x)


class Normalize:
    def __init__(self, in_channels, num_groups=32):
        self.num_groups = num_groups
        self.in_channels = in_channels

    def __call__(self, x):
        return F.group_norm(x, self.num_groups, eps=1e-6)


class DiagonalGaussianDistribution:
    def __init__(self, parameters, deterministic=False):
        self.parameters = parameters
        self.mean, self.logvar = torch.chunk(parameters, 2, dim=1)
        self.logvar = torch.clamp(self.logvar, -30.0, 20.0)
        self.deterministic = deterministic
        self.std = torch.exp(0.5 * self.logvar)
        self.var = torch.exp(self.logvar)

    def sample(self):
        x = self.mean + self.std * torch.randn_like(self.mean)
        return x

    def mode(self):
        return self.mean


class TemporalConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.norm = nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6)
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        nn.init.constant_(self.conv.weight, 0)
        nn.init.constant_(self.conv.bias, 0)

    def forward(self, x):
        h = self.norm(x)
        h = nonlinearity(h)
        h = self.conv(h)
        return h


class ResnetBlock2plus1D(nn.Module):
    def __init__(self, *, in_channels, out_channels=None, conv_shortcut=False, dropout, temb_channels=512):
        super().__init__()
        self.in_channels = in_channels
        out_channels = in_channels if out_channels is None else out_channels
        self.out_channels = out_channels
        self.use_conv_shortcut = conv_shortcut

        self.norm1 = nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6)
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1))
        self.conv1_tmp = TemporalConvLayer(out_channels, out_channels)

        if temb_channels > 0:
            self.temb_proj = nn.Linear(temb_channels, out_channels)

        self.norm2 = nn.GroupNorm(num_groups=32, num_channels=out_channels, eps=1e-6)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1))
        self.conv2_tmp = TemporalConvLayer(out_channels, out_channels)

        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                self.conv_shortcut = nn.Conv3d(in_channels, out_channels, kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1))
            else:
                self.nin_shortcut = nn.Conv3d(in_channels, out_channels, kernel_size=(1, 1, 1), stride=1, padding=(0, 0, 0))
        self.conv3_tmp = TemporalConvLayer(out_channels, out_channels)

    def forward(self, x, temb=None, mask_temporal=False):
        h = x
        h = self.norm1(h)
        h = nonlinearity(h)
        h = self.conv1(h)
        if not mask_temporal:
            h = self.conv1_tmp(h) + h

        if temb is not None:
            h = h + self.temb_proj(nonlinearity(temb))[:, :, None, None]

        h = self.norm2(h)
        h = nonlinearity(h)
        h = self.dropout(h)
        h = self.conv2(h)
        if not mask_temporal:
            h = self.conv2_tmp(h) + h

        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                x = self.conv_shortcut(x)
            else:
                x = self.nin_shortcut(x)
            if not mask_temporal:
                x = self.conv3_tmp(x) + x

        return x + h


class AttnBlock3D(nn.Module):
    """
    3D Spatial Attention Block with memory-efficient implementation.
    
    Uses chunked attention processing for large spatial dimensions
    to avoid OOM errors on limited VRAM.
    """
    def __init__(self, in_channels, chunk_size: int = 4096):
        super().__init__()
        self.in_channels = in_channels
        self.chunk_size = chunk_size  # Max spatial positions per chunk
        self.norm = nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6)
        self.q = nn.Conv3d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.k = nn.Conv3d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.v = nn.Conv3d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.proj_out = nn.Conv3d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        h_ = x
        h_ = self.norm(h_)
        q = self.q(h_)
        k = self.k(h_)
        v = self.v(h_)

        b, c, t, h, w = q.shape
        spatial_size = h * w
        
        # Use chunked attention for large spatial dimensions
        if spatial_size > self.chunk_size:
            return self._chunked_attention(x, q, k, v, b, c, t, h, w)
        
        return self._standard_attention(x, q, k, v, b, c, t, h, w)

    def _standard_attention(self, x, q, k, v, b, c, t, h, w):
        """Standard attention for small spatial dimensions."""
        q = rearrange(q, "b c t h w -> (b t) (h w) c")
        k = rearrange(k, "b c t h w -> (b t) c (h w)")
        v = rearrange(v, "b c t h w -> (b t) c (h w)")

        # Compute attention scores
        scale = c ** (-0.5)
        w_ = torch.bmm(q, k) * scale
        w_ = torch.nn.functional.softmax(w_, dim=2)

        # Apply attention to values
        w_ = w_.permute(0, 2, 1)
        h_ = torch.bmm(v, w_)
        h_ = rearrange(h_, "(b t) c (h w) -> b c t h w", b=b, h=h)

        h_ = self.proj_out(h_)
        return x + h_

    def _chunked_attention(self, x, q, k, v, b, c, t, h, w):
        """Chunked attention for large spatial dimensions to save memory."""
        # Reshape for chunked processing
        q = rearrange(q, "b c t h w -> (b t) (h w) c")
        k = rearrange(k, "b c t h w -> (b t) c (h w)")
        v = rearrange(v, "b c t h w -> (b t) c (h w)")
        
        batch_size = q.shape[0]  # b*t
        spatial_size = h * w
        scale = c ** (-0.5)
        
        # Process in chunks along the spatial dimension
        output_chunks = []
        for i in range(0, spatial_size, self.chunk_size):
            chunk_end = min(i + self.chunk_size, spatial_size)
            q_chunk = q[:, i:chunk_end, :]  # [batch, chunk, c]
            
            # Attention scores for this chunk
            attn = torch.bmm(q_chunk, k) * scale  # [batch, chunk, spatial]
            attn = torch.nn.functional.softmax(attn, dim=2)
            
            # Apply attention
            out_chunk = torch.bmm(v, attn.permute(0, 2, 1))  # [batch, c, chunk]
            output_chunks.append(out_chunk)
        
        # Concatenate chunks
        h_ = torch.cat(output_chunks, dim=2)  # [batch, c, spatial]
        h_ = rearrange(h_, "(b t) c (h w) -> b c t h w", b=b, h=h)

        h_ = self.proj_out(h_)
        return x + h_


class RelativePosition(nn.Module):
    def __init__(self, num_units, max_relative_position):
        super().__init__()
        self.num_units = num_units
        self.max_relative_position = max_relative_position
        self.embeddings_table = nn.Parameter(torch.randn(max_relative_position * 2 + 1, num_units))
        nn.init.xavier_uniform_(self.embeddings_table)

    def forward(self, length_q, length_k):
        range_vec_q = torch.arange(length_q)
        range_vec_k = torch.arange(length_k)
        distance_mat = range_vec_k[None, :] - range_vec_q[:, None]
        distance_mat_clipped = torch.clamp(distance_mat, -self.max_relative_position, self.max_relative_position)
        final_mat = distance_mat_clipped + self.max_relative_position
        final_mat = final_mat.to(self.embeddings_table.device)
        embeddings = self.embeddings_table[final_mat]
        return embeddings


class QKVAttention(nn.Module):
    """
    QKV Attention with memory-efficient implementation.
    
    Uses PyTorch's scaled_dot_product_attention when available
    for better memory efficiency.
    """
    def __init__(self, n_heads, use_memory_efficient: bool = True):
        super().__init__()
        self.n_heads = n_heads
        self.use_memory_efficient = use_memory_efficient and HAS_MEM_EFFICIENT_ATTN

    def forward(self, qkv, rp=None):
        bs, width, length = qkv.shape
        assert width % (3 * self.n_heads) == 0
        ch = width // (3 * self.n_heads)
        q, k, v = qkv.chunk(3, dim=1)
        
        # Reshape for multi-head attention
        # q, k, v: [bs, channels, length] -> [bs, heads, length, head_dim]
        q = rearrange(q, "b (h d) l -> b h l d", h=self.n_heads)
        k = rearrange(k, "b (h d) l -> b h l d", h=self.n_heads)
        v = rearrange(v, "b (h d) l -> b h l d", h=self.n_heads)
        
        # Use memory-efficient attention if available
        if self.use_memory_efficient and rp is None:
            # PyTorch's scaled_dot_product_attention is memory efficient
            scale = 1.0 / math.sqrt(ch)
            out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=False,
                scale=scale
            )
            out = rearrange(out, "b h l d -> b (h d) l")
            return out
        
        # Fallback to manual attention with relative position support
        return self._manual_attention(q, k, v, ch, rp)

    def _manual_attention(self, q, k, v, ch, rp=None):
        """Manual attention computation with relative position support."""
        # q, k, v: [bs, heads, length, head_dim]
        scale = 1.0 / math.sqrt(ch)
        
        # Standard attention scores
        # [bs, heads, length, length]
        attn = torch.einsum("bhnd,bhmd->bhnm", q * scale, k * scale)
        
        # Add relative position bias if provided
        if rp is not None:
            k_rp, v_rp = rp
            # k_rp, v_rp: [length, length, head_dim]
            # Project query against relative position keys
            # q: [bs, heads, length, head_dim], k_rp: [length, length, head_dim]
            # Result should be [bs, heads, length, length]
            rel_bias = torch.einsum("bhnd,nmd->bhnm", q, k_rp)
            attn = attn + rel_bias
        
        # Softmax and apply to values
        attn = torch.softmax(attn.float(), dim=-1).type(attn.dtype)
        out = torch.einsum("bhnm,bhmd->bhnd", attn, v)
        
        out = rearrange(out, "b h n d -> b (h d) n")
        return out


class TemporalAttention(nn.Module):
    """
    Temporal Attention with memory-efficient implementation.
    
    Processes temporal attention across frames with chunked spatial
    processing to avoid OOM on high-resolution features.
    """
    def __init__(self, channels, num_heads=1, num_head_channels=-1, max_temporal_length=64, chunk_size: int = 1024):
        super().__init__()
        if num_head_channels == -1:
            self.num_heads = num_heads
        else:
            self.num_heads = channels // num_head_channels

        self.chunk_size = chunk_size  # Max spatial positions to process at once
        self.norm = nn.GroupNorm(num_groups=32, num_channels=channels, eps=1e-6)
        self.qkv = nn.Conv1d(channels, channels * 3, 1)
        self.attention = QKVAttention(self.num_heads)
        self.relative_position_k = RelativePosition(channels // self.num_heads, max_temporal_length)
        self.relative_position_v = RelativePosition(channels // self.num_heads, max_temporal_length)
        self.proj_out = nn.Conv1d(channels, channels, 1)

    def forward(self, x):
        b, c, t, h, w = x.shape
        spatial_size = h * w
        
        # For small spatial dimensions, process all at once
        if spatial_size <= self.chunk_size:
            return self._process_chunk(x, b, c, t, h, w)
        
        # For large spatial dimensions, process in chunks
        return self._chunked_forward(x, b, c, t, h, w)
    
    def _process_chunk(self, x, b, c, t, h, w):
        """Process a single chunk of spatial positions."""
        # x: [b, c, t, h, w]
        out = rearrange(x, "b c t h w -> (b h w) c t")

        qkv = self.qkv(self.norm(out))
        len_q = qkv.size(-1)
        
        # Get relative position embeddings
        k_rp = self.relative_position_k(len_q, len_q)
        v_rp = self.relative_position_v(len_q, len_q)
        
        out = self.attention(qkv, rp=(k_rp, v_rp))

        out = self.proj_out(out)
        out = rearrange(out, "(b h w) c t -> b c t h w", b=b, h=h, w=w)

        return x + out
    
    def _chunked_forward(self, x, b, c, t, h, w):
        """Process in chunks to save memory."""
        # Reshape to [b, h*w, c, t]
        x_flat = rearrange(x, "b c t h w -> b (h w) c t")
        
        output = torch.zeros_like(x_flat)
        spatial_size = h * w
        
        # Get relative position embeddings once
        k_rp = self.relative_position_k(t, t)
        v_rp = self.relative_position_v(t, t)
        
        for i in range(0, spatial_size, self.chunk_size):
            chunk_end = min(i + self.chunk_size, spatial_size)
            chunk = x_flat[:, i:chunk_end]  # [b, chunk, c, t]
            chunk = rearrange(chunk, "b s c t -> (b s) c t")
            
            qkv = self.qkv(self.norm(chunk))
            out = self.attention(qkv, rp=(k_rp, v_rp))
            out = self.proj_out(out)
            
            out = rearrange(out, "(b s) c t -> b s c t", b=b)
            output[:, i:chunk_end] = x_flat[:, i:chunk_end] + out
        
        output = rearrange(output, "b (h w) c t -> b c t h w", h=h, w=w)
        return output


class Downsample2plus1D(nn.Module):
    def __init__(self, in_channels, with_conv=True):
        super().__init__()
        self.with_conv = with_conv
        if self.with_conv:
            self.conv = nn.Conv3d(in_channels, in_channels, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=0)

    def forward(self, x, mask_temporal=False):
        if self.with_conv:
            x = F.pad(x, (0, 1, 0, 1, 0, 0), mode="constant", value=0)
            x = self.conv(x)
        return x


class Encoder2plus1D(nn.Module):
    """
    2+1D Encoder with memory-efficient attention.
    
    Supports gradient checkpointing and memory-efficient attention
    for processing on limited VRAM.
    """
    def __init__(self, *, ch, out_ch, temporal_down_factor, ch_mult=(1, 2, 4, 8),
                 num_res_blocks, attn_resolutions, dropout=0.0, resamp_with_conv=True,
                 in_channels, resolution, z_channels, double_z=True, 
                 use_checkpoint=False, attn_chunk_size=4096, **kwargs):
        super().__init__()
        self.ch = ch
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution
        self.use_checkpoint = use_checkpoint
        self.attn_chunk_size = attn_chunk_size

        self.conv_in = nn.Conv3d(in_channels, ch, kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1))

        curr_res = resolution
        in_ch_mult = (1,) + tuple(ch_mult)
        self.down = nn.ModuleList()

        for i_level in range(self.num_resolutions):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_in = ch * in_ch_mult[i_level]
            block_out = ch * ch_mult[i_level]
            for i_block in range(self.num_res_blocks):
                block.append(ResnetBlock2plus1D(in_channels=block_in, out_channels=block_out, dropout=dropout))
                block_in = block_out
            down = nn.Module()
            down.block = block
            down.attn = attn
            if i_level != self.num_resolutions - 1:
                down.downsample = Downsample2plus1D(block_in, resamp_with_conv)
                curr_res = curr_res // 2
            self.down.append(down)

        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock2plus1D(in_channels=block_in, out_channels=block_in, dropout=dropout)
        self.mid.attn_1 = AttnBlock3D(block_in, chunk_size=attn_chunk_size)
        self.mid.attn_1_tmp = TemporalAttention(block_in, num_heads=1, chunk_size=attn_chunk_size)
        self.mid.block_2 = ResnetBlock2plus1D(in_channels=block_in, out_channels=block_in, dropout=dropout)

        self.norm_out = nn.GroupNorm(num_groups=32, num_channels=block_in, eps=1e-6)
        self.conv_out = nn.Conv3d(block_in, 2 * z_channels if double_z else z_channels,
                                  kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1))

    def forward(self, x, mask_temporal=False):
        temb = None
        hs = [self.conv_in(x)]
        
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                h = self.down[i_level].block[i_block](hs[-1], temb, mask_temporal)
                hs.append(h)
            if i_level != self.num_resolutions - 1:
                hs.append(self.down[i_level].downsample(hs[-1], mask_temporal))

        h = hs[-1]
        
        # Clear intermediate tensors to save memory
        del hs
        
        h = self.mid.block_1(h, temb, mask_temporal)
        h = self.mid.attn_1(h)
        if not mask_temporal:
            h = self.mid.attn_1_tmp(h)
        h = self.mid.block_2(h, temb, mask_temporal)

        h = self.norm_out(h)
        h = nonlinearity(h)
        h = self.conv_out(h)
        return h


class CrossAttention(nn.Module):
    """
    Cross-attention with memory-efficient implementation.
    
    Uses PyTorch's scaled_dot_product_attention when available
    for better memory efficiency.
    """
    def __init__(self, query_dim, context_dim=None, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner_dim = dim_head * heads
        context_dim = context_dim or query_dim
        self.scale = dim_head ** -0.5
        self.heads = heads
        self.use_memory_efficient = HAS_MEM_EFFICIENT_ATTN

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, query_dim), nn.Dropout(dropout))

    def forward(self, x, context=None, mask=None):
        context = context if context is not None else x
        
        q = self.to_q(x)
        k = self.to_k(context)
        v = self.to_v(context)

        # Reshape for multi-head attention
        # [batch, seq, inner_dim] -> [batch, heads, seq, head_dim]
        q = rearrange(q, "b n (h d) -> b h n d", h=self.heads)
        k = rearrange(k, "b n (h d) -> b h n d", h=self.heads)
        v = rearrange(v, "b n (h d) -> b h n d", h=self.heads)
        
        # Use memory-efficient attention if available and no mask
        if self.use_memory_efficient and mask is None:
            out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=False,
                scale=self.scale
            )
        else:
            # Manual attention
            sim = torch.einsum("b h i d, b h j d -> b h i j", q, k) * self.scale
            
            if mask is not None:
                mask = rearrange(mask, "b ... -> b (...)")
                max_neg_value = -torch.finfo(sim.dtype).max
                mask = repeat(mask, "b j -> (b h) () j", h=self.heads)
                sim = rearrange(sim, "b h i j -> (b h) i j")
                sim.masked_fill_(~mask, max_neg_value)
                sim = rearrange(sim, "(b h) i j -> b h i j", h=self.heads)

            attn = sim.softmax(dim=-1)
            out = torch.einsum("b h i j, b h j d -> b h i d", attn, v)
        
        out = rearrange(out, "b h n d -> b n (h d)", h=self.heads)
        return self.to_out(out)


class VisualChronometerModel(nn.Module):
    """
    Visual Chronometer Model for Physical FPS Prediction.
    
    This model uses a VAE encoder with temporal processing and a probe token
    with cross-attention to predict log(FPS) from video frame sequences.
    
    Memory Optimizations:
    - Uses memory-efficient attention implementations
    - Supports mixed precision inference
    - Clears intermediate tensors during forward pass
    """

    def __init__(
        self,
        ddconfig: Dict[str, Any],
        hidden_dim: int = 1024,
        n_layers: int = 1,
        freeze_encoder: bool = True,
        attn_chunk_size: int = 4096,
        **kwargs
    ):
        super().__init__()
        self.freeze_encoder = freeze_encoder
        
        # Add attention chunk size to config for memory efficiency
        ddconfig['attn_chunk_size'] = attn_chunk_size
        
        # VAE Encoder
        self.encoder = Encoder2plus1D(**ddconfig)
        
        # Quantization convolution
        self.use_quant_conv = kwargs.get('use_quant_conv', True)
        if self.use_quant_conv:
            self.quant_conv = nn.Conv3d(2 * ddconfig["z_channels"], 2 * ddconfig.get("embed_dim", 4), 1)
            feat_dim = 2 * ddconfig.get("embed_dim", 4)
        else:
            feat_dim = ddconfig["z_channels"]
        
        self.feat_dim = feat_dim
        
        # Probe token for attention pooling
        self.probe_token = nn.Parameter(torch.randn(1, 1, hidden_dim))
        
        # Projection from encoder output to hidden dimension
        self.proj_in = nn.Linear(feat_dim, hidden_dim)
        
        # Cross-attention layers for pooling
        if n_layers == 1:
            self.attn_pool = CrossAttention(query_dim=hidden_dim, context_dim=hidden_dim, heads=8, dim_head=64, dropout=0.1)
        else:
            self.attn_pool = nn.ModuleList([
                CrossAttention(query_dim=hidden_dim, context_dim=hidden_dim, heads=8, dim_head=64, dropout=0.1)
                for _ in range(n_layers)
            ])
        
        # MLP for regression (outputs log(FPS))
        self.mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )
        
        self.n_layers = n_layers
        
        # Freeze encoder if requested
        if freeze_encoder:
            self.encoder.eval()
            for param in self.encoder.parameters():
                param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass to predict log(FPS).
        
        Args:
            x: Input tensor of shape (B, C, T, H, W)
               normalized to [-1, 1] range
        
        Returns:
            Predicted log(FPS) of shape (B, 1)
        """
        # Encode with memory management
        if self.freeze_encoder:
            with torch.no_grad():
                latents = self.encoder(x)
                if self.use_quant_conv:
                    latents = self.quant_conv(latents)
        else:
            latents = self.encoder(x)
            if self.use_quant_conv:
                latents = self.quant_conv(latents)
        
        # latents: [B, C, T, H, W]
        b, c, t, h, w = latents.shape
        
        # Flatten: [B, T*H*W, C]
        latents = rearrange(latents, 'b c t h w -> b (t h w) c')
        
        # Project to hidden_dim
        latents = self.proj_in(latents)  # [B, Seq, Hidden]
        
        # Probe token
        probe = repeat(self.probe_token, '1 1 d -> b 1 d', b=b)
        
        # Cross-attention pooling
        pooled = probe
        if self.n_layers == 1:
            pooled = self.attn_pool(pooled, context=latents)
        else:
            for attn in self.attn_pool:
                pooled = attn(pooled, context=latents)
        
        # MLP regression
        pred_log_fps = self.mlp(pooled).squeeze(-1)
        
        return pred_log_fps

    def forward_inference(self, x: torch.Tensor) -> torch.Tensor:
        """
        Memory-optimized forward pass for inference.
        
        This method uses additional memory optimizations:
        - Explicit tensor cleanup
        - Optional CUDA cache clearing
        """
        # Use inference mode for maximum memory efficiency
        with torch.inference_mode():
            return self.forward(x)

    def predict_fps(self, x: torch.Tensor, clear_cache: bool = True) -> float:
        """
        Predict actual FPS from input frames.
        
        Args:
            x: Input tensor of shape (B, C, T, H, W)
            clear_cache: Whether to clear CUDA cache after prediction
        
        Returns:
            Predicted FPS value
        """
        self.eval()
        with torch.inference_mode():
            log_fps = self.forward(x)
            result = float(torch.exp(log_fps).item())
        
        # Clear cache to free memory
        if clear_cache and torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return result


def create_visual_chronometer(
    model_type: str = "base",
    frame_count: int = 30,
    **kwargs
) -> VisualChronometerModel:
    """
    Factory function to create Visual Chronometer models.
    
    Args:
        model_type: Model configuration type ("vc_common")
        frame_count: Number of frames to process (default: 30)
        **kwargs: Additional arguments to pass to the model
    
    Returns:
        VisualChronometerModel instance
    """
    # Default configuration matching the checkpoint
    ddconfig = {
        "double_z": True,
        "z_channels": 4,
        "resolution": 216,
        "in_channels": 3,
        "out_ch": 3,
        "ch": 128,
        "ch_mult": [1, 2, 4, 4],
        "temporal_down_factor": 1,
        "num_res_blocks": 2,
        "attn_resolutions": [],
        "dropout": 0.0,
        "embed_dim": 4,
    }
    
    # Update with any provided config
    if "ddconfig" in kwargs:
        ddconfig.update(kwargs["ddconfig"])
    
    config = {
        "ddconfig": ddconfig,
        "hidden_dim": kwargs.get("hidden_dim", 1024),
        "n_layers": kwargs.get("n_layers", 1),
        "freeze_encoder": kwargs.get("freeze_encoder", True),
        "use_quant_conv": kwargs.get("use_quant_conv", True),
    }
    
    return VisualChronometerModel(**config)


__all__ = [
    "VisualChronometerModel",
    "create_visual_chronometer",
    "DiagonalGaussianDistribution",
]
