# SPDX-License-Identifier: Apache-2.0
"""KV Cache quantization for efficient transfer"""

import torch
import logging
from typing import Tuple, Optional

logger = logging.getLogger(__name__)


class KVCacheQuantizer:
    """
    Quantizer for KV Cache to reduce transfer bandwidth.
    
    Supports:
    - 8-bit per-channel quantization (default)
    - 4-bit per-channel quantization
    """
    
    def __init__(self, bits: int = 8):
        if bits not in [4, 8]:
            raise ValueError(f"Only 4-bit or 8-bit quantization supported, got {bits}")
        self.bits = bits
        self.dtype = torch.uint8 if bits == 8 else torch.uint8  # 4-bit uses uint8 to store 2 values
        
    def quantize(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Quantize KV cache tensors.
        
        Args:
            k_cache: Key cache tensor [num_blocks, block_size, num_heads, head_size]
            v_cache: Value cache tensor [num_blocks, block_size, num_heads, head_size]
            
        Returns:
            k_quantized: Quantized key cache
            v_quantized: Quantized value cache
            k_scales: Scale factors for keys
            v_scales: Scale factors for values
        """
        if self.bits == 8:
            return self._quantize_8bit(k_cache, v_cache)
        else:
            return self._quantize_4bit(k_cache, v_cache)
    
    def dequantize(
        self,
        k_quantized: torch.Tensor,
        v_quantized: torch.Tensor,
        k_scales: torch.Tensor,
        v_scales: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Dequantize KV cache tensors.
        
        Args:
            k_quantized: Quantized key cache
            v_quantized: Quantized value cache
            k_scales: Scale factors for keys
            v_scales: Scale factors for values
            
        Returns:
            k_cache: Dequantized key cache
            v_cache: Dequantized value cache
        """
        if self.bits == 8:
            return self._dequantize_8bit(k_quantized, v_quantized, k_scales, v_scales)
        else:
            return self._dequantize_4bit(k_quantized, v_quantized, k_scales, v_scales)
    
    def _quantize_8bit(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """8-bit per-channel quantization"""
        # Reshape for per-channel quantization: [num_blocks * block_size, num_heads * head_size]
        num_blocks, block_size, num_heads, head_size = k_cache.shape
        k_flat = k_cache.reshape(-1, num_heads * head_size)
        v_flat = v_cache.reshape(-1, num_heads * head_size)
        
        # Compute min/max for each channel
        k_min = k_flat.min(dim=0, keepdim=True)[0]
        k_max = k_flat.max(dim=0, keepdim=True)[0]
        v_min = v_flat.min(dim=0, keepdim=True)[0]
        v_max = v_flat.max(dim=0, keepdim=True)[0]
        
        # Compute scales
        k_scale = (k_max - k_min) / 255.0
        v_scale = (v_max - v_min) / 255.0
        
        # Avoid division by zero
        k_scale = torch.where(k_scale == 0, torch.ones_like(k_scale), k_scale)
        v_scale = torch.where(v_scale == 0, torch.ones_like(v_scale), v_scale)
        
        # Quantize
        k_quantized = ((k_flat - k_min) / k_scale).round().clamp(0, 255).to(torch.uint8)
        v_quantized = ((v_flat - v_min) / v_scale).round().clamp(0, 255).to(torch.uint8)
        
        # Reshape back
        k_quantized = k_quantized.reshape(num_blocks, block_size, num_heads, head_size)
        v_quantized = v_quantized.reshape(num_blocks, block_size, num_heads, head_size)
        
        return k_quantized, v_quantized, k_scale, v_scale
    
    def _dequantize_8bit(
        self,
        k_quantized: torch.Tensor,
        v_quantized: torch.Tensor,
        k_scale: torch.Tensor,
        v_scale: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """8-bit per-channel dequantization"""
        # Reshape
        num_blocks, block_size, num_heads, head_size = k_quantized.shape
        k_flat = k_quantized.reshape(-1, num_heads * head_size).float()
        v_flat = v_quantized.reshape(-1, num_heads * head_size).float()
        
        # Dequantize
        k_cache = k_flat * k_scale
        v_cache = v_flat * v_scale
        
        # Reshape back
        k_cache = k_cache.reshape(num_blocks, block_size, num_heads, head_size)
        v_cache = v_cache.reshape(num_blocks, block_size, num_heads, head_size)
        
        return k_cache, v_cache
    
    def _quantize_4bit(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """4-bit per-channel quantization (packs 2 4-bit values into 1 byte)"""
        num_blocks, block_size, num_heads, head_size = k_cache.shape
        
        # Reshape
        k_flat = k_cache.reshape(-1, num_heads * head_size)
        v_flat = v_cache.reshape(-1, num_heads * head_size)
        
        # Compute min/max
        k_min = k_flat.min(dim=0, keepdim=True)[0]
        k_max = k_flat.max(dim=0, keepdim=True)[0]
        v_min = v_flat.min(dim=0, keepdim=True)[0]
        v_max = v_flat.max(dim=0, keepdim=True)[0]
        
        # Compute scales (15 = 2^4 - 1)
        k_scale = (k_max - k_min) / 15.0
        v_scale = (v_max - v_min) / 15.0
        
        k_scale = torch.where(k_scale == 0, torch.ones_like(k_scale), k_scale)
        v_scale = torch.where(v_scale == 0, torch.ones_like(v_scale), v_scale)
        
        # Quantize to 4-bit
        k_quant = ((k_flat - k_min) / k_scale).round().clamp(0, 15).to(torch.uint8)
        v_quant = ((v_flat - v_min) / v_scale).round().clamp(0, 15).to(torch.uint8)
        
        # Pack 2 4-bit values into 1 byte
        num_elements = k_flat.shape[0]
        if num_elements % 2 != 0:
            # Pad if odd
            k_quant = torch.cat([k_quant, torch.zeros(1, k_quant.shape[1], dtype=torch.uint8)], dim=0)
            v_quant = torch.cat([v_quant, torch.zeros(1, v_quant.shape[1], dtype=torch.uint8)], dim=0)
        
        # Pack: high 4 bits = first value, low 4 bits = second value
        k_packed = (k_quant[0::2] << 4) | k_quant[1::2]
        v_packed = (v_quant[0::2] << 4) | v_quant[1::2]
        
        return k_packed, v_packed, k_scale, v_scale
    
    def _dequantize_4bit(
        self,
        k_packed: torch.Tensor,
        v_packed: torch.Tensor,
        k_scale: torch.Tensor,
        v_scale: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """4-bit per-channel dequantization"""
        # Unpack
        k_high = (k_packed >> 4) & 0x0F
        k_low = k_packed & 0x0F
        v_high = (v_packed >> 4) & 0x0F
        v_low = v_packed & 0x0F
        
        # Interleave
        k_quant = torch.zeros(k_packed.shape[0] * 2, k_packed.shape[1], dtype=torch.float32)
        v_quant = torch.zeros(v_packed.shape[0] * 2, v_packed.shape[1], dtype=torch.float32)
        
        k_quant[0::2] = k_high.float()
        k_quant[1::2] = k_low.float()
        v_quant[0::2] = v_high.float()
        v_quant[1::2] = v_low.float()
        
        # Dequantize
        k_cache = k_quant * k_scale
        v_cache = v_quant * v_scale
        
        return k_cache, v_cache


class DummyQuantizer:
    """Dummy quantizer that does nothing (for testing/baseline)"""
    
    def quantize(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, None, None]:
        return k_cache, v_cache, None, None
    
    def dequantize(
        self,
        k_quantized: torch.Tensor,
        v_quantized: torch.Tensor,
        k_scales: Optional[torch.Tensor],
        v_scales: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return k_quantized, v_quantized
