#!/usr/bin/env python3
"""
Device consistency fix for ONNX export.
This module provides utilities to ensure all tensors are on the same device during ONNX export.
"""

import torch
import torch.nn as nn
from typing import Any, Dict, List, Optional, Tuple, Union


class DeviceConsistencyWrapper(nn.Module):
    """Wrapper that ensures all tensors are on the same device and dtype."""
    
    def __init__(self, inner_module: nn.Module):
        super().__init__()
        self.inner = inner_module
        self._device = None
        self._dtype = None
        
    def _ensure_consistent_device_dtype(self, *tensors) -> Tuple[torch.Tensor, ...]:
        """Ensure all tensors are on the same device and dtype."""
        if not tensors:
            return tensors
            
        # Get device and dtype from the first tensor
        first_tensor = next(t for t in tensors if isinstance(t, torch.Tensor))
        target_device = first_tensor.device
        target_dtype = first_tensor.dtype
        
        # Convert all tensors to the same device and dtype
        result = []
        for tensor in tensors:
            if isinstance(tensor, torch.Tensor):
                result.append(tensor.to(device=target_device, dtype=target_dtype))
            else:
                result.append(tensor)
        
        return tuple(result)
    
    def forward(self, *args, **kwargs):
        """Forward pass with device consistency."""
        # Convert positional arguments
        args = self._ensure_consistent_device_dtype(*args)
        
        # Convert keyword arguments that are tensors
        for key, value in kwargs.items():
            if isinstance(value, torch.Tensor):
                kwargs[key] = value.to(device=args[0].device, dtype=args[0].dtype)
            elif isinstance(value, (list, tuple)):
                # Handle lists/tuples of tensors
                converted_values = []
                for item in value:
                    if isinstance(item, torch.Tensor):
                        converted_values.append(item.to(device=args[0].device, dtype=args[0].dtype))
                    else:
                        converted_values.append(item)
                kwargs[key] = converted_values
        
        return self.inner(*args, **kwargs)


def wrap_for_onnx_export(module: nn.Module) -> DeviceConsistencyWrapper:
    """Wrap a module for ONNX export with device consistency."""
    return DeviceConsistencyWrapper(module)


def ensure_model_on_device(model: nn.Module, device: Union[str, torch.device]) -> nn.Module:
    """Ensure all model parameters and buffers are on the specified device."""
    model = model.to(device)
    
    # Also ensure all parameters are float32 for ONNX export
    for param in model.parameters():
        if param.dtype != torch.float32:
            param.data = param.data.float()
    
    for buffer in model.buffers():
        if buffer.dtype != torch.float32:
            buffer.data = buffer.data.float()
    
    return model


def create_onnx_export_inputs(
    shapes: List[Tuple[int, ...]], 
    device: Union[str, torch.device],
    dtype: torch.dtype = torch.float32
) -> List[torch.Tensor]:
    """Create dummy inputs for ONNX export with consistent device and dtype."""
    inputs = []
    for shape in shapes:
        inputs.append(torch.randn(shape, device=device, dtype=dtype))
    return inputs
