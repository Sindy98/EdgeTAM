# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from typing import List, Optional, Tuple, Type

import torch
from torch import nn

from sam2.modeling.sam.mask_decoder import MaskDecoder
from sam2.modeling.sam2_utils import LayerNorm2d, MLP


class MaskDecoderONNX(nn.Module):
    """ONNX Runtime wrapper for MaskDecoder that handles both full forward pass and individual conv operations."""
    
    def __init__(self, onnx_path: str, providers=None):
        super().__init__()
        self.onnx_path = onnx_path
        try:
            import onnxruntime as ort  # type: ignore
        except Exception as e:
            raise RuntimeError("onnxruntime is required to use MaskDecoderONNX") from e
        if providers is None:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self._ort_sess = ort.InferenceSession(self.onnx_path, providers=providers)

    def forward(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        sparse_prompt_embeddings: torch.Tensor,
        dense_prompt_embeddings: torch.Tensor,
        multimask_output: bool = False,
        repeat_image: bool = True,
        high_res_features: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass using ONNX Runtime."""
        device = image_embeddings.device
        dtype = image_embeddings.dtype
        
        # Prepare inputs for ONNX
        inputs = {
            "image_embeddings": image_embeddings.detach().to("cpu").float().numpy(),
            "image_pe": image_pe.detach().to("cpu").float().numpy(),
            "sparse_prompt_embeddings": sparse_prompt_embeddings.detach().to("cpu").float().numpy(),
            "dense_prompt_embeddings": dense_prompt_embeddings.detach().to("cpu").float().numpy(),
        }
        
        # Add high resolution features if provided
        if high_res_features is not None:
            for i, feat in enumerate(high_res_features):
                inputs[f"high_res_features_{i}"] = feat.detach().to("cpu").float().numpy()
        
        # Run ONNX inference
        outputs = self._ort_sess.run(
            ["masks", "iou_pred", "sam_tokens_out", "object_score_logits"], 
            inputs
        )
        
        # Convert back to torch tensors
        masks = torch.from_numpy(outputs[0]).to(device=device, dtype=dtype)
        iou_pred = torch.from_numpy(outputs[1]).to(device=device, dtype=dtype)
        sam_tokens_out = torch.from_numpy(outputs[2]).to(device=device, dtype=dtype)
        object_score_logits = torch.from_numpy(outputs[3]).to(device=device, dtype=dtype)
        
        return masks, iou_pred, sam_tokens_out, object_score_logits

    def conv_s0(self, x: torch.Tensor) -> torch.Tensor:
        """Conv_s0 operation using ONNX Runtime."""
        device = x.device
        dtype = x.dtype
        
        inputs = {"conv_s0_input": x.detach().to("cpu").float().numpy()}
        outputs = self._ort_sess.run(["conv_s0_output"], inputs)
        
        return torch.from_numpy(outputs[0]).to(device=device, dtype=dtype)

    def conv_s1(self, x: torch.Tensor) -> torch.Tensor:
        """Conv_s1 operation using ONNX Runtime."""
        device = x.device
        dtype = x.dtype
        
        inputs = {"conv_s1_input": x.detach().to("cpu").float().numpy()}
        outputs = self._ort_sess.run(["conv_s1_output"], inputs)
        
        return torch.from_numpy(outputs[0]).to(device=device, dtype=dtype)


def replace_sam_mask_decoder_with_onnx(model: nn.Module, onnx_path: str, providers=None):
    """Replace model.sam_mask_decoder with ONNX-backed module."""
    if not hasattr(model, "sam_mask_decoder"):
        raise AttributeError("Model has no attribute 'sam_mask_decoder'")
    
    model.sam_mask_decoder = MaskDecoderONNX(
        onnx_path=onnx_path,
        providers=providers,
    )
    return model
