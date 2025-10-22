#!/usr/bin/env python3
"""
Export SAM2 mask decoder with separate ONNX models for different usage patterns.
This approach creates:
1. A main ONNX model for the full forward pass
2. Separate ONNX models for conv_s0 and conv_s1 operations
3. A smart wrapper that routes to the appropriate model
"""

import os
import torch
import torch.nn as nn
from typing import Optional, List, Tuple
from device_consistency_fix import wrap_for_onnx_export, ensure_model_on_device


def export_mask_decoder_main(model, out_dir: str, opset: int = 17) -> str:
    """Export the main mask decoder forward pass to ONNX."""
    mask_decoder = model.sam_mask_decoder
    
    # Get dimensions from the model
    transformer_dim = mask_decoder.transformer_dim
    image_embedding_size = model.sam_image_embedding_size
    
    # Ensure we're using the correct device
    device = next(mask_decoder.parameters()).device
    
    # Create dummy inputs - ensure all are on the same device
    batch_size = 1
    num_prompts = 2
    
    image_embeddings = torch.randn(
        batch_size, transformer_dim, image_embedding_size, image_embedding_size,
        device=device, dtype=torch.float32
    )
    image_pe = torch.randn(
        batch_size, transformer_dim, image_embedding_size, image_embedding_size,
        device=device, dtype=torch.float32
    )
    sparse_prompt_embeddings = torch.randn(
        batch_size, num_prompts, transformer_dim, device=device, dtype=torch.float32
    )
    dense_prompt_embeddings = torch.randn(
        batch_size, transformer_dim, image_embedding_size, image_embedding_size,
        device=device, dtype=torch.float32
    )
    
    # High resolution features (if used)
    high_res_features = None
    if mask_decoder.use_high_res_features:
        high_res_features = [
            torch.randn(batch_size, transformer_dim // 8, image_embedding_size * 4, image_embedding_size * 4, device=device, dtype=torch.float32),
            torch.randn(batch_size, transformer_dim // 4, image_embedding_size * 2, image_embedding_size * 2, device=device, dtype=torch.float32),
        ]
    
    class MaskDecoderWrapper(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner
            
        def forward(
            self,
            image_embeddings,
            image_pe,
            sparse_prompt_embeddings,
            dense_prompt_embeddings,
            high_res_features_0=None,
            high_res_features_1=None,
        ):
            # Ensure all inputs are on the same device and dtype
            device = image_embeddings.device
            dtype = image_embeddings.dtype
            
            image_pe = image_pe.to(device=device, dtype=dtype)
            sparse_prompt_embeddings = sparse_prompt_embeddings.to(device=device, dtype=dtype)
            dense_prompt_embeddings = dense_prompt_embeddings.to(device=device, dtype=dtype)
            
            high_res_features = None
            if high_res_features_0 is not None and high_res_features_1 is not None:
                high_res_features_0 = high_res_features_0.to(device=device, dtype=dtype)
                high_res_features_1 = high_res_features_1.to(device=device, dtype=dtype)
                high_res_features = [high_res_features_0, high_res_features_1]
                
            return self.inner(
                image_embeddings=image_embeddings,
                image_pe=image_pe,
                sparse_prompt_embeddings=sparse_prompt_embeddings,
                dense_prompt_embeddings=dense_prompt_embeddings,
                multimask_output=True,
                repeat_image=False,
                high_res_features=high_res_features,
            )
    
    mask_decoder = ensure_model_on_device(mask_decoder, device)
    wrapper = wrap_for_onnx_export(MaskDecoderWrapper(mask_decoder)).to(device).eval()
    
    # Prepare input tuple
    input_tuple = (image_embeddings, image_pe, sparse_prompt_embeddings, dense_prompt_embeddings)
    if high_res_features is not None:
        input_tuple = input_tuple + tuple(high_res_features)
    
    output_path = os.path.join(out_dir, "mask_decoder_main.onnx")
    
    torch.onnx.export(
        wrapper,
        input_tuple,
        output_path,
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=[
            "image_embeddings", 
            "image_pe", 
            "sparse_prompt_embeddings", 
            "dense_prompt_embeddings"
        ] + ([f"high_res_features_{i}" for i in range(len(high_res_features))] if high_res_features else []),
        output_names=["masks", "iou_pred", "sam_tokens_out", "object_score_logits"],
        dynamic_axes={
            "image_embeddings": {0: "batch", 2: "H", 3: "W"},
            "image_pe": {0: "batch", 2: "H", 3: "W"},
            "sparse_prompt_embeddings": {0: "batch", 1: "num_prompts"},
            "dense_prompt_embeddings": {0: "batch", 2: "H", 3: "W"},
            "masks": {0: "batch", 1: "num_masks", 2: "H", 3: "W"},
            "iou_pred": {0: "batch", 1: "num_masks"},
            "sam_tokens_out": {0: "batch", 1: "num_tokens"},
            "object_score_logits": {0: "batch"},
        },
    )
    
    return output_path


def export_conv_s0(model, out_dir: str, opset: int = 17) -> str:
    """Export conv_s0 operation to ONNX."""
    mask_decoder = model.sam_mask_decoder
    transformer_dim = mask_decoder.transformer_dim
    image_embedding_size = model.sam_image_embedding_size
    
    # Ensure we're using the correct device
    device = next(mask_decoder.parameters()).device
    
    # Create dummy input
    batch_size = 1
    conv_s0_input = torch.randn(
        batch_size, transformer_dim, image_embedding_size, image_embedding_size,
        device=device, dtype=torch.float32
    )
    
    class ConvS0Wrapper(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner
            
        def forward(self, x):
            # Ensure input is on the correct device and dtype
            device = next(self.inner.parameters()).device
            dtype = next(self.inner.parameters()).dtype
            x = x.to(device=device, dtype=dtype)
            return self.inner.conv_s0(x)
    
    # Ensure the mask decoder is on the correct device and wrapped for device consistency
    mask_decoder = ensure_model_on_device(mask_decoder, device)
    wrapper = wrap_for_onnx_export(ConvS0Wrapper(mask_decoder)).to(device).eval()
    
    output_path = os.path.join(out_dir, "mask_decoder_conv_s0.onnx")
    
    torch.onnx.export(
        wrapper,
        (conv_s0_input,),
        output_path,
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["conv_s0_input"],
        output_names=["conv_s0_output"],
        dynamic_axes={
            "conv_s0_input": {0: "batch", 2: "H", 3: "W"},
            "conv_s0_output": {0: "batch", 2: "H", 3: "W"},
        },
    )
    
    return output_path


def export_conv_s1(model, out_dir: str, opset: int = 17) -> str:
    """Export conv_s1 operation to ONNX."""
    mask_decoder = model.sam_mask_decoder
    transformer_dim = mask_decoder.transformer_dim
    image_embedding_size = model.sam_image_embedding_size
    
    # Ensure we're using the correct device
    device = next(mask_decoder.parameters()).device
    
    # Create dummy input
    batch_size = 1
    conv_s1_input = torch.randn(
        batch_size, transformer_dim, image_embedding_size, image_embedding_size,
        device=device, dtype=torch.float32
    )
    
    class ConvS1Wrapper(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner
            
        def forward(self, x):
            # Ensure input is on the correct device and dtype
            device = next(self.inner.parameters()).device
            dtype = next(self.inner.parameters()).dtype
            x = x.to(device=device, dtype=dtype)
            return self.inner.conv_s1(x)
    
    # Ensure the mask decoder is on the correct device and wrapped for device consistency
    mask_decoder = ensure_model_on_device(mask_decoder, device)
    wrapper = wrap_for_onnx_export(ConvS1Wrapper(mask_decoder)).to(device).eval()
    
    output_path = os.path.join(out_dir, "mask_decoder_conv_s1.onnx")
    
    torch.onnx.export(
        wrapper,
        (conv_s1_input,),
        output_path,
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["conv_s1_input"],
        output_names=["conv_s1_output"],
        dynamic_axes={
            "conv_s1_input": {0: "batch", 2: "H", 3: "W"},
            "conv_s1_output": {0: "batch", 2: "H", 3: "W"},
        },
    )
    
    return output_path


class MaskDecoderONNXComprehensive(nn.Module):
    """Comprehensive ONNX wrapper that handles all three usage patterns."""
    
    def __init__(self, main_onnx_path: str, conv_s0_onnx_path: str, conv_s1_onnx_path: str, providers=None):
        super().__init__()
        self.main_onnx_path = main_onnx_path
        self.conv_s0_onnx_path = conv_s0_onnx_path
        self.conv_s1_onnx_path = conv_s1_onnx_path
        
        try:
            import onnxruntime as ort
        except Exception as e:
            raise RuntimeError("onnxruntime is required to use MaskDecoderONNXComprehensive") from e
        
        if providers is None:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        
        # Load all three ONNX models
        self._main_sess = ort.InferenceSession(main_onnx_path, providers=providers)
        self._conv_s0_sess = ort.InferenceSession(conv_s0_onnx_path, providers=providers)
        self._conv_s1_sess = ort.InferenceSession(conv_s1_onnx_path, providers=providers)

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
        """Full forward pass using main ONNX model."""
        device = image_embeddings.device
        dtype = image_embeddings.dtype
        
        # Prepare inputs for main ONNX model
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
        
        # Run main ONNX inference
        outputs = self._main_sess.run(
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
        """Conv_s0 operation using dedicated ONNX model."""
        device = x.device
        dtype = x.dtype
        
        inputs = {"conv_s0_input": x.detach().to("cpu").float().numpy()}
        outputs = self._conv_s0_sess.run(["conv_s0_output"], inputs)
        
        return torch.from_numpy(outputs[0]).to(device=device, dtype=dtype)

    def conv_s1(self, x: torch.Tensor) -> torch.Tensor:
        """Conv_s1 operation using dedicated ONNX model."""
        device = x.device
        dtype = x.dtype
        
        inputs = {"conv_s1_input": x.detach().to("cpu").float().numpy()}
        outputs = self._conv_s1_sess.run(["conv_s1_output"], inputs)
        
        return torch.from_numpy(outputs[0]).to(device=device, dtype=dtype)


def export_all_mask_decoder_components(model, out_dir: str, opset: int = 17) -> dict:
    """Export all mask decoder components to ONNX."""
    os.makedirs(out_dir, exist_ok=True)
    
    paths = {}
    paths["main"] = export_mask_decoder_main(model, out_dir, opset)
    paths["conv_s0"] = export_conv_s0(model, out_dir, opset)
    paths["conv_s1"] = export_conv_s1(model, out_dir, opset)
    
    return paths


def replace_sam_mask_decoder_with_onnx_comprehensive(
    model: nn.Module, 
    main_onnx_path: str, 
    conv_s0_onnx_path: str, 
    conv_s1_onnx_path: str, 
    providers=None
):
    """Replace model.sam_mask_decoder with comprehensive ONNX-backed module."""
    if not hasattr(model, "sam_mask_decoder"):
        raise AttributeError("Model has no attribute 'sam_mask_decoder'")
    
    model.sam_mask_decoder = MaskDecoderONNXComprehensive(
        main_onnx_path=main_onnx_path,
        conv_s0_onnx_path=conv_s0_onnx_path,
        conv_s1_onnx_path=conv_s1_onnx_path,
        providers=providers,
    )
    return model


def main():
    """Test the comprehensive export function."""
    import argparse
    from sam2.build_sam import build_sam2_video_predictor
    
    parser = argparse.ArgumentParser(description="Export SAM2 mask decoder comprehensively")
    parser.add_argument(
        "--config",
        default="edgetam.yaml",
        help="Hydra config file path",
    )
    parser.add_argument(
        "--ckpt",
        default="checkpoints/edgetam.pt",
        help="Checkpoint path",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=["cuda", "cpu"],
    )
    parser.add_argument("--out_dir", default="onnx_models", help="Output directory")
    parser.add_argument("--opset", type=int, default=17)

    args = parser.parse_args()

    model = build_sam2_video_predictor(
        config_file=args.config,
        ckpt_path=args.ckpt,
        device=args.device,
        mode="eval",
    )

    paths = export_all_mask_decoder_components(model, args.out_dir, args.opset)
    
    print("Exported mask decoder components:")
    for component, path in paths.items():
        print(f"- {component}: {path}")


if __name__ == "__main__":
    main()
