#!/usr/bin/env python3
"""
Example usage of the comprehensive ONNX mask decoder.
This shows how to replace the original mask decoder with ONNX versions
while preserving all three usage patterns.
"""

import torch
from sam2.build_sam import build_sam2_video_predictor
from export_mask_decoder_separate import (
    export_all_mask_decoder_components,
    replace_sam_mask_decoder_with_onnx_comprehensive
)


def main():
    """Example of using the comprehensive ONNX mask decoder."""
    
    # Load the original model
    print("Loading original model...")
    model = build_sam2_video_predictor(
        config_file="edgetam.yaml",
        ckpt_path="checkpoints/edgetam.pt",
        device="cuda" if torch.cuda.is_available() else "cpu",
        mode="eval",
    )
    
    # Export all mask decoder components to ONNX
    print("Exporting mask decoder components to ONNX...")
    onnx_paths = export_all_mask_decoder_components(model, "onnx_models", opset=17)
    
    print("Exported ONNX models:")
    for component, path in onnx_paths.items():
        print(f"- {component}: {path}")
    
    # Replace the original mask decoder with ONNX version
    print("Replacing mask decoder with ONNX version...")
    model = replace_sam_mask_decoder_with_onnx_comprehensive(
        model=model,
        main_onnx_path=onnx_paths["main"],
        conv_s0_onnx_path=onnx_paths["conv_s0"],
        conv_s1_onnx_path=onnx_paths["conv_s1"],
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    
    print("✅ Successfully replaced mask decoder with ONNX version!")
    
    # Test the different usage patterns
    print("\nTesting different usage patterns...")
    
    # Test 1: Full forward pass
    print("1. Testing full forward pass...")
    batch_size = 1
    transformer_dim = model.sam_mask_decoder.transformer_dim
    image_embedding_size = model.sam_image_embedding_size
    
    # Create dummy inputs for full forward pass
    image_embeddings = torch.randn(batch_size, transformer_dim, image_embedding_size, image_embedding_size)
    image_pe = torch.randn(batch_size, transformer_dim, image_embedding_size, image_embedding_size)
    sparse_prompt_embeddings = torch.randn(batch_size, 4, transformer_dim)
    dense_prompt_embeddings = torch.randn(batch_size, transformer_dim, image_embedding_size, image_embedding_size)
    
    try:
        masks, iou_pred, sam_tokens_out, object_score_logits = model.sam_mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse_prompt_embeddings,
            dense_prompt_embeddings=dense_prompt_embeddings,
            multimask_output=False,
            repeat_image=True,
        )
        print(f"   ✅ Full forward pass successful! Output shapes:")
        print(f"      masks: {masks.shape}")
        print(f"      iou_pred: {iou_pred.shape}")
        print(f"      sam_tokens_out: {sam_tokens_out.shape}")
        print(f"      object_score_logits: {object_score_logits.shape}")
    except Exception as e:
        print(f"   ❌ Full forward pass failed: {e}")
    
    # Test 2: Conv_s0 operation
    print("2. Testing conv_s0 operation...")
    conv_s0_input = torch.randn(batch_size, transformer_dim, image_embedding_size, image_embedding_size)
    
    try:
        conv_s0_output = model.sam_mask_decoder.conv_s0(conv_s0_input)
        print(f"   ✅ Conv_s0 operation successful! Output shape: {conv_s0_output.shape}")
    except Exception as e:
        print(f"   ❌ Conv_s0 operation failed: {e}")
    
    # Test 3: Conv_s1 operation
    print("3. Testing conv_s1 operation...")
    conv_s1_input = torch.randn(batch_size, transformer_dim, image_embedding_size, image_embedding_size)
    
    try:
        conv_s1_output = model.sam_mask_decoder.conv_s1(conv_s1_input)
        print(f"   ✅ Conv_s1 operation successful! Output shape: {conv_s1_output.shape}")
    except Exception as e:
        print(f"   ❌ Conv_s1 operation failed: {e}")
    
    print("\n🎉 All tests completed!")
    print("\nThe model now uses ONNX for the mask decoder while preserving all three usage patterns:")
    print("- Full forward pass (for mask prediction)")
    print("- Conv_s0 operation (for high-res feature processing)")
    print("- Conv_s1 operation (for high-res feature processing)")


if __name__ == "__main__":
    main()
