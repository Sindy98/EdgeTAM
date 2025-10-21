import argparse
import os
from typing import Optional

import torch
import torch.nn as nn

from sam2.build_sam import build_sam2_video_predictor


def export_memory_attention(model, out_dir: str, opset: int = 17):
    mem_attn = model.memory_attention
    d_model = mem_attn.d_model

    # MemoryAttention expects seq-first tensors; it converts to batch-first internally.
    seq_len_curr = 4096
    seq_len_mem = 516
    batch_size = 1
    memory_dim = 64
    curr = torch.randn(seq_len_curr, batch_size, d_model, device=model.device)
    memory = torch.randn(seq_len_mem, batch_size, memory_dim, device=model.device)
    curr_pos = torch.randn_like(curr)
    memory_pos = torch.randn_like(memory)

    class MemAttnWrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, curr, memory, curr_pos, memory_pos):
            # num_obj_ptr_tokens and num_spatial_mem are constants for export graph
            return self.inner(
                curr=curr,
                memory=memory,
                curr_pos=curr_pos,
                memory_pos=memory_pos,
                num_obj_ptr_tokens=0,
                num_spatial_mem=1,
            )

    wrapper = MemAttnWrapper(mem_attn).eval()

    output_path = os.path.join(out_dir, "memory_attention.onnx")
    res = torch.onnx.export(
        wrapper,
        (curr, memory, curr_pos, memory_pos),
        output_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["curr", "memory", "curr_pos", "memory_pos"],
        output_names=["normed_output"]
    )
    return output_path


def export_memory_encoder(model, out_dir: str, opset: int = 17):
    mem_enc = model.memory_encoder
    image_size = model.image_size
    backbone_stride = model.backbone_stride

    # Infer channels from the module
    in_dim = mem_enc.pix_feat_proj.in_channels
    B = 1
    Hf = image_size // backbone_stride
    Wf = image_size // backbone_stride

    pix_feat = torch.randn(B, in_dim, Hf, Wf, device=model.device)
    masks = torch.randn(B, 1, image_size, image_size, device=model.device)

    class MemEncWrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, pix_feat, masks):
            out = self.inner(pix_feat=pix_feat, masks=masks, skip_mask_sigmoid=True)
            # Flatten list output to tensors for ONNX
            vision_features = out["vision_features"]
            pos = out["vision_pos_enc"][0]
            return vision_features, pos

    wrapper = MemEncWrapper(mem_enc).to(model.device).eval()

    output_path = os.path.join(out_dir, "memory_encoder.onnx")
    torch.onnx.export(
        wrapper,
        (pix_feat, masks),
        output_path,
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["pix_feat", "masks"],
        output_names=["vision_features", "vision_pos_enc"]
    )
    return output_path


def export_perceiver(model, out_dir: str, opset: int = 17) -> Optional[str]:
    perceiver = getattr(model, "spatial_perceiver", None)
    if perceiver is None:
        return None

    B = 1
    C = model.mem_dim
    H = model.image_size // model.backbone_stride
    W = model.image_size // model.backbone_stride
    x = torch.randn(B, C, H, W, device=model.device)
    pos = torch.randn(B, C, H, W, device=model.device)

    class PerceiverWrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x, pos):
            latents, pos = self.inner(x, pos)
            return latents, pos

    wrapper = PerceiverWrapper(perceiver).to(model.device).eval()

    output_path = os.path.join(out_dir, "perceiver.onnx")
    torch.onnx.export(
        wrapper,
        (x, pos),
        output_path,
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["x","pos"],
        output_names=["latents_2d", "pos_2d"]
    )
    return output_path


def export_position_encoding(model, out_dir: str, opset: int = 17):
    # Use the position encoding module from memory encoder
    pos_enc = model.memory_encoder.position_encoding
    B = 1
    C = model.mem_dim
    H = model.image_size // model.backbone_stride
    W = model.image_size // model.backbone_stride
    x = torch.randn(B, C, H, W, device=model.device)

    class PosEncWrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            return self.inner(x)

    wrapper = PosEncWrapper(pos_enc).to(model.device).eval()

    output_path = os.path.join(out_dir, "position_encoding.onnx")
    torch.onnx.export(
        wrapper,
        (x,),
        output_path,
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["x"],
        output_names=["pos"],
        dynamic_axes={
            "x": {0: "batch", 2: "H", 3: "W"},
            "pos": {0: "batch", 2: "H", 3: "W"},
        },
    )
    return output_path

def export_prompt_encoder(model, out_dir: str, opset: int = 17):
    prompt_enc = model.sam_prompt_encoder
    embed_dim = prompt_enc.embed_dim
    image_embedding_size = prompt_enc.image_embedding_size
    
    B = 1  # Use batch size 1 to avoid broadcasting issues
    num_points = 1  # Use smaller number of points
    H, W = image_embedding_size
    
    # Create dummy inputs with proper shapes to avoid broadcasting issues
    point_coords = torch.randn(B, num_points, 2, device=model.device)
    point_labels = torch.randint(0, 4, (B, num_points), device=model.device)  # Use labels 0-3 as in original code
    
    class PromptEncWrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner
            
        def forward(self, point_coords, point_labels):
            # Call the inner model with both inputs
            sparse_embeddings, dense_embeddings, dense_pe = self.inner(point_coords=point_coords, point_labels=point_labels)
            
            # Ensure point_labels affects the output by adding a small contribution
            # This prevents ONNX from optimizing away the point_labels input
            # label_contribution = torch.sum(point_labels.float()) * 1e-16
            # sparse_embeddings = sparse_embeddings + label_contribution
            
            return sparse_embeddings, dense_embeddings, dense_pe
    
    wrapper = PromptEncWrapper(prompt_enc).to(model.device).eval()
    
    output_path = os.path.join(out_dir, "prompt_encoder.onnx")
    torch.onnx.export(
        wrapper,
        (point_coords, point_labels),
        output_path,
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["point_coords", "point_labels"],
        output_names=["sparse_embeddings", "dense_embeddings", "dense_pe"],
        dynamic_axes={
            "point_coords": {0: "batch", 1: "num_points"},
            "point_labels": {0: "batch", 1: "num_points"},
            "sparse_embeddings": {0: "batch", 1: "num_tokens"},
            "dense_embeddings": {0: "batch", 2: "H", 3: "W"},
        },
    )
    import onnxruntime as ort
    session = ort.InferenceSession(output_path)
    print (len(session.get_inputs()))
    return output_path

def export_mask_decoder(model, out_dir: str, opset: int = 17) -> str:
    """Export the mask decoder component to ONNX format."""
    mask_decoder = model.sam_mask_decoder
    
    # Get dimensions from the model
    transformer_dim = mask_decoder.transformer_dim
    image_embedding_size = model.sam_image_embedding_size
    
    # Create dummy inputs
    batch_size = 1
    num_prompts = 4  # Number of prompt tokens
    
    # Image embeddings: (B, C, H, W)
    image_embeddings = torch.randn(
        batch_size, transformer_dim, image_embedding_size, image_embedding_size,
        device=model.device
    )
    
    # Image positional encoding: (B, C, H, W)
    image_pe = torch.randn(
        batch_size, transformer_dim, image_embedding_size, image_embedding_size,
        device=model.device
    )
    
    # Sparse prompt embeddings: (B, num_prompts, C)
    sparse_prompt_embeddings = torch.randn(
        batch_size, num_prompts, transformer_dim, device=model.device
    )
    
    # Dense prompt embeddings: (B, C, H, W)
    dense_prompt_embeddings = torch.randn(
        batch_size, transformer_dim, image_embedding_size, image_embedding_size,
        device=model.device
    )
    
    # High resolution features (if used)
    high_res_features = None
    if mask_decoder.use_high_res_features:
        high_res_features = [
            torch.randn(batch_size, transformer_dim, image_embedding_size * 2, image_embedding_size * 2, device=model.device),
            torch.randn(batch_size, transformer_dim // 2, image_embedding_size * 4, image_embedding_size * 4, device=model.device),
        ]
    
    class MaskDecoderWrapper(nn.Module):
        """Wrapper to handle the mask decoder forward pass for ONNX export."""
        
        def __init__(self, inner):
            super().__init__()
            self.inner = inner
            
        def forward(
            self,
            image_embeddings,
            image_pe,
            sparse_prompt_embeddings,
            dense_prompt_embeddings,
            multimask_output=False,
            repeat_image=True,
            high_res_features=None,
        ):
            return self.inner(
                image_embeddings=image_embeddings,
                image_pe=image_pe,
                sparse_prompt_embeddings=sparse_prompt_embeddings,
                dense_prompt_embeddings=dense_prompt_embeddings,
                multimask_output=multimask_output,
                repeat_image=repeat_image,
                high_res_features=high_res_features,
            )
    
    wrapper = MaskDecoderWrapper(mask_decoder).to(model.device).eval()
    
    # Prepare input tuple for ONNX export
    input_tuple = (image_embeddings, image_pe, sparse_prompt_embeddings, dense_prompt_embeddings)
    
    # Add high resolution features if present
    if high_res_features is not None:
        input_tuple = input_tuple + tuple(high_res_features)
    
    output_path = os.path.join(out_dir, "mask_decoder.onnx")
    
    # Export to ONNX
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
def main():
    parser = argparse.ArgumentParser(description="Export SAM2 components to ONNX")
    parser.add_argument(
        "--config",
        default="edgetam.yaml",
        help="Hydra config file path (e.g., configs/sam2/sam2_hiera_t.yaml or sam2/edgetam.yaml)",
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

    os.makedirs(args.out_dir, exist_ok=True)

    model = build_sam2_video_predictor(
        config_file=args.config,
        ckpt_path=args.ckpt,
        device=args.device,
        mode="eval",
    )

    paths = {}
    # paths["memory_attention"] = export_memory_attention(model, args.out_dir, args.opset)
    # paths["memory_encoder"] = export_memory_encoder(model, args.out_dir, args.opset)
    # perc = export_perceiver(model, args.out_dir, args.opset)
    paths["prompt_encoder"] = export_prompt_encoder(model, args.out_dir, args.opset)
    # if perc is not None:
    #     paths["perceiver"] = perc
    # paths["position_encoding"] = export_position_encoding(model, args.out_dir, args.opset)

    print("Exported:")
    for k, v in paths.items():
        print(f"- {k}: {v}")


if __name__ == "__main__":
    main()


