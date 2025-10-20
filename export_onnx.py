import argparse
import os
from typing import Optional

import torch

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
    B = 2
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
        output_names=["vision_features", "vision_pos_enc"],
        dynamic_axes={
            "pix_feat": {0: "batch", 2: "Hf", 3: "Wf"},
            "masks": {0: "batch", 2: "H", 3: "W"},
            "vision_features": {0: "batch", 2: "Hf", 3: "Wf"},
            "vision_pos_enc": {0: "batch", 2: "Hf", 3: "Wf"},
        },
    )
    return output_path


def export_perceiver(model, out_dir: str, opset: int = 17) -> Optional[str]:
    perceiver = getattr(model, "spatial_perceiver", None)
    if perceiver is None:
        return None

    B = 2
    C = model.mem_dim
    H = model.image_size // model.backbone_stride
    W = model.image_size // model.backbone_stride
    x = torch.randn(B, C, H, W, device=model.device)

    class PerceiverWrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            latents, pos = self.inner(x)
            return latents, pos if pos is not None else torch.zeros(1, 1, 1)

    wrapper = PerceiverWrapper(perceiver).to(model.device).eval()

    output_path = os.path.join(out_dir, "perceiver.onnx")
    torch.onnx.export(
        wrapper,
        (x,),
        output_path,
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["x"],
        output_names=["latents", "pos"],
        dynamic_axes={
            "x": {0: "batch", 2: "H", 3: "W"},
            "latents": {0: "batch", 1: "tokens"},
            "pos": {0: "batch", 1: "tokens"},
        },
    )
    return output_path


def export_position_encoding(model, out_dir: str, opset: int = 17):
    # Use the position encoding module from memory encoder
    pos_enc = model.memory_encoder.position_encoding
    B = 2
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
    paths["memory_attention"] = export_memory_attention(model, args.out_dir, args.opset)
    # paths["memory_encoder"] = export_memory_encoder(model, args.out_dir, args.opset)
    # perc = export_perceiver(model, args.out_dir, args.opset)
    # if perc is not None:
    #     paths["perceiver"] = perc
    # paths["position_encoding"] = export_position_encoding(model, args.out_dir, args.opset)

    print("Exported:")
    for k, v in paths.items():
        print(f"- {k}: {v}")


if __name__ == "__main__":
    main()


