import argparse
import os
from typing import Optional

import torch


def _monkey_patch_rope_to_real_only():
    """Replace rotary positional encoding helpers with ONNX-friendly real ops.

    This avoids torch.view_as_complex and any ComplexFloat tensors by implementing
    rotations with explicit sin/cos on real-valued channel pairs.
    """
    import sam2.modeling.position_encoding as pe

    def _rotate_real(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x: (..., C), cos/sin: broadcastable to (..., C/2)
        C = x.shape[-1]
        assert C % 2 == 0, "Channel dim for RoPE must be even"
        x = x.float()
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        y_even = x_even * cos - x_odd * sin
        y_odd = x_even * sin + x_odd * cos
        y = torch.empty_like(x)
        y[..., 0::2] = y_even
        y[..., 1::2] = y_odd
        return y.type_as(x)

    def apply_rotary_enc(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor, repeat_freqs_k: bool = False):
        # freqs_cis is complex; convert to real-valued cos/sin
        # shape: (seq_len, C/2) complex -> cos/sin: (seq_len, C/2)
        cos = torch.real(freqs_cis)
        sin = torch.imag(freqs_cis)

        # xq: (B, N_heads, N_tokens, C)
        # reshape cos/sin to broadcast to xq last dims
        shape = [1] * (xq.ndim - 2) + [cos.shape[0], cos.shape[1]]
        cos_b = cos.view(*shape)
        sin_b = sin.view(*shape)

        xq_out = _rotate_real(xq, cos_b, sin_b)

        if xk is None or xk.shape[-2] == 0:
            return xq_out.type_as(xq).to(xq.device), xk

        if repeat_freqs_k:
            # Repeat cos/sin along sequence to match keys
            r = xk.shape[-2] // xq.shape[-2]
            if r > 1:
                cos_b = cos_b.repeat(*([1] * (cos_b.ndim - 2)), r, 1)
                sin_b = sin_b.repeat(*([1] * (sin_b.ndim - 2)), r, 1)

        xk_out = _rotate_real(xk, cos_b, sin_b)
        return xq_out.type_as(xq).to(xq.device), xk_out.type_as(xk).to(xk.device)

    def apply_rotary_enc_v2(x: torch.Tensor, freqs_cis: torch.Tensor, repeat_freqs: int):
        if repeat_freqs == 0:
            assert x.shape[-2] == 0
        if x.shape[-2] == 0:
            return x

        B, N_heads, N_tokens, C = x.shape
        cos = torch.real(freqs_cis)
        sin = torch.imag(freqs_cis)

        if repeat_freqs > 1:
            rope_tokens = cos.shape[0]
            no_rope_tokens = N_tokens // repeat_freqs - rope_tokens
            x_view = x.view(B, N_heads, repeat_freqs, N_tokens // repeat_freqs, C)
            x_no_rope = x_view[..., :no_rope_tokens, :].reshape(B, N_heads, -1, C)
            x_rope = x_view[..., no_rope_tokens:, :].reshape(B, N_heads, -1, C)
        else:
            x_no_rope = None
            x_rope = x

        shape = [1] * (x_rope.ndim - 2) + [cos.shape[0], cos.shape[1]]
        cos_b = cos.view(*shape)
        sin_b = sin.view(*shape)
        if repeat_freqs > 1:
            cos_b = cos_b.repeat(*([1] * (cos_b.ndim - 2)), repeat_freqs, 1)
            sin_b = sin_b.repeat(*([1] * (sin_b.ndim - 2)), repeat_freqs, 1)

        x_out = _rotate_real(x_rope, cos_b, sin_b).type_as(x).to(x.device)

        if x_no_rope is not None:
            x_out = x_out.view(B, N_heads, repeat_freqs, -1, C)
            x_no_rope = x_no_rope.view(B, N_heads, repeat_freqs, -1, C)
            x_out = torch.cat((x_no_rope, x_out), dim=3).view(B, N_heads, N_tokens, C)
        return x_out

    pe.apply_rotary_enc = apply_rotary_enc
    pe.apply_rotary_enc_v2 = apply_rotary_enc_v2


def _build_model(config: str, ckpt: Optional[str], device: str):
    from sam2.build_sam import build_sam2_video_predictor
    model = build_sam2_video_predictor(
        config_file=config,
        ckpt_path=ckpt,
        device=device,
        mode="eval",
    )
    return model


def export_memory_attention(model, out_dir: str, opset: int = 17):
    mem_attn = model.memory_attention
    d_model = mem_attn.d_model

    # MemoryAttention expects seq-first tensors; it converts to batch-first internally.
    seq_len_curr = 10
    seq_len_mem = 100
    batch_size = 2

    curr = torch.randn(seq_len_curr, batch_size, d_model, device=model.device)
    memory = torch.randn(seq_len_mem, batch_size, d_model, device=model.device)
    curr_pos = torch.randn_like(curr)
    memory_pos = torch.randn_like(memory)

    class MemAttnWrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, curr, memory, curr_pos, memory_pos):
            return self.inner(
                curr=curr,
                memory=memory,
                curr_pos=curr_pos,
                memory_pos=memory_pos,
                num_obj_ptr_tokens=0,
                num_spatial_mem=-1,
            )

    wrapper = MemAttnWrapper(mem_attn).to(model.device).eval()

    output_path = os.path.join(out_dir, "memory_attention.onnx")
    torch.onnx.export(
        wrapper,
        (curr, memory, curr_pos, memory_pos),
        output_path,
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["curr", "memory", "curr_pos", "memory_pos"],
        output_names=["output"],
        dynamic_axes={
            "curr": {0: "seq_curr", 1: "batch"},
            "memory": {0: "seq_mem", 1: "batch"},
            "curr_pos": {0: "seq_curr", 1: "batch"},
            "memory_pos": {0: "seq_mem", 1: "batch"},
            "output": {0: "seq_curr", 1: "batch"},
        },
    )
    return output_path


def export_memory_encoder(model, out_dir: str, opset: int = 17):
    mem_enc = model.memory_encoder
    image_size = model.image_size
    backbone_stride = model.backbone_stride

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
            if pos is None:
                pos = torch.zeros(latents.shape[0], latents.shape[1], latents.shape[2], device=latents.device)
            return latents, pos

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
    parser = argparse.ArgumentParser(description="Export SAM2 components to ONNX (complex-free)")
    parser.add_argument("--config", default="sam2/edgetam.yaml")
    parser.add_argument("--ckpt", default="checkpoints/edgetam.pt")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cuda", "cpu"])
    parser.add_argument("--out_dir", default="onnx_models")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Make RoPE export-safe
    _monkey_patch_rope_to_real_only()

    model = _build_model(args.config, args.ckpt, args.device)

    paths = {}
    paths["memory_attention"] = export_memory_attention(model, args.out_dir, args.opset)
    paths["memory_encoder"] = export_memory_encoder(model, args.out_dir, args.opset)
    perc = export_perceiver(model, args.out_dir, args.opset)
    if perc is not None:
        paths["perceiver"] = perc
    paths["position_encoding"] = export_position_encoding(model, args.out_dir, args.opset)

    print("Exported:")
    for k, v in paths.items():
        print(f"- {k}: {v}")


if __name__ == "__main__":
    main()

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
    memory_pos = torch.randn(batch_size, memory_dim, device=model.device)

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
                num_spatial_mem=-1,
            )

    wrapper = MemAttnWrapper(mem_attn).to(model.device).eval()

    output_path = os.path.join(out_dir, "memory_attention.onnx")
    torch.onnx.export(
        wrapper,
        (curr, memory, curr_pos, memory_pos),
        output_path,
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["curr", "memory", "curr_pos", "memory_pos"],
        output_names=["output"],
        dynamic_axes={
            "curr": {0: "seq_curr", 1: "batch"},
            "memory": {0: "seq_mem", 1: "batch"},
            "curr_pos": {0: "seq_curr", 1: "batch"},
            "memory_pos": {0: "seq_mem", 1: "batch"},
            "output": {0: "seq_curr", 1: "batch"},
        },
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
        default="sam2/edgetam.yaml",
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



