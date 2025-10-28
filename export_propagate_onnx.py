import argparse
import os
from typing import Optional, Tuple, Dict, Any
import torch
import torch.nn as nn
import numpy as np
from collections import OrderedDict

from sam2.build_sam import build_sam2_video_predictor
from sam2.sam2_video_predictor import SAM2VideoPredictor
from device_consistency_fix import wrap_for_onnx_export, ensure_model_on_device


class PropagateONNXWrapper(nn.Module):
    """ONNX wrapper for propagate_in_video that handles single frame tracking with memory."""
    
    def __init__(self, predictor: SAM2VideoPredictor):
        super().__init__()
        self.predictor = predictor
        self.image_size = predictor.image_size
        self.device = predictor.device
        
    def forward(self, 
                # Current frame inputs
                current_image: torch.Tensor,
                
                # Memory features from previous frames
                prev_maskmem_features: torch.Tensor,
                prev_maskmem_pos_enc: torch.Tensor,
                prev_obj_ptr: torch.Tensor,
                prev_object_score_logits: torch.Tensor,
                
                # Video metadata
                video_height: torch.Tensor,
                video_width: torch.Tensor,
               ):

            # Create a minimal inference state for this frame
        inference_state = self._create_inference_state(
            current_image, video_height, video_width
        )
        
        # Set up object tracking state
        obj_id = 0
        obj_idx = 0
        inference_state["obj_id_to_idx"][obj_id] = obj_idx
        inference_state["obj_idx_to_id"][obj_idx] = obj_id
        inference_state["obj_ids"] = [obj_id]
        
        # Set up output structures
        inference_state["output_dict_per_obj"][obj_idx] = {
            "cond_frame_outputs": {},
            "non_cond_frame_outputs": {},
        }
        inference_state["temp_output_dict_per_obj"][obj_idx] = {
            "cond_frame_outputs": {},
            "non_cond_frame_outputs": {},
        }
        
        # Set up previous frame output (simulating memory from previous frames)
        prev_frame_idx = 0
        inference_state["output_dict_per_obj"][obj_idx]["cond_frame_outputs"][prev_frame_idx] = {
            "pred_masks": torch.zeros(1, 1, 64, 64, device=current_image.device),
            "maskmem_features": prev_maskmem_features.to(current_image.device),
            "maskmem_pos_enc": [prev_maskmem_pos_enc.to(current_image.device)],
            "obj_ptr": prev_obj_ptr.to(current_image.device),
            "object_score_logits": prev_object_score_logits.to(current_image.device),
        }
    

        inference_state["frames_already_tracked"][prev_frame_idx] = {
            "reverse": False,
            "obj_ids": [obj_id]
        }
        
        # Run single frame inference for propagation
        current_out, _ = self.predictor._run_single_frame_inference(
            inference_state=inference_state,
            output_dict=inference_state["output_dict_per_obj"][obj_idx],
            frame_idx=1,
            batch_size=1,
            is_init_cond_frame=False,  # This is propagation, not initial conditioning
            point_inputs=None,
            mask_inputs=None,
            reverse=False,
            run_mem_encoder=True,
            prev_sam_mask_logits=None,
        )
        
        # Process output
        obj_ids = [obj_id]
        _, video_res_masks = self.predictor._get_orig_video_res_output(
            inference_state, current_out["pred_masks"]
        )
        
        return (
            video_height,
            video_width,
            video_res_masks.detach().requires_grad_(False)
        )

    def _create_inference_state(self, image: torch.Tensor, video_height: int, video_width: int) -> Dict[str, Any]:
        """Create a minimal inference state for the session."""
        # Ensure image doesn't require gradients and is on the correct device
        image = image.detach().requires_grad_(False).to(self.device)
        image_copy = image.clone().detach().requires_grad_(False).to(self.device)
        images_tensor = torch.stack([image_copy, image_copy]).to(self.device)
        
        inference_state = {
            "images": images_tensor,
            "num_frames": 2,  # Current frame + previous frame
            "offload_video_to_cpu": False,
            "offload_state_to_cpu": False,
            "device": self.device,
            "storage_device": self.device,
            "point_inputs_per_obj": {},
            "mask_inputs_per_obj": {},
            "cached_features": {},
            "constants": {},
            "obj_id_to_idx": OrderedDict(),
            "obj_idx_to_id": OrderedDict(),
            "obj_ids": [],
            "output_dict": {
                "cond_frame_outputs": {},
                "non_cond_frame_outputs": {},
            },
            "output_dict_per_obj": {},
            "temp_output_dict_per_obj": {},
            "consolidated_frame_inds": {
                "cond_frame_outputs": set(),
                "non_cond_frame_outputs": set(),
            },
            "video_height": int(video_height.item() if isinstance(video_height, torch.Tensor) else video_height),
            "video_width": int(video_width.item() if isinstance(video_width, torch.Tensor) else video_width),
            "tracking_has_started": True,  # We're in propagation mode
            "frames_already_tracked": {},
        }
        return inference_state


def export_propagate_onnx(model, out_dir: str, opset: int = 17) -> str:
    """Export the propagate_in_video session to ONNX."""
    # Create wrapper and ensure no gradients
    wrapper = PropagateONNXWrapper(model).eval()
    
    # Disable gradients for all parameters in the entire model hierarchy
    for param in wrapper.parameters():
        param.requires_grad = False
    
    # Also disable gradients for the underlying predictor model
    for param in wrapper.predictor.parameters():
        param.requires_grad = False
    
    # Disable gradients for all submodules
    for module in wrapper.modules():
        for param in module.parameters():
            param.requires_grad = False
    
    # Create dummy inputs
    image_size = model.image_size
    video_height = 256.0
    video_width = 256.0

    
    # Current frame inputs (ensure no gradients)
    current_image = torch.randn(3, image_size, image_size, dtype=torch.float64, device=model.device, requires_grad=False)
    
    # Memory features from previous frame
    prev_maskmem_features = torch.randn(1, 512, 64, dtype=torch.float32, device=model.device, requires_grad=False)
    prev_maskmem_pos_enc = torch.randn(1, 512, 64, dtype=torch.float32, device=model.device, requires_grad=False)
    prev_obj_ptr = torch.randn(1, 256, dtype=torch.float32, device=model.device, requires_grad=False)
    prev_object_score_logits = torch.randn(1, 1, dtype=torch.float32, device=model.device, requires_grad=False)
    
    # Video metadata (ensure no gradients and int64 for ONNX compatibility)
    video_height_tensor = torch.tensor(video_height, device=model.device, requires_grad=False)
    video_width_tensor = torch.tensor(video_width, device=model.device, requires_grad=False)

    # Export to ONNX
    output_path = os.path.join(out_dir, "propagate_onnx.onnx")
    
    # Prepare input tuple
    input_tuple = (current_image, prev_maskmem_features, prev_maskmem_pos_enc, 
                   prev_obj_ptr, prev_object_score_logits,
                   video_height_tensor, video_width_tensor)
    
    # Set the model to eval mode and disable gradients globally
    wrapper.eval()
    torch.set_grad_enabled(False)

    torch.onnx.export(
        wrapper,
        input_tuple,
        output_path,
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=[
            "current_image", "prev_maskmem_features", "prev_maskmem_pos_enc",
            "prev_obj_ptr", "prev_object_score_logits",
            "video_height", "video_width"
        ],
        output_names=[
            "video_height_ori", "video_width_ori", "video_res_masks"
        ],
        dynamic_axes={
            "current_image": {0: "batch_size"},
            "video_res_masks": {0: "batch_size", 1: "num_objects"}
        },
        verbose=False
    )

    return output_path


def main():
    parser = argparse.ArgumentParser(description="Export propagate_in_video to ONNX")
    parser.add_argument(
        "--config",
        default="edgetam.yaml",
        help="Hydra config file path",
    )
    parser.add_argument(
        "--ckpt",
        default="checkpoints/edgetam.pt",
        help="Path to checkpoint file",
    )
    parser.add_argument(
        "--out_dir",
        default="onnx_models",
        help="Output directory for ONNX model",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset version",
    )
    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.out_dir, exist_ok=True)

    # Load model
    print("Loading model...")
    model = build_sam2_video_predictor(args.config, args.ckpt)
    model = model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    # Export to ONNX
    print("Exporting to ONNX...")
    output_path = export_propagate_onnx(model, args.out_dir, args.opset)
    print(f"ONNX model exported to: {output_path}")


if __name__ == "__main__":
    main()
