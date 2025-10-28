import argparse
import os
from typing import Optional, Tuple, Dict, Any
import torch
import torch.nn as nn
import numpy as np
from collections import OrderedDict

from sam2.build_sam import build_sam2_video_predictor
from sam2.sam2_top_layer_predictor import SAM2TopLayerPredictor
from device_consistency_fix import wrap_for_onnx_export, ensure_model_on_device


class AddPointsONNXWrapper(nn.Module):
    """ONNX wrapper for add_new_points_or_box that properly handles inference state."""
    
    def __init__(self, predictor: SAM2TopLayerPredictor):
        super().__init__()
        self.predictor = predictor
        self.image_size = predictor.image_size
        self.device = predictor.device
        
    def forward(self, 
                # Current frame inputs
                current_image: torch.Tensor,
                points: torch.Tensor,
                labels: torch.Tensor,
                
                # Video metadata
                video_height: torch.Tensor,
                video_width: torch.Tensor):
        """
        Forward pass for add_new_points_or_box with proper state management.
        
        Args:
            current_image: Current frame image (3, H, W)
            frame_idx: Frame index (scalar)
            obj_id: Object ID (scalar)
            points: Point coordinates (1, N, 2) - normalized to [0, 1]
            labels: Point labels (1, N) - 1 for positive, 0 for negative
            prev_pred_masks: Previous mask logits (1, 1, H, W) or zeros if None
            prev_maskmem_features: Previous memory features (1, C, H, W) or zeros if None
            prev_maskmem_pos_enc: Previous memory pos enc (1, C, H, W) or zeros if None
            prev_obj_ptr: Previous object pointer (1, C) or zeros if None
            prev_object_score_logits: Previous object scores (1, 1) or zeros if None
            video_height: Video height (scalar)
            video_width: Video width (scalar)
            num_frames: Number of frames (scalar)
            is_init_cond_frame: Whether this is initial conditioning frame (scalar)
            is_cond: Whether this is a conditioning frame (scalar)
            reverse: Whether tracking in reverse (scalar)
            run_mem_encoder: Whether to run memory encoder (scalar)
        """
        with torch.no_grad():
            obj_id_val = 0
            num_frames_val = 1

            # Ensure input image doesn't require gradients
            current_image = current_image.detach()
            
            # Create minimal inference state
            inference_state = self._create_inference_state(
                current_image, video_height, video_width,
            )
            
            # Process points - avoid unnecessary CPU transfers and conversions
            points_normalized = points.squeeze(0) * self.image_size  # (N, 2)
            labels_squeezed = labels.squeeze(0)  # (N,)
            
            # Create point inputs directly on device
            point_inputs = {
                "point_coords": points_normalized.unsqueeze(0).detach(),
                "point_labels": labels_squeezed.unsqueeze(0).detach()
            }
            
            # Set up object state
            obj_idx = 0  # For single object case
            inference_state["obj_id_to_idx"][obj_id_val] = obj_idx
            inference_state["obj_idx_to_id"][obj_idx] = obj_id_val
            inference_state["obj_ids"] = [obj_id_val]
            
            # Initialize output structures
            inference_state["output_dict_per_obj"][obj_idx] = {
                "cond_frame_outputs": {},
                "non_cond_frame_outputs": {},
            }
            inference_state["temp_output_dict_per_obj"][obj_idx] = {
                "cond_frame_outputs": {},
                "non_cond_frame_outputs": {},
            }
            


            # Get previous mask logits for SAM
            prev_sam_mask_logits = None
            
            # Run single frame inference
            current_out, _ = self.predictor.model_predictor._run_single_frame_inference(
                inference_state=inference_state,
                output_dict=inference_state["output_dict_per_obj"][obj_idx],
                frame_idx=0,
                batch_size=1,
                is_init_cond_frame=True,
                point_inputs=point_inputs,
                mask_inputs=None,
                reverse=False,
                run_mem_encoder=True,
                prev_sam_mask_logits=prev_sam_mask_logits,
            )
            
            # Process output
            obj_ids = [obj_id_val]
            _, video_res_masks = self.predictor.model_predictor._get_orig_video_res_output(
                inference_state, current_out["pred_masks"]
            )
            
            return (
                video_height,
                video_width,
                video_res_masks.detach().requires_grad_(False),
                current_out["pred_masks"].detach().requires_grad_(False),
                current_out["maskmem_features"].detach().float().requires_grad_(False) if current_out["maskmem_features"] is not None else torch.zeros(1, 64, 32, 32, dtype=torch.float32, device=self.device, requires_grad=False),
                current_out["maskmem_pos_enc"][0].detach().float().requires_grad_(False) if current_out["maskmem_pos_enc"] is not None else torch.zeros(1, 64, 32, 32, dtype=torch.float32, device=self.device, requires_grad=False),
                current_out["obj_ptr"].detach().requires_grad_(False),
                current_out["object_score_logits"].detach().requires_grad_(False)
            )

    def _create_inference_state(self, image: torch.Tensor, video_height: int, video_width: int) -> Dict[str, Any]:
        """Create a minimal inference state for the session."""
        # Ensure image doesn't require gradients
        image = image.detach().requires_grad_(False)
        
        inference_state = {
            "images": image.unsqueeze(0).to(self.device).requires_grad_(False),  # (1, 1, 3, H, W)
            "num_frames": 1,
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
            "tracking_has_started": False,
            "frames_already_tracked": {},
        }
        return inference_state


def export_add_points_onnx(model, out_dir: str, opset: int = 17) -> str:
    """Export the add_new_points_or_box session to ONNX."""
    # Create wrapper and ensure no gradients
    wrapper = AddPointsONNXWrapper(model).eval()
    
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
    batch_size = 1
    num_points = 3
    image_size = model.image_size
    video_height = 256.0
    video_width = 256.0
    
    # Current frame inputs (ensure no gradients)
    current_image = torch.randn(3, image_size, image_size, dtype=torch.float64, device=model.device, requires_grad=False)
    points = torch.rand(batch_size, num_points, 2, device=model.device, requires_grad=False)  # Normalized to [0, 1]
    labels = torch.randint(0, 2, (batch_size, num_points), device=model.device, requires_grad=False)
    
    # Video metadata (ensure no gradients and int64 for ONNX compatibility)
    video_height_tensor = torch.tensor(video_height, device=model.device, requires_grad=False)
    video_width_tensor = torch.tensor(video_width, device=model.device, requires_grad=False)

    
    # Export to ONNX
    output_path = os.path.join(out_dir, "add_points_onnx.onnx")
    
    # Prepare input tuple
    input_tuple = (current_image, points, labels,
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
            "current_image", "points", "labels",
            "video_height", "video_width"
        ],
        output_names=[
            "video_height_ori","video_width_ori", "video_res_masks", "pred_masks",
            "maskmem_features", "maskmem_pos_enc", "obj_ptr", "object_score_logits"
        ],
        dynamic_axes={
            "current_image": {0: "batch_size"},
            "points": {1: "num_points"},
            "labels": {1: "num_points"},
            "video_res_masks": {0: "batch_size", 1: "num_objects"},
            "pred_masks": {0: "batch_size", 1: "num_objects"}
        },
        verbose=False
    )

    
    return output_path



def main():
    parser = argparse.ArgumentParser(description="Export add_new_points_or_box to ONNX")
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

    os.makedirs(args.out_dir, exist_ok=True)

    # Build the model
    model = build_sam2_video_predictor(
        config_file=args.config,
        ckpt_path=args.ckpt,
        device=args.device,
        mode="eval",
    )
    
    # Create the top layer predictor
    top_layer_predictor = SAM2TopLayerPredictor(
        model,
        fill_hole_area=model.fill_hole_area,
        non_overlap_masks=model.non_overlap_masks,
        clear_non_cond_mem_around_input=model.clear_non_cond_mem_around_input,
    )

    # Export the session
    output_path = export_add_points_onnx(top_layer_predictor, args.out_dir, args.opset)
    print(f"\nSuccessfully exported add_new_points_or_box to: {output_path}")


if __name__ == "__main__":
    main()
