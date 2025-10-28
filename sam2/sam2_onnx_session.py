# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import torch
import numpy as np
from typing import Optional, Tuple, Dict, Any
import onnxruntime as ort


class SAM2ONNXSession:
    """ONNX session wrapper for SAM2 add_points functionality."""
    
    def __init__(self, onnx_model_path: str, device: str = "cuda"):
        """
        Initialize the ONNX session.
        
        Args:
            onnx_model_path: Path to the ONNX model file
            device: Device to run inference on ("cuda" or "cpu")
        """
        self.onnx_model_path = onnx_model_path
        self.device = device
        
        # Set up ONNX Runtime providers
        if device == "cuda" and torch.cuda.is_available():
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        else:
            providers = ['CPUExecutionProvider']
            
        # Create ONNX Runtime session
        self.session = ort.InferenceSession(
            onnx_model_path,
            providers=providers
        )
        
        # Get input/output names
        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.output_names = [out.name for out in self.session.get_outputs()]
        
        print(f"ONNX session loaded with providers: {self.session.get_providers()}")
        print(f"Input names: {self.input_names}")
        print(f"Output names: {self.output_names}")
    
    def run_inference(
        self,
        current_image: torch.Tensor,
        points: torch.Tensor,
        labels: torch.Tensor,
        video_height: torch.Tensor,
        video_width: torch.Tensor,
    ) -> Tuple[torch.Tensor, ...]:
        """
        Run inference using the ONNX session.
        
        Args:
            current_image: Current frame image (3, H, W)
            points: Point coordinates (1, N, 2) - normalized to [0, 1]
            labels: Point labels (1, N) - 1 for positive, 0 for negative
            video_height: Video height (scalar)
            video_width: Video width (scalar)
            
        Returns:
            Tuple of output tensors: (video_height, video_width, video_res_masks, 
                                    pred_masks, maskmem_features, maskmem_pos_enc, 
                                    obj_ptr, object_score_logits)
        """
        # Convert tensors to numpy arrays for ONNX Runtime
        inputs = {
            "current_image": current_image.detach().cpu().numpy(),
            "points": points.detach().cpu().numpy(),
            "labels": labels.detach().cpu().numpy(),
            "video_height": video_height.detach().cpu().numpy().astype(np.float32),
            "video_width": video_width.detach().cpu().numpy().astype(np.float32),
        }
        
        # Run inference
        outputs = self.session.run(self.output_names, inputs)
        
        # Convert outputs back to tensors on the appropriate device
        output_tensors = []
        for i, output_name in enumerate(self.output_names):
            tensor = torch.from_numpy(outputs[i]).to(self.device)
            output_tensors.append(tensor)
        
        return tuple(output_tensors)
    
    def __call__(
        self,
        current_image: torch.Tensor,
        points: torch.Tensor,
        labels: torch.Tensor,
        video_height: torch.Tensor,
        video_width: torch.Tensor,
    ) -> Tuple[torch.Tensor, ...]:
        """Make the session callable."""
        return self.run_inference(
            current_image, points, labels, video_height, video_width
        )


class SAM2AddPointsONNXWrapper:
    """Wrapper that integrates ONNX session with SAM2TopLayerPredictor interface."""
    
    def __init__(self, onnx_model_path: str, device: str = "cuda"):
        """
        Initialize the wrapper.
        
        Args:
            onnx_model_path: Path to the ONNX model file
            device: Device to run inference on
        """
        self.onnx_session = SAM2ONNXSession(onnx_model_path, device)
        self.device = device
    
    def add_new_points_or_box(
        self,
        inference_state: Dict[str, Any],
        frame_idx: int,
        obj_id: int,
        points: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        clear_old_points: bool = True,
        normalize_coords: bool = True,
        box: Optional[torch.Tensor] = None,
    ) -> Tuple[int, list, torch.Tensor]:
        """
        Add new points or box using ONNX session.
        
        Args:
            inference_state: The inference state containing all intermediate variables
            frame_idx: Index of the frame to add points/box to
            obj_id: Object ID for the points/box
            points: Point coordinates (optional)
            labels: Point labels (optional)
            clear_old_points: Whether to clear existing points
            normalize_coords: Whether to normalize coordinates
            box: Bounding box coordinates (optional)
            
        Returns:
            tuple: (frame_idx, obj_ids, video_res_masks)
        """
        # Get current frame image
        current_image = inference_state["images"][frame_idx].squeeze(0)  # (3, H, W)
        
        # Process points/box inputs
        if points is None and box is None:
            raise ValueError("At least one of points or box must be provided")
        
        if points is None:
            points = torch.zeros(0, 2, dtype=torch.float32, device=self.device)
        elif not isinstance(points, torch.Tensor):
            points = torch.tensor(points, dtype=torch.float32, device=self.device)
            
        if labels is None:
            labels = torch.zeros(0, dtype=torch.int64, device=self.device)
        elif not isinstance(labels, torch.Tensor):
            labels = torch.tensor(labels, dtype=torch.int64, device=self.device)

        # Add batch dimension if needed
        if points.dim() == 2:
            points = points.unsqueeze(0)  # (1, N, 2)
            labels = labels.unsqueeze(0)  # (1, N)
        
        # Handle box input
        if box is not None:
            if not clear_old_points:
                raise ValueError(
                    "Cannot add box without clearing old points, since "
                    "box prompt must be provided before any point prompt"
                )
            if not isinstance(box, torch.Tensor):
                box = torch.tensor(box, dtype=torch.float32, device=self.device)
            box_coords = box.reshape(1, 2, 2)
            box_labels = torch.tensor([2, 3], dtype=torch.int32, device=self.device)
            box_labels = box_labels.reshape(1, 2)
            points = torch.cat([box_coords, points], dim=1)
            labels = torch.cat([box_labels, labels], dim=1)
        
        # Normalize coordinates if needed
        if normalize_coords:
            video_H = inference_state["video_height"]
            video_W = inference_state["video_width"]
            points = points / torch.tensor([video_W, video_H], device=self.device)
        
        # Prepare video metadata tensors
        video_height = torch.tensor(inference_state["video_height"], device=self.device)
        video_width = torch.tensor(inference_state["video_width"], device=self.device)
        
        # Run ONNX inference
        outputs = self.onnx_session(
            current_image=current_image,
            points=points,
            labels=labels,
            video_height=video_height,
            video_width=video_width,
        )
        
        # Unpack outputs
        (video_height_out, video_width_out, video_res_masks, 
         pred_masks, maskmem_features, maskmem_pos_enc, 
         obj_ptr, object_score_logits) = outputs
        
        # Update inference state with outputs (similar to original implementation)
        obj_idx = self._obj_id_to_idx(inference_state, obj_id)
        
        # Determine if this is an initial conditioning frame
        is_init_cond_frame = frame_idx not in inference_state["frames_already_tracked"]
        is_cond = is_init_cond_frame  # Assuming initial conditioning frame
        storage_key = "cond_frame_outputs" if is_cond else "non_cond_frame_outputs"
        
        # Create consolidated output similar to original implementation
        consolidated_out = {
            "maskmem_features": maskmem_features,
            "maskmem_pos_enc": [maskmem_pos_enc],  # Wrap in list for consistency
            "pred_masks": pred_masks,
            "obj_ptr": obj_ptr,
            "object_score_logits": object_score_logits,
            "pred_masks_video_res": video_res_masks,  # Add video resolution masks
        }
        
        # Store in the main output_dict (this was missing!)
        inference_state["output_dict"][storage_key][frame_idx] = consolidated_out
        
        # Update consolidated frame indices
        inference_state["consolidated_frame_inds"][storage_key].add(frame_idx)
        
        # Store per-object slices in output_dict_per_obj
        self._add_output_per_object(inference_state, frame_idx, consolidated_out, storage_key)
        
        # Mark frame as tracked
        inference_state["frames_already_tracked"][frame_idx] = {
            "reverse": False,
            "obj_ids": [obj_id]
        }
        
        return frame_idx, [obj_id], video_res_masks
    
    def _add_output_per_object(self, inference_state: Dict[str, Any], frame_idx: int, consolidated_out: Dict[str, Any], storage_key: str):
        """
        Split a multi-object output into per-object output slices and add them into
        `output_dict_per_obj`. The resulting slices share the same tensor storage.
        """
        maskmem_features = consolidated_out["maskmem_features"]
        maskmem_pos_enc = consolidated_out["maskmem_pos_enc"]
        
        output_dict_per_obj = inference_state["output_dict_per_obj"]
        for obj_idx, obj_output_dict in output_dict_per_obj.items():
            obj_slice = slice(obj_idx, obj_idx + 1)
            obj_out = {
                "maskmem_features": None,
                "maskmem_pos_enc": None,
                "pred_masks": consolidated_out["pred_masks"][obj_slice],
                "obj_ptr": consolidated_out["obj_ptr"][obj_slice],
                "object_score_logits": consolidated_out["object_score_logits"][obj_slice],
            }
            if maskmem_features is not None:
                obj_out["maskmem_features"] = maskmem_features[obj_slice]
            if maskmem_pos_enc is not None:
                obj_out["maskmem_pos_enc"] = [x[obj_slice] for x in maskmem_pos_enc]
            obj_output_dict[storage_key][frame_idx] = obj_out
    
    def _obj_id_to_idx(self, inference_state: Dict[str, Any], obj_id: int) -> int:
        """Map client-side object id to model-side object index."""
        obj_idx = inference_state["obj_id_to_idx"].get(obj_id, None)
        if obj_idx is not None:
            return obj_idx

        # This is a new object id not sent to the server before
        allow_new_object = not inference_state["tracking_has_started"]
        if allow_new_object:
            # Get the next object slot
            obj_idx = len(inference_state["obj_id_to_idx"])
            inference_state["obj_id_to_idx"][obj_id] = obj_idx
            inference_state["obj_idx_to_id"][obj_idx] = obj_id
            inference_state["obj_ids"] = list(inference_state["obj_id_to_idx"])
            # Set up input and output structures for this object
            inference_state["point_inputs_per_obj"][obj_idx] = {}
            inference_state["mask_inputs_per_obj"][obj_idx] = {}
            inference_state["output_dict_per_obj"][obj_idx] = {
                "cond_frame_outputs": {},
                "non_cond_frame_outputs": {},
            }
            inference_state["temp_output_dict_per_obj"][obj_idx] = {
                "cond_frame_outputs": {},
                "non_cond_frame_outputs": {},
            }
            return obj_idx
        else:
            raise RuntimeError(
                f"Cannot add new object id {obj_id} after tracking starts. "
                f"All existing object ids: {inference_state['obj_ids']}. "
                f"Please call 'reset_state' to restart from scratch."
            )
