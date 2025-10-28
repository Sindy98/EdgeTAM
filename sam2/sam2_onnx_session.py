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


class SAM2PropagateONNXSession:
    """ONNX session wrapper for SAM2 propagate_in_video functionality."""
    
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
        
        print(f"ONNX propagation session loaded with providers: {self.session.get_providers()}")
        print(f"Input names: {self.input_names}")
        print(f"Output names: {self.output_names}")
    
    def run_inference(
        self,
        current_image: torch.Tensor,
        prev_maskmem_features: torch.Tensor,
        prev_maskmem_pos_enc: torch.Tensor,
        prev_obj_ptr: torch.Tensor,
        prev_object_score_logits: torch.Tensor,
        video_height: torch.Tensor,
        video_width: torch.Tensor,
    ) -> Tuple[torch.Tensor, ...]:
        """
        Run inference using the ONNX session.
        
        Args:
            current_image: Current frame image (3, H, W)
            prev_maskmem_features: Previous memory features (1, C, H, W)
            prev_maskmem_pos_enc: Previous memory pos enc (1, C, H, W)
            prev_obj_ptr: Previous object pointer (1, C)
            prev_object_score_logits: Previous object scores (1, 1)
            video_height: Video height (scalar)
            video_width: Video width (scalar)
            
        Returns:
            Tuple of output tensors: (video_height, video_width, video_res_masks)
        """
        # Convert tensors to numpy arrays for ONNX Runtime
        inputs = {
            "current_image": current_image.detach().cpu().numpy(),
            "prev_maskmem_features": prev_maskmem_features.detach().cpu().numpy(),
            "prev_maskmem_pos_enc": prev_maskmem_pos_enc.detach().cpu().numpy(),
            "prev_obj_ptr": prev_obj_ptr.detach().cpu().numpy(),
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
        prev_maskmem_features: torch.Tensor,
        prev_maskmem_pos_enc: torch.Tensor,
        prev_obj_ptr: torch.Tensor,
        prev_object_score_logits: torch.Tensor,
        video_height: torch.Tensor,
        video_width: torch.Tensor,
    ) -> Tuple[torch.Tensor, ...]:
        """Make the session callable."""
        return self.run_inference(
            current_image, prev_maskmem_features, prev_maskmem_pos_enc,
            prev_obj_ptr, prev_object_score_logits, video_height, video_width
        )


class SAM2PropagateONNXWrapper:
    """Wrapper that integrates ONNX propagation session with SAM2TopLayerPredictor interface."""
    
    def __init__(self, onnx_model_path: str, device: str = "cuda"):
        """
        Initialize the wrapper.
        
        Args:
            onnx_model_path: Path to the ONNX model file
            device: Device to run inference on
        """
        self.onnx_session = SAM2PropagateONNXSession(onnx_model_path, device)
        self.device = device
    
    def propagate_in_video(
        self,
        inference_state: Dict[str, Any],
        start_frame_idx: Optional[int] = None,
        max_frame_num_to_track: Optional[int] = None,
        reverse: bool = False,
    ):
        """
        Propagate the input points across frames to track in the entire video using ONNX.
        
        Args:
            inference_state: The inference state containing all intermediate variables
            start_frame_idx: Starting frame index for propagation (optional)
            max_frame_num_to_track: Maximum number of frames to track (optional)
            reverse: Whether to track in reverse order (optional)
            
        Yields:
            tuple: (frame_idx, obj_ids, video_res_masks) for each frame
        """
        # Prepare inference state (similar to original implementation)
        self._propagate_in_video_preflight(inference_state)

        output_dict = inference_state["output_dict"]
        obj_ids = inference_state["obj_ids"]
        num_frames = inference_state["num_frames"]
        batch_size = len(inference_state["obj_ids"])
        
        if len(output_dict["cond_frame_outputs"]) == 0:
            raise RuntimeError("No points are provided; please add points first")

        # Run propagation for each frame
        for frame_idx in range(1, num_frames):
            # Get current frame image
            current_image = inference_state["images"][frame_idx].squeeze(0)  # (3, H, W)
            
            # Get memory features from previous frame
            prev_frame_idx = frame_idx - 1
            prev_out = None
            
            # Try to get previous output from cond_frame_outputs first, then non_cond_frame_outputs
            for storage_key in ["cond_frame_outputs", "non_cond_frame_outputs"]:
                if prev_frame_idx in output_dict[storage_key]:
                    prev_out = output_dict[storage_key][prev_frame_idx]
                    break
            
            if prev_out is None:
                # No previous frame data, use zeros
                prev_maskmem_features = torch.zeros(1, 512, 64, device=current_image.device)
                prev_maskmem_pos_enc = torch.zeros(1, 512, 64, device=current_image.device)
                prev_obj_ptr = torch.zeros(1, 256, device=current_image.device)
                prev_object_score_logits = torch.zeros(1, 1, device=current_image.device)
            else:
                prev_maskmem_features = prev_out["maskmem_features"].to(current_image.device)
                prev_maskmem_pos_enc = prev_out["maskmem_pos_enc"][0].to(current_image.device) if prev_out["maskmem_pos_enc"] else torch.zeros(1, 512, 64, device=current_image.device)
                prev_obj_ptr = prev_out["obj_ptr"].to(current_image.device)
                prev_object_score_logits = prev_out["object_score_logits"].to(current_image.device)
            
            # Prepare video metadata tensors
            video_height = torch.tensor(inference_state["video_height"], device=current_image.device)
            video_width = torch.tensor(inference_state["video_width"], device=current_image.device)
            
            # Run ONNX inference
            outputs = self.onnx_session(
                current_image=current_image,
                prev_maskmem_features=prev_maskmem_features,
                prev_maskmem_pos_enc=prev_maskmem_pos_enc,
                prev_obj_ptr=prev_obj_ptr,
                prev_object_score_logits=prev_object_score_logits,
                video_height=video_height,
                video_width=video_width,
            )
            
            # Unpack outputs (simplified format)
            (video_height_out, video_width_out, video_res_masks, prev_obj_ptr_out) = outputs
            
            # # For propagation, we need to create dummy outputs for the missing components
            # # since the simplified ONNX model only outputs video_res_masks
            # pred_masks = video_res_masks  # Use video resolution masks as pred_masks
            # maskmem_features = torch.zeros(1, 512, 64, device=current_image.device)
            # maskmem_pos_enc = torch.zeros(1, 512, 64, device=current_image.device)
            # obj_ptr = torch.zeros(1, 256, device=current_image.device)
            # object_score_logits = torch.zeros(1, 1, device=current_image.device)
            
            # # Create consolidated output similar to original implementation
            # storage_key = "non_cond_frame_outputs"  # Propagation frames are non-conditioning
            # consolidated_out = {
            #     "maskmem_features": maskmem_features,
            #     "maskmem_pos_enc": [maskmem_pos_enc],  # Wrap in list for consistency
            #     "pred_masks": pred_masks,
            #     "obj_ptr": obj_ptr,
            #     "object_score_logits": object_score_logits,
            #     "pred_masks_video_res": video_res_masks,  # Add video resolution masks
            # }
            
            # # Store in the main output_dict
            # output_dict[storage_key][frame_idx] = consolidated_out
            
            # # Update consolidated frame indices
            # inference_state["consolidated_frame_inds"][storage_key].add(frame_idx)
            
            # # Store per-object slices in output_dict_per_obj
            # self._add_output_per_object(inference_state, frame_idx, consolidated_out, storage_key)
            
            yield frame_idx, obj_ids, video_res_masks
    
    def _propagate_in_video_preflight(self, inference_state: Dict[str, Any]):
        """Prepare inference_state and consolidate temporary outputs before tracking."""
        # Tracking has started and we don't allow adding new objects until session is reset.
        inference_state["tracking_has_started"] = True
        batch_size = len(inference_state["obj_ids"])

        # Consolidate per-object temporary outputs in "temp_output_dict_per_obj" and
        # add them into "output_dict".
        temp_output_dict_per_obj = inference_state["temp_output_dict_per_obj"]
        output_dict = inference_state["output_dict"]
        consolidated_frame_inds = inference_state["consolidated_frame_inds"]
        
        for is_cond in [False, True]:
            # Separately consolidate conditioning and non-conditioning temp outputs
            storage_key = "cond_frame_outputs" if is_cond else "non_cond_frame_outputs"
            # Find all the frames that contain temporary outputs for any objects
            temp_frame_inds = set()
            for obj_temp_output_dict in temp_output_dict_per_obj.values():
                temp_frame_inds.update(obj_temp_output_dict[storage_key].keys())
            consolidated_frame_inds[storage_key].update(temp_frame_inds)
            
            # For ONNX propagation, we'll skip the complex consolidation
            # and just clear temporary outputs
            for obj_temp_output_dict in temp_output_dict_per_obj.values():
                obj_temp_output_dict[storage_key].clear()

        # Edge case: if an output is added to "cond_frame_outputs", we remove any prior
        # output on the same frame in "non_cond_frame_outputs"
        for frame_idx in output_dict["cond_frame_outputs"]:
            output_dict["non_cond_frame_outputs"].pop(frame_idx, None)
        for obj_output_dict in inference_state["output_dict_per_obj"].values():
            for frame_idx in obj_output_dict["cond_frame_outputs"]:
                obj_output_dict["non_cond_frame_outputs"].pop(frame_idx, None)
        for frame_idx in consolidated_frame_inds["cond_frame_outputs"]:
            consolidated_frame_inds["non_cond_frame_outputs"].discard(frame_idx)
    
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
