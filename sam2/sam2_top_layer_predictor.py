# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import warnings
from collections import OrderedDict
import torch
import numpy as np
from sam2.modeling.sam2_base import NO_OBJ_SCORE
from sam2.utils.misc import concat_points, load_video_frames
from sam2.sam2_onnx_session import SAM2ONNXSession, SAM2PropagateONNXSession


class SAM2TopLayerPredictor:
    """
    Top layer predictor that manages all state and handlers for SAM2 video prediction.
    This class only has two main methods: add_new_points_or_box and propagate_in_video.
    It manages all intermediate variables and state, delegating model operations to SAM2VideoPredictor.
    """
    
    def __init__(
        self,
        onnx_model_path=None,
        onnx_propagate_model_path=None,
    ):
        """
        Initialize the top layer predictor.
        
        Args:
            onnx_model_path: Path to ONNX model file for add_points functionality
            onnx_propagate_model_path: Path to ONNX model file for propagate functionality
        """

        self.fill_hole_area = 8
        self.non_overlap_masks = False
        self.clear_non_cond_mem_around_input = False
        self.clear_non_cond_mem_for_multi_obj = False
        self.add_all_frames_to_correct_as_cond = False
        self.image_size = 1024
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.hidden_dim = 256
        self.non_overlap_masks_for_mem_enc = False
        
        # Initialize ONNX sessions directly
        if onnx_model_path:
            self.onnx_session = SAM2ONNXSession(onnx_model_path, self.device)
        else:
            self.onnx_session = None
        
        if onnx_propagate_model_path:
            self.onnx_propagate_session = SAM2PropagateONNXSession(onnx_propagate_model_path, self.device)
        else:
            self.onnx_propagate_session = None
       

    @torch.inference_mode()
    def add_new_points_or_box(
        self,
        inference_state,
        frame_idx,
        obj_id,
        points=None,
        labels=None,
        clear_old_points=True,
        normalize_coords=True,
        box=None,
    ):
        """
        Add new points or box to a frame and run inference.
        This is one of the two main methods of the top layer predictor.
        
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
        
        # Update inference state with outputs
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
        
        # Store in the main output_dict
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
        

    @torch.inference_mode()
    def propagate_in_video(
        self,
        inference_state,
        start_frame_idx=None,
        max_frame_num_to_track=None,
        reverse=False,
    ):
        """
        Propagate the input points across frames to track in the entire video.
        This is one of the two main methods of the top layer predictor.
        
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
            outputs = self.onnx_propagate_session(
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
            
            yield frame_idx, obj_ids, video_res_masks

    def _propagate_in_video_preflight(self, inference_state):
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

    # State management methods (these are used internally by the main methods)
    
    def _obj_id_to_idx(self, inference_state, obj_id):
        """Map client-side object id to model-side object index."""
        obj_idx = inference_state["obj_id_to_idx"].get(obj_id, None)
        if obj_idx is not None:
            return obj_idx

        # This is a new object id not sent to the server before. We only allow adding
        # new objects *before* the tracking starts.
        allow_new_object = not inference_state["tracking_has_started"]
        if allow_new_object:
            # get the next object slot
            obj_idx = len(inference_state["obj_id_to_idx"])
            inference_state["obj_id_to_idx"][obj_id] = obj_idx
            inference_state["obj_idx_to_id"][obj_idx] = obj_id
            inference_state["obj_ids"] = list(inference_state["obj_id_to_idx"])
            # set up input and output structures for this object
            inference_state["point_inputs_per_obj"][obj_idx] = {}
            inference_state["mask_inputs_per_obj"][obj_idx] = {}
            inference_state["output_dict_per_obj"][obj_idx] = {
                "cond_frame_outputs": {},  # dict containing {frame_idx: <out>}
                "non_cond_frame_outputs": {},  # dict containing {frame_idx: <out>}
            }
            inference_state["temp_output_dict_per_obj"][obj_idx] = {
                "cond_frame_outputs": {},  # dict containing {frame_idx: <out>}
                "non_cond_frame_outputs": {},  # dict containing {frame_idx: <out>}
            }
            return obj_idx
        else:
            raise RuntimeError(
                f"Cannot add new object id {obj_id} after tracking starts. "
                f"All existing object ids: {inference_state['obj_ids']}. "
                f"Please call 'reset_state' to restart from scratch."
            )

    def _obj_idx_to_id(self, inference_state, obj_idx):
        """Map model-side object index to client-side object id."""
        return inference_state["obj_idx_to_id"][obj_idx]

    def _get_obj_num(self, inference_state):
        """Get the total number of unique object ids received so far in this session."""
        return len(inference_state["obj_idx_to_id"])

    def _get_orig_video_res_output(self, inference_state, any_res_masks):
        """
        Resize the object scores to the original video resolution (video_res_masks)
        and apply non-overlapping constraints for final output.
        """
        device = inference_state["device"]
        video_H = inference_state["video_height"]
        video_W = inference_state["video_width"]
        any_res_masks = any_res_masks.to(device, non_blocking=True)
        if any_res_masks.shape[-2:] == (video_H, video_W):
            video_res_masks = any_res_masks
        else:
            video_res_masks = torch.nn.functional.interpolate(
                any_res_masks,
                size=(video_H, video_W),
                mode="bilinear",
                align_corners=False,
            )
        return any_res_masks, video_res_masks

    def _add_output_per_object(
        self, inference_state, frame_idx, current_out, storage_key
    ):
        """
        Split a multi-object output into per-object output slices and add them into
        `output_dict_per_obj`. The resulting slices share the same tensor storage.
        """
        maskmem_features = current_out["maskmem_features"]
        assert maskmem_features is None or isinstance(maskmem_features, torch.Tensor)

        maskmem_pos_enc = current_out["maskmem_pos_enc"]
        assert maskmem_pos_enc is None or isinstance(maskmem_pos_enc, list)

        output_dict_per_obj = inference_state["output_dict_per_obj"]
        for obj_idx, obj_output_dict in output_dict_per_obj.items():
            obj_slice = slice(obj_idx, obj_idx + 1)
            obj_out = {
                "maskmem_features": None,
                "maskmem_pos_enc": None,
                "pred_masks": current_out["pred_masks"][obj_slice],
                "obj_ptr": current_out["obj_ptr"][obj_slice],
                "object_score_logits": current_out["object_score_logits"][obj_slice],
            }
            if maskmem_features is not None:
                obj_out["maskmem_features"] = maskmem_features[obj_slice]
            if maskmem_pos_enc is not None:
                obj_out["maskmem_pos_enc"] = [x[obj_slice] for x in maskmem_pos_enc]
            obj_output_dict[storage_key][frame_idx] = obj_out

