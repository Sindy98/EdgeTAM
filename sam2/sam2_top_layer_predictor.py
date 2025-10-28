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
from sam2.sam2_onnx_session import SAM2AddPointsONNXWrapper, SAM2PropagateONNXWrapper


class SAM2TopLayerPredictor:
    """
    Top layer predictor that manages all state and handlers for SAM2 video prediction.
    This class only has two main methods: add_new_points_or_box and propagate_in_video.
    It manages all intermediate variables and state, delegating model operations to SAM2VideoPredictor.
    """
    
    def __init__(
        self,
        model_predictor,
        fill_hole_area=0,
        non_overlap_masks=False,
        clear_non_cond_mem_around_input=False,
        clear_non_cond_mem_for_multi_obj=False,
        add_all_frames_to_correct_as_cond=False,
        onnx_model_path=None,
        use_onnx=False,
        onnx_propagate_model_path=None,
        use_onnx_propagate=False,
    ):
        """
        Initialize the top layer predictor.
        
        Args:
            model_predictor: The underlying SAM2VideoPredictor model
            fill_hole_area: Area threshold for filling holes in masks
            non_overlap_masks: Whether to apply non-overlapping constraints
            clear_non_cond_mem_around_input: Whether to clear non-conditioning memory
            clear_non_cond_mem_for_multi_obj: Whether to clear memory for multi-object
            add_all_frames_to_correct_as_cond: Whether to add correction frames as conditioning
            onnx_model_path: Path to ONNX model file for add_points functionality
            use_onnx: Whether to use ONNX session for add_points instead of original model
            onnx_propagate_model_path: Path to ONNX model file for propagate functionality
            use_onnx_propagate: Whether to use ONNX session for propagate instead of original model
        """
        self.model_predictor = model_predictor
        self.fill_hole_area = fill_hole_area
        self.non_overlap_masks = non_overlap_masks
        self.clear_non_cond_mem_around_input = clear_non_cond_mem_around_input
        self.clear_non_cond_mem_for_multi_obj = clear_non_cond_mem_for_multi_obj
        self.add_all_frames_to_correct_as_cond = add_all_frames_to_correct_as_cond
        self.use_onnx = use_onnx
        self.use_onnx_propagate = use_onnx_propagate
        
        # Store configuration for direct use
        self.image_size = model_predictor.image_size
        self.device = model_predictor.device
        self.hidden_dim = model_predictor.hidden_dim
        self.non_overlap_masks_for_mem_enc = getattr(model_predictor, 'non_overlap_masks_for_mem_enc', False)
        
        # Initialize ONNX wrappers if requested
        if self.use_onnx:
            if onnx_model_path is None:
                raise ValueError("onnx_model_path must be provided when use_onnx=True")
            self.onnx_wrapper = SAM2AddPointsONNXWrapper(onnx_model_path, self.device)
        else:
            self.onnx_wrapper = None
            
        if self.use_onnx_propagate:
            if onnx_propagate_model_path is None:
                raise ValueError("onnx_propagate_model_path must be provided when use_onnx_propagate=True")
            self.onnx_propagate_wrapper = SAM2PropagateONNXWrapper(onnx_propagate_model_path, self.device)
        else:
            self.onnx_propagate_wrapper = None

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
        # Use ONNX session if enabled, otherwise delegate to original model
        if self.use_onnx and self.onnx_wrapper is not None:
            return self.onnx_wrapper.add_new_points_or_box(
                inference_state=inference_state,
                frame_idx=frame_idx,
                obj_id=obj_id,
                points=points,
                labels=labels,
                clear_old_points=clear_old_points,
                normalize_coords=normalize_coords,
                box=box,
            )
        else:
            # Delegate to the model predictor's add_new_points_or_box method
            return self.model_predictor.add_new_points_or_box(
                inference_state=inference_state,
                frame_idx=frame_idx,
                obj_id=obj_id,
                points=points,
                labels=labels,
                clear_old_points=clear_old_points,
                normalize_coords=normalize_coords,
                box=box,
            )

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
        # Use ONNX propagation if enabled, otherwise delegate to original model
        if self.use_onnx_propagate and self.onnx_propagate_wrapper is not None:
            yield from self.onnx_propagate_wrapper.propagate_in_video(
                inference_state=inference_state,
                start_frame_idx=start_frame_idx,
                max_frame_num_to_track=max_frame_num_to_track,
                reverse=reverse,
            )
        else:
            # Delegate to the model predictor's propagate_in_video method
            yield from self.model_predictor.propagate_in_video(
                inference_state=inference_state,
                start_frame_idx=start_frame_idx,
                max_frame_num_to_track=max_frame_num_to_track,
                reverse=reverse,
            )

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

    # Delegate model-specific methods to the underlying model predictor
    def __getattr__(self, name):
        """Delegate unknown attributes to the model predictor."""
        return getattr(self.model_predictor, name)
