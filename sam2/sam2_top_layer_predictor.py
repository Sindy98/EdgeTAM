# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import warnings
from collections import OrderedDict
import torch
import numpy as np

from sam2.utils.video_state_manager import VideoStateManager
from sam2.utils.video_input_handler import VideoInputHandler
from sam2.utils.video_output_processor import VideoOutputProcessor
from sam2.utils.video_propagation_manager import VideoPropagationManager
from sam2.utils.video_object_manager import VideoObjectManager


class SAM2TopLayerPredictor:
    """Top layer predictor that manages all state and handlers for SAM2 video prediction."""
    
    def __init__(
        self,
        model_predictor,
        fill_hole_area=0,
        non_overlap_masks=False,
        clear_non_cond_mem_around_input=False,
        clear_non_cond_mem_for_multi_obj=False,
        add_all_frames_to_correct_as_cond=False,
    ):
        """
        Initialize the top layer predictor.
        
        Args:
            model_predictor: The underlying model predictor (torch or ONNX)
            fill_hole_area: Area threshold for filling holes in masks
            non_overlap_masks: Whether to apply non-overlapping constraints
            clear_non_cond_mem_around_input: Whether to clear non-conditioning memory
            clear_non_cond_mem_for_multi_obj: Whether to clear memory for multi-object
            add_all_frames_to_correct_as_cond: Whether to add correction frames as conditioning
        """
        self.model_predictor = model_predictor
        self.fill_hole_area = fill_hole_area
        self.non_overlap_masks = non_overlap_masks
        self.clear_non_cond_mem_around_input = clear_non_cond_mem_around_input
        self.clear_non_cond_mem_for_multi_obj = clear_non_cond_mem_for_multi_obj
        self.add_all_frames_to_correct_as_cond = add_all_frames_to_correct_as_cond
        
        # Initialize utility managers
        self.state_manager = VideoStateManager(
            model_predictor.image_size, model_predictor.device
        )
        self.input_handler = VideoInputHandler(
            model_predictor.image_size, model_predictor.device
        )
        self.output_processor = VideoOutputProcessor(
            model_predictor.image_size, 
            model_predictor.device, 
            model_predictor.hidden_dim,
            getattr(model_predictor, 'non_overlap_masks_for_mem_enc', False)
        )
        self.propagation_manager = VideoPropagationManager(
            clear_non_cond_mem_around_input, clear_non_cond_mem_for_multi_obj
        )
        self.object_manager = VideoObjectManager(
            model_predictor._get_maskmem_pos_enc
        )
    
    @torch.inference_mode()
    def init_state(
        self,
        video_path=None,
        images_ori=None,
        offload_video_to_cpu=False,
        offload_state_to_cpu=False,
        async_loading_frames=False,
    ):
        """Initialize an inference state from video path or images."""
        if video_path is not None:
            inference_state = self.state_manager.init_state_from_video(
                video_path, offload_video_to_cpu, offload_state_to_cpu, async_loading_frames
            )
        elif images_ori is not None:
            inference_state = self.state_manager.init_state_from_images(
                images_ori, offload_video_to_cpu, offload_state_to_cpu, async_loading_frames
            )
        else:
            raise ValueError("Either video_path or images_ori must be provided")
        
        # Warm up the model and cache the image feature on frame 0
        self.model_predictor._get_image_feature(inference_state, frame_idx=0, batch_size=1)
        return inference_state
    
    def _obj_id_to_idx(self, inference_state, obj_id):
        """Map client-side object id to model-side object index."""
        return self.state_manager._obj_id_to_idx(inference_state, obj_id)

    def _obj_idx_to_id(self, inference_state, obj_idx):
        """Map model-side object index to client-side object id."""
        return self.state_manager._obj_idx_to_id(inference_state, obj_idx)

    def _get_obj_num(self, inference_state):
        """Get the total number of unique object ids received so far in this session."""
        return self.state_manager._get_obj_num(inference_state)
    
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
        """Add new points to a frame."""
        # Process input using input handler
        point_inputs = self.input_handler.add_new_points_or_box(
            inference_state, frame_idx, obj_id, points, labels, 
            clear_old_points, normalize_coords, box, self.state_manager
        )
        
        # If this frame hasn't been tracked before, we treat it as an initial conditioning
        # frame, meaning that the inputs points are to generate segments on this frame without
        # using any memory from other frames, like in SAM. Otherwise (if it has been tracked),
        # the input points will be used to correct the already tracked masks.
        is_init_cond_frame = frame_idx not in inference_state["frames_already_tracked"]
        # whether to track in reverse time order
        if is_init_cond_frame:
            reverse = False
        else:
            reverse = inference_state["frames_already_tracked"][frame_idx]["reverse"]
        
        obj_idx = self._obj_id_to_idx(inference_state, obj_id)
        obj_output_dict = inference_state["output_dict_per_obj"][obj_idx]
        obj_temp_output_dict = inference_state["temp_output_dict_per_obj"][obj_idx]
        # Add a frame to conditioning output if it's an initial conditioning frame or
        # if the model sees all frames receiving clicks/mask as conditioning frames.
        is_cond = is_init_cond_frame or self.add_all_frames_to_correct_as_cond
        storage_key = "cond_frame_outputs" if is_cond else "non_cond_frame_outputs"

        # Get any previously predicted mask logits on this object and feed it along with
        # the new clicks into the SAM mask decoder.
        prev_sam_mask_logits = None
        # lookup temporary output dict first, which contains the most recent output
        # (if not found, then lookup conditioning and non-conditioning frame output)
        prev_out = obj_temp_output_dict[storage_key].get(frame_idx)
        if prev_out is None:
            prev_out = obj_output_dict["cond_frame_outputs"].get(frame_idx)
            if prev_out is None:
                prev_out = obj_output_dict["non_cond_frame_outputs"].get(frame_idx)

        if prev_out is not None and prev_out["pred_masks"] is not None:
            device = inference_state["device"]
            prev_sam_mask_logits = prev_out["pred_masks"].to(device, non_blocking=True)
            # Clamp the scale of prev_sam_mask_logits to avoid rare numerical issues.
            prev_sam_mask_logits = torch.clamp(prev_sam_mask_logits, -32.0, 32.0)
        
        # Run single frame inference using the model predictor
        current_out, _ = self.model_predictor._run_single_frame_inference(
            inference_state=inference_state,
            output_dict=obj_output_dict,  # run on the slice of a single object
            frame_idx=frame_idx,
            batch_size=1,  # run on the slice of a single object
            is_init_cond_frame=is_init_cond_frame,
            point_inputs=point_inputs,
            mask_inputs=None,
            reverse=reverse,
            # Skip the memory encoder when adding clicks or mask. We execute the memory encoder
            # at the beginning of `propagate_in_video` (after user finalize their clicks). This
            # allows us to enforce non-overlapping constraints on all objects before encoding
            # them into memory.
            run_mem_encoder=False,
            prev_sam_mask_logits=prev_sam_mask_logits,
        )
        # Add the output to the output dict (to be used as future memory)
        obj_temp_output_dict[storage_key][frame_idx] = current_out

        # Resize the output mask to the original video resolution
        obj_ids = inference_state["obj_ids"]
        consolidated_out = self.output_processor.consolidate_temp_output_across_obj(
            inference_state,
            frame_idx,
            is_cond=is_cond,
            run_mem_encoder=False,
            consolidate_at_video_res=True,
            get_obj_num_func=self._get_obj_num,
            get_empty_mask_ptr_func=self._get_empty_mask_ptr,
            run_memory_encoder_func=self.model_predictor._run_memory_encoder,
            apply_non_overlapping_constraints_func=self.model_predictor._apply_non_overlapping_constraints,
        )
        _, video_res_masks = self.output_processor.get_orig_video_res_output(
            inference_state, consolidated_out["pred_masks_video_res"]
        )
        return frame_idx, obj_ids, video_res_masks

    def add_new_points(self, *args, **kwargs):
        """Deprecated method. Please use `add_new_points_or_box` instead."""
        return self.add_new_points_or_box(*args, **kwargs)

    def _get_orig_video_res_output(self, inference_state, any_res_masks):
        """
        Resize the object scores to the original video resolution (video_res_masks)
        and apply non-overlapping constraints for final output.
        """
        return self.output_processor.get_orig_video_res_output(inference_state, any_res_masks)

    def _consolidate_temp_output_across_obj(
        self,
        inference_state,
        frame_idx,
        is_cond,
        run_mem_encoder,
        consolidate_at_video_res=False,
    ):
        """
        Consolidate the per-object temporary outputs in `temp_output_dict_per_obj` on
        a frame into a single output for all objects, including
        1) fill any missing objects either from `output_dict_per_obj` (if they exist in
           `output_dict_per_obj` for this frame) or leave them as placeholder values
           (if they don't exist in `output_dict_per_obj` for this frame);
        2) if specified, rerun memory encoder after apply non-overlapping constraints
           on the object scores.
        """
        return self.output_processor.consolidate_temp_output_across_obj(
            inference_state, frame_idx, is_cond, run_mem_encoder, consolidate_at_video_res,
            get_obj_num_func=self._get_obj_num,
            get_empty_mask_ptr_func=self._get_empty_mask_ptr,
            run_memory_encoder_func=self.model_predictor._run_memory_encoder,
            apply_non_overlapping_constraints_func=self.model_predictor._apply_non_overlapping_constraints,
        )

    def _get_empty_mask_ptr(self, inference_state, frame_idx):
        """Get a dummy object pointer based on an empty mask on the current frame."""
        # A dummy (empty) mask with a single object
        batch_size = 1
        mask_inputs = torch.zeros(
            (batch_size, 1, self.model_predictor.image_size, self.model_predictor.image_size),
            dtype=torch.float32,
            device=inference_state["device"],
        )

        # Retrieve correct image features
        (
            _,
            _,
            current_vision_feats,
            current_vision_pos_embeds,
            feat_sizes,
        ) = self.model_predictor._get_image_feature(inference_state, frame_idx, batch_size)

        # Feed the empty mask and image feature above to get a dummy object pointer
        current_out = self.model_predictor.track_step(
            frame_idx=frame_idx,
            is_init_cond_frame=True,
            current_vision_feats=current_vision_feats,
            current_vision_pos_embeds=current_vision_pos_embeds,
            feat_sizes=feat_sizes,
            point_inputs=None,
            mask_inputs=mask_inputs,
            output_dict={},
            num_frames=inference_state["num_frames"],
            track_in_reverse=False,
            run_mem_encoder=False,
            prev_sam_mask_logits=None,
        )
        return current_out["obj_ptr"]

    @torch.inference_mode()
    def propagate_in_video_preflight(self, inference_state):
        """Prepare inference_state and consolidate temporary outputs before tracking."""
        self.propagation_manager.propagate_in_video_preflight(
            inference_state,
            get_obj_num_func=self._get_obj_num,
            consolidate_temp_output_func=self._consolidate_temp_output_across_obj,
            add_output_per_object_func=self._add_output_per_object,
            clear_non_cond_mem_func=self._clear_non_cond_mem_around_input,
        )

    @torch.inference_mode()
    def propagate_in_video(
        self,
        inference_state,
        start_frame_idx=None,
        max_frame_num_to_track=None,
        reverse=False,
    ):
        """Propagate the input points across frames to track in the entire video."""
        self.propagate_in_video_preflight(inference_state)

        output_dict = inference_state["output_dict"]
        consolidated_frame_inds = inference_state["consolidated_frame_inds"]
        obj_ids = inference_state["obj_ids"]
        num_frames = inference_state["num_frames"]
        batch_size = self._get_obj_num(inference_state)
        if len(output_dict["cond_frame_outputs"]) == 0:
            raise RuntimeError("No points are provided; please add points first")

        frame_idx = 1
        current_out, pred_masks = self.model_predictor._run_single_frame_inference(
            inference_state=inference_state,
            output_dict=output_dict,
            frame_idx=frame_idx,
            batch_size=1,
            is_init_cond_frame=False,
            point_inputs=None,
            mask_inputs=None,
            reverse=reverse,
            run_mem_encoder=True,
        )

        # Resize the output mask to the original video resolution (we directly use
        # the mask scores on GPU for output to avoid any CPU conversion in between)
        _, video_res_masks = self._get_orig_video_res_output(
            inference_state, pred_masks
        )
        yield frame_idx, obj_ids, video_res_masks

    def _add_output_per_object(
        self, inference_state, frame_idx, current_out, storage_key
    ):
        """
        Split a multi-object output into per-object output slices and add them into
        `output_dict_per_obj`. The resulting slices share the same tensor storage.
        """
        return self.output_processor.add_output_per_object(
            inference_state, frame_idx, current_out, storage_key
        )

    @torch.inference_mode()
    def clear_all_prompts_in_frame(
        self, inference_state, frame_idx, obj_id, need_output=True
    ):
        """Remove all input points or mask in a specific frame for a given object."""
        result = self.input_handler.clear_all_prompts_in_frame(
            inference_state, frame_idx, obj_id, self.state_manager, need_output
        )
        
        if not need_output or result is None:
            return result
            
        frame_idx, obj_ids, is_cond = result
        
        consolidated_out = self._consolidate_temp_output_across_obj(
            inference_state,
            frame_idx,
            is_cond=is_cond,
            run_mem_encoder=False,
            consolidate_at_video_res=True,
        )
        _, video_res_masks = self._get_orig_video_res_output(
            inference_state, consolidated_out["pred_masks_video_res"]
        )
        return frame_idx, obj_ids, video_res_masks

    @torch.inference_mode()
    def reset_state(self, inference_state):
        """Remove all input points or mask in all frames throughout the video."""
        self.state_manager.reset_state(inference_state)

    def _reset_tracking_results(self, inference_state):
        """Reset all tracking inputs and results across the videos."""
        self.state_manager._reset_tracking_results(inference_state)

    def _clear_non_cond_mem_around_input(self, inference_state, frame_idx):
        """
        Remove the non-conditioning memory around the input frame. When users provide
        correction clicks, the surrounding frames' non-conditioning memories can still
        contain outdated object appearance information and could confuse the model.

        This method clears those non-conditioning memories surrounding the interacted
        frame to avoid giving the model both old and new information about the object.
        """
        self.propagation_manager.clear_non_cond_mem_around_input(
            inference_state, frame_idx, 
            self.model_predictor.memory_temporal_stride_for_eval, 
            self.model_predictor.num_maskmem
        )

    @torch.inference_mode()
    def remove_object(self, inference_state, obj_id, strict=False, need_output=True):
        """
        Remove an object id from the tracking state. If strict is True, we check whether
        the object id actually exists and raise an error if it doesn't exist.
        """
        return self.object_manager.remove_object(
            inference_state, obj_id, self.state_manager, strict, need_output,
            consolidate_temp_output_func=self._consolidate_temp_output_across_obj,
            get_orig_video_res_output_func=self._get_orig_video_res_output,
        )
    
    # Delegate model-specific methods to the underlying model predictor
    def __getattr__(self, name):
        """Delegate unknown attributes to the model predictor."""
        return getattr(self.model_predictor, name)
