# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import warnings
from collections import OrderedDict
import torch
import numpy as np
from sam2.modeling.sam2_base import NO_OBJ_SCORE, SAM2Base
from sam2.utils.misc import concat_points, fill_holes_in_mask_scores, load_video_frames


class SAM2VideoPredictor(SAM2Base):
    """
    Process model for SAM2 video prediction. 
    This class contains all model-related functions but doesn't store/record intermediate variables.
    It focuses purely on the computational aspects of video prediction.
    """

    def __init__(
        self,
        fill_hole_area=0,
        non_overlap_masks=False,
        clear_non_cond_mem_around_input=False,
        clear_non_cond_mem_for_multi_obj=False,
        add_all_frames_to_correct_as_cond=False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.fill_hole_area = fill_hole_area
        self.non_overlap_masks = non_overlap_masks
        self.clear_non_cond_mem_around_input = clear_non_cond_mem_around_input
        self.clear_non_cond_mem_for_multi_obj = clear_non_cond_mem_for_multi_obj
        self.add_all_frames_to_correct_as_cond = add_all_frames_to_correct_as_cond

    @classmethod
    def from_pretrained(cls, model_id: str, **kwargs) -> "SAM2VideoPredictor":
        """
        Load a pretrained model from the Hugging Face hub.

        Arguments:
          model_id (str): The Hugging Face repository ID.
          **kwargs: Additional arguments to pass to the model constructor.

        Returns:
          (SAM2VideoPredictor): The loaded model.
        """
        from sam2.build_sam import build_sam2_video_predictor_hf

        sam_model = build_sam2_video_predictor_hf(model_id, **kwargs)
        return sam_model

    def _get_image_feature(self, images, device, batch_size):
        """Get image features for a specific frame."""
        image = images[-1].to(device).float().unsqueeze(0)
        backbone_out = self.forward_image(image)

        # expand the features to have the same dimension as the number of objects
        expanded_image = image.expand(batch_size, -1, -1, -1)
        expanded_backbone_out = {
            "backbone_fpn": backbone_out["backbone_fpn"].copy(),
            "vision_pos_enc": backbone_out["vision_pos_enc"].copy(),
        }
        for i, feat in enumerate(expanded_backbone_out["backbone_fpn"]):
            expanded_backbone_out["backbone_fpn"][i] = feat.expand(
                batch_size, -1, -1, -1
            )
        for i, pos in enumerate(expanded_backbone_out["vision_pos_enc"]):
            pos = pos.expand(batch_size, -1, -1, -1)
            expanded_backbone_out["vision_pos_enc"][i] = pos

        features = self._prepare_backbone_features(expanded_backbone_out)
        features = (expanded_image,) + features
        return features

    def _run_single_frame_inference(
        self,
        images,
        device,
        storage_device,
        num_frames,
        constants,
        cond_frame_outputs,
        non_cond_frame_outputs,
        frame_idx,
        batch_size,
        is_init_cond_frame,
        point_inputs,
        mask_inputs,
        reverse,
        run_mem_encoder,
        prev_sam_mask_logits=None,
    ):
        """Run tracking on a single frame based on current inputs and previous memory."""
        # Retrieve correct image features
        (
            _,
            _,
            current_vision_feats,
            current_vision_pos_embeds,
            feat_sizes,
        ) = self._get_image_feature(images, device, batch_size)

        # point and mask should not appear as input simultaneously on the same frame
        assert point_inputs is None or mask_inputs is None
        
        # Build output_dict structure for track_step (compatibility layer)
        output_dict = {
            "cond_frame_outputs": cond_frame_outputs,
            "non_cond_frame_outputs": non_cond_frame_outputs,
        }
        
        current_out = self.track_step(
            frame_idx=frame_idx,
            is_init_cond_frame=is_init_cond_frame,
            current_vision_feats=current_vision_feats,
            current_vision_pos_embeds=current_vision_pos_embeds,
            feat_sizes=feat_sizes,
            point_inputs=point_inputs,
            mask_inputs=mask_inputs,
            output_dict=output_dict,
            num_frames=num_frames,
            track_in_reverse=reverse,
            run_mem_encoder=run_mem_encoder,
            prev_sam_mask_logits=prev_sam_mask_logits,
        )

        # optionally offload the output to CPU memory to save GPU space
        maskmem_features = current_out["maskmem_features"]
        if maskmem_features is not None:
            maskmem_features = maskmem_features.to(torch.bfloat16)
            maskmem_features = maskmem_features.to(storage_device, non_blocking=True)
        pred_masks_gpu = current_out["pred_masks"]
        # potentially fill holes in the predicted masks
        if self.fill_hole_area > 0:
            pred_masks_gpu = fill_holes_in_mask_scores(
                pred_masks_gpu, self.fill_hole_area
            )
        pred_masks = pred_masks_gpu.to(storage_device, non_blocking=True)
        # "maskmem_pos_enc" is the same across frames, so we only need to store one copy of it
        maskmem_pos_enc = self._get_maskmem_pos_enc(constants, current_out)
        # object pointer is a small tensor, so we always keep it on GPU memory for fast access
        obj_ptr = current_out["obj_ptr"]
        object_score_logits = current_out["object_score_logits"]
        # make a compact version of this frame's output to reduce the state size
        compact_current_out = {
            "maskmem_features": maskmem_features,
            "maskmem_pos_enc": maskmem_pos_enc,
            "pred_masks": pred_masks,
            "obj_ptr": obj_ptr,
            "object_score_logits": object_score_logits,
        }
        return compact_current_out, pred_masks_gpu

    def _run_memory_encoder(
        self,
        images,
        device,
        storage_device,
        constants,
        frame_idx,
        batch_size,
        high_res_masks,
        object_score_logits,
        is_mask_from_pts,
    ):
        """
        Run the memory encoder on `high_res_masks`. This is usually after applying
        non-overlapping constraints to object scores. Since their scores changed, their
        memory also need to be computed again with the memory encoder.
        """
        # Retrieve correct image features
        _, _, current_vision_feats, _, feat_sizes = self._get_image_feature(
            images, device, batch_size
        )
        maskmem_features, maskmem_pos_enc = self._encode_new_memory(
            current_vision_feats=current_vision_feats,
            feat_sizes=feat_sizes,
            pred_masks_high_res=high_res_masks,
            object_score_logits=object_score_logits,
            is_mask_from_pts=is_mask_from_pts,
        )

        # optionally offload the output to CPU memory to save GPU space
        maskmem_features = maskmem_features.to(torch.bfloat16)
        maskmem_features = maskmem_features.to(storage_device, non_blocking=True)
        # "maskmem_pos_enc" is the same across frames, so we only need to store one copy of it
        maskmem_pos_enc = self._get_maskmem_pos_enc(
            constants, {"maskmem_pos_enc": maskmem_pos_enc}
        )
        return maskmem_features, maskmem_pos_enc

    def _get_maskmem_pos_enc(self, constants, current_out):
        """
        `maskmem_pos_enc` is the same across frames and objects, so we cache it as
        a constant in the inference session to reduce session storage size.
        """
        model_constants = constants
        # "out_maskmem_pos_enc" should be either a list of tensors or None
        out_maskmem_pos_enc = current_out["maskmem_pos_enc"]
        if out_maskmem_pos_enc is not None:
            if "maskmem_pos_enc" not in model_constants:
                assert isinstance(out_maskmem_pos_enc, list)
                # only take the slice for one object, since it's same across objects
                maskmem_pos_enc = [x[0:1].clone() for x in out_maskmem_pos_enc]
                model_constants["maskmem_pos_enc"] = maskmem_pos_enc
            else:
                maskmem_pos_enc = model_constants["maskmem_pos_enc"]
            # expand the cached maskmem_pos_enc to the actual batch size
            batch_size = out_maskmem_pos_enc[0].size(0)
            if (
                out_maskmem_pos_enc[0].ndim == 3
            ):  # (B, HW, C) because of spatial perceiver
                expanded_maskmem_pos_enc = [
                    x.expand(batch_size, -1, -1) for x in maskmem_pos_enc
                ]
            else:  # (B, C, H, W)
                expanded_maskmem_pos_enc = [
                    x.expand(batch_size, -1, -1, -1) for x in maskmem_pos_enc
                ]
        else:
            expanded_maskmem_pos_enc = None
        return expanded_maskmem_pos_enc

    def _apply_non_overlapping_constraints(self, high_res_masks):
        """Apply non-overlapping constraints to object masks."""
        if not self.non_overlap_masks:
            return high_res_masks
        
        # Apply non-overlapping constraints
        # This is a simplified version - the actual implementation would be more complex
        batch_size, num_objects, height, width = high_res_masks.shape
        constrained_masks = high_res_masks.clone()
        
        for i in range(num_objects):
            for j in range(i + 1, num_objects):
                # Find overlapping regions
                mask_i = constrained_masks[:, i:i+1]
                mask_j = constrained_masks[:, j:j+1]
                overlap = torch.min(mask_i, mask_j)
                
                # Reduce overlapping regions
                constrained_masks[:, i:i+1] = torch.max(mask_i - overlap, torch.zeros_like(mask_i))
                constrained_masks[:, j:j+1] = torch.max(mask_j - overlap, torch.zeros_like(mask_j))
        
        return constrained_masks

    def _get_orig_video_res_output(self, device, video_height, video_width, any_res_masks):
        """
        Resize the object scores to the original video resolution (video_res_masks)
        and apply non-overlapping constraints for final output.
        """
        any_res_masks = any_res_masks.to(device, non_blocking=True)
        if any_res_masks.shape[-2] == video_height and any_res_masks.shape[-1] == video_width:
            video_res_masks = any_res_masks
        else:
            video_res_masks = torch.nn.functional.interpolate(
                any_res_masks,
                size=(video_height, video_width),
                mode="bilinear",
                align_corners=False,
            )
        return any_res_masks, video_res_masks

    def add_new_points_or_box(
        self,
        images,
        device,
        storage_device,
        num_frames,
        video_height,
        video_width,
        constants,
        point_inputs_per_obj,
        mask_inputs_per_obj,
        obj_id_to_idx,
        obj_idx_to_id,
        obj_ids,
        output_dict,
        output_dict_per_obj,
        temp_output_dict_per_obj,
        consolidated_frame_inds,
        frames_already_tracked,
        tracking_has_started,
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
        This is the main entry point for adding user interactions.
        """
        # Get object index first (this will create it if needed)
        obj_idx = self._obj_id_to_idx(obj_id_to_idx, obj_idx_to_id, obj_ids,
                                     output_dict_per_obj, temp_output_dict_per_obj,
                                     point_inputs_per_obj, mask_inputs_per_obj,
                                     tracking_has_started, obj_id)
        
        # Now process input points/box (obj_idx is guaranteed to exist)
        point_inputs = self._process_points_or_box(
            point_inputs_per_obj, mask_inputs_per_obj,
            obj_idx, device, video_height, video_width,
            frame_idx, points, labels, clear_old_points, normalize_coords, box
        )
        
        # Determine if this is an initial conditioning frame
        is_init_cond_frame = frame_idx not in frames_already_tracked
        reverse = False if is_init_cond_frame else frames_already_tracked[frame_idx]["reverse"]
        
        obj_output_dict = output_dict_per_obj[obj_idx]
        obj_temp_output_dict = temp_output_dict_per_obj[obj_idx]
        
        # Determine if this is a conditioning frame
        is_cond = is_init_cond_frame or self.add_all_frames_to_correct_as_cond
        storage_key = "cond_frame_outputs" if is_cond else "non_cond_frame_outputs"

        # Get previous mask logits if available
        prev_sam_mask_logits = None
        prev_out = obj_temp_output_dict[storage_key].get(frame_idx)
        if prev_out is None:
            prev_out = obj_output_dict["cond_frame_outputs"].get(frame_idx)
            if prev_out is None:
                prev_out = obj_output_dict["non_cond_frame_outputs"].get(frame_idx)

        if prev_out is not None and prev_out["pred_masks"] is not None:
            prev_sam_mask_logits = prev_out["pred_masks"].to(device, non_blocking=True)
            prev_sam_mask_logits = torch.clamp(prev_sam_mask_logits, -32.0, 32.0)
        
        # Run single frame inference
        # For conditioning frames, we need to run the memory encoder to generate maskmem_features
        run_mem_encoder = is_cond
        current_out, _ = self._run_single_frame_inference(
            images=images,
            device=device,
            storage_device=storage_device,
            num_frames=num_frames,
            constants=constants,
            cond_frame_outputs=obj_output_dict["cond_frame_outputs"],
            non_cond_frame_outputs=obj_output_dict["non_cond_frame_outputs"],
            frame_idx=frame_idx,
            batch_size=1,
            is_init_cond_frame=is_init_cond_frame,
            point_inputs=point_inputs,
            mask_inputs=None,
            reverse=reverse,
            run_mem_encoder=run_mem_encoder,
            prev_sam_mask_logits=prev_sam_mask_logits,
        )
        
        # Store the output in temporary storage
        obj_temp_output_dict[storage_key][frame_idx] = current_out
        
        # Consolidate temporary outputs into the main output_dict
        self._consolidate_and_store_output(
            output_dict, output_dict_per_obj, consolidated_frame_inds,
            device, video_height, video_width, num_frames,
            frame_idx, is_cond, current_out
        )
        
        # Update frames_already_tracked
        frames_already_tracked[frame_idx] = {
            "reverse": reverse,
            "obj_ids": [obj_id]
        }
        
        # Return the processed output
        return self._process_output(obj_ids, device, video_height, video_width, frame_idx, is_cond, current_out)

    def propagate_in_video(
        self,
        images,
        device,
        storage_device,
        num_frames,
        video_height,
        video_width,
        constants,
        output_dict,
        output_dict_per_obj,
        obj_ids,
        obj_idx_to_id,
        consolidated_frame_inds,
        tracking_has_started,
        start_frame_idx=None,
        max_frame_num_to_track=None,
        reverse=False,
    ):
        """
        Propagate the input points across frames to track in the entire video.
        This is the main entry point for video propagation.
        """
        batch_size = len(obj_idx_to_id)
        
        if len(output_dict["cond_frame_outputs"]) == 0:
            raise RuntimeError("No points are provided; please add points first")

        # Run propagation for each frame
        for frame_idx in range(1, num_frames):
            current_out, pred_masks = self._run_single_frame_inference(
                images=images,
                device=device,
                storage_device=storage_device,
                num_frames=num_frames,
                constants=constants,
                cond_frame_outputs=output_dict["cond_frame_outputs"],
                non_cond_frame_outputs=output_dict["non_cond_frame_outputs"],
                frame_idx=frame_idx,
                batch_size=batch_size,
                is_init_cond_frame=False,
                point_inputs=None,
                mask_inputs=None,
                reverse=reverse,
                run_mem_encoder=True,
            )

            # Store the output in the main output_dict
            storage_key = "non_cond_frame_outputs"  # Propagation frames are non-conditioning
            consolidated_out = {
                "maskmem_features": current_out["maskmem_features"],
                "maskmem_pos_enc": current_out["maskmem_pos_enc"],
                "pred_masks": current_out["pred_masks"],
                "obj_ptr": current_out["obj_ptr"],
                "object_score_logits": current_out["object_score_logits"],
            }
            
            # Add video resolution masks
            _, video_res_masks = self._get_orig_video_res_output(
                device, video_height, video_width, pred_masks
            )
            consolidated_out["pred_masks_video_res"] = video_res_masks
            
            # Store in the main output_dict
            output_dict[storage_key][frame_idx] = consolidated_out
            
            # Update consolidated frame indices
            consolidated_frame_inds[storage_key].add(frame_idx)
            
            # Store per-object slices
            self._add_output_per_object(output_dict_per_obj, batch_size, frame_idx, consolidated_out, storage_key)

            yield frame_idx, obj_ids, video_res_masks

    # Helper methods for the main functions
    def _obj_id_to_idx(self, obj_id_to_idx, obj_idx_to_id, obj_ids,
                      output_dict_per_obj, temp_output_dict_per_obj,
                      point_inputs_per_obj, mask_inputs_per_obj,
                      tracking_has_started, obj_id):
        """Map client-side object id to model-side object index."""
        obj_idx = obj_id_to_idx.get(obj_id, None)
        if obj_idx is not None:
            return obj_idx

        # This is a new object id not sent to the server before
        allow_new_object = not tracking_has_started
        if allow_new_object:
            obj_idx = len(obj_id_to_idx)
            obj_id_to_idx[obj_id] = obj_idx
            obj_idx_to_id[obj_idx] = obj_id
            obj_ids[:] = list(obj_id_to_idx.keys())
            # set up input and output structures for this object
            if obj_idx not in point_inputs_per_obj:
                point_inputs_per_obj[obj_idx] = {}
            if obj_idx not in mask_inputs_per_obj:
                mask_inputs_per_obj[obj_idx] = {}
            output_dict_per_obj[obj_idx] = {
                "cond_frame_outputs": {},
                "non_cond_frame_outputs": {},
            }
            temp_output_dict_per_obj[obj_idx] = {
                "cond_frame_outputs": {},
                "non_cond_frame_outputs": {},
            }
            return obj_idx
        else:
            raise RuntimeError(
                f"Cannot add new object id {obj_id} after tracking starts. "
                f"All existing object ids: {obj_ids}. "
                f"Please call 'reset_state' to restart from scratch."
            )

    def _process_points_or_box(
        self,
        point_inputs_per_obj,
        mask_inputs_per_obj,
        obj_idx,
        device,
        video_height,
        video_width,
        frame_idx,
        points=None,
        labels=None,
        clear_old_points=True,
        normalize_coords=True,
        box=None,
    ):
        """Process points or box input for a frame."""
        # Ensure point_inputs_per_obj and mask_inputs_per_obj have entries for this obj_idx
        if obj_idx not in point_inputs_per_obj:
            point_inputs_per_obj[obj_idx] = {}
        if obj_idx not in mask_inputs_per_obj:
            mask_inputs_per_obj[obj_idx] = {}
            
        point_inputs_per_frame = point_inputs_per_obj[obj_idx]
        mask_inputs_per_frame = mask_inputs_per_obj[obj_idx]

        if (points is not None) != (labels is not None):
            raise ValueError("points and labels must be provided together")
        if points is None and box is None:
            raise ValueError("at least one of points or box must be provided as input")

        if points is None:
            points = torch.zeros(0, 2, dtype=torch.float32)
        elif not isinstance(points, torch.Tensor):
            points = torch.tensor(points, dtype=torch.float32)
        if labels is None:
            labels = torch.zeros(0, dtype=torch.int32)
        elif not isinstance(labels, torch.Tensor):
            labels = torch.tensor(labels, dtype=torch.int32)
        if points.dim() == 2:
            points = points.unsqueeze(0)  # add batch dimension
        if labels.dim() == 1:
            labels = labels.unsqueeze(0)  # add batch dimension

        # Handle box input
        if box is not None:
            if not clear_old_points:
                raise ValueError(
                    "cannot add box without clearing old points, since "
                    "box prompt must be provided before any point prompt "
                    "(please use clear_old_points=True instead)"
                )
            warnings.warn(
                "You are adding a box after tracking starts. SAM 2 may not always be "
                "able to incorporate a box prompt for *refinement*. If you intend to "
                "use box prompt as an *initial* input before tracking, please call "
                "'reset_state' to restart from scratch.",
                category=UserWarning,
                stacklevel=2,
            )
            if not isinstance(box, torch.Tensor):
                box = torch.tensor(box, dtype=torch.float32, device=points.device)
            box_coords = box.reshape(1, 2, 2)
            box_labels = torch.tensor([2, 3], dtype=torch.int32, device=labels.device)
            box_labels = box_labels.reshape(1, 2)
            points = torch.cat([box_coords, points], dim=1)
            labels = torch.cat([box_labels, labels], dim=1)

        if normalize_coords:
            points = points / torch.tensor([video_width, video_height]).to(points.device)
        # scale the (normalized) coordinates by the model's internal image size
        points = points * self.image_size
        points = points.to(device)
        labels = labels.to(device)

        if not clear_old_points:
            point_inputs = point_inputs_per_frame.get(frame_idx, None)
        else:
            point_inputs = None
        point_inputs = concat_points(point_inputs, points, labels)

        point_inputs_per_frame[frame_idx] = point_inputs
        mask_inputs_per_frame.pop(frame_idx, None)
        
        return point_inputs

    def _consolidate_and_store_output(self, output_dict, output_dict_per_obj, consolidated_frame_inds,
                                     device, video_height, video_width, num_frames,
                                     frame_idx, is_cond, current_out):
        """Consolidate temporary outputs and store them in the main output_dict."""
        # Get the storage key
        storage_key = "cond_frame_outputs" if is_cond else "non_cond_frame_outputs"
        
        # Initialize consolidated output
        consolidated_out = {
            "maskmem_features": current_out["maskmem_features"],
            "maskmem_pos_enc": current_out["maskmem_pos_enc"],
            "pred_masks": current_out["pred_masks"],
            "obj_ptr": current_out["obj_ptr"],
            "object_score_logits": current_out["object_score_logits"],
        }
        
        # Add video resolution masks
        _, video_res_masks = self._get_orig_video_res_output(
            device, video_height, video_width, current_out["pred_masks"]
        )
        consolidated_out["pred_masks_video_res"] = video_res_masks
        
        # Store in the main output_dict
        output_dict[storage_key][frame_idx] = consolidated_out
        
        # Update consolidated frame indices
        consolidated_frame_inds[storage_key].add(frame_idx)
        
        # Store per-object slices in output_dict_per_obj
        batch_size = len(output_dict_per_obj)
        self._add_output_per_object(output_dict_per_obj, batch_size, frame_idx, consolidated_out, storage_key)

    def _add_output_per_object(self, output_dict_per_obj, batch_size, frame_idx, consolidated_out, storage_key):
        """Split consolidated output into per-object slices and store them."""
        
        for obj_idx in range(batch_size):
            if obj_idx not in output_dict_per_obj:
                continue
                
            obj_slice = slice(obj_idx, obj_idx + 1)
            obj_out = {
                "maskmem_features": None,
                "maskmem_pos_enc": None,
                "pred_masks": consolidated_out["pred_masks"][obj_slice],
                "obj_ptr": consolidated_out["obj_ptr"][obj_slice],
                "object_score_logits": consolidated_out["object_score_logits"][obj_slice],
            }
            
            # Handle maskmem_features if present
            if consolidated_out["maskmem_features"] is not None:
                obj_out["maskmem_features"] = consolidated_out["maskmem_features"][obj_slice]
            
            # Handle maskmem_pos_enc if present
            if consolidated_out["maskmem_pos_enc"] is not None:
                obj_out["maskmem_pos_enc"] = [x[obj_slice] for x in consolidated_out["maskmem_pos_enc"]]
            
            # Add video resolution masks if present
            if "pred_masks_video_res" in consolidated_out:
                obj_out["pred_masks_video_res"] = consolidated_out["pred_masks_video_res"][obj_slice]
            
            # Store in per-object output dict
            output_dict_per_obj[obj_idx][storage_key][frame_idx] = obj_out

    def _process_output(self, obj_ids, device, video_height, video_width, frame_idx, is_cond, current_out):
        """Process the output from inference."""
        # This would include consolidating outputs, resizing to video resolution, etc.
        # For now, return a simplified version
        _, video_res_masks = self._get_orig_video_res_output(
            device, video_height, video_width, current_out["pred_masks"]
        )
        return frame_idx, obj_ids, video_res_masks
