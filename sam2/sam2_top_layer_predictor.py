# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import warnings
from collections import OrderedDict
import torch
import numpy as np
import cv2
from sam2.utils.misc import concat_points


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
        """
        self.model_predictor = model_predictor
        self.fill_hole_area = fill_hole_area
        self.non_overlap_masks = non_overlap_masks
        self.clear_non_cond_mem_around_input = clear_non_cond_mem_around_input
        self.clear_non_cond_mem_for_multi_obj = clear_non_cond_mem_for_multi_obj
        self.add_all_frames_to_correct_as_cond = add_all_frames_to_correct_as_cond
        
        # Store configuration for direct use
        self.image_size = model_predictor.image_size
        self.device = model_predictor.device
        self.hidden_dim = model_predictor.hidden_dim
        self.non_overlap_masks_for_mem_enc = getattr(model_predictor, 'non_overlap_masks_for_mem_enc', False)
        
        # Initialize state variables (replaces inference_state dictionary)
        self.reset_state()
    
    def _process_cv2_image(self, image):
        """
        Process a cv2 image (numpy array) to torch tensor format.
        
        Args:
            image: numpy array (H, W, 3) in BGR format with uint8 values [0, 255]
            
        Returns:
            torch.Tensor: Processed image in CHW format, normalized with ImageNet stats
            int: Original image height
            int: Original image width
        """
        # Store original dimensions
        original_height, original_width = image.shape[:2]
        
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Resize to model's image size
        # Use INTER_LINEAR for consistency (default, but explicit for clarity)
        # Note: cv2.resize uses INTER_LINEAR by default, which is appropriate for upsampling
        image_resized = cv2.resize(image_rgb, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        
        # Convert to float32 and normalize to [0, 1] range
        # This must be done before any other operations to preserve precision
        if image_resized.dtype == np.uint8:
            image_resized = image_resized.astype(np.float32) / 255.0
        else:
            raise RuntimeError(f"Unexpected image dtype: {image_resized.dtype}. Expected uint8.")
       
        
        # Convert to CHW format
        image_chw = np.transpose(image_resized, (2, 0, 1))  # (3, H, W)
        
        # Apply ImageNet normalization
        img_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, np.newaxis, np.newaxis]
        img_std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, np.newaxis, np.newaxis]
        image_normalized = (image_chw - img_mean) / img_std
        
        # Convert to torch tensor and move to device
        # Explicitly ensure float32 dtype for precision consistency
        image_tensor = torch.from_numpy(image_normalized).float()
        image_tensor = image_tensor.to(self.device)
        
        return image_tensor, original_height, original_width
    
    def reset_state(self):
        """Reset all state variables to initial values."""
        # Video data
        self.images = None
        self.num_frames = 0
        self.video_height = None
        self.video_width = None
        self.offload_video_to_cpu = False
        self.offload_state_to_cpu = False
        self.storage_device = self.device
        
        # Input tracking
        self.point_inputs_per_obj = {}
        self.mask_inputs_per_obj = {}
        
        # Constants (values that don't change across frames)
        self.constants = {}
        
        # Object management
        self.obj_id_to_idx = OrderedDict()
        self.obj_idx_to_id = OrderedDict()
        self.obj_ids = []
        
        # Output storage
        self.output_dict = {
            "cond_frame_outputs": {},
            "non_cond_frame_outputs": {},
        }
        self.output_dict_per_obj = {}
        self.temp_output_dict_per_obj = {}
        
        # Frame tracking
        self.consolidated_frame_inds = {
            "cond_frame_outputs": set(),
            "non_cond_frame_outputs": set(),
        }
        self.tracking_has_started = False
        self.frames_already_tracked = {}
        self.next_frame_idx = 1  # Track next frame index for propagation
    

    @torch.inference_mode()
    def add_new_points_or_box(
        self,
        image,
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
            image: cv2 image as numpy array (H, W, 3) in BGR format with uint8 values [0, 255]
            obj_id: Object ID for the points/box
            points: Point coordinates (optional)
            labels: Point labels (optional)
            clear_old_points: Whether to clear existing points
            normalize_coords: Whether to normalize coordinates
            box: Bounding box coordinates (optional)
            
        Returns:
            tuple: (frame_idx, obj_ids, video_res_masks)
        """
        # Process cv2 image to torch tensor
        image_tensor, original_height, original_width = self._process_cv2_image(image)
        
        # Update video dimensions if not set or if this is the first frame
        if self.video_height is None or self.video_width is None:
            self.video_height = original_height
            self.video_width = original_width
        
        # Add batch dimension for sequence format (1, 3, H, W)
        image_seq = image_tensor.unsqueeze(0)
        
        # Set num_frames to 1 for single frame processing
        num_frames = 1
        
        result = self.model_predictor.add_new_points_or_box(
            images=image_seq,
            device=self.device,
            storage_device=self.storage_device,
            num_frames=num_frames,
            video_height=self.video_height,
            video_width=self.video_width,
            constants=self.constants,
            point_inputs_per_obj=self.point_inputs_per_obj,
            mask_inputs_per_obj=self.mask_inputs_per_obj,
            obj_id_to_idx=self.obj_id_to_idx,
            obj_idx_to_id=self.obj_idx_to_id,
            obj_ids=self.obj_ids,
            output_dict=self.output_dict,
            output_dict_per_obj=self.output_dict_per_obj,
            temp_output_dict_per_obj=self.temp_output_dict_per_obj,
            consolidated_frame_inds=self.consolidated_frame_inds,
            frames_already_tracked=self.frames_already_tracked,
            tracking_has_started=self.tracking_has_started,
            frame_idx=0,
            obj_id=obj_id,
            points=points,
            labels=labels,
            clear_old_points=clear_old_points,
            normalize_coords=normalize_coords,
            box=box,
        )
        
        # Reset next_frame_idx after adding points (frame 0 is the conditioning frame)
        self.next_frame_idx = 1
        
        return result

    @torch.inference_mode()
    def propagate_frame(self, image):
        """
        Propagate tracking to a single frame using stored embeddings from add_points.
        This method processes one frame at a time using the current image and stored memory.
        
        Args:
            image: cv2 image as numpy array (H, W, 3) in BGR format with uint8 values [0, 255]
            
        Returns:
            tuple: (frame_idx, obj_ids, video_res_masks)
        """
        # Check that we have conditioning frames (from add_points)
        if len(self.output_dict["cond_frame_outputs"]) == 0:
            raise RuntimeError("No points are provided; please call add_new_points_or_box first")
        
        # Process cv2 image to torch tensor
        image_tensor, original_height, original_width = self._process_cv2_image(image)
        
        # Update video dimensions if not set
        if self.video_height is None or self.video_width is None:
            self.video_height = original_height
            self.video_width = original_width
        
        # Add batch dimension for sequence format (1, 3, H, W)
        image_seq = image_tensor.unsqueeze(0)
        
        # Use the next frame index
        frame_idx = self.next_frame_idx
        
        # Get batch size from number of tracked objects
        batch_size = len(self.obj_idx_to_id)
        if batch_size == 0:
            raise RuntimeError("No objects to track")
        
        # Run single frame inference using stored embeddings
        current_out, pred_masks = self.model_predictor._run_single_frame_inference(
            images=image_seq,
            device=self.device,
            storage_device=self.storage_device,
            num_frames=frame_idx + 1,  # Total frames processed so far
            constants=self.constants,
            cond_frame_outputs=self.output_dict["cond_frame_outputs"],
            non_cond_frame_outputs=self.output_dict["non_cond_frame_outputs"],
            frame_idx=frame_idx,
            batch_size=batch_size,
            is_init_cond_frame=False,
            point_inputs=None,
            mask_inputs=None,
            reverse=False,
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
        
        # Add video resolution masks (use GPU version for computation)
        pred_masks_gpu = pred_masks.to(self.device, non_blocking=True)
        _, video_res_masks = self._get_orig_video_res_output(
            pred_masks_gpu
        )
        consolidated_out["pred_masks_video_res"] = video_res_masks
        
        # Store in the main output_dict
        self.output_dict[storage_key][frame_idx] = consolidated_out
        
        # Update consolidated frame indices
        self.consolidated_frame_inds[storage_key].add(frame_idx)
        
        # Store per-object slices
        self.model_predictor._add_output_per_object(
            self.output_dict_per_obj, batch_size, frame_idx, consolidated_out, storage_key
        )
        
        # Update tracking state
        self.tracking_has_started = True
        self.frames_already_tracked[frame_idx] = {
            "reverse": False,
            "obj_ids": self.obj_ids.copy()
        }
        
        # Increment frame index for next call
        self.next_frame_idx += 1
        
        return frame_idx, self.obj_ids, video_res_masks
    
    @torch.inference_mode()
    def propagate_in_video(
        self,
        start_frame_idx=None,
        max_frame_num_to_track=None,
        reverse=False,
    ):
        """
        Legacy method: Propagate the input points across frames to track in the entire video.
        This method is kept for backward compatibility but requires self.images.
        For new code, use propagate_frame() instead which processes frames one at a time.
        
        Args:
            start_frame_idx: Starting frame index for propagation (optional)
            max_frame_num_to_track: Maximum number of frames to track (optional)
            reverse: Whether to track in reverse order (optional)
            
        Yields:
            tuple: (frame_idx, obj_ids, video_res_masks) for each frame
        """
        if self.images is None:
            raise RuntimeError(
                "propagate_in_video requires self.images. Use propagate_frame() instead "
                "for frame-by-frame processing with cv2 images."
            )
        
        # Pass state directly to model_predictor
        for result in self.model_predictor.propagate_in_video(
            images=self.images,
            device=self.device,
            storage_device=self.storage_device,
            num_frames=self.num_frames,
            video_height=self.video_height,
            video_width=self.video_width,
            constants=self.constants,
            output_dict=self.output_dict,
            output_dict_per_obj=self.output_dict_per_obj,
            obj_ids=self.obj_ids,
            obj_idx_to_id=self.obj_idx_to_id,
            consolidated_frame_inds=self.consolidated_frame_inds,
            tracking_has_started=self.tracking_has_started,
            start_frame_idx=start_frame_idx,
            max_frame_num_to_track=max_frame_num_to_track,
            reverse=reverse,
        ):
            # Update tracking_has_started since propagate modifies it
            self.tracking_has_started = True
            yield result


    # State management methods (these are used internally by the main methods)
    
    def _obj_id_to_idx(self, obj_id):
        """Map client-side object id to model-side object index."""
        obj_idx = self.obj_id_to_idx.get(obj_id, None)
        if obj_idx is not None:
            return obj_idx

        # This is a new object id not sent to the server before. We only allow adding
        # new objects *before* the tracking starts.
        allow_new_object = not self.tracking_has_started
        if allow_new_object:
            # get the next object slot
            obj_idx = len(self.obj_id_to_idx)
            self.obj_id_to_idx[obj_id] = obj_idx
            self.obj_idx_to_id[obj_idx] = obj_id
            self.obj_ids = list(self.obj_id_to_idx.keys())
            # set up input and output structures for this object
            self.point_inputs_per_obj[obj_idx] = {}
            self.mask_inputs_per_obj[obj_idx] = {}
            self.output_dict_per_obj[obj_idx] = {
                "cond_frame_outputs": {},
                "non_cond_frame_outputs": {},
            }
            self.temp_output_dict_per_obj[obj_idx] = {
                "cond_frame_outputs": {},
                "non_cond_frame_outputs": {},
            }
            return obj_idx
        else:
            raise RuntimeError(
                f"Cannot add new object id {obj_id} after tracking starts. "
                f"All existing object ids: {self.obj_ids}. "
                f"Please call 'reset_state' to restart from scratch."
            )

    def _obj_idx_to_id(self, obj_idx):
        """Map model-side object index to client-side object id."""
        return self.obj_idx_to_id[obj_idx]

    def _get_obj_num(self):
        """Get the total number of unique object ids received so far in this session."""
        return len(self.obj_idx_to_id)

    def _get_orig_video_res_output(self, any_res_masks):
        """
        Resize the object scores to the original video resolution (video_res_masks)
        and apply non-overlapping constraints for final output.
        """
        # Ensure masks are on the correct device and in float32 for precision
        any_res_masks = any_res_masks.to(self.device, non_blocking=True).float()
        if any_res_masks.shape[-2:] == (self.video_height, self.video_width):
            video_res_masks = any_res_masks
        else:
            # Use bilinear interpolation with align_corners=False for consistency
            video_res_masks = torch.nn.functional.interpolate(
                any_res_masks,
                size=(self.video_height, self.video_width),
                mode="bilinear",
                align_corners=False,
            )
        return any_res_masks, video_res_masks

    # Delegate model-specific methods to the underlying model predictor
    def __getattr__(self, name):
        """Delegate unknown attributes to the model predictor."""
        return getattr(self.model_predictor, name)

