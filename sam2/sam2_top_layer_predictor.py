# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import warnings
from collections import OrderedDict
import torch
import numpy as np
import cv2
from sam2.modeling.sam2_base import NO_OBJ_SCORE
from sam2.utils.misc import concat_points, load_video_frames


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
        image_resized = cv2.resize(image_rgb, (self.image_size, self.image_size))
        
        # Convert to float and normalize to [0, 1]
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
        self.cached_features = {}
        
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
    
    def initialize_state(self, images, video_height=None, video_width=None, 
                        offload_video_to_cpu=False, offload_state_to_cpu=False):
        """
        Initialize the state with video frames.
        
        Args:
            images: Tensor of images (N, 3, H, W)
            video_height: Original video height
            video_width: Original video width
            offload_video_to_cpu: Whether to offload video to CPU
            offload_state_to_cpu: Whether to offload state to CPU
        """
        self.reset_state()
        self.images = images.to(self.device) if isinstance(images, torch.Tensor) else images
        self.num_frames = len(self.images)
        self.video_height = video_height if video_height is not None else images.shape[-2]
        self.video_width = video_width if video_width is not None else images.shape[-1]
        self.offload_video_to_cpu = offload_video_to_cpu
        self.offload_state_to_cpu = offload_state_to_cpu
        if offload_state_to_cpu:
            self.storage_device = torch.device("cpu")
        else:
            self.storage_device = self.device
       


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
        return result

    @torch.inference_mode()
    def propagate_in_video(
        self,
        start_frame_idx=None,
        max_frame_num_to_track=None,
        reverse=False,
    ):
        """
        Propagate the input points across frames to track in the entire video.
        This is one of the two main methods of the top layer predictor.
        
        Args:
            start_frame_idx: Starting frame index for propagation (optional)
            max_frame_num_to_track: Maximum number of frames to track (optional)
            reverse: Whether to track in reverse order (optional)
            
        Yields:
            tuple: (frame_idx, obj_ids, video_res_masks) for each frame
        """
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
        any_res_masks = any_res_masks.to(self.device, non_blocking=True)
        if any_res_masks.shape[-2:] == (self.video_height, self.video_width):
            video_res_masks = any_res_masks
        else:
            video_res_masks = torch.nn.functional.interpolate(
                any_res_masks,
                size=(self.video_height, self.video_width),
                mode="bilinear",
                align_corners=False,
            )
        return any_res_masks, video_res_masks

    def _add_output_per_object(self, frame_idx, current_out, storage_key):
        """
        Split a multi-object output into per-object output slices and add them into
        `output_dict_per_obj`. The resulting slices share the same tensor storage.
        """
        maskmem_features = current_out["maskmem_features"]
        assert maskmem_features is None or isinstance(maskmem_features, torch.Tensor)

        maskmem_pos_enc = current_out["maskmem_pos_enc"]
        assert maskmem_pos_enc is None or isinstance(maskmem_pos_enc, list)

        for obj_idx, obj_output_dict in self.output_dict_per_obj.items():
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

