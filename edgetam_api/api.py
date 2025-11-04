"""
EdgeTAM API - Core functions for video object tracking.

This module provides standalone functions for:
1. Building the model predictor
2. Adding points to initialize tracking
3. Propagating tracking to next frames
"""

import os
import numpy as np
import torch
import cv2
from typing import Optional, Dict, Any
from collections import OrderedDict

from sam2.build_sam import build_sam2_video_predictor
from sam2.sam2_video_predictor import SAM2VideoPredictor
from sam2.sam2_top_layer_predictor import SAM2TopLayerPredictor


def build_model_predictor(
    model_cfg: str,
    checkpoint_path: str,
    device: Optional[torch.device] = None,
) -> SAM2VideoPredictor:
    """
    Build and return the SAM2VideoPredictor model.
    
    Args:
        model_cfg: Path to model configuration file. Can be:
            - A Hydra config name (e.g., "configs/edgetam.yaml" or "edgetam.yaml")
              that will be searched in the sam2 package configs
            - An absolute file path to a config file
        checkpoint_path: Path to model checkpoint file
        device: Device to run inference on (if None, will auto-detect)
        
    Returns:
        SAM2VideoPredictor instance
    """
    # Set up device if not provided
    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    
    # Handle config path - convert absolute paths to relative if inside sam2 package
    config_name = model_cfg
    
    if os.path.isabs(model_cfg):
        # Check if the file exists
        if not os.path.exists(model_cfg):
            raise FileNotFoundError(f"Config file not found: {model_cfg}")
        
        # Try to convert absolute path to relative path within sam2 package
        import sam2
        sam2_path = sam2.__path__[0]
        
        try:
            # Check if the config is inside the sam2 package
            rel_path = os.path.relpath(model_cfg, sam2_path)
            # If it's a relative path within sam2 (not going up), use it as config name
            if not rel_path.startswith('..'):
                config_name = rel_path.replace('\\', '/')  # Normalize path separators
            else:
                # Config is outside sam2 package - need to use Hydra's config_path
                # For now, raise an error with helpful message
                raise ValueError(
                    f"Config file is outside the sam2 package: {model_cfg}\n"
                    f"Please use a config name relative to the sam2 package (e.g., 'configs/edgetam.yaml') "
                    f"or copy your config file into the sam2 package."
                )
        except ValueError as e:
            # If it's a ValueError about paths on different drives, re-raise our custom error
            if "outside" in str(e):
                raise
            # Otherwise, it's a path issue (different drives on Windows)
            raise ValueError(
                f"Cannot resolve config path: {model_cfg}\n"
                f"Please use a config name relative to the sam2 package (e.g., 'configs/edgetam.yaml')."
            )
    
    # Build the SAM2VideoPredictor model
    model_predictor = build_sam2_video_predictor(
        config_name,
        checkpoint_path,
        device=device
    )
    
    return model_predictor


def add_points(
    model_predictor: SAM2VideoPredictor,
    image: np.ndarray,
    clicks: np.ndarray,
    obj_id: int = 1,
) -> Dict[str, Any]:
    """
    Add points to an image and return history embeddings for propagation.
    
    Args:
        model_predictor: SAM2VideoPredictor instance from build_model_predictor()
        image: cv2 image as numpy array (H, W, 3) in BGR format with uint8 values [0, 255]
        clicks: Array of click coordinates with shape (N, 2) where each row is (x, y)
        obj_id: Object ID for tracking (default: 1)
        
    Returns:
        Dictionary containing history embeddings and state:
        {
            'video_height': int,
            'video_width': int,
            'obj_ids': list,
            'cond_frame_outputs': dict,  # Conditioning frame outputs
            'constants': dict,  # Cached constants
            'obj_id_to_idx': dict,
            'obj_idx_to_id': dict,
            'next_frame_idx': int,
            'image_size': int,
        }
    """
    # Create the top layer predictor
    predictor = SAM2TopLayerPredictor(
        model_predictor,
        fill_hole_area=model_predictor.fill_hole_area,
        non_overlap_masks=model_predictor.non_overlap_masks,
        clear_non_cond_mem_around_input=model_predictor.clear_non_cond_mem_around_input,
    )
    
    # Prepare points and labels
    if clicks.ndim == 1:
        clicks = clicks.reshape(-1, 2)
    points = clicks.astype(np.float32)
    labels = np.ones(len(clicks), dtype=np.int32)  # All positive clicks
    
    # Add points to the frame
    frame_idx, obj_ids, mask_logits = predictor.add_new_points_or_box(
        image=image,
        obj_id=obj_id,
        points=points,
        labels=labels,
        clear_old_points=True,
        normalize_coords=True
    )
    
    # Extract history embeddings (state needed for propagation)
    history_embeddings = {
        'video_height': predictor.video_height,
        'video_width': predictor.video_width,
        'obj_ids': predictor.obj_ids.copy(),
        'cond_frame_outputs': {},  # Deep copy of conditioning frame outputs
        'constants': {},  # Deep copy of constants
        'obj_id_to_idx': dict(predictor.obj_id_to_idx),
        'obj_idx_to_id': dict(predictor.obj_idx_to_id),
        'next_frame_idx': predictor.next_frame_idx,
        'image_size': predictor.image_size,
    }
    
    # Deep copy conditioning frame outputs (they contain the actual embeddings)
    for frame_idx_key, frame_output in predictor.output_dict["cond_frame_outputs"].items():
        history_embeddings['cond_frame_outputs'][frame_idx_key] = {
            'maskmem_features': frame_output.get('maskmem_features'),
            'maskmem_pos_enc': frame_output.get('maskmem_pos_enc'),
            'pred_masks': frame_output.get('pred_masks'),
            'obj_ptr': frame_output.get('obj_ptr'),
            'object_score_logits': frame_output.get('object_score_logits'),
            'pred_masks_video_res': frame_output.get('pred_masks_video_res'),
        }
    
    # Deep copy constants
    for key, value in predictor.constants.items():
        if isinstance(value, torch.Tensor):
            history_embeddings['constants'][key] = value.clone()
        elif isinstance(value, list):
            history_embeddings['constants'][key] = [v.clone() if isinstance(v, torch.Tensor) else v for v in value]
        else:
            history_embeddings['constants'][key] = value
    
    return history_embeddings


def propagate_next_frame(
    model_predictor: SAM2VideoPredictor,
    history_embeddings: Dict[str, Any],
    next_image: np.ndarray,
) -> Dict[int, np.ndarray]:
    """
    Propagate tracking to the next frame using history embeddings.
    
    Args:
        model_predictor: SAM2VideoPredictor instance from build_model_predictor()
        history_embeddings: History embeddings dictionary from add_points()
        next_image: Next frame image as numpy array (H, W, 3) in BGR format with uint8 values [0, 255]
        
    Returns:
        Dictionary mapping object IDs to segmentation masks: {obj_id: mask}
        where mask is a numpy array (H, W) with boolean values
    """
    # Create the top layer predictor
    predictor = SAM2TopLayerPredictor(
        model_predictor,
        fill_hole_area=model_predictor.fill_hole_area,
        non_overlap_masks=model_predictor.non_overlap_masks,
        clear_non_cond_mem_around_input=model_predictor.clear_non_cond_mem_around_input,
    )
    
    # Restore state from history embeddings
    predictor.video_height = history_embeddings['video_height']
    predictor.video_width = history_embeddings['video_width']
    predictor.obj_ids = history_embeddings['obj_ids'].copy()
    predictor.obj_id_to_idx = OrderedDict(history_embeddings['obj_id_to_idx'])
    predictor.obj_idx_to_id = OrderedDict(history_embeddings['obj_idx_to_id'])
    predictor.next_frame_idx = history_embeddings['next_frame_idx']
    
    # Get device from model predictor
    device = model_predictor.device
    
    # Restore constants
    for key, value in history_embeddings['constants'].items():
        if isinstance(value, torch.Tensor):
            predictor.constants[key] = value.to(device)
        elif isinstance(value, list):
            predictor.constants[key] = [v.to(device) if isinstance(v, torch.Tensor) else v for v in value]
        else:
            predictor.constants[key] = value
    
    # Restore conditioning frame outputs
    for frame_idx_key, frame_output in history_embeddings['cond_frame_outputs'].items():
        restored_output = {}
        for key, value in frame_output.items():
            if value is not None and isinstance(value, torch.Tensor):
                restored_output[key] = value.to(device)
            else:
                restored_output[key] = value
        predictor.output_dict["cond_frame_outputs"][frame_idx_key] = restored_output
    
    # Update consolidated frame indices
    predictor.consolidated_frame_inds["cond_frame_outputs"] = set(history_embeddings['cond_frame_outputs'].keys())
    predictor.tracking_has_started = True
    
    # Propagate to next frame
    frame_idx, obj_ids, mask_logits = predictor.propagate_frame(next_image)
    
    # Process mask_logits - shape is (batch, num_objects, H, W) or (num_objects, H, W)
    video_segments = {}
    batch_idx = 0
    
    # Create dilation kernel
    kernel = np.ones((3, 3), np.uint8)
    
    # Process each mask with dilation
    for i, obj_id in enumerate(obj_ids):
        # Convert mask logits to boolean mask
        mask = (mask_logits[batch_idx, i] > 0.0).cpu().numpy()
        
        # Convert boolean to uint8 (0 and 255) for cv2.dilate
        mask_uint8 = mask.astype(np.uint8) * 255
        
        # Apply morphological dilation
        mask_dilated = cv2.dilate(mask_uint8, kernel, iterations=1)
        
        # Convert back to boolean
        mask_dilated_bool = mask_dilated > 0
        
        video_segments[obj_id] = mask_dilated_bool
    
    # Return only the segmentation masks for the current frame
    return video_segments

