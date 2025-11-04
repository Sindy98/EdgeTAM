import os
import argparse
import numpy as np
import torch
import cv2
import time
import pickle
from collections import OrderedDict
from typing import Optional, Tuple, Dict, Any
from sam2.build_sam import build_sam2_video_predictor
from sam2.sam2_top_layer_predictor import SAM2TopLayerPredictor


def setup_device():
    # """Set up the computation device and configure PyTorch settings."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cuda")
    
    print(f"using device: {device}")

    if device.type == "cuda":
        # use bfloat16 for the entire script
        torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
        # turn on tfloat32 for Ampere GPUs
        if torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    elif device.type == "mps":
        print(
            "\nSupport for MPS devices is preliminary. EdgeTAM is trained with CUDA and might "
            "give numerically different outputs and sometimes degraded performance on MPS. "
            "See e.g. https://github.com/pytorch/pytorch/issues/84936 for a discussion."
        )
    
    return device


def show_mask(mask, ax, random_color=False, borders=True):
    """Display a mask on the given axis."""
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        color = np.array([30/255, 144/255, 255/255, 0.6])
    h, w = mask.shape[-2:]
    mask = mask.astype(np.uint8)
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    if borders:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        # Try to smooth contours
        contours = [cv2.approxPolyDP(contour, epsilon=0.01, closed=True) for contour in contours]
        mask_image = cv2.drawContours(mask_image, contours, -1, (1, 1, 1, 0.5), thickness=2)
    ax.imshow(mask_image)


def show_points(coords, labels, ax, marker_size=375):
    """Display points on the given axis."""
    pos_points = coords[labels == 1]
    neg_points = coords[labels == 0]
    ax.scatter(pos_points[:, 0], pos_points[:, 1], color='green', marker='*', 
               s=marker_size, edgecolor='white', linewidth=1.25)
    ax.scatter(neg_points[:, 0], neg_points[:, 1], color='red', marker='*', 
               s=marker_size, edgecolor='white', linewidth=1.25)


def main():
    """Main function demonstrating sequential prediction."""
    parser = argparse.ArgumentParser(description='EdgeTAM Sequential Predictor Example')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/edgetam.pt',
                        help='Path to EdgeTAM checkpoint')
    parser.add_argument('--config', type=str, default='edgetam.yaml',
                        help='Path to model config file')
    parser.add_argument('--video_dir', type=str, default='/home/xinyu.sun/EdgeTAM/notebooks/videos/cone_shuffled',
                        help='Directory containing video frames')
    
    args = parser.parse_args()
    
    # Set up device
    device = setup_device()
    
    # Get list of frame files
    frame_names = [
        p for p in os.listdir(args.video_dir)
        if os.path.splitext(p)[-1] in [".jpg", ".jpeg", ".JPG", ".JPEG"]
    ]
    frame_names.sort(key=lambda p: int(os.path.splitext(p)[0]))
    model_predictor = build_sam2_video_predictor(
        args.config,
        args.checkpoint,
        device=device
    )
    if not frame_names:
        print(f"No image files found in {args.video_dir}")
        return
    
    # Load first frame
    first_frame_path = os.path.join(args.video_dir, frame_names[0])
    print(f"Loading first frame: {first_frame_path}")
    first_frame_bgr = cv2.imread(first_frame_path)
    if first_frame_bgr is None:
        raise FileNotFoundError(f"Could not read image: {first_frame_path}")
    
    # Interactive point selection on first frame
    clicks = []
    window_name = "Click to add positive points (ESC to continue)"
    img_display = cv2.cvtColor(first_frame_bgr, cv2.COLOR_BGR2RGB)  # RGB for display
    
    # Temporary predictor for interactive preview (optional - can be removed for faster startup)
    preview_history = None
    
    def mouse_callback(event, x, y, flags, param):
        nonlocal preview_history
        if event == cv2.EVENT_LBUTTONDOWN:
            print(f"Mouse clicked at: ({x}, {y})")
            clicks.append((x, y))
            # Show click on image
            cv2.circle(img_display, (x, y), 7, (0, 255, 0), -1)
            cv2.imshow(window_name, img_display)
    
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)
    cv2.imshow(window_name, img_display)
    
    print("Click on objects to track, then press ESC to start sequential processing.")
    while True:
        key = cv2.waitKey(1)
        if key == 27:  # ESC key
            break
    
    cv2.destroyAllWindows()
    
    if not clicks:
        print("No points selected. Exiting.")
        return
    
    print(f"Selected {len(clicks)} points. Starting sequential processing...")
    
    # Step 1: Add points to first frame and get history embeddings
    clicks_array = np.array(clicks, dtype=np.float32)
    print("Adding points to first frame...")
    history_embeddings = add_points(
        model_predictor=model_predictor,
        image=first_frame_bgr,
        clicks=clicks_array,
        obj_id=1,
        device=device
    )
    print(f"Initialized with video dimensions: {history_embeddings['video_height']}x{history_embeddings['video_width']}")
    print(f"Tracking {len(history_embeddings['obj_ids'])} object(s)")
    
    # Step 2: Process subsequent frames using propagate_next_frame
    average_time = 0
    frames = 0
    video_height = history_embeddings['video_height']
    video_width = history_embeddings['video_width']
    
    for i in range(1, len(frame_names)):
        frame_path = os.path.join(args.video_dir, frame_names[i])
        print(f"Processing frame {i}: {frame_names[i]}")
        
        start_time = time.time()
        frame_image = cv2.imread(frame_path)
        if frame_image is None:
            print(f"  Warning: Could not load frame {i}")
            continue
        
        # Propagate tracking to the new frame
        masks = propagate_next_frame(
            model_predictor=model_predictor,
            history_embeddings=history_embeddings,
            next_image=frame_image,
            device=device
        )
        
        # Process and visualize results
        if masks:
            frames += 1
            combined_mask = np.zeros((video_height, video_width), dtype=np.uint8)
            print(f"  Found {len(masks)} objects")
            for obj_id, mask in masks.items():
                # mask is already (H, W) boolean array
                if mask.ndim > 2:
                    mask = mask.squeeze()
                mask_uint8 = mask.astype(np.uint8)
                mask_sum = mask_uint8.sum()
                print(f"  Object {obj_id}: mask shape={mask.shape}, non-zero pixels={mask_sum}")
                combined_mask = np.logical_or(combined_mask, mask_uint8).astype(np.uint8)
            print(f"  Combined mask: non-zero pixels={combined_mask.sum()}")
            
            used_time = time.time() - start_time
            average_time += used_time
            print(f"Frame {i} processed in {used_time:.6f}s, average time: {average_time/frames:.6f}s")
            
            # Visualize
            kernel = np.ones((5, 5), np.uint8)
            mask_dilated = cv2.dilate(combined_mask, kernel, iterations=1)
            frame_img_rgb = cv2.cvtColor(frame_image, cv2.COLOR_BGR2RGB)
            mask_color = np.zeros_like(frame_img_rgb)
            mask_color[:, :, 1] = 255  # green mask
            mask_overlay = cv2.addWeighted(frame_img_rgb, 0.7, mask_color * mask_dilated[..., None], 0.3, 0)
            cv2.imshow(f"Sequential Frame", mask_overlay)
            cv2.waitKey(500)  # Display each frame for 500ms
        else:
            print(f"  Warning: No masks returned for frame {i}")
    
    cv2.destroyAllWindows()
    print("Sequential processing complete!")


def add_points(
    model_predictor: SAM2TopLayerPredictor,
    image: np.ndarray,
    clicks: np.ndarray,
    obj_id: int = 1,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Add points to an image and return history embeddings for propagation.
    
    Args:
        model_cfg: Path to model configuration file
        checkpoint_path: Path to model checkpoint
        image: cv2 image as numpy array (H, W, 3) in BGR format with uint8 values [0, 255]
        clicks: Array of click coordinates with shape (N, 2) where each row is (x, y)
        obj_id: Object ID for tracking (default: 1)
        device: Device to run inference on (if None, will auto-detect)
        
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
        }
    """
    # Set up device if not provided
    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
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
    model_predictor: SAM2TopLayerPredictor,
    history_embeddings: Dict[str, Any],
    next_image: np.ndarray,
    device: Optional[torch.device] = None,
) -> Dict[int, np.ndarray]:
    """
    Propagate tracking to the next frame using history embeddings.
    
    Args:
        model_cfg: Path to model configuration file
        checkpoint_path: Path to model checkpoint
        history_embeddings: History embeddings dictionary from add_points()
        next_image: Next frame image as numpy array (H, W, 3) in BGR format with uint8 values [0, 255]
        device: Device to run inference on (if None, will auto-detect)
        
    Returns:
        Dictionary mapping object IDs to segmentation masks: {obj_id: mask}
        where mask is a numpy array (H, W) with boolean values
    """
    # Set up device if not provided
    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
       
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
    video_segments[frame_idx] = {
        obj_id: (mask_logits[batch_idx, i] > 0.0).cpu().numpy()
        for i, obj_id in enumerate(obj_ids)
    }
    
    # Return only the segmentation masks for the current frame
    return video_segments[frame_idx]


if __name__ == "__main__":
    main()
