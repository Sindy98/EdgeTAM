import os
import argparse
import numpy as np
import torch
import cv2
import time
from typing import Optional, Tuple, Dict, Any
from sam2.build_sam import build_sam2_video_predictor
from sam2.sam2_top_layer_predictor import SAM2TopLayerPredictor


class SequentialPredictor:
    """
    A wrapper around SAM2VideoPredictor that supports sequential frame processing.
    Instead of loading all frames at once, this class processes frames one by one.
    """
    
    def __init__(self, model_cfg: str, checkpoint_path: str, device: torch.device):
        """
        Initialize the sequential predictor.
        
        Args:
            model_cfg: Path to model configuration file
            checkpoint_path: Path to model checkpoint
            device: Device to run inference on
        """
        self.device = device
        
        # Build the SAM2VideoPredictor model
        model_predictor = build_sam2_video_predictor(
            model_cfg, 
            checkpoint_path, 
            device=device
        )
        
        # Create the top layer predictor with the model
        self.predictor = SAM2TopLayerPredictor(
            model_predictor,
            fill_hole_area=model_predictor.fill_hole_area,
            non_overlap_masks=model_predictor.non_overlap_masks,
            clear_non_cond_mem_around_input=model_predictor.clear_non_cond_mem_around_input,
        )

        self.current_frame_idx = 0
        self.video_height = None
        self.video_width = None
        self.image_size = self.predictor.image_size
        self.frame_images = {}  # Store frame images for retrieval if needed
        
    def init_with_first_frame(self, first_frame_path: str) -> Dict[str, Any]:
        """
        Initialize the predictor with just the first frame.
        Note: This method only loads the image to get dimensions.
        The actual frame processing happens in add_points_to_frame.
        
        Args:
            first_frame_path: Path to the first frame image
            
        Returns:
            Dictionary containing initialization info
        """
        # Load image to get dimensions
        img_cv2 = cv2.imread(first_frame_path)
        if img_cv2 is None:
            raise FileNotFoundError(f"Could not read image: {first_frame_path}")
        
        # Store video dimensions (original size, not resized)
        self.video_height, self.video_width = img_cv2.shape[:2]
        
        # Store the first frame image for later use
        self.frame_images[0] = img_cv2.copy()
        
        self.current_frame_idx = 0
        
        return {
            "video_height": self.video_height,
            "video_width": self.video_width,
            "num_frames": 1,
            "current_frame_idx": 0
        }
    
    def load_frame_image(self, frame_path: str) -> np.ndarray:
        """
        Load a frame image from path.
        
        Args:
            frame_path: Path to the frame image
            
        Returns:
            cv2 image as numpy array (BGR format, uint8)
        """
        if not os.path.exists(frame_path):
            raise FileNotFoundError(f"Frame not found: {frame_path}")
        
        img_cv2 = cv2.imread(frame_path)
        if img_cv2 is None:
            raise ValueError(f"Could not read image: {frame_path}")
        
        return img_cv2
    
    def add_points_to_frame(self, image: np.ndarray, obj_id: int, points: np.ndarray, 
                           labels: np.ndarray) -> Tuple[int, list, torch.Tensor]:
        """
        Add points to a specific frame for object tracking.
        
        Args:
            image: cv2 image as numpy array (H, W, 3) in BGR format with uint8 values [0, 255]
            obj_id: Object ID for tracking
            points: Array of point coordinates
            labels: Array of point labels (1 for positive, 0 for negative)
            
        Returns:
            Tuple of (frame_idx, obj_ids, mask_logits)
        """
        # Store video dimensions if not set
        if self.video_height is None or self.video_width is None:
            self.video_height, self.video_width = image.shape[:2]
        
        # Store the first frame image
        self.frame_images[0] = image.copy()
        
        # Use the predictor's add_new_points_or_box method
        frame_idx, obj_ids, mask_logits = self.predictor.add_new_points_or_box(
            image=image,
            obj_id=obj_id,
            points=points,
            labels=labels,
            clear_old_points=True,
            normalize_coords=True
        )
        
        return frame_idx, obj_ids, mask_logits
    
    def propagate_to_next_frame(self, frame_image: np.ndarray) -> Dict[int, Dict[int, np.ndarray]]:
        """
        Propagate tracking to the next frame in the sequence.
        
        Args:
            frame_image: cv2 image as numpy array (H, W, 3) in BGR format with uint8 values [0, 255]
            
        Returns:
            Dictionary containing segmentation results for the frame
        """
        # Check that we have points added first
        if len(self.predictor.output_dict["cond_frame_outputs"]) == 0:
            raise RuntimeError("Must add points to first frame before propagation")
        
        # Use propagate_frame to process the new frame
        frame_idx, obj_ids, mask_logits = self.predictor.propagate_frame(frame_image)
        
        # Store the frame image for later retrieval
        self.frame_images[frame_idx] = frame_image.copy()
        self.current_frame_idx = frame_idx
        
        # Process mask_logits - shape is (batch, num_objects, H, W) or (num_objects, H, W)
        video_segments = {}

        # Shape is (batch, num_objects, H, W)
        batch_idx = 0
        video_segments[frame_idx] = {
            obj_id: (mask_logits[batch_idx, i] > 0.0).cpu().numpy()
            for i, obj_id in enumerate(obj_ids)
        }
        
        return video_segments
    
    def get_current_frame_segmentation(self, frame_idx: int) -> Dict[int, np.ndarray]:
        """
        Get segmentation results for a specific frame.
        
        Args:
            frame_idx: Index of the frame
            
        Returns:
            Dictionary mapping object IDs to segmentation masks
        """
        # Check if we have results for this frame
        output_dict = self.predictor.output_dict
        
        # Look for results in both conditioning and non-conditioning outputs
        frame_results = {}
        
        # Check conditioning frame outputs
        if frame_idx in output_dict["cond_frame_outputs"]:
            frame_output = output_dict["cond_frame_outputs"][frame_idx]
            if "pred_masks_video_res" in frame_output:
                obj_ids = self.predictor.obj_ids
                masks = frame_output["pred_masks_video_res"]
                # Handle different mask shapes
                if masks.dim() == 4:  # (batch, num_objects, H, W)
                    masks = masks[0]  # Remove batch dimension
                for i, obj_id in enumerate(obj_ids):
                    if masks.dim() == 3:  # (num_objects, H, W)
                        frame_results[obj_id] = (masks[i] > 0.0).cpu().numpy()
                    else:
                        frame_results[obj_id] = (masks > 0.0).cpu().numpy()
        
        # Check non-conditioning frame outputs
        if frame_idx in output_dict["non_cond_frame_outputs"]:
            frame_output = output_dict["non_cond_frame_outputs"][frame_idx]
            if "pred_masks_video_res" in frame_output:
                obj_ids = self.predictor.obj_ids
                masks = frame_output["pred_masks_video_res"]
                # Handle different mask shapes
                if masks.dim() == 4:  # (batch, num_objects, H, W)
                    masks = masks[0]  # Remove batch dimension
                for i, obj_id in enumerate(obj_ids):
                    if masks.dim() == 3:  # (num_objects, H, W)
                        frame_results[obj_id] = (masks[i] > 0.0).cpu().numpy()
                    else:
                        frame_results[obj_id] = (masks > 0.0).cpu().numpy()
        
        return frame_results
    
    def get_frame_image(self, frame_idx: int) -> np.ndarray:
        """
        Get the image data for a specific frame.
        
        Args:
            frame_idx: Index of the frame
            
        Returns:
            Frame image as numpy array (BGR format, uint8)
        """
        if frame_idx not in self.frame_images:
            raise ValueError(f"Frame index {frame_idx} not found in stored frames")
        
        return self.frame_images[frame_idx].copy()
    
    def reset(self):
        """Reset the predictor to initial state."""
        self.predictor.reset_state()
        self.current_frame_idx = 0
        self.video_height = None
        self.video_width = None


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
    
    # Initialize sequential predictor
    predictor = SequentialPredictor(args.config, args.checkpoint, device)
    
    # Get list of frame files
    frame_names = [
        p for p in os.listdir(args.video_dir)
        if os.path.splitext(p)[-1] in [".jpg", ".jpeg", ".JPG", ".JPEG"]
    ]
    frame_names.sort(key=lambda p: int(os.path.splitext(p)[0]))
    
    if not frame_names:
        print(f"No image files found in {args.video_dir}")
        return
    
    # Initialize with first frame
    first_frame_path = os.path.join(args.video_dir, frame_names[0])
    print(f"Initializing with first frame: {first_frame_path}")
    init_info = predictor.init_with_first_frame(first_frame_path)
    print(f"Initialized: {init_info}")
    
    # Interactive point selection on first frame
    clicks = []
    window_name = "Click to add positive points (ESC to continue)"
    img_display_bgr = cv2.imread(first_frame_path)  # Keep BGR for processing
    img_display = cv2.cvtColor(img_display_bgr, cv2.COLOR_BGR2RGB)  # RGB for display
    
    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            print(f"Mouse clicked at: ({x}, {y})")
            clicks.append((x, y))
            points = np.array(clicks, dtype=np.float32)
            labels = np.array([1] * len(clicks), dtype=np.int32)
            
            # Add points to the first frame (use BGR format)
            frame_idx, obj_ids, mask_logits = predictor.add_points_to_frame(
                img_display_bgr, obj_id=1, points=points, labels=labels
            )
            
            # Show mask result
            # mask_logits is video_res_masks with shape (batch, num_objects, H, W) or (num_objects, H, W)
            if mask_logits.dim() == 4:  # (batch, num_objects, H, W)
                mask = (mask_logits[0, 0] > 0).cpu().numpy().astype(np.uint8)
            elif mask_logits.dim() == 3:  # (num_objects, H, W)
                mask = (mask_logits[0] > 0).cpu().numpy().astype(np.uint8)
            else:
                mask = (mask_logits > 0).cpu().numpy().astype(np.uint8)
            
            # Resize mask to match display image if needed
            if mask.shape[:2] != img_display.shape[:2]:
                mask = cv2.resize(mask, (img_display.shape[1], img_display.shape[0]), interpolation=cv2.INTER_NEAREST)
            
            mask_color = np.zeros_like(img_display)
            mask_color[:, :, 1] = 255  # green mask
            mask_overlay = cv2.addWeighted(img_display, 0.7, mask_color * mask[..., None], 0.3, 0)
            cv2.circle(mask_overlay, (x, y), 7, (0, 255, 0), -1)
            cv2.imshow(window_name, mask_overlay)
    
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
    average_time = 0
    frames = 0
    import time
    
    # Process frames sequentially
    for i in range(1, len(frame_names)):
        frame_path = os.path.join(args.video_dir, frame_names[i])
        print(f"Processing frame {i}: {frame_names[i]}")
        
        # Load the frame image
        frame_image = predictor.load_frame_image(frame_path)
        start_time = time.time()
        
        # Propagate tracking to the new frame
        video_segments = predictor.propagate_to_next_frame(frame_image)
        
        # Get the frame_idx from the return value
        frame_idx = list(video_segments.keys())[0] if video_segments else None
        
        # Collect all masks for this frame
        if frame_idx is not None and frame_idx in video_segments:
            frames += 1
            combined_mask = np.zeros((predictor.video_height, predictor.video_width), dtype=np.uint8)
            print(f"  Found {len(video_segments[frame_idx])} objects in video_segments for frame {frame_idx}")
            for obj_id, mask in video_segments[frame_idx].items():
                # mask is already (H, W) from the indexing fix above
                if mask.ndim > 2:
                    # If there's an extra dimension, squeeze it
                    mask = mask.squeeze()
                mask = (mask > 0.0).astype(np.uint8)
                mask_sum = mask.sum()
                print(f"  Object {obj_id}: mask shape={mask.shape}, non-zero pixels={mask_sum}")
                combined_mask = np.logical_or(combined_mask, mask).astype(np.uint8)
            print(f"  Combined mask: non-zero pixels={combined_mask.sum()}")
            
            used_time = time.time() - start_time
            average_time += used_time
            print(f"Frame {i} processed in {used_time:.6f}s, average time: {average_time/frames:.6f}s")
            kernel = np.ones((5, 5), np.uint8)
            mask_dilated = cv2.dilate(combined_mask, kernel, iterations=1)
            frame_img = cv2.imread(frame_path)
            frame_img = cv2.cvtColor(frame_img, cv2.COLOR_BGR2RGB)
            mask_color = np.zeros_like(frame_img)
            mask_color[:, :, 1] = 255  # green mask
            mask_overlay = cv2.addWeighted(frame_img, 0.7, mask_color * mask_dilated[..., None], 0.3, 0)
            cv2.imshow(f"Sequential Frame", mask_overlay)
            cv2.waitKey(500)  # Display each frame for 500ms
        else:
            print(f"  Warning: frame_idx {frame_idx} not found in video_segments. Keys: {list(video_segments.keys())}")
    
    cv2.destroyAllWindows()
    print("Sequential processing complete!")


if __name__ == "__main__":
    main()
