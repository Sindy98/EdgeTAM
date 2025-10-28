import os
import argparse
import numpy as np
import torch
import cv2
import time
from typing import Optional, Tuple, Dict, Any
from collections import OrderedDict
from PIL import Image
from sam2.build_sam import build_sam2_video_predictor
from sam2.utils.misc import load_video_frames
import copy
from sam2.modeling.memory_attention import replace_memory_attention_with_onnx
from sam2.modeling.memory_encoder import replace_memory_encoder_with_onnx
from sam2.modeling.perceiver import replace_spatial_perceiver_with_onnx
from sam2.modeling.sam.prompt_encoder import replace_sam_prompt_encoder_with_onnx
from export_mask_decoder_separate import replace_sam_mask_decoder_with_onnx_comprehensive
from sam2.sam2_top_layer_predictor import SAM2TopLayerPredictor
def get_image(path, image_size: int):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")

    img_pil = Image.open(path)
    img_np = np.array(img_pil.convert("RGB").resize((image_size, image_size)))
    if img_np.dtype == np.uint8:  # np.uint8 is expected for JPEG images
        img_np = img_np / 255.0
    
    img = torch.from_numpy(img_np).permute(2, 0, 1)
    # Compute mean and std from the image itself
    img_mean = (0.485, 0.456, 0.406)
    img_std = (0.229, 0.224, 0.225)
    img_mean = torch.tensor(img_mean, dtype=torch.float32)[:, None, None]
    img_std = torch.tensor(img_std, dtype=torch.float32)[:, None, None]
    img = (img - img_mean) / img_std
    height, width = img_pil.size[1], img_pil.size[0]
    return img, height, width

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
        predictor = build_sam2_video_predictor(model_cfg, checkpoint_path, device=device)
        self.predictor = SAM2TopLayerPredictor(
            predictor, 
            fill_hole_area=predictor.fill_hole_area,
            non_overlap_masks=predictor.non_overlap_masks,
            clear_non_cond_mem_around_input=predictor.clear_non_cond_mem_around_input,
            onnx_model_path="onnx_models/add_points_onnx.onnx",
            use_onnx=True,
            onnx_propagate_model_path="onnx_models/propagate_onnx.onnx",
            use_onnx_propagate=True,
        )
        
        # Log ONNX configuration
        print(f"✓ ONNX Add Points: {'Enabled' if self.predictor.use_onnx else 'Disabled'}")
        print(f"✓ ONNX Propagate: {'Enabled' if self.predictor.use_onnx_propagate else 'Disabled'}")
        if self.predictor.use_onnx:
            print(f"  - Add Points ONNX model: {self.predictor.onnx_wrapper is not None}")
        if self.predictor.use_onnx_propagate:
            print(f"  - Propagate ONNX model: {self.predictor.onnx_propagate_wrapper is not None}")
        # replace_memory_attention_with_onnx(
        #     self.predictor,
        #     onnx_path="onnx_models/memory_attention.onnx",
        #     providers=["CUDAExecutionProvider"] if device.type == "cuda" else None
        # )
        # replace_memory_encoder_with_onnx(self.predictor, "onnx_models/memory_encoder.onnx")
        # replace_spatial_perceiver_with_onnx(self.predictor, "onnx_models/perceiver.onnx")
        # replace_sam_prompt_encoder_with_onnx(
        #     self.predictor,
        #     onnx_path="onnx_models/prompt_encoder.onnx"
        # )
        # replace_sam_mask_decoder_with_onnx_comprehensive(
        #     self.predictor,
        #     main_onnx_path="onnx_models/mask_decoder_main.onnx",
        #     conv_s0_onnx_path="onnx_models/mask_decoder_conv_s0.onnx",
        #     conv_s1_onnx_path="onnx_models/mask_decoder_conv_s1.onnx"
        # )
        self.inference_state = None
        self.current_frame_idx = 0
        self.video_height = None
        self.video_width = None
        self.image_size = self.predictor.image_size
        
    def init_with_first_frame(self, first_frame_path: str) -> Dict[str, Any]:
        """
        Initialize the predictor with just the first frame.
        
        Args:
            first_frame_path: Path to the first frame image
            
        Returns:
            Dictionary containing initialization info
        """
        img, height, width = get_image(first_frame_path, self.image_size)
        # Store video dimensions
        self.video_height = height
        self.video_width = width
        
        # Initialize inference state with just the first frame
        self.inference_state = {}
        self.inference_state["images"] = img.unsqueeze(0).to(self.device)  # (1, 3, H, W)
        self.inference_state["num_frames"] = 1  # Start with just one frame
        self.inference_state["offload_video_to_cpu"] = False
        self.inference_state["offload_state_to_cpu"] = False
        self.inference_state["video_height"] = height
        self.inference_state["video_width"] = width
        self.inference_state["device"] = self.device
        self.inference_state["storage_device"] = self.device
        
        # Initialize tracking state
        self.inference_state["point_inputs_per_obj"] = {}
        self.inference_state["mask_inputs_per_obj"] = {}
        self.inference_state["cached_features"] = {}
        self.inference_state["constants"] = {}
        self.inference_state["obj_id_to_idx"] = OrderedDict()
        self.inference_state["obj_idx_to_id"] = OrderedDict()
        self.inference_state["obj_ids"] = []
        
        # Initialize output dictionaries
        self.inference_state["output_dict"] = {
            "cond_frame_outputs": {},
            "non_cond_frame_outputs": {},
        }
        self.inference_state["output_dict_per_obj"] = {}
        self.inference_state["temp_output_dict_per_obj"] = {}
        
        # Initialize consolidated frame tracking
        self.inference_state["consolidated_frame_inds"] = {
            "cond_frame_outputs": set(),
            "non_cond_frame_outputs": set(),
        }
        
        # Initialize tracking metadata
        self.inference_state["tracking_has_started"] = False
        self.inference_state["frames_already_tracked"] = {}
        
        self.current_frame_idx = 0
        
        return {
            "video_height": height,
            "video_width": width,
            "num_frames": 1,
            "current_frame_idx": 0
        }
    
    def add_frame(self, frame_path: str) -> int:
        """
        Add a new frame to the sequence.
        
        Args:
            frame_path: Path to the new frame image
            
        Returns:
            Frame index of the added frame
        """
        if self.inference_state is None:
            raise RuntimeError("Must initialize with first frame before adding more frames")
            
        if not os.path.exists(frame_path):
            raise FileNotFoundError(f"Frame not found: {frame_path}")
        
        img, height, width = get_image(frame_path, self.image_size)
        
        # Add the new frame to the images tensor
        self.inference_state["images"] = torch.cat([
            self.inference_state["images"][:1], 
            img.unsqueeze(0).to(self.device)
        ], dim=0)
        
        # Update frame count
        self.inference_state["num_frames"] = 2
        self.current_frame_idx = self.inference_state["num_frames"] - 1
        
        return self.current_frame_idx
    
    def add_points_to_frame(self, frame_idx: int, obj_id: int, points: np.ndarray, 
                           labels: np.ndarray) -> Tuple[int, list, torch.Tensor]:
        """
        Add points to a specific frame for object tracking.
        
        Args:
            frame_idx: Index of the frame to add points to
            obj_id: Object ID for tracking
            points: Array of point coordinates
            labels: Array of point labels (1 for positive, 0 for negative)
            
        Returns:
            Tuple of (frame_idx, obj_ids, mask_logits)
        """
        if self.inference_state is None:
            raise RuntimeError("Must initialize with first frame before adding points")
            
        if frame_idx >= self.inference_state["num_frames"]:
            raise ValueError(f"Frame index {frame_idx} exceeds available frames")


        
        # Use the predictor's add_new_points_or_box method
        return self.predictor.add_new_points_or_box(
            inference_state=self.inference_state,
            frame_idx=frame_idx,
            obj_id=obj_id,
            points=points,
            labels=labels,
            clear_old_points=True,
            normalize_coords=True
        )
    
    def propagate_to_next_frame(self, start_frame_idx: Optional[int] = None) -> Dict[int, Dict[int, np.ndarray]]:
        """
        Propagate tracking to the next frame in the sequence.
        
        Args:
            start_frame_idx: Frame to start propagation from (defaults to current frame)
            
        Returns:
            Dictionary containing segmentation results for each frame
        """
        if self.inference_state is None:
            raise RuntimeError("Must initialize with first frame before propagation")
            
        if start_frame_idx is None:
            start_frame_idx = self.current_frame_idx
            
        # Log which method is being used for propagation
        if self.predictor.use_onnx_propagate and self.predictor.onnx_propagate_wrapper is not None:
            print(f"  Using ONNX propagation for frame {start_frame_idx}")
        else:
            print(f"  Using original model propagation for frame {start_frame_idx}")
            
        # Run propagation for just the next frame
        video_segments = {}
        
        for out_frame_idx, out_obj_ids, out_mask_logits in self.predictor.propagate_in_video(
            self.inference_state,
            start_frame_idx=start_frame_idx,
            max_frame_num_to_track=1  # Only process one frame at a time
        ):
            video_segments[out_frame_idx] = {
            out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
            for i, out_obj_id in enumerate(out_obj_ids)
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
        if self.inference_state is None:
            raise RuntimeError("Must initialize with first frame")
            
        if frame_idx >= self.inference_state["num_frames"]:
            raise ValueError(f"Frame index {frame_idx} exceeds available frames")
        
        # Check if we have results for this frame
        output_dict = self.inference_state["output_dict"]
        consolidated_frame_inds = self.inference_state["consolidated_frame_inds"]
        
        # Look for results in both conditioning and non-conditioning outputs
        frame_results = {}
        
        # Check conditioning frame outputs
        if frame_idx in output_dict["cond_frame_outputs"]:
            frame_output = output_dict["cond_frame_outputs"][frame_idx]
            if "pred_masks_video_res" in frame_output:
                obj_ids = self.inference_state["obj_ids"]
                masks = frame_output["pred_masks_video_res"]
                for i, obj_id in enumerate(obj_ids):
                    frame_results[obj_id] = (masks[i] > 0.0).cpu().numpy()
        
        # Check non-conditioning frame outputs
        if frame_idx in output_dict["non_cond_frame_outputs"]:
            frame_output = output_dict["non_cond_frame_outputs"][frame_idx]
            if "pred_masks_video_res" in frame_output:
                obj_ids = self.inference_state["obj_ids"]
                masks = frame_output["pred_masks_video_res"]
                for i, obj_id in enumerate(obj_ids):
                    frame_results[obj_id] = (masks[i] > 0.0).cpu().numpy()
        
        return frame_results
    
    def get_frame_image(self, frame_idx: int) -> np.ndarray:
        """
        Get the image data for a specific frame.
        
        Args:
            frame_idx: Index of the frame
            
        Returns:
            Frame image as numpy array
        """
        if self.inference_state is None:
            raise RuntimeError("Must initialize with first frame")
            
        if frame_idx >= self.inference_state["num_frames"]:
            raise ValueError(f"Frame index {frame_idx} exceeds available frames")
        
        # Get the frame from the images tensor
        frame_tensor = self.inference_state["images"][frame_idx]
        
        # Convert from tensor to numpy array and denormalize
        frame_np = frame_tensor.cpu().numpy().transpose(1, 2, 0)
        
        # Denormalize (assuming ImageNet normalization)
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        frame_np = frame_np * std + mean
        frame_np = np.clip(frame_np, 0, 1)
        frame_np = (frame_np * 255).astype(np.uint8)
        
        return frame_np
    
    def reset(self):
        """Reset the predictor to initial state."""
        self.inference_state = None
        self.current_frame_idx = 0
        self.video_height = None
        self.video_width = None


def setup_device():
    """Set up the computation device and configure PyTorch settings."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    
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
    img_display = cv2.imread(first_frame_path)
    img_display = cv2.cvtColor(img_display, cv2.COLOR_BGR2RGB)
    
    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            print(f"Mouse clicked at: ({x}, {y})")
            clicks.append((x, y))
            points = np.array(clicks, dtype=np.float32)
            labels = np.array([1] * len(clicks), dtype=np.int32)
            
            # Add points to the first frame
            frame_idx, obj_ids, mask_logits = predictor.add_points_to_frame(
                frame_idx=0, obj_id=1, points=points, labels=labels
            )
            
            # Show mask result
            mask = (mask_logits[0] > 0).cpu().numpy().astype(np.uint8)[0]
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
        
        # Add the new frame
        frame_idx = predictor.add_frame(frame_path)
        start_time = time.time()
        
        # Propagate tracking to the new frame
        video_segments = predictor.propagate_to_next_frame(start_frame_idx=frame_idx - 1)
        
        # Collect all masks for this frame
        if frame_idx in video_segments:
            frames += 1
            combined_mask = np.zeros((predictor.video_height, predictor.video_width), dtype=np.uint8)
            for obj_id, mask in video_segments[frame_idx].items():
                mask = mask.astype(np.uint8)[0]
                combined_mask = np.logical_or(combined_mask, mask).astype(np.uint8)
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
    
    cv2.destroyAllWindows()
    print("Sequential processing complete!")


if __name__ == "__main__":
    main()
