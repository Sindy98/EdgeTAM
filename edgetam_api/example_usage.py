"""
Example usage of EdgeTAM API

This script demonstrates how to use the EdgeTAM API library for video object tracking.
"""

import cv2
import numpy as np
from edgetam_api import build_model_predictor, add_points, propagate_next_frame

def main():
    # Configuration
    # Use config name relative to sam2 package (works with installed package)
    # Options: "edgetam.yaml", "configs/edgetam.yaml", or absolute path to your config file
    model_cfg = "edgetam.yaml"  # This will be found in sam2/configs/edgetam.yaml
    checkpoint_path = "checkpoints/edgetam.pt"  # Update this to your checkpoint path
    
    # Step 1: Build the model predictor (once, reuse for all frames)
    print("Building model predictor...")
    model_predictor = build_model_predictor(
        model_cfg=model_cfg,
        checkpoint_path=checkpoint_path
    )
    print("Model predictor built successfully!")
    
    # Step 2: Load first frame and add points
    print("\nLoading first frame and adding points...")
    first_frame = cv2.imread("/home/xinyu.sun/EdgeTAM/notebooks/videos/cone_shuffled/00078.jpg")  # Replace with your image path
    
    if first_frame is None:
        print("Error: Could not load image. Please check the path.")
        return
    
    # Define click points (x, y) coordinates
    clicks = np.array([
        [122, 122]
    ])
    
    # Add points and get history embeddings
    history_embeddings = add_points(
        model_predictor=model_predictor,
        image=first_frame,
        clicks=clicks,
        obj_id=1
    )
    print(f"Added points. History embeddings created for {len(history_embeddings['obj_ids'])} object(s).")
    
    # Step 3: Propagate to next frames (example with same image, but in practice use video frames)
    print("\nPropagating to next frame...")
    next_frame = first_frame.copy()  # In practice, load next video frame
    
    masks = propagate_next_frame(
        model_predictor=model_predictor,
        history_embeddings=history_embeddings,
        next_image=next_frame
    )
    
    print(f"Propagation complete. Got masks for {len(masks)} object(s).")
    
    # Visualize results
    for obj_id, mask in masks.items():
        mask_pixels = mask.sum()
        print(f"  Object {obj_id}: {mask_pixels} pixels segmented")
        
        # Create visualization (optional)
        overlay = next_frame.copy()
        overlay[mask] = [0, 255, 0]  # Green overlay
        result = cv2.addWeighted(next_frame, 0.7, overlay, 0.3, 0)
        
        cv2.imwrite(f"result_object_{obj_id}.jpg", result)
        print(f"  Saved visualization to result_object_{obj_id}.jpg")

if __name__ == "__main__":
    main()

