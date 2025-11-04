# EdgeTAM API

Simple API library for EdgeTAM video object tracking.

## Installation

### Using pip:
```bash
pip install -e .
```

### Using uv:
```bash
uv pip install -e .
```

## Usage

```python
import cv2
import numpy as np
from edgetam_api import build_model_predictor, add_points, propagate_next_frame

# Step 1: Build the model predictor (once)
# Use config name relative to sam2 package (e.g., "configs/edgetam.yaml")
# or provide an absolute path to your config file
model_predictor = build_model_predictor(
    model_cfg="configs/edgetam.yaml",  # Found in sam2/configs/edgetam.yaml
    checkpoint_path="checkpoints/edgetam.pt"
)

# Step 2: Load first frame and add points
first_frame = cv2.imread("frame0.jpg")
clicks = np.array([[100, 200], [150, 250]])  # (x, y) coordinates

history_embeddings = add_points(
    model_predictor=model_predictor,
    image=first_frame,
    clicks=clicks,
    obj_id=1
)

# Step 3: Propagate to next frames
for frame_idx in range(1, 10):
    next_frame = cv2.imread(f"frame{frame_idx}.jpg")
    masks = propagate_next_frame(
        model_predictor=model_predictor,
        history_embeddings=history_embeddings,
        next_image=next_frame
    )
    
    # masks is a dict: {obj_id: mask_array}
    for obj_id, mask in masks.items():
        print(f"Object {obj_id}: {mask.sum()} pixels")
```

## API Reference

### `build_model_predictor(model_cfg, checkpoint_path, device=None)`

Build and return the SAM2VideoPredictor model.

**Parameters:**
- `model_cfg` (str): Path to model configuration file. Can be:
    - A config name relative to sam2 package (e.g., "configs/edgetam.yaml" or "edgetam.yaml")
    - An absolute file path to a config file
- `checkpoint_path` (str): Path to model checkpoint file
- `device` (torch.device, optional): Device to run inference on. Auto-detects if None.

**Returns:**
- `SAM2VideoPredictor`: Model predictor instance

### `add_points(model_predictor, image, clicks, obj_id=1)`

Add points to an image and return history embeddings for propagation.

**Parameters:**
- `model_predictor` (SAM2VideoPredictor): Model predictor from `build_model_predictor()`
- `image` (np.ndarray): cv2 image (H, W, 3) in BGR format, uint8 [0, 255]
- `clicks` (np.ndarray): Click coordinates (N, 2) where each row is (x, y)
- `obj_id` (int): Object ID for tracking (default: 1)

**Returns:**
- `dict`: History embeddings dictionary containing:
  - `video_height`, `video_width`: Video dimensions
  - `obj_ids`: List of object IDs
  - `cond_frame_outputs`: Conditioning frame outputs with embeddings
  - `constants`: Cached constants
  - `obj_id_to_idx`, `obj_idx_to_id`: Object ID mappings
  - `next_frame_idx`: Next frame index
  - `image_size`: Model image size

### `propagate_next_frame(model_predictor, history_embeddings, next_image)`

Propagate tracking to the next frame using history embeddings.

**Parameters:**
- `model_predictor` (SAM2VideoPredictor): Model predictor from `build_model_predictor()`
- `history_embeddings` (dict): History embeddings from `add_points()`
- `next_image` (np.ndarray): Next frame image (H, W, 3) in BGR format, uint8 [0, 255]

**Returns:**
- `dict`: Dictionary mapping object IDs to segmentation masks `{obj_id: mask}`
  where mask is a numpy array (H, W) with boolean values

