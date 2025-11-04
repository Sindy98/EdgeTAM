# Quick Start Guide

## Installation

```bash
pip install edgetam-1.0.0-*.whl
```

## Basic Usage

```python
import cv2
import numpy as np
from edgetam_api import build_model_predictor, add_points, propagate_next_frame

# Step 1: Build model (once)
model_predictor = build_model_predictor(
    model_cfg="configs/edgetam.yaml",  # Config name in sam2 package
    checkpoint_path="path/to/edgetam.pt"  # Your checkpoint file
)

# Step 2: Initialize with points on first frame
first_frame = cv2.imread("frame0.jpg")
clicks = np.array([[100, 200]])  # (x, y) coordinates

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

## Config File Paths

The `model_cfg` parameter accepts:

1. **Config names relative to sam2 package** (recommended):
   - `"configs/edgetam.yaml"` - searches in `sam2/configs/edgetam.yaml`
   - `"edgetam.yaml"` - searches in `sam2/edgetam.yaml`

2. **Absolute paths** (only if inside sam2 package):
   - If your config is at `/path/to/sam2/configs/myconfig.yaml`, it will work
   - Configs outside the sam2 package are not supported

**Note:** When using the installed package, config files are included in the `sam2` package. Use config names like `"configs/edgetam.yaml"` rather than absolute paths.

## Available Config Files

After installation, these configs are available:
- `configs/edgetam.yaml` - EdgeTAM model config
- `configs/sam2/sam2_hiera_t.yaml` - SAM2 tiny
- `configs/sam2/sam2_hiera_s.yaml` - SAM2 small
- `configs/sam2/sam2_hiera_b+.yaml` - SAM2 base+
- `configs/sam2/sam2_hiera_l.yaml` - SAM2 large

## Troubleshooting

### "Cannot find primary config"
- Use config names relative to sam2 package (e.g., `"configs/edgetam.yaml"`)
- Don't use absolute paths unless the file is inside the sam2 package

### "ModuleNotFoundError: No module named 'sam2'"
- Make sure the package is installed: `pip list | grep edgetam`
- Reinstall the wheel if needed

