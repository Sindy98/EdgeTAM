# Installing EdgeTAM API Library

This guide explains how to install the EdgeTAM API library using pip or uv.

## Installation Methods

### Method 1: Install from Wheel (Binary Distribution) - Recommended for End Users

If you have a pre-built wheel file (`.whl`), install it directly:
```bash
pip install edgetam-1.0.0-*.whl
```

Or from a URL:
```bash
pip install https://example.com/path/to/edgetam-1.0.0-*.whl
```

**Benefits:**
- No compilation required
- Faster installation
- Works on the target platform without build tools

See [BUILD_DISTRIBUTION.md](BUILD_DISTRIBUTION.md) for building wheel files.

### Method 2: Install from Source (Development)

Install in editable mode (for development):
```bash
pip install -e .
```

Install in production mode:
```bash
pip install .
```

### Method 3: Using uv (Modern Python Package Manager)

Install in editable mode (for development):
```bash
uv pip install -e .
```

Install in production mode:
```bash
uv pip install .
```

Install from wheel:
```bash
uv pip install edgetam-1.0.0-*.whl
```

## What Gets Installed

The installation includes:
- `edgetam_api`: The main API library with `build_model_predictor`, `add_points`, and `propagate_next_frame` functions
- `sam2`: The underlying SAM2 model implementation
- **All required dependencies are automatically installed**, including:
  - `torch>=2.3.1` (PyTorch)
  - `torchvision>=0.18.1`
  - `numpy>=1.24.4`
  - `opencv-python>=4.7.0`
  - `hydra-core>=1.3.2`
  - `iopath>=0.1.10`
  - `pillow>=9.4.0`
  - `timm>=1.0.0` (PyTorch Image Models - required for EdgeTAM config)

### Installing PyTorch Separately (Optional)

**You don't need to install torch separately** - pip will automatically install it along with the package.

However, if you need a specific PyTorch version or CUDA support, you may want to install torch first:

```bash
# Install PyTorch with CUDA (example)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Then install EdgeTAM
pip install edgetam-1.0.0-*.whl
```

Or for CPU-only:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install edgetam-1.0.0-*.whl
```

**Note:** If you install torch separately, pip will still check the version requirements and won't reinstall unless needed.

## Usage After Installation

Once installed, you can import and use the API from anywhere:

```python
from edgetam_api import build_model_predictor, add_points, propagate_next_frame

# Build model once
model_predictor = build_model_predictor(
    model_cfg="sam2/configs/edgetam.yaml",
    checkpoint_path="checkpoints/edgetam.pt"
)

# Use the API functions...
```

## Development Installation

For development with editable installation:
```bash
pip install -e .[dev]
```

This includes development dependencies like black, pytest, etc.

## Troubleshooting

### CUDA Extension Build Errors

If you encounter errors building the CUDA extension, the installation will still proceed. The CUDA extension is optional and only affects some post-processing functionality.

To disable CUDA extension building:
```bash
export SAM2_BUILD_CUDA=0
pip install -e .
```

### Import Errors

If you get import errors after installation, make sure:
1. You're using the correct Python environment (virtualenv/conda)
2. The package was installed successfully: `pip list | grep edgetam`
3. You're importing from the correct module: `from edgetam_api import ...`

## Uninstallation

To uninstall:
```bash
pip uninstall edgetam
```

