# Building Binary Distribution (Wheel Files)

This guide explains how to build wheel files (`.whl`) for EdgeTAM that can be distributed and installed directly without requiring the source code.

## Quick Start

### Prerequisites

Install the build tools:
```bash
pip install build wheel
```

### Build Wheel

**Option 1: Using the build script**
```bash
python build_wheel.py
```

**Option 2: Using build directly**
```bash
python -m build --wheel
```

**Option 3: Using pip**
```bash
pip wheel . --no-deps
```

The wheel file will be created in the `dist/` directory.

## Installing from Wheel

Once you have the wheel file, others can install it directly:

```bash
pip install dist/edgetam-1.0.0-*.whl
```

This will **automatically install all dependencies** including PyTorch, numpy, opencv-python, etc.

Or if distributing via a URL or file share:
```bash
pip install https://example.com/path/to/edgetam-1.0.0-*.whl
pip install file:///path/to/edgetam-1.0.0-*.whl
```

### Dependencies

The wheel metadata includes all required dependencies. When users install the wheel, pip will automatically:
- Install `torch>=2.3.1` (PyTorch)
- Install `torchvision>=0.18.1`
- Install all other dependencies (numpy, opencv-python, hydra-core, etc.)

**Users don't need to manually install torch** - it's handled automatically by pip.

If users want to install a specific PyTorch version (e.g., with CUDA), they can install it first:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install edgetam-1.0.0-*.whl  # pip will use the existing torch installation
```

## Platform-Specific Wheels

Since EdgeTAM includes CUDA extensions, you'll need to build platform-specific wheels:

### Linux (x86_64)
```bash
python -m build --wheel
# Creates: edgetam-1.0.0-cp310-cp310-linux_x86_64.whl
```

### macOS (ARM64 / Apple Silicon)
```bash
python -m build --wheel
# Creates: edgetam-1.0.0-cp310-cp310-macosx_11_0_arm64.whl
```

### Windows (x86_64)
```bash
python -m build --wheel
# Creates: edgetam-1.0.0-cp310-cp310-win_amd64.whl
```

## Building for Multiple Platforms

To build wheels for multiple platforms, you'll need to:

1. Use a CI/CD system (GitHub Actions, etc.)
2. Use Docker containers for each platform
3. Build on each target platform natively

### Example GitHub Actions Workflow

Create `.github/workflows/build_wheels.yml`:

```yaml
name: Build Wheels

on: [push, release]

jobs:
  build_wheels:
    runs-on: ${{ matrix.os }}
    strategy:
      matrix:
        os: [ubuntu-latest, windows-latest, macos-latest]
        python-version: ["3.10", "3.11"]
    
    steps:
      - uses: actions/checkout@v3
      - uses: actions/setup-python@v4
        with:
          python-version: ${{ matrix.python-version }}
      
      - name: Install build dependencies
        run: |
          python -m pip install build wheel
      
      - name: Build wheel
        run: python -m build --wheel
      
      - name: Upload artifacts
        uses: actions/upload-artifact@v3
        with:
          name: wheels-${{ matrix.os }}-py${{ matrix.python-version }}
          path: dist/*.whl
```

## Distribution Options

### 1. PyPI (Python Package Index)

Upload to PyPI for public distribution:
```bash
pip install twine
python -m build --wheel --sdist
twine upload dist/*
```

Users can then install with:
```bash
pip install edgetam
```

### 2. Private Package Index

Set up a private PyPI server or use services like:
- AWS CodeArtifact
- Azure Artifacts
- GitHub Packages

### 3. Direct File Sharing

Share the `.whl` file directly:
- Upload to cloud storage (S3, Google Drive, etc.)
- Host on a web server
- Share via email/file transfer

Users install with:
```bash
pip install https://your-server.com/edgetam-1.0.0-*.whl
```

### 4. GitHub Releases

Upload wheels to GitHub Releases:
```bash
# Build wheels
python -m build --wheel

# Create release on GitHub, upload dist/*.whl files
# Users can install with:
pip install https://github.com/yourorg/EdgeTAM/releases/download/v1.0.0/edgetam-1.0.0-*.whl
```

## Notes

### CUDA Extension

The CUDA extension (`sam2._C`) is optional. If it fails to build:
- The installation will still proceed (see `SAM2_BUILD_ALLOW_ERRORS=1` in setup.py)
- Most functionality will work without it
- Some post-processing features may be limited

To disable CUDA extension in wheel:
```bash
export SAM2_BUILD_CUDA=0
python -m build --wheel
```

### Universal vs Platform-Specific

- **Universal wheels** (py3-none-any): Only pure Python packages
- **Platform wheels** (e.g., linux_x86_64): Include compiled extensions

EdgeTAM requires platform-specific wheels due to CUDA extensions.

### Testing the Wheel

Before distributing, test the wheel in a clean environment:

```bash
# Create virtual environment
python -m venv test_env
source test_env/bin/activate  # On Windows: test_env\Scripts\activate

# Install from wheel
pip install dist/edgetam-1.0.0-*.whl

# Test import
python -c "from edgetam_api import build_model_predictor, add_points, propagate_next_frame; print('✓ Import successful')"
```

## Troubleshooting

### Build fails with CUDA errors
- This is expected if CUDA is not available
- Set `SAM2_BUILD_CUDA=0` to skip CUDA extension
- The wheel will still be created and functional

### Import errors after installation
- Ensure the wheel matches your Python version and platform
- Check that dependencies are installed: `pip install -r requirements.txt`

### Wheel not found for platform
- Build the wheel on the target platform
- Or provide source distribution as fallback: `python -m build --sdist`

