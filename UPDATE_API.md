# How to Update the API

This guide explains how to rebuild and install the updated API after making changes.

## Quick Update Steps

### 1. Make Your Changes

Edit the API files in `edgetam_api/`:
- `edgetam_api/api.py` - Main API functions
- `edgetam_api/__init__.py` - Package exports
- `edgetam_api/example_usage.py` - Example code

### 2. Rebuild the Wheel

```bash
# Navigate to project root
cd /home/xinyu.sun/Documents/EdgeTAM

# Clean old builds
rm -rf dist/ build/ *.egg-info

# Rebuild the wheel
python -m build --wheel
```

Or use the build script:
```bash
python build_wheel.py
```

### 3. Install the Updated Wheel

**Option A: Uninstall and reinstall (clean install)**
```bash
conda activate edgetest
pip uninstall -y edgetam
pip install dist/edgetam-1.0.0-py3-none-any.whl
```

**Option B: Force reinstall (overwrite)**
```bash
conda activate edgetest
pip install --force-reinstall --no-deps dist/edgetam-1.0.0-py3-none-any.whl
```

**Note:** If you added new dependencies (like `timm`), install them first:
```bash
pip install timm  # or whatever new dependency
pip install dist/edgetam-1.0.0-py3-none-any.whl
```

### 4. Verify the Update

```bash
# Test import
python -c "from edgetam_api import build_model_predictor, add_points, propagate_next_frame; print('✓ API updated successfully')"

# Check version/location
python -c "import edgetam_api; print(edgetam_api.__file__)"
```

## Development Workflow

For faster iteration during development, you can use **editable install** instead of rebuilding wheels:

```bash
# Install in editable mode (changes take effect immediately)
pip install -e .

# Or uninstall wheel and use editable mode
pip uninstall -y edgetam
pip install -e .
```

With editable install, changes to `edgetam_api/` files are immediately available without rebuilding.

## Adding New Dependencies

If you add a new dependency:

1. **Update `pyproject.toml`:**
   ```toml
   dependencies = [
       # ... existing dependencies ...
       "new-package>=1.0.0",
   ]
   ```

2. **Rebuild the wheel:**
   ```bash
   python -m build --wheel
   ```

3. **Install dependencies:**
   ```bash
   pip install new-package
   pip install dist/edgetam-1.0.0-py3-none-any.whl
   ```

## Troubleshooting

### Changes not taking effect

1. **Check if you're using the installed package:**
   ```bash
   python -c "import edgetam_api; print(edgetam_api.__file__)"
   ```
   Should show path in `site-packages/`, not the source directory.

2. **Clear Python cache:**
   ```bash
   find . -type d -name __pycache__ -exec rm -r {} +
   find . -name "*.pyc" -delete
   ```

3. **Reinstall after clean:**
   ```bash
   pip uninstall -y edgetam
   rm -rf dist/ build/ *.egg-info
   python -m build --wheel
   pip install dist/edgetam-1.0.0-py3-none-any.whl
   ```

### Missing dependencies

If you get `ModuleNotFoundError` after installing the wheel:
- Check if the dependency is in `pyproject.toml` dependencies
- Install it manually: `pip install missing-package`
- Rebuild the wheel if you updated dependencies

### Version conflicts

If you have multiple versions, check:
```bash
pip list | grep edgetam
pip show edgetam
```

## Updating Package Version

If you want to bump the version:

1. Edit `pyproject.toml`:
   ```toml
   version = "1.0.1"  # Increment version
   ```

2. Rebuild:
   ```bash
   python -m build --wheel
   ```

3. Install new version:
   ```bash
   pip install dist/edgetam-1.0.1-py3-none-any.whl
   ```
