#!/usr/bin/env python3
"""
Build wheel distribution for EdgeTAM.

This script builds a wheel (.whl) file that can be distributed and installed directly.
"""

import subprocess
import sys
import os

def build_wheel():
    """Build a wheel distribution."""
    print("Building wheel distribution...")
    
    # Ensure we have the build package
    try:
        import build
    except ImportError:
        print("Installing build package...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "build"])
    
    # Build the wheel
    cmd = [sys.executable, "-m", "build", "--wheel"]
    
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=os.path.dirname(os.path.abspath(__file__)))
    
    if result.returncode == 0:
        print("\n✓ Wheel built successfully!")
        print("Wheel file location: dist/edgetam-*.whl")
        print("\nTo install the wheel:")
        print("  pip install dist/edgetam-*.whl")
        print("\nOr for a specific wheel:")
        print("  pip install dist/edgetam-<version>-<platform>.whl")
    else:
        print("\n✗ Wheel build failed!")
        sys.exit(1)

if __name__ == "__main__":
    build_wheel()

