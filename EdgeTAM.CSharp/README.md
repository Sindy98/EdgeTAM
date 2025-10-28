# EdgeTAM C# Implementation

This is a C# port of the Python `sequence_predictor.py` from the EdgeTAM project. It provides the same functionality for sequential video object tracking using ONNX models.

## Features

- **Sequential Frame Processing**: Process video frames one by one instead of loading all frames at once
- **Interactive Point Selection**: Click on objects in the first frame to start tracking
- **ONNX Model Inference**: Uses ONNX Runtime for efficient model inference
- **Real-time Visualization**: Shows tracking results with mask overlays
- **Cross-platform Support**: Works on Windows, Linux, and macOS

## Prerequisites

- .NET 8.0 or later
- ONNX models (`add_points_onnx.onnx` and `propagate_onnx.onnx`) in the `onnx_models/` directory
- CUDA support (optional, for GPU acceleration)

## Project Structure

```
EdgeTAM.CSharp/
├── EdgeTAM.CSharp.csproj          # Project file with dependencies
├── Program.cs                     # Main entry point
├── SequentialPredictor.cs         # Main predictor class
├── Models/                        # Data models
│   ├── Point2D.cs
│   ├── InferenceState.cs
│   └── AddPointsResult.cs
├── Inference/                     # ONNX inference classes
│   ├── SAM2ONNXSession.cs
│   ├── SAM2PropagateONNXSession.cs
│   └── SAM2TopLayerPredictor.cs
└── Utils/                         # Utility classes
    ├── DeviceHelper.cs
    └── ImageProcessor.cs
```

## Usage

### Build the Project

```bash
cd EdgeTAM.CSharp
dotnet build
```

### Run the Application

```bash
dotnet run -- --video_dir /path/to/video/frames --checkpoint checkpoints/edgetam.pt --config edgetam.yaml
```

### Command Line Arguments

- `--video_dir` or `-v`: Directory containing video frames (default: `/home/xinyu.sun/EdgeTAM/notebooks/videos/cone_shuffled`)
- `--checkpoint` or `-c`: Path to EdgeTAM checkpoint (default: `checkpoints/edgetam.pt`)
- `--config` or `-g`: Path to model config file (default: `edgetam.yaml`)

### Interactive Usage

1. Run the application with your video directory
2. Click on objects in the first frame to add positive points
3. Press ESC to start sequential processing
4. Watch as the tracker follows objects across frames

## Key Classes

### SequentialPredictor

The main class that wraps the SAM2 video predictor for sequential frame processing:

```csharp
var predictor = new SequentialPredictor(config, checkpoint, device);

// Initialize with first frame
var initInfo = predictor.InitWithFirstFrame(firstFramePath);

// Add points to track
var result = predictor.AddPointsToFrame(0, 1, points, labels);

// Add new frame
var frameIdx = predictor.AddFrame(framePath);

// Propagate tracking
var segments = predictor.PropagateToNextFrame();
```

### SAM2TopLayerPredictor

Handles ONNX model inference for both adding points and propagating tracking:

```csharp
var predictor = new SAM2TopLayerPredictor(
    onnxModelPath: "onnx_models/add_points_onnx.onnx",
    onnxPropagateModelPath: "onnx_models/propagate_onnx.onnx"
);
```

## Dependencies

- **Microsoft.ML.OnnxRuntime**: ONNX model inference
- **OpenCvSharp4**: Computer vision and image processing
- **CommandLineParser**: Command line argument parsing
- **System.Drawing.Common**: Image handling

## Differences from Python Version

1. **Memory Management**: Uses `IDisposable` pattern for proper resource cleanup
2. **Type Safety**: Strong typing throughout the codebase
3. **Error Handling**: Uses C# exceptions instead of Python exceptions
4. **Tensor Handling**: Simplified tensor operations using OpenCV Mat
5. **UI**: Uses OpenCV's C# bindings for display instead of matplotlib

## Performance Notes

- GPU acceleration is automatically detected and used when available
- Memory usage is optimized for sequential processing
- ONNX Runtime provides efficient model inference
- OpenCV operations are optimized for real-time performance

## Troubleshooting

### Common Issues

1. **ONNX Models Not Found**: Ensure the ONNX model files are in the `onnx_models/` directory
2. **CUDA Not Available**: The application will fall back to CPU inference
3. **OpenCV Display Issues**: Make sure you have a display available for the interactive UI

### Debug Mode

Run with verbose logging to see detailed information:

```bash
dotnet run -- --video_dir /path/to/frames --verbose
```

## Contributing

This is a direct port of the Python implementation. For improvements or bug fixes, please ensure compatibility with the original Python version.
