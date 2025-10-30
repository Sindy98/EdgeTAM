using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using EdgeTAM.CSharp;
using EdgeTAM.CSharp.Models;
using EdgeTAM.CSharp.Utils;
using CommandLine;
using OpenCvSharp;

namespace EdgeTAM.CSharp
{
    class Program
    {
        static async Task Main(string[] args)
        {
            // Run full video processing with correct data types
            await Parser.Default.ParseArguments<CommandLineOptions>(args)
                .WithParsedAsync(async options =>
                {
                    try
                    {
                        await RunSequentialPrediction(options);
                    }
                    catch (Exception ex)
                    {
                        Console.WriteLine($"Error: {ex.Message}");
                        Console.WriteLine($"Stack trace: {ex.StackTrace}");
                    }
                });
        }

        static async Task RunSequentialPrediction(CommandLineOptions options)
        {
            // Set up OpenCV library path
            var opencvPath = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "runtimes", "linux-x64", "native");
            var currentLdPath = Environment.GetEnvironmentVariable("LD_LIBRARY_PATH") ?? "";
            var newLdPath = opencvPath + ":" + currentLdPath;
            Environment.SetEnvironmentVariable("LD_LIBRARY_PATH", newLdPath);
            Console.WriteLine($"Set LD_LIBRARY_PATH to: {opencvPath}");
            
            // Set up device
            var device = DeviceHelper.SetupDevice();
            Console.WriteLine($"Using device: {device}");

            // Initialize sequential predictor
            var predictor = new SequentialPredictor(device);

            // Check if video directory exists
            if (!Directory.Exists(options.VideoDir))
            {
                Console.WriteLine($"Video directory not found: {options.VideoDir}");
                Console.WriteLine("Please provide a valid video directory with image files.");
                return;
            }

            // Create result directory
            var resultDir = Path.Combine(options.VideoDir, "result");
            if (Directory.Exists(resultDir))
            {
                Directory.Delete(resultDir, true);
            }
            Directory.CreateDirectory(resultDir);
            Console.WriteLine($"Created result directory: {resultDir}");

            // Get list of frame files
            var frameFiles = Directory.GetFiles(options.VideoDir, "*.jpg")
                .Concat(Directory.GetFiles(options.VideoDir, "*.jpeg"))
                .Concat(Directory.GetFiles(options.VideoDir, "*.JPG"))
                .Concat(Directory.GetFiles(options.VideoDir, "*.JPEG"))
                .OrderBy(f => int.Parse(Path.GetFileNameWithoutExtension(f)))
                .ToArray();

            if (frameFiles.Length == 0)
            {
                Console.WriteLine($"No image files found in {options.VideoDir}");
                return;
            }

            // Initialize with first frame
            var firstFramePath = frameFiles[0];
            Console.WriteLine($"Initializing with first frame: {firstFramePath}");
            var initInfo = predictor.InitWithFirstFrame(firstFramePath);
            Console.WriteLine($"Initialized: {initInfo}");

            // For headless operation, use predefined points instead of interactive selection
            Console.WriteLine("Running in headless mode - using predefined points for demonstration.");
            var clicks = new List<Point2D>
            {
                new Point2D(128, 122), // Center point
            };
            
            Console.WriteLine($"Using predefined points: {string.Join(", ", clicks.Select(c => $"({c.X}, {c.Y})"))}");
            
            // Add points to the first frame
            var points = clicks.Select(c => new float[] { c.X, c.Y }).ToArray();
            var labels = Enumerable.Repeat(1, clicks.Count).ToArray();
            
            var result = predictor.AddPointsToFrame(0, 1, points, labels);
            Console.WriteLine($"Added {clicks.Count} points to frame 0");

            // Save first frame with points and masks
            SaveFrameWithPointsAndMasks(firstFramePath, clicks, result.MaskLogits, resultDir, 0);

            Console.WriteLine($"Selected {clicks.Count} points. Starting sequential processing...");
            var averageTime = 0.0;
            var frames = 0;

            // Process frames sequentially
            for (int i = 1; i < frameFiles.Length; i++)
            {
                var framePath = frameFiles[i];
                Console.WriteLine($"Processing frame {i}: {Path.GetFileName(framePath)}");

                // Add the new frame
                var frameIdx = predictor.AddFrame(framePath);
                var startTime = DateTime.Now;

                // Propagate tracking to the new frame
                var videoSegments = predictor.PropagateToNextFrame(frameIdx - 1);

                // Collect all masks for this frame
                if (videoSegments.ContainsKey(frameIdx))
                {
                    frames++;
                    var combinedMask = new Mat(predictor.VideoHeight, predictor.VideoWidth, MatType.CV_8UC1, Scalar.All(0));
                    foreach (var kvp in videoSegments[frameIdx])
                    {
                        var mask = kvp.Value.Clone();
                        
                        // Convert probability mask to binary mask (threshold at 0.5)
                        var binaryMask = new Mat();
                        
                        // Debug: Check mask values before thresholding
                        Console.WriteLine($"DEBUG: Mask type: {mask.Type()}, size: {mask.Width}x{mask.Height}");
                        if (mask.Type() == MatType.CV_32F)
                        {
                            var maskData = new float[mask.Width * mask.Height];
                            mask.GetArray(out maskData);
                            Console.WriteLine($"DEBUG: Before thresholding (float) - min={maskData.Min()}, max={maskData.Max()}, >0.5 count={maskData.Count(x => x > 0.5f)}");
                        }
                        else if (mask.Type() == MatType.CV_8UC1)
                        {
                            var maskData = new byte[mask.Width * mask.Height];
                            mask.GetArray(out maskData);
                            Console.WriteLine($"DEBUG: Before thresholding (byte) - min={maskData.Min()}, max={maskData.Max()}, >127 count={maskData.Count(x => x > 127)}");
                        }
                        
                        // Convert CV_8UC1 back to CV_32F if needed, or use appropriate threshold
                        if (mask.Type() == MatType.CV_8UC1)
                        {
                            // For CV_8UC1, threshold at 127 (middle of 0-255 range)
                            Cv2.Threshold(mask, binaryMask, 127, 255, ThresholdTypes.Binary);
                        }
                        else
                        {
                            // For CV_32F, threshold at 0.5
                            Cv2.Threshold(mask, binaryMask, 0.5, 255, ThresholdTypes.Binary);
                        }
                        
                        // Debug: Check binary mask after thresholding
                        var binaryData = new byte[binaryMask.Width * binaryMask.Height];
                        binaryMask.GetArray(out binaryData);
                        Console.WriteLine($"DEBUG: After thresholding - min={binaryData.Min()}, max={binaryData.Max()}, >0 count={binaryData.Count(x => x > 0)}");
                        
                        // Ensure mask is the same size and type as combinedMask
                        if (binaryMask.Width != combinedMask.Width || binaryMask.Height != combinedMask.Height)
                        {
                            Cv2.Resize(binaryMask, binaryMask, new OpenCvSharp.Size(combinedMask.Width, combinedMask.Height));
                        }
                        
                        if (binaryMask.Type() != combinedMask.Type())
                        {
                            binaryMask.ConvertTo(binaryMask, combinedMask.Type());
                        }
                        
                        Cv2.BitwiseOr(combinedMask, binaryMask, combinedMask);
                    }

                    var usedTime = (DateTime.Now - startTime).TotalSeconds;
                    averageTime += usedTime;
                    Console.WriteLine($"Frame {i} processed in {usedTime:F6}s, average time: {averageTime / frames:F6}s");

                    // Process mask (dilation for better visualization)
                    var kernel = Cv2.GetStructuringElement(MorphShapes.Rect, new OpenCvSharp.Size(5, 5));
                    var maskDilated = new Mat();
                    Cv2.Dilate(combinedMask, maskDilated, kernel, iterations: 1);
                    
                    // Log mask statistics
                    var maskPixels = Cv2.CountNonZero(maskDilated);
                    Console.WriteLine($"  Mask pixels: {maskPixels}, Frame size: {predictor.VideoWidth}x{predictor.VideoHeight}");
                    
                    // Save frame with mask overlay
                    SaveFrameWithMask(framePath, maskDilated, resultDir, i);
                }
            }

            Console.WriteLine($"Sequential processing complete! Results saved to: {resultDir}");
        }

        private static void SaveFrameWithPoints(string framePath, List<Point2D> points, string resultDir, int frameIndex)
        {
            // Load original image
            var originalImage = Cv2.ImRead(framePath);
            var imageWithPoints = originalImage.Clone();
            
            // Draw points on the image
            foreach (var point in points)
            {
                Cv2.Circle(imageWithPoints, new OpenCvSharp.Point(point.X, point.Y), 5, Scalar.Green, -1);
                Cv2.Circle(imageWithPoints, new OpenCvSharp.Point(point.X, point.Y), 7, Scalar.White, 2);
            }
            
            // Save image with points
            var outputPath = Path.Combine(resultDir, $"frame_{frameIndex:D3}_with_points.jpg");
            Cv2.ImWrite(outputPath, imageWithPoints);
            Console.WriteLine($"  Saved: {outputPath}");
        }

        private static void SaveFrameWithPointsAndMasks(string framePath, List<Point2D> points, Mat[] masks, string resultDir, int frameIndex)
        {
            // Load original image
            var originalImage = Cv2.ImRead(framePath);
            var imageWithPoints = originalImage.Clone();
            
            // Draw points on the image
            foreach (var point in points)
            {
                Cv2.Circle(imageWithPoints, new OpenCvSharp.Point(point.X, point.Y), 5, Scalar.Green, -1);
                Cv2.Circle(imageWithPoints, new OpenCvSharp.Point(point.X, point.Y), 7, Scalar.White, 2);
            }
            
            // Process masks if available
            if (masks != null && masks.Length > 0)
            {
                // Create combined mask from all masks
                var combinedMask = new Mat(originalImage.Height, originalImage.Width, MatType.CV_8UC1, Scalar.All(0));
                
                foreach (var mask in masks)
                {
                    var resizedMask = mask.Clone();
                    
                    // Resize mask to match original image if needed
                    if (resizedMask.Width != originalImage.Width || resizedMask.Height != originalImage.Height)
                    {
                        Cv2.Resize(resizedMask, resizedMask, new OpenCvSharp.Size(originalImage.Width, originalImage.Height));
                    }
                    
                    // Ensure mask is CV_8UC1 format
                    if (resizedMask.Type() != MatType.CV_8UC1)
                    {
                        resizedMask.ConvertTo(resizedMask, MatType.CV_8UC1);
                    }
                    
                    // Combine masks using bitwise OR
                    Cv2.BitwiseOr(combinedMask, resizedMask, combinedMask);
                }
                
                // Create colored mask overlay
                var coloredMask = new Mat(originalImage.Size(), MatType.CV_8UC3, Scalar.All(0));
                coloredMask.SetTo(new Scalar(0, 255, 0), combinedMask); // Green mask
                
                // Blend original image with mask
                var maskOverlay = new Mat();
                Cv2.AddWeighted(originalImage, 0.7, coloredMask, 0.3, 0, maskOverlay);
                
                // Draw points on the overlay as well
                foreach (var point in points)
                {
                    Cv2.Circle(maskOverlay, new OpenCvSharp.Point(point.X, point.Y), 5, Scalar.Red, -1);
                    Cv2.Circle(maskOverlay, new OpenCvSharp.Point(point.X, point.Y), 7, Scalar.White, 2);
                }
                
                // Save only the mask overlay with points
                var overlayPath = Path.Combine(resultDir, $"frame_{frameIndex:D3}_overlay.jpg");
                Cv2.ImWrite(overlayPath, maskOverlay);
                Console.WriteLine($"  Saved: {overlayPath}");
                
                // Log mask statistics
                var maskPixels = Cv2.CountNonZero(combinedMask);
                Console.WriteLine($"  Mask pixels: {maskPixels}, Frame size: {originalImage.Width}x{originalImage.Height}");
            }
            else
            {
                Console.WriteLine($"  Warning: No masks available for frame {frameIndex}");
            }
        }

        private static void SaveFrameWithMask(string framePath, Mat mask, string resultDir, int frameIndex)
        {
            // Load original image
            var originalImage = Cv2.ImRead(framePath);
            
            // Resize mask to match original image if needed
            if (mask.Width != originalImage.Width || mask.Height != originalImage.Height)
            {
                Cv2.Resize(mask, mask, new OpenCvSharp.Size(originalImage.Width, originalImage.Height));
            }
            
            // Create colored mask overlay
            var coloredMask = new Mat(originalImage.Size(), MatType.CV_8UC3, Scalar.All(0));
            coloredMask.SetTo(new Scalar(0, 255, 0), mask); // Green mask
            
            // Blend original image with mask
            var maskOverlay = new Mat();
            Cv2.AddWeighted(originalImage, 0.7, coloredMask, 0.3, 0, maskOverlay);
            
            // // Save original image
            // var originalPath = Path.Combine(resultDir, $"frame_{frameIndex:D3}_original.jpg");
            // Cv2.ImWrite(originalPath, originalImage);
            
            // // Save mask only
            // var maskPath = Path.Combine(resultDir, $"frame_{frameIndex:D3}_mask.jpg");
            // Cv2.ImWrite(maskPath, mask);
            
            // Save mask overlay
            var overlayPath = Path.Combine(resultDir, $"frame_{frameIndex:D3}_overlay.jpg");
            Cv2.ImWrite(overlayPath, maskOverlay);
            
            // Console.WriteLine($"  Saved: {originalPath}, {maskPath}, {overlayPath}");
        }
    }

    public class CommandLineOptions
    {
        [Option('c', "checkpoint", Default = "checkpoints/edgetam.pt", HelpText = "Path to EdgeTAM checkpoint")]
        public string Checkpoint { get; set; } = "checkpoints/edgetam.pt";

        [Option('g', "config", Default = "edgetam.yaml", HelpText = "Path to model config file")]
        public string Config { get; set; } = "edgetam.yaml";

        [Option('v', "video_dir", Default = "/home/xinyu.sun/EdgeTAM/notebooks/videos/cone_shuffled", HelpText = "Directory containing video frames")]
        public string VideoDir { get; set; } = "/home/xinyu.sun/EdgeTAM/notebooks/videos/cone_shuffled";
    }
}
