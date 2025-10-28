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
            // For now, run simple test instead of full video processing
            SimpleTest.RunTest();
            
            // Uncomment below to run full video processing
            /*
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
            */
        }

        static async Task RunSequentialPrediction(CommandLineOptions options)
        {
            // Set up device
            var device = DeviceHelper.SetupDevice();
            Console.WriteLine($"Using device: {device}");

            // Initialize sequential predictor
            var predictor = new SequentialPredictor(options.Config, options.Checkpoint, device);

            // Check if video directory exists
            if (!Directory.Exists(options.VideoDir))
            {
                Console.WriteLine($"Video directory not found: {options.VideoDir}");
                Console.WriteLine("Please provide a valid video directory with image files.");
                return;
            }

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

            // Interactive point selection on first frame
            var clicks = new List<Point2D>();
            var windowName = "Click to add positive points (ESC to continue)";
            var imgDisplay = Cv2.ImRead(firstFramePath);
            var imgDisplayRgb = imgDisplay.CvtColor(ColorConversionCodes.BGR2RGB);

            // Create a copy for display
            var displayImage = imgDisplayRgb.Clone();

            // Mouse callback for point selection
            Cv2.SetMouseCallback(windowName, (MouseEventTypes eventType, int x, int y, MouseEventFlags flags, IntPtr userData) =>
            {
                if (eventType == MouseEventTypes.LButtonDown)
                {
                    Console.WriteLine($"Mouse clicked at: ({x}, {y})");
                    clicks.Add(new Point2D(x, y));
                    var points = clicks.Select(c => new float[] { c.X, c.Y }).ToArray();
                    var labels = Enumerable.Repeat(1, clicks.Count).ToArray();

                    // Add points to the first frame
                    var result = predictor.AddPointsToFrame(0, 1, points, labels);

                    // Show mask result
                    var mask = new Mat();
                    Cv2.Compare(result.MaskLogits[0], Scalar.All(0), mask, 0); // CMP_GT = 0
                    var maskColor = new Mat(imgDisplayRgb.Size(), MatType.CV_8UC3, Scalar.All(0));
                    maskColor.SetTo(new Scalar(0, 255, 0), mask);
                    var maskOverlay = new Mat();
                    Cv2.AddWeighted(imgDisplayRgb, 0.7, maskColor, 0.3, 0, maskOverlay);
                    Cv2.Circle(maskOverlay, new OpenCvSharp.Point(x, y), 7, Scalar.Green, -1);
                    maskOverlay.CopyTo(displayImage);
                    Cv2.ImShow(windowName, displayImage);
                }
            });

            Cv2.NamedWindow(windowName);
            Cv2.ImShow(windowName, displayImage);

            Console.WriteLine("Click on objects to track, then press ESC to start sequential processing.");
            while (true)
            {
                var key = Cv2.WaitKey(1);
                if (key == 27) // ESC key
                    break;
            }

            Cv2.DestroyAllWindows();

            if (clicks.Count == 0)
            {
                Console.WriteLine("No points selected. Exiting.");
                return;
            }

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
                        Cv2.BitwiseOr(combinedMask, mask, combinedMask);
                    }

                    var usedTime = (DateTime.Now - startTime).TotalSeconds;
                    averageTime += usedTime;
                    Console.WriteLine($"Frame {i} processed in {usedTime:F6}s, average time: {averageTime / frames:F6}s");

                    var kernel = Cv2.GetStructuringElement(MorphShapes.Rect, new OpenCvSharp.Size(5, 5));
                    var maskDilated = new Mat();
                    Cv2.Dilate(combinedMask, maskDilated, kernel, iterations: 1);

                    var frameImg = Cv2.ImRead(framePath);
                    var frameImgRgb = frameImg.CvtColor(ColorConversionCodes.BGR2RGB);
                    var maskColor = new Mat(frameImgRgb.Size(), MatType.CV_8UC3, Scalar.All(0));
                    maskColor.SetTo(new Scalar(0, 255, 0), maskDilated);
                    var maskOverlay = new Mat();
                    Cv2.AddWeighted(frameImgRgb, 0.7, maskColor, 0.3, 0, maskOverlay);
                    Cv2.ImShow("Sequential Frame", maskOverlay);
                    Cv2.WaitKey(500); // Display each frame for 500ms
                }
            }

            Cv2.DestroyAllWindows();
            Console.WriteLine("Sequential processing complete!");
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
