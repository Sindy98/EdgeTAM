using System;
using System.IO;
using EdgeTAM.CSharp;
using EdgeTAM.CSharp.Models;
using EdgeTAM.CSharp.Utils;

namespace EdgeTAM.CSharp
{
    public class SimpleTest
    {
        public static void RunTest()
        {
            Console.WriteLine("EdgeTAM C# Simple Test");
            Console.WriteLine("=====================");
            
            // Set up OpenCV library path
            var opencvPath = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "runtimes", "linux-x64", "native");
            var currentLdPath = Environment.GetEnvironmentVariable("LD_LIBRARY_PATH") ?? "";
            var newLdPath = opencvPath + ":" + currentLdPath;
            Environment.SetEnvironmentVariable("LD_LIBRARY_PATH", newLdPath);
            Console.WriteLine($"Set LD_LIBRARY_PATH to: {opencvPath}");
            Console.WriteLine($"Full LD_LIBRARY_PATH: {newLdPath}");
            
            try
            {
                // Test 1: Device detection
                Console.WriteLine("\n1. Testing device detection...");
                var device = DeviceHelper.SetupDevice();
                Console.WriteLine($"   Device: {device}");
                
                // Test 2: ONNX model loading
                Console.WriteLine("\n2. Testing ONNX model loading...");
                var predictor = new SequentialPredictor("edgetam.yaml", "checkpoints/edgetam.pt", device);
                Console.WriteLine("   ONNX models loaded successfully!");
                
                // Test 3: Check if video directory exists
                Console.WriteLine("\n3. Checking video directory...");
                var videoDir = "/home/xinyu.sun/EdgeTAM/notebooks/videos/cone_shuffled";
                if (Directory.Exists(videoDir))
                {
                    var frameFiles = Directory.GetFiles(videoDir, "*.jpg")
                        .Concat(Directory.GetFiles(videoDir, "*.jpeg"))
                        .Concat(Directory.GetFiles(videoDir, "*.JPG"))
                        .Concat(Directory.GetFiles(videoDir, "*.JPEG"))
                        .ToArray();
                    Console.WriteLine($"   Found {frameFiles.Length} image files in {videoDir}");
                    
                    if (frameFiles.Length > 0)
                    {
                        Console.WriteLine($"   First frame: {Path.GetFileName(frameFiles[0])}");
                    }
                }
                else
                {
                    Console.WriteLine($"   Video directory not found: {videoDir}");
                }
                
                // Test 4: OpenCV initialization (without loading image)
                Console.WriteLine("\n4. Testing OpenCV initialization...");
                try
                {
                    // Test basic OpenCV functionality
                    Console.WriteLine("   Testing Mat creation...");
                    var testMat = new OpenCvSharp.Mat(100, 100, OpenCvSharp.MatType.CV_8UC3, OpenCvSharp.Scalar.All(0));
                    Console.WriteLine($"   Mat created successfully: {testMat.Width}x{testMat.Height}");
                    
                    Console.WriteLine("   Testing image loading...");
                    var testImage = OpenCvSharp.Cv2.ImRead("/home/xinyu.sun/EdgeTAM/notebooks/videos/cone_shuffled/00032.jpg");
                    if (testImage != null && !testImage.Empty())
                    {
                        Console.WriteLine($"   Image loaded successfully: {testImage.Width}x{testImage.Height}");
                        testImage.Dispose();
                    }
                    else
                    {
                        Console.WriteLine("   Image loading failed - image is null or empty");
                    }
                    
                    testMat.Dispose();
                    Console.WriteLine("   OpenCV initialization successful!");
                }
                catch (Exception ex)
                {
                    Console.WriteLine($"   OpenCV initialization failed: {ex.Message}");
                    Console.WriteLine($"   Exception type: {ex.GetType().Name}");
                    if (ex.InnerException != null)
                    {
                        Console.WriteLine($"   Inner exception: {ex.InnerException.Message}");
                    }
                }
                
                Console.WriteLine("\nTest completed!");
            }
            catch (Exception ex)
            {
                Console.WriteLine($"Test failed: {ex.Message}");
                Console.WriteLine($"Stack trace: {ex.StackTrace}");
            }
        }
    }
}
