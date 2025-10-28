using System;
using System.IO;
using EdgeTAM.CSharp;
using EdgeTAM.CSharp.Models;
using EdgeTAM.CSharp.Utils;

namespace EdgeTAM.CSharp
{
    public class TestExample
    {
        public static void RunTest()
        {
            Console.WriteLine("EdgeTAM C# Test Example");
            Console.WriteLine("======================");
            
            try
            {
                // Set up device
                var device = DeviceHelper.SetupDevice();
                Console.WriteLine($"Using device: {device}");
                
                // Initialize sequential predictor
                var predictor = new SequentialPredictor("edgetam.yaml", "checkpoints/edgetam.pt", device);
                
                // Test image processing
                Console.WriteLine("\nTesting image processing...");
                var testImagePath = "test_image.jpg"; // You would need to provide a test image
                
                if (File.Exists(testImagePath))
                {
                    var (img, height, width) = ImageProcessor.GetImage(testImagePath, 1024);
                    Console.WriteLine($"Image loaded: {height}x{width}, channels: {img.Channels()}");
                    
                    // Test denormalization
                    var denormalized = ImageProcessor.DenormalizeImage(img);
                    Console.WriteLine($"Denormalized image: {denormalized.Width}x{denormalized.Height}");
                }
                else
                {
                    Console.WriteLine("No test image found, skipping image processing test");
                }
                
                Console.WriteLine("\nTest completed successfully!");
            }
            catch (Exception ex)
            {
                Console.WriteLine($"Test failed: {ex.Message}");
                Console.WriteLine($"Stack trace: {ex.StackTrace}");
            }
        }
    }
}
