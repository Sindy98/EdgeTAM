using System;
using System.Runtime.InteropServices;
using Microsoft.ML.OnnxRuntime;

namespace EdgeTAM.CSharp.Utils
{
    public static class DeviceHelper
    {
        public static string SetupDevice()
        {
            // Check if we have NVIDIA GPU available
            if (HasNvidiaGpu())
            {
                Console.WriteLine("NVIDIA GPU detected, attempting to use CUDA acceleration");
                return "cuda";
            }
            else if (RuntimeInformation.IsOSPlatform(OSPlatform.OSX))
            {
                Console.WriteLine("MPS support is preliminary. EdgeTAM is trained with CUDA and might give numerically different outputs and sometimes degraded performance on MPS.");
                return "mps";
            }
            else
            {
                Console.WriteLine("Using CPU for inference");
                return "cpu";
            }
        }

        public static SessionOptions CreateSessionOptions(string device)
        {
            
            if (device == "cuda")
            {
               var sessionOptions = SessionOptions.MakeSessionOptionWithCudaProvider(0);
               return sessionOptions;
            }
            else
            {
                var sessionOptions = new SessionOptions();
                return sessionOptions;
            }
           
        }

        private static bool HasNvidiaGpu()
        {
            try
            {
                // Check if nvidia-smi is available and shows a GPU
                var process = new System.Diagnostics.Process
                {
                    StartInfo = new System.Diagnostics.ProcessStartInfo
                    {
                        FileName = "nvidia-smi",
                        Arguments = "--query-gpu=name --format=csv,noheader",
                        RedirectStandardOutput = true,
                        RedirectStandardError = true,
                        UseShellExecute = false,
                        CreateNoWindow = true
                    }
                };
                
                process.Start();
                process.WaitForExit();
                
                if (process.ExitCode == 0)
                {
                    var output = process.StandardOutput.ReadToEnd();
                    if (!string.IsNullOrWhiteSpace(output) && output.Contains("NVIDIA"))
                    {
                        Console.WriteLine($"NVIDIA GPU detected: {output.Trim()}");
                        return true;
                    }
                }
                
                return false;
            }
            catch
            {
                return false;
            }
        }

        private static bool IsCudaAvailable()
        {
            try
            {
                // Try to create a CUDA execution provider to test availability
                var sessionOptions = new SessionOptions();
                sessionOptions.AppendExecutionProvider_CUDA();
                Console.WriteLine("CUDA execution provider test: SUCCESS");
                return true;
            }
            catch (Exception ex)
            {
                // If CUDA provider creation fails, CUDA is not available
                Console.WriteLine($"CUDA execution provider test: FAILED - {ex.Message}");
                return false;
            }
        }
    }
}
