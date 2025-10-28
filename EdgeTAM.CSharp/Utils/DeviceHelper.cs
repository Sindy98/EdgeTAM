using System;
using System.Runtime.InteropServices;

namespace EdgeTAM.CSharp.Utils
{
    public static class DeviceHelper
    {
        public static string SetupDevice()
        {
            // Check for CUDA availability
            if (IsCudaAvailable())
            {
                Console.WriteLine("CUDA is available, using GPU acceleration");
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

        private static bool IsCudaAvailable()
        {
            try
            {
                // Check if CUDA is available by checking environment variables or system capabilities
                // This is a simplified check - in practice you might want to check for CUDA libraries
                return !string.IsNullOrEmpty(Environment.GetEnvironmentVariable("CUDA_PATH")) ||
                       File.Exists("/usr/local/cuda/lib64/libcudart.so") ||
                       File.Exists("/usr/lib/x86_64-linux-gnu/libcudart.so");
            }
            catch
            {
                return false;
            }
        }
    }
}
