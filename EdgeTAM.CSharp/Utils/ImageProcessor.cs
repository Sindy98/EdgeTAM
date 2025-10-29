using System;
using System.Drawing;
using System.Drawing.Imaging;
using OpenCvSharp;
using System.Runtime.InteropServices;

namespace EdgeTAM.CSharp.Utils
{
    public static class ImageProcessor
    {
        private static readonly float[] ImageMean = { 0.485f, 0.456f, 0.406f };
        private static readonly float[] ImageStd = { 0.229f, 0.224f, 0.225f };

        public static (Mat image, int height, int width) GetImage(string path, int imageSize)
        {
            if (!System.IO.File.Exists(path))
            {
                throw new FileNotFoundException($"Image not found: {path}");
            }

            // Load image using OpenCV
            var imgBgr = Cv2.ImRead(path);
            var imgRgb = imgBgr.CvtColor(ColorConversionCodes.BGR2RGB);
            
            // Get original dimensions
            var height = imgRgb.Height;
            var width = imgRgb.Width;

            // Resize to target size
            var resized = new Mat();
            Cv2.Resize(imgRgb, resized, new OpenCvSharp.Size(imageSize, imageSize));

            // Convert to float and normalize to [0, 1]
            var normalized = new Mat();
            resized.ConvertTo(normalized, MatType.CV_32F, 1.0 / 255.0);

            // Convert from HWC to CHW format
            var channels = Cv2.Split(normalized);
            
            // Create CHW format by stacking channels vertically
            var chwImage = new Mat();
            Cv2.VConcat(channels, chwImage);
            
            // Debug: Check dimensions after CHW conversion
            Console.WriteLine($"DEBUG: After CHW conversion - Width: {chwImage.Width}, Height: {chwImage.Height}, Channels: {chwImage.Channels()}");

            // Apply ImageNet normalization
            var mean = new Scalar(ImageMean[0], ImageMean[1], ImageMean[2]);
            var std = new Scalar(ImageStd[0], ImageStd[1], ImageStd[2]);
            
            var normalizedImage = new Mat();
            Cv2.Subtract(chwImage, mean, normalizedImage);
            Cv2.Divide(normalizedImage, std, normalizedImage);

            return (normalizedImage, height, width);
        }

        public static Mat DenormalizeImage(Mat normalizedImage)
        {
            // Convert from CHW to HWC format
            var channels = Cv2.Split(normalizedImage);
            var hwcImage = new Mat();
            Cv2.Merge(channels, hwcImage);

            // Denormalize (reverse ImageNet normalization)
            var mean = new Scalar(ImageMean[0], ImageMean[1], ImageMean[2]);
            var std = new Scalar(ImageStd[0], ImageStd[1], ImageStd[2]);
            
            var denormalized = new Mat();
            Cv2.Multiply(hwcImage, std, denormalized);
            Cv2.Add(denormalized, mean, denormalized);
            
            // Clip to [0, 1] and convert to uint8
            Cv2.Threshold(denormalized, denormalized, 1.0, 1.0, ThresholdTypes.Trunc);
            Cv2.Threshold(denormalized, denormalized, 0.0, 0.0, ThresholdTypes.Binary);
            
            var result = new Mat();
            denormalized.ConvertTo(result, MatType.CV_8U, 255.0);
            
            return result;
        }

        public static Mat ConvertToNumpyArray(Mat image)
        {
            // Convert OpenCV Mat to numpy-like array format
            // This is a simplified conversion - in practice you might need more sophisticated handling
            return image.Clone();
        }

        public static void ShowMask(Mat mask, string windowName, bool randomColor = false, bool borders = true)
        {
            var h = mask.Height;
            var w = mask.Width;
            
            // Create colored mask
            var maskImage = new Mat(h, w, MatType.CV_8UC4);
            
            Scalar color;
            if (randomColor)
            {
                var random = new Random();
                color = new Scalar(random.Next(256), random.Next(256), random.Next(256), 153); // 0.6 alpha
            }
            else
            {
                color = new Scalar(30, 144, 255, 153); // Blue with alpha
            }

            // Apply mask color
            maskImage.SetTo(color, mask);
            
            if (borders)
            {
                // Find contours and draw them
                Cv2.FindContours(mask, out var contours, out var hierarchy, RetrievalModes.External, ContourApproximationModes.ApproxNone);
                
                // Draw contours
                Cv2.DrawContours(maskImage, contours, -1, new Scalar(255, 255, 255, 128), 2);
            }

            Cv2.ImShow(windowName, maskImage);
        }

        public static void ShowPoints(float[][] coords, int[] labels, Mat image, string windowName, int markerSize = 375)
        {
            var displayImage = image.Clone();
            
            for (int i = 0; i < coords.Length; i++)
            {
                var point = new OpenCvSharp.Point(coords[i][0], coords[i][1]);
                var color = labels[i] == 1 ? Scalar.Green : Scalar.Red;
                
                Cv2.Circle(displayImage, point, markerSize / 75, color, -1);
                Cv2.Circle(displayImage, point, markerSize / 75, Scalar.White, 2);
            }
            
            Cv2.ImShow(windowName, displayImage);
        }
    }
}
