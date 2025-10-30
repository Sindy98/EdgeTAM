using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;

namespace EdgeTAM.CSharp.Inference
{
    public class SAM2ONNXSession : IDisposable
    {
        private readonly InferenceSession _session;
        private readonly string _device;
        private readonly string[] _inputNames;
        private readonly string[] _outputNames;

        public SAM2ONNXSession(string onnxModelPath, string device = "cuda")
        {
            _device = device;
            
            // Check if model file exists
            if (!File.Exists(onnxModelPath))
            {
                throw new FileNotFoundException($"ONNX model file not found: {onnxModelPath}");
            }
            
            // Set up ONNX Runtime providers
            var sessionOptions = new SessionOptions();
            
            // Let ONNX Runtime use default providers to avoid execution provider issues

            // Create ONNX Runtime session
            _session = new InferenceSession(onnxModelPath, sessionOptions);
            
            // Get input/output names
            _inputNames = _session.InputMetadata.Keys.ToArray();
            _outputNames = _session.OutputMetadata.Keys.ToArray();
            
            Console.WriteLine($"ONNX session loaded with default providers");
            Console.WriteLine($"Input names: {string.Join(", ", _inputNames)}");
            Console.WriteLine($"Output names: {string.Join(", ", _outputNames)}");
        }

        public (float videoHeight, float videoWidth, Tensor<float> videoResMasks, Tensor<float> predMasks, Tensor<float> maskmemFeatures, Tensor<float> maskmemPosEnc, Tensor<float> objPtr, Tensor<float> objectScoreLogits) RunInference(
            Mat currentImage,
            float[][] points,
            int[] labels,
            float videoHeight,
            float videoWidth)
        {
            // Convert Mat to tensor format
            var imageTensor = ConvertMatToTensor(currentImage);
            var pointsTensor = ConvertPointsToTensor(points);
            var labelsTensor = ConvertLabelsToTensor(labels);
            var videoHeightTensor = new DenseTensor<float>(new[] { videoHeight }, new[] { 1 });
            var videoWidthTensor = new DenseTensor<float>(new[] { videoWidth }, new[] { 1 });

            // Prepare inputs
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("current_image", imageTensor),
                NamedOnnxValue.CreateFromTensor("points", pointsTensor),
                NamedOnnxValue.CreateFromTensor("labels", labelsTensor),
                NamedOnnxValue.CreateFromTensor("video_height", videoHeightTensor),
                NamedOnnxValue.CreateFromTensor("video_width", videoWidthTensor)
            };

            // Run inference
            using var results = _session.Run(inputs);
            
            
            var videoHeightOut = results.First(r => r.Name == "video_height_ori").AsTensor<float>().ToArray()[0];
            var videoWidthOut = results.First(r => r.Name == "video_width_ori").AsTensor<float>().ToArray()[0];
            var videoResMasks = results.First(r => r.Name == "video_res_masks").AsTensor<float>();
            var predMasks = results.First(r => r.Name == "pred_masks").AsTensor<float>();
            var maskmemFeatures = results.First(r => r.Name == "maskmem_features").AsTensor<float>();
            var maskmemPosEnc = results.First(r => r.Name == "maskmem_pos_enc").AsTensor<float>();
            var objPtr = results.First(r => r.Name == "obj_ptr").AsTensor<float>();
            var objectScoreLogits = results.First(r => r.Name == "object_score_logits").AsTensor<float>();

            return (videoHeightOut, videoWidthOut, videoResMasks, predMasks, maskmemFeatures, maskmemPosEnc, objPtr, objectScoreLogits);
        }

        /// <summary>
        /// Run inference with a pre-normalized image tensor.
        /// This method accepts a tensor that has already been normalized with ImageNet normalization.
        /// </summary>
        public (float videoHeight, float videoWidth, Tensor<float> videoResMasks, Tensor<float> predMasks, Tensor<float> maskmemFeatures, Tensor<float> maskmemPosEnc, Tensor<float> objPtr, Tensor<float> objectScoreLogits) RunInferenceWithTensor(
            DenseTensor<double> imageTensor,
            float[][] points,
            int[] labels,
            float videoHeight,
            float videoWidth)
        {
            var pointsTensor = ConvertPointsToTensor(points);
            var labelsTensor = ConvertLabelsToTensor(labels);
            var videoHeightTensor = new DenseTensor<float>(new[] { videoHeight }, new[] { 1 });
            var videoWidthTensor = new DenseTensor<float>(new[] { videoWidth }, new[] { 1 });

            // Prepare inputs
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("current_image", imageTensor),
                NamedOnnxValue.CreateFromTensor("points", pointsTensor),
                NamedOnnxValue.CreateFromTensor("labels", labelsTensor),
                NamedOnnxValue.CreateFromTensor("video_height", videoHeightTensor),
                NamedOnnxValue.CreateFromTensor("video_width", videoWidthTensor)
            };

            // Run inference
            using var results = _session.Run(inputs);
            
            var videoHeightOut = results.First(r => r.Name == "video_height_ori").AsTensor<float>().ToArray()[0];
            var videoWidthOut = results.First(r => r.Name == "video_width_ori").AsTensor<float>().ToArray()[0];
            var videoResMasks = results.First(r => r.Name == "video_res_masks").AsTensor<float>();
            var predMasks = results.First(r => r.Name == "pred_masks").AsTensor<float>();
            var maskmemFeatures = results.First(r => r.Name == "maskmem_features").AsTensor<float>();
            var maskmemPosEnc = results.First(r => r.Name == "maskmem_pos_enc").AsTensor<float>();
            var objPtr = results.First(r => r.Name == "obj_ptr").AsTensor<float>();
            var objectScoreLogits = results.First(r => r.Name == "object_score_logits").AsTensor<float>();

            return (videoHeightOut, videoWidthOut, videoResMasks, predMasks, maskmemFeatures, maskmemPosEnc, objPtr, objectScoreLogits);
        }

        private DenseTensor<double> ConvertMatToTensor(Mat image)
        {
            var width = image.Width;  // 1024
            var height = image.Height;  // 1024
            var channels = 3;

            Console.WriteLine($"DEBUG: Image dimensions: {width}x{height}, Channels: {channels}, Height per channel: {height}");
            
            var tensor = new DenseTensor<double>(new[] { channels, height, width });

            // Get the image data
            var imageData = new byte[width * height * channels];
            image.GetArray(out imageData);

            // Convert BGR to RGB and fill tensor in CHW format
            for (int c = 0; c < channels; c++)
            {
                for (int h = 0; h < height; h++)
                {
                    for (int w = 0; w < width; w++)
                    {
                        // OpenCV uses BGR format, so we need to swap B and R channels
                        int bgrChannel = (c == 0) ? 2 : (c == 2) ? 0 : 1; // B->R, G->G, R->B
                        var sourceIndex = (h * width + w) * channels + bgrChannel;
                        tensor[c, h, w] = (double)imageData[sourceIndex] / 255.0; // Normalize to [0,1]
                    }
                }
            }
            
            return tensor;
        }

        private DenseTensor<float> ConvertPointsToTensor(float[][] points)
        {
            // Convert points to tensor format (1, N, 2)
            var numPoints = points.Length;
            var tensor = new DenseTensor<float>(new[] { 1, numPoints, 2 });
            
            for (int i = 0; i < numPoints; i++)
            {
                tensor[0, i, 0] = points[i][0];
                tensor[0, i, 1] = points[i][1];
            }
            
            return tensor;
        }

        private DenseTensor<long> ConvertLabelsToTensor(int[] labels)
        {
            // Convert labels to tensor format (1, N)
            var numLabels = labels.Length;
            var tensor = new DenseTensor<long>(new[] { 1, numLabels });
            
            for (int i = 0; i < numLabels; i++)
            {
                tensor[0, i] = labels[i];
            }
            
            return tensor;
        }

        private Mat ConvertTensorToMat(Tensor<float> tensor)
        {
            // Convert tensor back to Mat
            var dimensions = tensor.Dimensions.ToArray();
            var data = tensor.ToArray();
            
            Console.WriteLine($"DEBUG: Converting tensor with dimensions: [{string.Join(", ", dimensions)}]");
            Console.WriteLine($"DEBUG: Data range: min={data.Min()}, max={data.Max()}, non-zero count={data.Count(x => x != 0)}");
            
            if (dimensions.Length == 2)
            {
                return new Mat(dimensions[0], dimensions[1], MatType.CV_32F, data);
            }
            else if (dimensions.Length == 3)
            {
                // For 3D tensors, assume (batch, height, width) and take first batch
                var height = dimensions[1];
                var width = dimensions[2];
                var batchData = new float[height * width];
                Array.Copy(data, 0, batchData, 0, height * width);
                return new Mat(height, width, MatType.CV_32F, batchData);
            }
            else if (dimensions.Length == 4)
            {
                // For 4D tensors, assume (batch, channels, height, width) and take first batch, first channel
                var channels = dimensions[1];
                var height = dimensions[2];
                var width = dimensions[3];
                var batchChannelData = new float[height * width];
                Array.Copy(data, 0, batchChannelData, 0, height * width);


                var result = new Mat(height, width, MatType.CV_32F, batchChannelData);
                Console.WriteLine($"DEBUG: Created Mat with type: {result.Type()}");
                return result;
            }
            
            throw new NotSupportedException($"Unsupported tensor dimensions: {string.Join(", ", dimensions)}");
        }

        /// <summary>
        /// Converts videoResMasks tensor to Mat by finding values > 0.
        /// This creates a binary mask where values > 0 become 255 (white) and others become 0 (black).
        /// </summary>
        /// <param name="videoResMasks">The videoResMasks tensor</param>
        /// <returns>Mat with binary mask</returns>
        public static Mat ConvertVideoResMasksToMat(Tensor<float> videoResMasks)
        {
            var dimensions = videoResMasks.Dimensions.ToArray();
            var data = videoResMasks.ToArray();
            
            Console.WriteLine($"DEBUG: Converting videoResMasks tensor with dimensions: [{string.Join(", ", dimensions)}]");
            
            if (dimensions.Length == 4)
            {
                // For 4D tensors, assume (batch, channels, height, width) and take first batch, first channel
                var channels = dimensions[1];
                var height = dimensions[2];
                var width = dimensions[3];
                var batchChannelData = new float[height * width];
                Array.Copy(data, 0, batchChannelData, 0, height * width);
                
                // Convert to binary mask: values <= 0 become 255 (object), others become 0 (background)
                // This handles cases where the model outputs negative values for the object
                var maskData = new byte[height * width];
                for (int i = 0; i < batchChannelData.Length; i++)
                {
                    maskData[i] = batchChannelData[i] <= 0 ? (byte)255 : (byte)0;
                }
                
                Console.WriteLine($"DEBUG: Binary mask - object pixels (255) count={maskData.Count(x => x > 0)}");
                
                return new Mat(height, width, MatType.CV_8U, maskData);
            }
            else if (dimensions.Length == 3)
            {
                // For 3D tensors, assume (batch, height, width) and take first batch
                var height = dimensions[1];
                var width = dimensions[2];
                var batchData = new float[height * width];
                Array.Copy(data, 0, batchData, 0, height * width);
                
                // Convert to binary mask: values <= 0 become 255 (object), others become 0 (background)
                var maskData = new byte[height * width];
                for (int i = 0; i < batchData.Length; i++)
                {
                    maskData[i] = batchData[i] <= 0 ? (byte)255 : (byte)0;
                }
                
                Console.WriteLine($"DEBUG: Binary mask - object pixels (255) count={maskData.Count(x => x > 0)}");
                
                return new Mat(height, width, MatType.CV_8U, maskData);
            }
            else if (dimensions.Length == 2)
            {
                // For 2D tensors, assume (height, width)
                var height = dimensions[0];
                var width = dimensions[1];
                
                // Convert to binary mask: values <= 0 become 255 (object), others become 0 (background)
                var maskData = new byte[height * width];
                for (int i = 0; i < data.Length; i++)
                {
                    maskData[i] = data[i] <= 0 ? (byte)255 : (byte)0;
                }
                
                Console.WriteLine($"DEBUG: Binary mask - object pixels (255) count={maskData.Count(x => x > 0)}");
                
                return new Mat(height, width, MatType.CV_8U, maskData);
            }
            
            throw new NotSupportedException($"Unsupported tensor dimensions for videoResMasks: {string.Join(", ", dimensions)}");
        }

        public void Dispose()
        {
            _session?.Dispose();
        }
    }
}
