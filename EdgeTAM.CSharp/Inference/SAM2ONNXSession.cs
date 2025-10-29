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

        public (float videoHeight, float videoWidth, Mat videoResMasks, Mat predMasks, Mat maskmemFeatures, Mat maskmemPosEnc, Mat objPtr, Mat objectScoreLogits) RunInference(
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
            var videoResMasks = ConvertTensorToMat(results.First(r => r.Name == "video_res_masks").AsTensor<float>());
            var predMasks = ConvertTensorToMat(results.First(r => r.Name == "pred_masks").AsTensor<float>());
            var maskmemFeatures = ConvertTensorToMat(results.First(r => r.Name == "maskmem_features").AsTensor<float>());
            var maskmemPosEnc = ConvertTensorToMat(results.First(r => r.Name == "maskmem_pos_enc").AsTensor<float>());
            var objPtr = ConvertTensorToMat(results.First(r => r.Name == "obj_ptr").AsTensor<float>());
            var objectScoreLogits = ConvertTensorToMat(results.First(r => r.Name == "object_score_logits").AsTensor<float>());

            return (videoHeightOut, videoWidthOut, videoResMasks, predMasks, maskmemFeatures, maskmemPosEnc, objPtr, objectScoreLogits);
        }

        private DenseTensor<double> ConvertMatToTensor(Mat image)
        {
            // Convert Mat to tensor format (3, H, W) - channels=3
            // The image is in CHW format: width=1024, height=3072 (3*1024), channels=1
            var width = image.Width;  // 1024
            var totalHeight = image.Height;  // 3072
            var height = totalHeight / 3;  // 1024
            var channels = 3;
            
            Console.WriteLine($"DEBUG: Image dimensions: {width}x{totalHeight}, Channels: {channels}, Height per channel: {height}");
            
            var tensor = new DenseTensor<double>(new[] { 3, height, width });
            
            // Get the image data
            var imageData = new float[width * totalHeight];
            image.GetArray(out imageData);
            
            // Extract each channel from the CHW format
            for (int c = 0; c < 3; c++)
            {
                for (int h = 0; h < height; h++)
                {
                    for (int w = 0; w < width; w++)
                    {
                        var sourceIndex = (c * height + h) * width + w;
                        tensor[c, h, w] = (double)imageData[sourceIndex];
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
                
                // Apply sigmoid to convert logits to probabilities
                for (int i = 0; i < batchChannelData.Length; i++)
                {
                    batchChannelData[i] = 1.0f / (1.0f + (float)Math.Exp(-batchChannelData[i]));
                }
                
                Console.WriteLine($"DEBUG: After sigmoid - min={batchChannelData.Min()}, max={batchChannelData.Max()}, >0.5 count={batchChannelData.Count(x => x > 0.5f)}");
                
                // Create Mat with CV_32F to preserve precision
                var result = new Mat(height, width, MatType.CV_32F, batchChannelData);
                Console.WriteLine($"DEBUG: Created Mat with type: {result.Type()}");
                
                // Verify the data is preserved
                var verifyData = new float[height * width];
                result.GetArray(out verifyData);
                Console.WriteLine($"DEBUG: Verify data - min={verifyData.Min()}, max={verifyData.Max()}, >0.5 count={verifyData.Count(x => x > 0.5f)}");
                
                return result;
            }
            
            throw new NotSupportedException($"Unsupported tensor dimensions: {string.Join(", ", dimensions)}");
        }

        public void Dispose()
        {
            _session?.Dispose();
        }
    }
}
