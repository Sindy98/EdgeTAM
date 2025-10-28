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
            
            // Extract outputs
            var videoHeightOut = results.First(r => r.Name == "video_height").AsTensor<float>().ToArray()[0];
            var videoWidthOut = results.First(r => r.Name == "video_width").AsTensor<float>().ToArray()[0];
            var videoResMasks = ConvertTensorToMat(results.First(r => r.Name == "video_res_masks").AsTensor<float>());
            var predMasks = ConvertTensorToMat(results.First(r => r.Name == "pred_masks").AsTensor<float>());
            var maskmemFeatures = ConvertTensorToMat(results.First(r => r.Name == "maskmem_features").AsTensor<float>());
            var maskmemPosEnc = ConvertTensorToMat(results.First(r => r.Name == "maskmem_pos_enc").AsTensor<float>());
            var objPtr = ConvertTensorToMat(results.First(r => r.Name == "obj_ptr").AsTensor<float>());
            var objectScoreLogits = ConvertTensorToMat(results.First(r => r.Name == "object_score_logits").AsTensor<float>());

            return (videoHeightOut, videoWidthOut, videoResMasks, predMasks, maskmemFeatures, maskmemPosEnc, objPtr, objectScoreLogits);
        }

        private DenseTensor<float> ConvertMatToTensor(Mat image)
        {
            // Convert Mat to tensor format (3, H, W)
            var channels = Cv2.Split(image);
            var height = image.Height;
            var width = image.Width;
            
            var tensor = new DenseTensor<float>(new[] { 3, height, width });
            
            for (int c = 0; c < 3; c++)
            {
                var channelData = new float[height * width];
                channels[c].GetArray(out channelData);
                
                for (int h = 0; h < height; h++)
                {
                    for (int w = 0; w < width; w++)
                    {
                        tensor[c, h, w] = channelData[h * width + w];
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
            
            if (dimensions.Length == 2)
            {
                return new Mat(dimensions[0], dimensions[1], MatType.CV_32F, data);
            }
            else if (dimensions.Length == 3)
            {
                // Reshape to 2D
                var totalElements = dimensions[0] * dimensions[1] * dimensions[2];
                var reshapedData = new float[totalElements];
                Array.Copy(data, reshapedData, totalElements);
                return new Mat(dimensions[0] * dimensions[1], dimensions[2], MatType.CV_32F, reshapedData);
            }
            else if (dimensions.Length == 4)
            {
                // Reshape to 2D
                var totalElements = dimensions[0] * dimensions[1] * dimensions[2] * dimensions[3];
                var reshapedData = new float[totalElements];
                Array.Copy(data, reshapedData, totalElements);
                return new Mat(dimensions[0] * dimensions[1], dimensions[2] * dimensions[3], MatType.CV_32F, reshapedData);
            }
            
            throw new NotSupportedException($"Unsupported tensor dimensions: {string.Join(", ", dimensions)}");
        }

        public void Dispose()
        {
            _session?.Dispose();
        }
    }
}
