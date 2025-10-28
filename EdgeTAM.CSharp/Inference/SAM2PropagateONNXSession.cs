using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;

namespace EdgeTAM.CSharp.Inference
{
    public class SAM2PropagateONNXSession : IDisposable
    {
        private readonly InferenceSession _session;
        private readonly string _device;
        private readonly string[] _inputNames;
        private readonly string[] _outputNames;

        public SAM2PropagateONNXSession(string onnxModelPath, string device = "cuda")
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
            
            Console.WriteLine($"ONNX propagation session loaded with default providers");
            Console.WriteLine($"Input names: {string.Join(", ", _inputNames)}");
            Console.WriteLine($"Output names: {string.Join(", ", _outputNames)}");
        }

        public (float videoHeight, float videoWidth, Mat videoResMasks) RunInference(
            Mat currentImage,
            Mat prevMaskmemFeatures,
            Mat prevMaskmemPosEnc,
            Mat prevObjPtr,
            Mat prevObjectScoreLogits,
            float videoHeight,
            float videoWidth)
        {
            // Convert Mats to tensor format
            var imageTensor = ConvertMatToTensor(currentImage);
            var maskmemFeaturesTensor = ConvertMatToTensor(prevMaskmemFeatures);
            var maskmemPosEncTensor = ConvertMatToTensor(prevMaskmemPosEnc);
            var objPtrTensor = ConvertMatToTensor(prevObjPtr);
            var videoHeightTensor = new DenseTensor<float>(new[] { videoHeight }, new[] { 1 });
            var videoWidthTensor = new DenseTensor<float>(new[] { videoWidth }, new[] { 1 });

            // Prepare inputs
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("current_image", imageTensor),
                NamedOnnxValue.CreateFromTensor("prev_maskmem_features", maskmemFeaturesTensor),
                NamedOnnxValue.CreateFromTensor("prev_maskmem_pos_enc", maskmemPosEncTensor),
                NamedOnnxValue.CreateFromTensor("prev_obj_ptr", objPtrTensor),
                NamedOnnxValue.CreateFromTensor("video_height", videoHeightTensor),
                NamedOnnxValue.CreateFromTensor("video_width", videoWidthTensor)
            };

            // Run inference
            using var results = _session.Run(inputs);
            
            // Extract outputs
            var videoHeightOut = results.First(r => r.Name == "video_height").AsTensor<float>().ToArray()[0];
            var videoWidthOut = results.First(r => r.Name == "video_width").AsTensor<float>().ToArray()[0];
            var videoResMasks = ConvertTensorToMat(results.First(r => r.Name == "video_res_masks").AsTensor<float>());

            return (videoHeightOut, videoWidthOut, videoResMasks);
        }

        private DenseTensor<float> ConvertMatToTensor(Mat image)
        {
            // Convert Mat to tensor format
            var channels = Cv2.Split(image);
            var height = image.Height;
            var width = image.Width;
            
            if (channels.Length == 1)
            {
                // Single channel
                var tensor = new DenseTensor<float>(new[] { 1, height, width });
                var data = new float[height * width];
                image.GetArray(out data);
                
                for (int h = 0; h < height; h++)
                {
                    for (int w = 0; w < width; w++)
                    {
                        tensor[0, h, w] = data[h * width + w];
                    }
                }
                
                return tensor;
            }
            else
            {
                // Multi-channel
                var tensor = new DenseTensor<float>(new[] { channels.Length, height, width });
                
                for (int c = 0; c < channels.Length; c++)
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
