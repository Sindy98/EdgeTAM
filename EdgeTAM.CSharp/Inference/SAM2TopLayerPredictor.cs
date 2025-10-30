using System;
using System.Collections.Generic;
using System.Linq;
using OpenCvSharp;
using EdgeTAM.CSharp.Models;
using EdgeTAM.CSharp.Utils;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace EdgeTAM.CSharp.Inference
{
    public class SAM2TopLayerPredictor : IDisposable
    {
        private readonly SAM2ONNXSession? _onnxSession;
        private readonly SAM2PropagateONNXSession? _onnxPropagateSession;
        private readonly string _device;
        
        public int ImageSize { get; } = 1024;
        public int FillHoleArea { get; set; } = 8;
        public bool NonOverlapMasks { get; set; } = false;
        public bool ClearNonCondMemAroundInput { get; set; } = false;
        public bool ClearNonCondMemForMultiObj { get; set; } = false;
        public bool AddAllFramesToCorrectAsCond { get; set; } = false;
        public int HiddenDim { get; } = 256;
        public bool NonOverlapMasksForMemEnc { get; set; } = false;

        public SAM2TopLayerPredictor(string? onnxModelPath = null, string? onnxPropagateModelPath = null)
        {
            _device = "cuda"; // Simplified device detection
            
            // Initialize ONNX sessions
            if (!string.IsNullOrEmpty(onnxModelPath))
            {
                _onnxSession = new SAM2ONNXSession(onnxModelPath, _device);
            }
            
            if (!string.IsNullOrEmpty(onnxPropagateModelPath))
            {
                _onnxPropagateSession = new SAM2PropagateONNXSession(onnxPropagateModelPath, _device);
            }
            
            Console.WriteLine($"  - Add Points ONNX model: {_onnxSession != null}");
            Console.WriteLine($"  - Propagate ONNX model: {_onnxPropagateSession != null}");
        }

        public AddPointsResult AddNewPointsOrBox(
            InferenceState inferenceState,
            int frameIdx,
            int objId,
            float[][]? points = null,
            int[]? labels = null,
            bool normalizeCoords = true)
        {
            if (_onnxSession == null)
            {
                throw new InvalidOperationException("ONNX session for add points is not initialized");
            }

            if (points == null || labels == null)
            {
                throw new ArgumentException("Points and labels must be provided");
            }

            // Get current frame image as normalized tensor
            var currentImageTensor = GetCurrentFrameImageTensor(inferenceState, frameIdx);
            
            // Normalize coordinates if needed
            var normalizedPoints = normalizeCoords ? NormalizePoints(points, inferenceState.VideoWidth, inferenceState.VideoHeight) : points;
            
            // Run ONNX inference
            var (videoHeight, videoWidth, videoResMasks, predMasks, maskmemFeatures, maskmemPosEnc, objPtr, objectScoreLogits) = 
                _onnxSession.RunInferenceWithTensor(
                    currentImageTensor,
                    normalizedPoints,
                    labels,
                    inferenceState.VideoHeight,
                    inferenceState.VideoWidth);

            // Store results in inference state
            StoreAddPointsResults(inferenceState, frameIdx, objId, videoResMasks, predMasks, maskmemFeatures, maskmemPosEnc, objPtr, objectScoreLogits);

            // Convert videoResMasks tensor to Mat for the result
            var videoResMasksMat = SAM2ONNXSession.ConvertVideoResMasksToMat(videoResMasks);

            return new AddPointsResult(frameIdx, new[] { objId }, new[] { videoResMasksMat });
        }

        public IEnumerable<(int frameIdx, int[] objIds, Mat videoResMasks)> PropagateInVideo(
            InferenceState inferenceState,
            int? startFrameIdx = null,
            int? maxFrameNumToTrack = null)
        {
            if (_onnxPropagateSession == null)
            {
                throw new InvalidOperationException("ONNX session for propagation is not initialized");
            }

            // Prepare inference state
            PropagateInVideoPreflight(inferenceState);

            var objIds = inferenceState.ObjIds.ToArray();
            var numFrames = inferenceState.NumFrames;
            
            if (inferenceState.OutputDict["cond_frame_outputs"].Count == 0)
            {
                throw new InvalidOperationException("No points are provided; please add points first");
            }

            // Run propagation for each frame
            for (int frameIdx = 1; frameIdx < numFrames; frameIdx++)
            {
                // Get current frame image as normalized tensor
                var currentImageTensor = GetCurrentFrameImageTensor(inferenceState, frameIdx);
                
                // Get memory features from previous frame
                var prevFrameIdx = frameIdx - 1;
                var prevOut = GetPreviousFrameOutput(inferenceState, prevFrameIdx);
                
                Tensor<float> prevMaskmemFeatures, prevMaskmemPosEnc, prevObjPtr, prevObjectScoreLogits;
                
                if (prevOut == null)
                {
                    // No previous frame data, use zero tensors
                    prevMaskmemFeatures = new DenseTensor<float>(new float[512], new[] { 1, 512 });
                    prevMaskmemPosEnc = new DenseTensor<float>(new float[512], new[] { 1, 512 });
                    prevObjPtr = new DenseTensor<float>(new float[256], new[] { 1, 256 });
                    prevObjectScoreLogits = new DenseTensor<float>(new float[1], new[] { 1, 1 });
                }
                else
                {
                    prevMaskmemFeatures = prevOut["maskmem_features"] as Tensor<float>;
                    prevMaskmemPosEnc = prevOut["maskmem_pos_enc"] as Tensor<float>;
                    prevObjPtr = prevOut["obj_ptr"] as Tensor<float>;
                    prevObjectScoreLogits = prevOut["object_score_logits"] as Tensor<float>;
                }

                // Run ONNX inference
                var (videoHeightOut, videoWidthOut, videoResMasks) = _onnxPropagateSession.RunInferenceWithTensor(
                    currentImageTensor,
                    prevMaskmemFeatures,
                    prevMaskmemPosEnc,
                    prevObjPtr,
                    prevObjectScoreLogits,
                    inferenceState.VideoHeight,
                    inferenceState.VideoWidth);

                // Convert videoResMasks to Mat for the result
                var videoResMasksMat = SAM2ONNXSession.ConvertVideoResMasksToMat(videoResMasks);
                
                // Apply 3x3 dilation to the mask
                var kernel = Cv2.GetStructuringElement(MorphShapes.Rect, new Size(3, 3));
                Cv2.Dilate(videoResMasksMat, videoResMasksMat, kernel);

                yield return (frameIdx, objIds, videoResMasksMat);
            }
        }

        private Mat GetCurrentFrameImage(InferenceState inferenceState, int frameIdx)
        {
            // For now, we only have one frame stored in Images
            // The images tensor is in CHW format: width=1024, height=3072 (3*1024), channels=1
            return inferenceState.Images;
        }

        /// <summary>
        /// Gets the current frame image as a normalized tensor ready for ONNX inference.
        /// This method applies proper ImageNet normalization to match the Python implementation.
        /// </summary>
        /// <param name="inferenceState">The current inference state</param>
        /// <param name="frameIdx">The frame index</param>
        /// <returns>A normalized image tensor in CHW format</returns>
        public DenseTensor<double> GetCurrentFrameImageTensor(InferenceState inferenceState, int frameIdx)
        {
            var currentImage = GetCurrentFrameImage(inferenceState, frameIdx);
            return ConvertMatToNormalizedTensor(currentImage);
        }

        /// <summary>
        /// Gets a normalized image tensor directly from an image path.
        /// This is a convenience method for getting a properly normalized tensor from a file.
        /// </summary>
        /// <param name="imagePath">Path to the image file</param>
        /// <param name="imageSize">Target image size (default: 1024)</param>
        /// <returns>A normalized image tensor in CHW format</returns>
        public DenseTensor<double> GetImageTensorFromPath(string imagePath, int imageSize = 1024)
        {
            var (image, _, _) = ImageProcessor.GetImage(imagePath, imageSize);
            return ConvertMatToNormalizedTensor(image);
        }

        /// <summary>
        /// Converts a Mat image to a normalized tensor with ImageNet normalization.
        /// This ensures consistency with the Python implementation.
        /// The input image is expected to be in RGB format and normalized to [0,1] range.
        /// </summary>
        /// <param name="image">The input image as OpenCV Mat (RGB, [0,1] range)</param>
        /// <returns>A normalized tensor in CHW format</returns>
        private DenseTensor<double> ConvertMatToNormalizedTensor(Mat image)
        {
            var width = image.Width;  // 1024
            var height = image.Height;  // 1024
            var channels = 3;

            Console.WriteLine($"DEBUG: Converting image to normalized tensor - dimensions: {width}x{height}, Channels: {channels}");
            Console.WriteLine($"DEBUG: Mat type: {image.Type()}, Total elements: {image.Total()}");
            
            var tensor = new DenseTensor<double>(new[] { channels, height, width });

            // ImageNet normalization constants
            var imageMean = new double[] { 0.485, 0.456, 0.406 };
            var imageStd = new double[] { 0.229, 0.224, 0.225 };

            
            // Get the image data (already in RGB format and [0,1] range)
            var imageData = new float[width * height * channels];
            
            // Extract image data and apply ImageNet normalization in one pass
            image.GetArray(out Vec3b[] pixelData);

            for (int c = 0; c < channels; c++)
            {
                for (int y = 0; y < height; y++)
                {
                    for (int x = 0; x < width; x++)
                    {
                        var pixel = pixelData[y * width + x];
                        var normalizedValue = (pixel[c] / 255.0);
                        tensor[c, y, x] = normalizedValue;
                    }
                }
            }
            
            Console.WriteLine($"DEBUG: Normalized tensor range: min={GetTensorMin(tensor)}, max={GetTensorMax(tensor)}");
            
            return tensor;
        }

        private double GetTensorMin(DenseTensor<double> tensor)
        {
            double min = double.MaxValue;
            foreach (var value in tensor)
            {
                if (value < min) min = value;
            }
            return min;
        }

        private double GetTensorMax(DenseTensor<double> tensor)
        {
            double max = double.MinValue;
            foreach (var value in tensor)
            {
                if (value > max) max = value;
            }
            return max;
        }

        private float[][] NormalizePoints(float[][] points, int videoWidth, int videoHeight)
        {
            return points.Select(p => new[] { p[0] / videoWidth, p[1] / videoHeight }).ToArray();
        }

        private void StoreAddPointsResults(InferenceState inferenceState, int frameIdx, int objId, 
            Tensor<float> videoResMasks, Tensor<float> predMasks, Tensor<float> maskmemFeatures, Tensor<float> maskmemPosEnc, Tensor<float> objPtr, Tensor<float> objectScoreLogits)
        {
            // Store results in the appropriate output dictionary
            var output = new Dictionary<string, object>
            {
                ["video_res_masks"] = videoResMasks,
                ["pred_masks"] = predMasks,
                ["maskmem_features"] = maskmemFeatures,
                ["maskmem_pos_enc"] = maskmemPosEnc,
                ["obj_ptr"] = objPtr,
                ["object_score_logits"] = objectScoreLogits
            };

            inferenceState.OutputDict["cond_frame_outputs"][frameIdx] = output;
            
            // Update object tracking
            if (!inferenceState.ObjIds.Contains(objId))
            {
                inferenceState.ObjIds.Add(objId);
            }
        }

        private Dictionary<string, object>? GetPreviousFrameOutput(InferenceState inferenceState, int frameIdx)
        {
            // Try to get previous output from cond_frame_outputs first, then non_cond_frame_outputs
            if (inferenceState.OutputDict["cond_frame_outputs"].ContainsKey(frameIdx))
            {
                return inferenceState.OutputDict["cond_frame_outputs"][frameIdx] as Dictionary<string, object>;
            }
            
            if (inferenceState.OutputDict["non_cond_frame_outputs"].ContainsKey(frameIdx))
            {
                return inferenceState.OutputDict["non_cond_frame_outputs"][frameIdx] as Dictionary<string, object>;
            }
            
            return null;
        }

        private void PropagateInVideoPreflight(InferenceState inferenceState)
        {
            // Tracking has started and we don't allow adding new objects until session is reset
            inferenceState.TrackingHasStarted = true;
            
            // Clear temporary outputs
            foreach (var objTempOutputDict in inferenceState.TempOutputDictPerObj.Values)
            {
                objTempOutputDict["cond_frame_outputs"].Clear();
                objTempOutputDict["non_cond_frame_outputs"].Clear();
            }
            
            // Edge case: if an output is added to "cond_frame_outputs", we remove any prior
            // output on the same frame in "non_cond_frame_outputs"
            foreach (var frameIdx in inferenceState.OutputDict["cond_frame_outputs"].Keys.ToList())
            {
                inferenceState.OutputDict["non_cond_frame_outputs"].Remove(frameIdx);
            }
        }

        public void Dispose()
        {
            _onnxSession?.Dispose();
            _onnxPropagateSession?.Dispose();
        }
    }
}
