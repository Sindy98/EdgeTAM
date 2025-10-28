using System;
using System.Collections.Generic;
using System.Linq;
using OpenCvSharp;
using EdgeTAM.CSharp.Models;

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

            // Get current frame image
            var currentImage = GetCurrentFrameImage(inferenceState, frameIdx);
            
            // Normalize coordinates if needed
            var normalizedPoints = normalizeCoords ? NormalizePoints(points, inferenceState.VideoWidth, inferenceState.VideoHeight) : points;
            
            // Run ONNX inference
            var (videoHeight, videoWidth, videoResMasks, predMasks, maskmemFeatures, maskmemPosEnc, objPtr, objectScoreLogits) = 
                _onnxSession.RunInference(
                    currentImage,
                    normalizedPoints,
                    labels,
                    inferenceState.VideoHeight,
                    inferenceState.VideoWidth);

            // Store results in inference state
            StoreAddPointsResults(inferenceState, frameIdx, objId, videoResMasks, predMasks, maskmemFeatures, maskmemPosEnc, objPtr, objectScoreLogits);

            return new AddPointsResult(frameIdx, new[] { objId }, new[] { videoResMasks });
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
                // Get current frame image
                var currentImage = GetCurrentFrameImage(inferenceState, frameIdx);
                
                // Get memory features from previous frame
                var prevFrameIdx = frameIdx - 1;
                var prevOut = GetPreviousFrameOutput(inferenceState, prevFrameIdx);
                
                Mat prevMaskmemFeatures, prevMaskmemPosEnc, prevObjPtr, prevObjectScoreLogits;
                
                if (prevOut == null)
                {
                // No previous frame data, use zeros
                prevMaskmemFeatures = new Mat(1, 512, MatType.CV_32F, Scalar.All(0));
                prevMaskmemPosEnc = new Mat(1, 512, MatType.CV_32F, Scalar.All(0));
                prevObjPtr = new Mat(1, 256, MatType.CV_32F, Scalar.All(0));
                prevObjectScoreLogits = new Mat(1, 1, MatType.CV_32F, Scalar.All(0));
                }
                else
                {
                    prevMaskmemFeatures = prevOut["maskmem_features"] as Mat;
                    prevMaskmemPosEnc = prevOut["maskmem_pos_enc"] as Mat;
                    prevObjPtr = prevOut["obj_ptr"] as Mat;
                    prevObjectScoreLogits = prevOut["object_score_logits"] as Mat;
                }

                // Run ONNX inference
                var (videoHeightOut, videoWidthOut, videoResMasks) = _onnxPropagateSession.RunInference(
                    currentImage,
                    prevMaskmemFeatures,
                    prevMaskmemPosEnc,
                    prevObjPtr,
                    prevObjectScoreLogits,
                    inferenceState.VideoHeight,
                    inferenceState.VideoWidth);

                yield return (frameIdx, objIds, videoResMasks);
            }
        }

        private Mat GetCurrentFrameImage(InferenceState inferenceState, int frameIdx)
        {
            // Extract the specific frame from the images tensor
            // This is a simplified implementation - in practice you'd need to handle the tensor properly
            var frame = inferenceState.Images.Row(frameIdx);
            return frame.Reshape(1, new[] { 3, ImageSize, ImageSize });
        }

        private float[][] NormalizePoints(float[][] points, int videoWidth, int videoHeight)
        {
            return points.Select(p => new[] { p[0] / videoWidth, p[1] / videoHeight }).ToArray();
        }

        private void StoreAddPointsResults(InferenceState inferenceState, int frameIdx, int objId, 
            Mat videoResMasks, Mat predMasks, Mat maskmemFeatures, Mat maskmemPosEnc, Mat objPtr, Mat objectScoreLogits)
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
