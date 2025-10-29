using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using OpenCvSharp;
using EdgeTAM.CSharp.Models;
using EdgeTAM.CSharp.Inference;
using EdgeTAM.CSharp.Utils;

namespace EdgeTAM.CSharp
{
    public class SequentialPredictor : IDisposable
    {
        private readonly SAM2TopLayerPredictor _predictor;
        private readonly string _device;
        
        private InferenceState? _inferenceState;
        private int _currentFrameIdx;
        private int _videoHeight;
        private int _videoWidth;
        private int _imageSize;

        public int VideoHeight => _videoHeight;
        public int VideoWidth => _videoWidth;

        public SequentialPredictor(string device)
        {
            _device = device;
            _predictor = new SAM2TopLayerPredictor(
                onnxModelPath: "/home/xinyu.sun/Documents/EdgeTAM/onnx_models/add_points_onnx.onnx",
                onnxPropagateModelPath: "/home/xinyu.sun/Documents/EdgeTAM/onnx_models/propagate_onnx.onnx"
            );
            
            _imageSize = _predictor.ImageSize;
            _inferenceState = null;
            _currentFrameIdx = 0;
            _videoHeight = 0;
            _videoWidth = 0;
        }

        public Dictionary<string, object> InitWithFirstFrame(string firstFramePath)
        {
            var (img, height, width) = ImageProcessor.GetImage(firstFramePath, _imageSize);
            
            // Store video dimensions
            _videoHeight = height;
            _videoWidth = width;
            
            // Initialize inference state with just the first frame
            _inferenceState = new InferenceState
            {
                Images = img,
                NumFrames = 1,
                OffloadVideoToCpu = false,
                OffloadStateToCpu = false,
                VideoHeight = height,
                VideoWidth = width,
                Device = _device,
                StorageDevice = _device
            };
            
            _currentFrameIdx = 0;
            
            return new Dictionary<string, object>
            {
                ["video_height"] = height,
                ["video_width"] = width,
                ["num_frames"] = 1,
                ["current_frame_idx"] = 0
            };
        }

        public int AddFrame(string framePath)
        {
            if (_inferenceState == null)
            {
                throw new InvalidOperationException("Must initialize with first frame before adding more frames");
            }
            
            if (!File.Exists(framePath))
            {
                throw new FileNotFoundException($"Frame not found: {framePath}");
            }
            
            var (img, height, width) = ImageProcessor.GetImage(framePath, _imageSize);
            
            // Add the new frame to the images tensor
            // This is a simplified implementation - in practice you'd need to handle tensor concatenation properly
            _inferenceState.Images = img; // Simplified: just replace the current frame
            
            // Update frame count
            _inferenceState.NumFrames = 2;
            _currentFrameIdx = _inferenceState.NumFrames - 1;
            
            return _currentFrameIdx;
        }

        public AddPointsResult AddPointsToFrame(int frameIdx, int objId, float[][] points, int[] labels)
        {
            if (_inferenceState == null)
            {
                throw new InvalidOperationException("Must initialize with first frame before adding points");
            }
            
            if (frameIdx >= _inferenceState.NumFrames)
            {
                throw new ArgumentException($"Frame index {frameIdx} exceeds available frames");
            }
            
            // Use the predictor's add_new_points_or_box method
            return _predictor.AddNewPointsOrBox(
                inferenceState: _inferenceState,
                frameIdx: frameIdx,
                objId: objId,
                points: points,
                labels: labels,
                normalizeCoords: true
            );
        }

        public Dictionary<int, Dictionary<int, Mat>> PropagateToNextFrame(int? startFrameIdx = null)
        {
            if (_inferenceState == null)
            {
                throw new InvalidOperationException("Must initialize with first frame before propagation");
            }
            
            if (startFrameIdx == null)
            {
                startFrameIdx = _currentFrameIdx;
            }
            
            Console.WriteLine($"  Using ONNX propagation for frame {startFrameIdx}");
            
            // Run propagation for just the next frame
            var videoSegments = new Dictionary<int, Dictionary<int, Mat>>();
            
            foreach (var (outFrameIdx, outObjIds, outMaskLogits) in _predictor.PropagateInVideo(
                _inferenceState,
                startFrameIdx: startFrameIdx,
                maxFrameNumToTrack: 1)) // Only process one frame at a time
            {
                videoSegments[outFrameIdx] = new Dictionary<int, Mat>();
                for (int i = 0; i < outObjIds.Length; i++)
                {
                    var mask = new Mat();
                    Cv2.Compare(outMaskLogits, Scalar.All(0), mask, 0); // CMP_GT = 0
                    videoSegments[outFrameIdx][outObjIds[i]] = mask;
                }
            }
            
            return videoSegments;
        }

        public Dictionary<int, Mat> GetCurrentFrameSegmentation(int frameIdx)
        {
            if (_inferenceState == null)
            {
                throw new InvalidOperationException("Must initialize with first frame");
            }
            
            if (frameIdx >= _inferenceState.NumFrames)
            {
                throw new ArgumentException($"Frame index {frameIdx} exceeds available frames");
            }
            
            // Check if we have results for this frame
            var outputDict = _inferenceState.OutputDict;
            
            // Look for results in both conditioning and non-conditioning outputs
            var frameResults = new Dictionary<int, Mat>();
            
            // Check conditioning frame outputs
            if (outputDict["cond_frame_outputs"].ContainsKey(frameIdx))
            {
                var frameOutput = outputDict["cond_frame_outputs"][frameIdx] as Dictionary<string, object>;
                if (frameOutput != null && frameOutput.ContainsKey("pred_masks_video_res"))
                {
                    var objIds = _inferenceState.ObjIds;
                    var masks = frameOutput["pred_masks_video_res"] as Mat[];
                    if (masks != null)
                    {
                        for (int i = 0; i < objIds.Count; i++)
                        {
                            var mask = new Mat();
                            Cv2.Compare(masks[i], Scalar.All(0), mask, 0); // CMP_GT = 0
                            frameResults[objIds[i]] = mask;
                        }
                    }
                }
            }
            
            // Check non-conditioning frame outputs
            if (outputDict["non_cond_frame_outputs"].ContainsKey(frameIdx))
            {
                var frameOutput = outputDict["non_cond_frame_outputs"][frameIdx] as Dictionary<string, object>;
                if (frameOutput != null && frameOutput.ContainsKey("pred_masks_video_res"))
                {
                    var objIds = _inferenceState.ObjIds;
                    var masks = frameOutput["pred_masks_video_res"] as Mat[];
                    if (masks != null)
                    {
                        for (int i = 0; i < objIds.Count; i++)
                        {
                            var mask = new Mat();
                            Cv2.Compare(masks[i], Scalar.All(0), mask, 0); // CMP_GT = 0
                            frameResults[objIds[i]] = mask;
                        }
                    }
                }
            }
            
            return frameResults;
        }

        public Mat GetFrameImage(int frameIdx)
        {
            if (_inferenceState == null)
            {
                throw new InvalidOperationException("Must initialize with first frame");
            }
            
            if (frameIdx >= _inferenceState.NumFrames)
            {
                throw new ArgumentException($"Frame index {frameIdx} exceeds available frames");
            }
            
            // Get the frame from the images tensor
            var frameTensor = _inferenceState.Images; // Simplified: just return the current frame
            
            // Convert from tensor to numpy array and denormalize
            var frameNp = ImageProcessor.DenormalizeImage(frameTensor);
            
            return frameNp;
        }

        public void Reset()
        {
            _inferenceState = null;
            _currentFrameIdx = 0;
            _videoHeight = 0;
            _videoWidth = 0;
        }

        public void Dispose()
        {
            _predictor?.Dispose();
        }
    }
}
