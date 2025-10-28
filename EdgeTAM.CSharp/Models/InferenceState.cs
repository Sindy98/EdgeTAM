using System;
using System.Collections.Generic;
using System.Collections.Specialized;
using OpenCvSharp;

namespace EdgeTAM.CSharp.Models
{
    public class InferenceState
    {
        public Mat Images { get; set; } = new Mat();
        public int NumFrames { get; set; }
        public bool OffloadVideoToCpu { get; set; }
        public bool OffloadStateToCpu { get; set; }
        public int VideoHeight { get; set; }
        public int VideoWidth { get; set; }
        public string Device { get; set; } = "cpu";
        public string StorageDevice { get; set; } = "cpu";

        // Tracking state
        public Dictionary<int, float[][]> PointInputsPerObj { get; set; } = new();
        public Dictionary<int, Mat> MaskInputsPerObj { get; set; } = new();
        public Dictionary<string, object> CachedFeatures { get; set; } = new();
        public Dictionary<string, object> Constants { get; set; } = new();
        public OrderedDictionary ObjIdToIdx { get; set; } = new();
        public OrderedDictionary ObjIdxToId { get; set; } = new();
        public List<int> ObjIds { get; set; } = new();

        // Output dictionaries
        public Dictionary<string, Dictionary<int, object>> OutputDict { get; set; } = new()
        {
            ["cond_frame_outputs"] = new Dictionary<int, object>(),
            ["non_cond_frame_outputs"] = new Dictionary<int, object>()
        };
        public Dictionary<int, Dictionary<string, Dictionary<int, object>>> OutputDictPerObj { get; set; } = new();
        public Dictionary<int, Dictionary<string, Dictionary<int, object>>> TempOutputDictPerObj { get; set; } = new();

        // Consolidated frame tracking
        public Dictionary<string, HashSet<int>> ConsolidatedFrameInds { get; set; } = new()
        {
            ["cond_frame_outputs"] = new HashSet<int>(),
            ["non_cond_frame_outputs"] = new HashSet<int>()
        };

        // Tracking metadata
        public bool TrackingHasStarted { get; set; }
        public Dictionary<int, bool> FramesAlreadyTracked { get; set; } = new();
    }
}
