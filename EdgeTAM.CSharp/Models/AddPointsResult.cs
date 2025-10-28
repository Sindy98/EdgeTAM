using System;
using OpenCvSharp;

namespace EdgeTAM.CSharp.Models
{
    public class AddPointsResult
    {
        public int FrameIdx { get; set; }
        public int[] ObjIds { get; set; }
        public Mat[] MaskLogits { get; set; }

        public AddPointsResult(int frameIdx, int[] objIds, Mat[] maskLogits)
        {
            FrameIdx = frameIdx;
            ObjIds = objIds;
            MaskLogits = maskLogits;
        }
    }
}
