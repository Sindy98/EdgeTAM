# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import torch
import numpy as np
from typing import Optional, Tuple, Dict, Any
import onnxruntime as ort


class SAM2ONNXSession:
    """ONNX session wrapper for SAM2 add_points functionality."""
    
    def __init__(self, onnx_model_path: str, device: str = "cuda"):
        """
        Initialize the ONNX session.
        
        Args:
            onnx_model_path: Path to the ONNX model file
            device: Device to run inference on ("cuda" or "cpu")
        """
        self.onnx_model_path = onnx_model_path
        self.device = device
        
        # Set up ONNX Runtime providers
        if device == "cuda" and torch.cuda.is_available():
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        else:
            providers = ['CPUExecutionProvider']
            
        # Create ONNX Runtime session
        self.session = ort.InferenceSession(
            onnx_model_path,
            providers=providers
        )
        
        # Get input/output names
        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.output_names = [out.name for out in self.session.get_outputs()]
        
        print(f"ONNX session loaded with providers: {self.session.get_providers()}")
        print(f"Input names: {self.input_names}")
        print(f"Output names: {self.output_names}")
    
    def run_inference(
        self,
        current_image: np.ndarray,
        points: np.ndarray,
        labels: np.ndarray,
        video_height: float,
        video_width: float,
    ) -> Tuple[np.ndarray, ...]:
        """
        Run inference using the ONNX session.
        
        Args:
            current_image: Current frame image (3, H, W) as numpy array
            points: Point coordinates (1, N, 2) - normalized to [0, 1] as numpy array
            labels: Point labels (1, N) - 1 for positive, 0 for negative as numpy array
            video_height: Video height (scalar)
            video_width: Video width (scalar)
            
        Returns:
            Tuple of output numpy arrays: (video_height, video_width, video_res_masks, 
                                    pred_masks, maskmem_features, maskmem_pos_enc, 
                                    obj_ptr, object_score_logits)
        """
        # Prepare inputs directly as numpy arrays for ONNX Runtime
        inputs = {
            "current_image": current_image.astype(np.float64),  # DOUBLE
            "points": points.astype(np.float32),  # FLOAT
            "labels": labels.astype(np.int64),  # INT64
            "video_height": np.array(video_height, dtype=np.float32),  # FLOAT
            "video_width": np.array(video_width, dtype=np.float32),  # FLOAT
        }
        
        # Run inference
        outputs = self.session.run(self.output_names, inputs)
        
        # Return outputs as numpy arrays (no conversion to tensors)
        return tuple(outputs)
    
    def __call__(
        self,
        current_image: np.ndarray,
        points: np.ndarray,
        labels: np.ndarray,
        video_height: float,
        video_width: float,
    ) -> Tuple[np.ndarray, ...]:
        """Make the session callable."""
        return self.run_inference(
            current_image, points, labels, video_height, video_width
        )


class SAM2PropagateONNXSession:
    """ONNX session wrapper for SAM2 propagate_in_video functionality."""
    
    def __init__(self, onnx_model_path: str, device: str = "cuda"):
        """
        Initialize the ONNX session.
        
        Args:
            onnx_model_path: Path to the ONNX model file
            device: Device to run inference on ("cuda" or "cpu")
        """
        self.onnx_model_path = onnx_model_path
        self.device = device
        
        # Set up ONNX Runtime providers
        if device == "cuda" and torch.cuda.is_available():
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        else:
            providers = ['CPUExecutionProvider']
            
        # Create ONNX Runtime session
        self.session = ort.InferenceSession(
            onnx_model_path,
            providers=providers
        )
        
        # Get input/output names
        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.output_names = [out.name for out in self.session.get_outputs()]
        
        print(f"ONNX propagation session loaded with providers: {self.session.get_providers()}")
        print(f"Input names: {self.input_names}")
        print(f"Output names: {self.output_names}")
    
    def run_inference(
        self,
        current_image: np.ndarray,
        prev_maskmem_features: np.ndarray,
        prev_maskmem_pos_enc: np.ndarray,
        prev_obj_ptr: np.ndarray,
        prev_object_score_logits: np.ndarray,
        video_height: float,
        video_width: float,
    ) -> Tuple[np.ndarray, ...]:
        """
        Run inference using the ONNX session.
        
        Args:
            current_image: Current frame image (3, H, W) as numpy array
            prev_maskmem_features: Previous memory features (1, C, H, W) as numpy array
            prev_maskmem_pos_enc: Previous memory pos enc (1, C, H, W) as numpy array
            prev_obj_ptr: Previous object pointer (1, C) as numpy array
            prev_object_score_logits: Previous object scores (1, 1) as numpy array
            video_height: Video height (scalar)
            video_width: Video width (scalar)
            
        Returns:
            Tuple of output numpy arrays: (video_height, video_width, video_res_masks)
        """
        # Prepare inputs directly as numpy arrays for ONNX Runtime
        inputs = {
            "current_image": current_image.astype(np.float64),  # DOUBLE
            "prev_maskmem_features": prev_maskmem_features.astype(np.float32),  # FLOAT
            "prev_maskmem_pos_enc": prev_maskmem_pos_enc.astype(np.float32),  # FLOAT
            "prev_obj_ptr": prev_obj_ptr.astype(np.float32),  # FLOAT
            "video_height": np.array(video_height, dtype=np.float32),  # FLOAT
            "video_width": np.array(video_width, dtype=np.float32),  # FLOAT
        }
        
        # Run inference
        outputs = self.session.run(self.output_names, inputs)
        
        # Return outputs as numpy arrays (no conversion to tensors)
        return tuple(outputs)
    
    def __call__(
        self,
        current_image: np.ndarray,
        prev_maskmem_features: np.ndarray,
        prev_maskmem_pos_enc: np.ndarray,
        prev_obj_ptr: np.ndarray,
        prev_object_score_logits: np.ndarray,
        video_height: float,
        video_width: float,
    ) -> Tuple[np.ndarray, ...]:
        """Make the session callable."""
        return self.run_inference(
            current_image, prev_maskmem_features, prev_maskmem_pos_enc,
            prev_obj_ptr, prev_object_score_logits, video_height, video_width
        )


class SAM2PropagateONNXWrapper:
    """Wrapper that integrates ONNX propagation session with SAM2TopLayerPredictor interface."""
    
    def __init__(self, onnx_model_path: str, device: str = "cuda"):
        """
        Initialize the wrapper.
        
        Args:
            onnx_model_path: Path to the ONNX model file
            device: Device to run inference on
        """
        self.onnx_session = SAM2PropagateONNXSession(onnx_model_path, device)
        self.device = device
    
    def propagate_in_video(
        self,
        inference_state: Dict[str, Any],
        start_frame_idx: Optional[int] = None,
        max_frame_num_to_track: Optional[int] = None,
        reverse: bool = False,
    ):
        """
        Propagate the input points across frames to track in the entire video using ONNX.
        
        Args:
            inference_state: The inference state containing all intermediate variables
            start_frame_idx: Starting frame index for propagation (optional)
            max_frame_num_to_track: Maximum number of frames to track (optional)
            reverse: Whether to track in reverse order (optional)
            
        Yields:
            tuple: (frame_idx, obj_ids, video_res_masks) for each frame
        """
        # Prepare inference state (similar to original implementation)
        self._propagate_in_video_preflight(inference_state)

        output_dict = inference_state["output_dict"]
        obj_ids = inference_state["obj_ids"]
        num_frames = inference_state["num_frames"]
        batch_size = len(inference_state["obj_ids"])
        
        if len(output_dict["cond_frame_outputs"]) == 0:
            raise RuntimeError("No points are provided; please add points first")

        # Run propagation for each frame
        for frame_idx in range(1, num_frames):
            # Get current frame image as numpy array
            current_image = inference_state["images"][frame_idx].squeeze(0).cpu().numpy()  # (3, H, W)
            
            # Get memory features from previous frame
            prev_frame_idx = frame_idx - 1
            prev_out = None
            
            # Try to get previous output from cond_frame_outputs first, then non_cond_frame_outputs
            for storage_key in ["cond_frame_outputs", "non_cond_frame_outputs"]:
                if prev_frame_idx in output_dict[storage_key]:
                    prev_out = output_dict[storage_key][prev_frame_idx]
                    break
            
            if prev_out is None:
                # No previous frame data, use zeros as numpy arrays
                prev_maskmem_features = np.zeros((1, 512, 64), dtype=np.float32)
                prev_maskmem_pos_enc = np.zeros((1, 512, 64), dtype=np.float32)
                prev_obj_ptr = np.zeros((1, 256), dtype=np.float32)
                prev_object_score_logits = np.zeros((1, 1), dtype=np.float32)
            else:
                prev_maskmem_features = prev_out["maskmem_features"].cpu().numpy()
                prev_maskmem_pos_enc = prev_out["maskmem_pos_enc"][0].cpu().numpy() if prev_out["maskmem_pos_enc"] else np.zeros((1, 512, 64), dtype=np.float32)
                prev_obj_ptr = prev_out["obj_ptr"].cpu().numpy()
                prev_object_score_logits = prev_out["object_score_logits"].cpu().numpy()
            
            # Prepare video metadata as scalars
            video_height = inference_state["video_height"]
            video_width = inference_state["video_width"]
            
            # Run ONNX inference
            outputs = self.onnx_session(
                current_image=current_image,
                prev_maskmem_features=prev_maskmem_features,
                prev_maskmem_pos_enc=prev_maskmem_pos_enc,
                prev_obj_ptr=prev_obj_ptr,
                prev_object_score_logits=prev_object_score_logits,
                video_height=video_height,
                video_width=video_width,
            )
            
            # Unpack outputs (simplified format) - now numpy arrays
            (video_height_out, video_width_out, video_res_masks, prev_obj_ptr_out) = outputs
            
            # Convert video_res_masks back to torch tensor for compatibility with existing code
            video_res_masks_tensor = torch.from_numpy(video_res_masks)
            
            yield frame_idx, obj_ids, video_res_masks_tensor
    
    def _propagate_in_video_preflight(self, inference_state: Dict[str, Any]):
        """Prepare inference_state and consolidate temporary outputs before tracking."""
        # Tracking has started and we don't allow adding new objects until session is reset.
        inference_state["tracking_has_started"] = True
        batch_size = len(inference_state["obj_ids"])

        # Consolidate per-object temporary outputs in "temp_output_dict_per_obj" and
        # add them into "output_dict".
        temp_output_dict_per_obj = inference_state["temp_output_dict_per_obj"]
        output_dict = inference_state["output_dict"]
        consolidated_frame_inds = inference_state["consolidated_frame_inds"]
        
        for is_cond in [False, True]:
            # Separately consolidate conditioning and non-conditioning temp outputs
            storage_key = "cond_frame_outputs" if is_cond else "non_cond_frame_outputs"
            # Find all the frames that contain temporary outputs for any objects
            temp_frame_inds = set()
            for obj_temp_output_dict in temp_output_dict_per_obj.values():
                temp_frame_inds.update(obj_temp_output_dict[storage_key].keys())
            consolidated_frame_inds[storage_key].update(temp_frame_inds)
            
            # For ONNX propagation, we'll skip the complex consolidation
            # and just clear temporary outputs
            for obj_temp_output_dict in temp_output_dict_per_obj.values():
                obj_temp_output_dict[storage_key].clear()

        # Edge case: if an output is added to "cond_frame_outputs", we remove any prior
        # output on the same frame in "non_cond_frame_outputs"
        for frame_idx in output_dict["cond_frame_outputs"]:
            output_dict["non_cond_frame_outputs"].pop(frame_idx, None)
        for obj_output_dict in inference_state["output_dict_per_obj"].values():
            for frame_idx in obj_output_dict["cond_frame_outputs"]:
                obj_output_dict["non_cond_frame_outputs"].pop(frame_idx, None)
        for frame_idx in consolidated_frame_inds["cond_frame_outputs"]:
            consolidated_frame_inds["non_cond_frame_outputs"].discard(frame_idx)
    
    def _add_output_per_object(self, inference_state: Dict[str, Any], frame_idx: int, consolidated_out: Dict[str, Any], storage_key: str):
        """
        Split a multi-object output into per-object output slices and add them into
        `output_dict_per_obj`. The resulting slices share the same tensor storage.
        """
        maskmem_features = consolidated_out["maskmem_features"]
        maskmem_pos_enc = consolidated_out["maskmem_pos_enc"]
        
        output_dict_per_obj = inference_state["output_dict_per_obj"]
        for obj_idx, obj_output_dict in output_dict_per_obj.items():
            obj_slice = slice(obj_idx, obj_idx + 1)
            obj_out = {
                "maskmem_features": None,
                "maskmem_pos_enc": None,
                "pred_masks": consolidated_out["pred_masks"][obj_slice],
                "obj_ptr": consolidated_out["obj_ptr"][obj_slice],
                "object_score_logits": consolidated_out["object_score_logits"][obj_slice],
            }
            if maskmem_features is not None:
                obj_out["maskmem_features"] = maskmem_features[obj_slice]
            if maskmem_pos_enc is not None:
                obj_out["maskmem_pos_enc"] = [x[obj_slice] for x in maskmem_pos_enc]
            obj_output_dict[storage_key][frame_idx] = obj_out


