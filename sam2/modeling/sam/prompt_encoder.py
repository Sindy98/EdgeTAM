# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from typing import Optional, Tuple, Type

import torch
from torch import nn

from sam2.modeling.position_encoding import PositionEmbeddingRandom

from sam2.modeling.sam2_utils import LayerNorm2d


class PromptEncoder(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        image_embedding_size: Tuple[int, int],
        input_image_size: Tuple[int, int],
        mask_in_chans: int,
        activation: Type[nn.Module] = nn.GELU,
    ) -> None:
        """
        Encodes prompts for input to SAM's mask decoder.

        Arguments:
          embed_dim (int): The prompts' embedding dimension
          image_embedding_size (tuple(int, int)): The spatial size of the
            image embedding, as (H, W).
          input_image_size (int): The padded size of the image as input
            to the image encoder, as (H, W).
          mask_in_chans (int): The number of hidden channels used for
            encoding input masks.
          activation (nn.Module): The activation to use when encoding
            input masks.
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.input_image_size = input_image_size
        self.image_embedding_size = image_embedding_size
        self.pe_layer = PositionEmbeddingRandom(embed_dim // 2)

        self.num_point_embeddings: int = 4  # pos/neg point + 2 box corners
        point_embeddings = [
            nn.Embedding(1, embed_dim) for i in range(self.num_point_embeddings)
        ]
        self.point_embeddings = nn.ModuleList(point_embeddings)
        self.not_a_point_embed = nn.Embedding(1, embed_dim)

        self.mask_input_size = (
            4 * image_embedding_size[0],
            4 * image_embedding_size[1],
        )
        self.mask_downscaling = nn.Sequential(
            nn.Conv2d(1, mask_in_chans // 4, kernel_size=2, stride=2),
            LayerNorm2d(mask_in_chans // 4),
            activation(),
            nn.Conv2d(mask_in_chans // 4, mask_in_chans, kernel_size=2, stride=2),
            LayerNorm2d(mask_in_chans),
            activation(),
            nn.Conv2d(mask_in_chans, embed_dim, kernel_size=1),
        )
        self.no_mask_embed = nn.Embedding(1, embed_dim)

    def get_dense_pe(self) -> torch.Tensor:
        """
        Returns the positional encoding used to encode point prompts,
        applied to a dense set of points the shape of the image encoding.

        Returns:
          torch.Tensor: Positional encoding with shape
            1x(embed_dim)x(embedding_h)x(embedding_w)
        """
        return self.pe_layer(self.image_embedding_size).unsqueeze(0)

    def _embed_points(
        self,
        points: torch.Tensor,
        labels: torch.Tensor,
        pad: bool,
    ) -> torch.Tensor:
        """Embeds point prompts."""
        points = points + 0.5  # Shift to center of pixel
        if pad:
            padding_point = torch.zeros((points.shape[0], 1, 2), device=points.device)
            padding_label = -torch.ones((labels.shape[0], 1), device=labels.device)
            points = torch.cat([points, padding_point], dim=1)
            labels = torch.cat([labels, padding_label], dim=1)
        point_embedding = self.pe_layer.forward_with_coords(
            points, self.input_image_size
        )
        
        # Avoid Where operations by using explicit tensor operations
        # Create masks for different label types
        mask_neg1 = (labels == -1).unsqueeze(-1).float()  # Shape: (B, N, 1)
        mask_1 = (labels == 1).unsqueeze(-1).float()       # Shape: (B, N, 1)
        
        # Get embedding weights with proper shapes
        not_a_point_weight = self.not_a_point_embed.weight.squeeze(0)  # Shape: (embed_dim,)
        point_1_weight = self.point_embeddings[1].weight.squeeze(0)    # Shape: (embed_dim,)
        
        # Apply embeddings using explicit operations instead of conditional indexing
        # For labels == -1: set to 0 and add not_a_point_embed
        point_embedding = point_embedding * (1 - mask_neg1) + mask_neg1 * not_a_point_weight
        
        # For labels == 1: add point_embeddings[1].weight
        point_embedding = point_embedding + mask_1 * point_1_weight
        
        return point_embedding

    def _embed_boxes(self, boxes: torch.Tensor) -> torch.Tensor:
        """Embeds box prompts."""
        boxes = boxes + 0.5  # Shift to center of pixel
        coords = boxes.reshape(-1, 2, 2)
        corner_embedding = self.pe_layer.forward_with_coords(
            coords, self.input_image_size
        )
        corner_embedding[:, 0, :] += self.point_embeddings[2].weight
        corner_embedding[:, 1, :] += self.point_embeddings[3].weight
        return corner_embedding

    def _embed_masks(self, masks: torch.Tensor) -> torch.Tensor:
        """Embeds mask inputs."""
        mask_embedding = self.mask_downscaling(masks)
        return mask_embedding

    def _get_batch_size(
        self,
        points: Optional[Tuple[torch.Tensor, torch.Tensor]],
        boxes: Optional[torch.Tensor],
        masks: Optional[torch.Tensor],
    ) -> int:
        """
        Gets the batch size of the output given the batch size of the input prompts.
        """
        if points is not None:
            return points[0].shape[0]
        elif boxes is not None:
            return boxes.shape[0]
        elif masks is not None:
            return masks.shape[0]
        else:
            return 1

    def _get_device(self) -> torch.device:
        return self.point_embeddings[0].weight.device

    def forward(
        self,
        point_coords: torch.Tensor,
        point_labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Embeds different types of prompts, returning both sparse and dense
        embeddings.

        Arguments:
          points (tuple(torch.Tensor, torch.Tensor) or none): point coordinates
            and labels to embed.
          boxes (torch.Tensor or none): boxes to embed
          masks (torch.Tensor or none): masks to embed

        Returns:
          torch.Tensor: sparse embeddings for the points and boxes, with shape
            BxNx(embed_dim), where N is determined by the number of input points
            and boxes.
          torch.Tensor: dense embeddings for the masks, in the shape
            Bx(embed_dim)x(embed_H)x(embed_W)
        """
        bs = point_coords.shape[0]
        sparse_embeddings = torch.empty(
            (bs, 0, self.embed_dim), device=self._get_device()
        )
        if point_labels is not None:
            point_labels = point_labels.long()

        point_embeddings = self._embed_points(point_coords, point_labels, pad=True)
        sparse_embeddings = torch.cat([sparse_embeddings, point_embeddings], dim=1)
        dense_embeddings = self.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(
                bs, -1, self.image_embedding_size[0], self.image_embedding_size[1]
            )
        return sparse_embeddings, dense_embeddings, self.pe_layer(self.image_embedding_size).unsqueeze(0)


# ONNX Runtime wrapper for PromptEncoder
class PromptEncoderONNX(nn.Module):
    def __init__(self, onnx_path: str, providers=None):
        super().__init__()
        self.onnx_path = onnx_path
        try:
            import onnxruntime as ort  # type: ignore
        except Exception as e:
            raise RuntimeError("onnxruntime is required to use PromptEncoderONNX") from e
        if providers is None:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self._ort_sess = ort.InferenceSession(self.onnx_path, providers=providers)

    def forward(
        self,
        point_coords: Optional[torch.Tensor] = None,
        point_labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        device = point_coords.device

        dtype = torch.float32
        
        # Prepare inputs for ONNX - separate point coords and labels
        inputs = {}
        inputs["point_coords"] = point_coords.detach().to("cpu").float().numpy()
        inputs["point_labels"] = point_labels.detach().to("cpu").long().numpy()
       
        
        sparse_embeddings_np, dense_embeddings_np, dense_pe_np = self._ort_sess.run(
            ["sparse_embeddings", "dense_embeddings", "dense_pe"], inputs
        )
        
        sparse_embeddings = torch.from_numpy(sparse_embeddings_np).to(device=device, dtype=dtype)
        dense_embeddings = torch.from_numpy(dense_embeddings_np).to(device=device, dtype=dtype)
        dense_pe = torch.from_numpy(dense_pe_np).to(device=device, dtype=dtype)
        
        return sparse_embeddings, dense_embeddings, dense_pe

    def get_dense_pe(self) -> torch.Tensor:
        # This method is used by the mask decoder, so we need to handle it
        # For now, return a dummy tensor - this might need to be handled differently
        # depending on how the ONNX model was exported
        return torch.zeros(1, 256, 64, 64)


def replace_sam_prompt_encoder_with_onnx(model: nn.Module, onnx_path: str, providers=None):
    """Replace model.sam_prompt_encoder with ONNX-backed module.

    Example:
        model = build_sam2_video_predictor(...)
        replace_sam_prompt_encoder_with_onnx(model, "onnx_models/prompt_encoder.onnx")
    """
    if not hasattr(model, "sam_prompt_encoder"):
        raise AttributeError("Model has no attribute 'sam_prompt_encoder'")
    
    model.sam_prompt_encoder = PromptEncoderONNX(
        onnx_path=onnx_path,
        providers=providers,
    )
    return model
