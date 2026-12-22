"""DTRNet-V2: disaster type recognition with DINOv3 and cross-attention.

The same frozen DINOv3 backbone processes both images. Each pass produces
a spatial grid of patch features and a global CLS token. The model fuses
the two grids and uses the CLS tokens to give the queries scene context.

Architecture with the default image size and a ViT-L/16 backbone
(batch dimension omitted):

    Pre-event image T1                 Post-event image T2
       (3, 1024, 1024)                    (3, 1024, 1024)
              |                                  |
        Frozen DINOv3  <--- shared weights ---> Frozen DINOv3
              |                                  |
       Patches F1, CLS1                   Patches F2, CLS2
              |                                  |
              +----------------+-----------------+
                               |
    1. Feature fusion and projection
       Concatenate F1, F2, and abs(F1 - F2) along the channel axis.
       A 1 x 1 convolution projects 3C channels to D channels.
                               |
    2. Spatial sequence and positional embeddings
       Flatten the h x w patch grid into N = h * w tokens.
       Add learned positional embeddings to the (N, D) sequence.
                               |
    3. Cross-attention with disaster queries
       Queries: M learned vectors plus the projected CLS1 and CLS2 context.
       Keys and values: the fused patch sequence.
       Outputs: M query vectors and attention weights for spatial heatmaps.
                               |
    4. MLP classification head
       Average the M query vectors, then apply a linear layer, layer
       normalization, GELU, dropout, and a final linear layer.
                               |
                     Logits for 10 classes

The optional attention maps show which patches each query attends to.
"""

import logging
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

LOGGER = logging.getLogger(__name__)


# ==================== Stage 0: Frozen DINOv3 backbone ====================

class DINOv3Backbone(nn.Module):
    """Extract patch features and global CLS tokens with a frozen DINOv3 model.

    Load the model locally with Hugging Face Transformers and keep all of its
    parameters frozen.

    Args:
        model_path: Directory containing DINOv3 weights in Hugging Face format.
    """

    def __init__(self, model_path: str):
        super().__init__()

        LOGGER.info(f"  加载 DINOv3 模型: {model_path}")
        self.model = AutoModel.from_pretrained(model_path, local_files_only=True)

        self.config = self.model.config
        self.hidden_size = self.config.hidden_size          # e.g. 1024 for ViT-L
        self.patch_size = self.config.patch_size             # e.g. 16
        self.num_register = getattr(self.config, "num_register_tokens", 0)

        # Freeze all backbone parameters.
        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()

        LOGGER.info(f"  DINOv3 加载完成: hidden_size={self.hidden_size}, "
              f"patch_size={self.patch_size}, "
              f"register_tokens={self.num_register}")

    def train(self, mode=True):
        """Keep the DINOv3 model in evaluation mode even when training the classifier."""
        super().train(mode)
        self.model.eval()
        return self

    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor):
        """Extract spatial and global features from a batch of images.

        Args:
            pixel_values: Normalized images of shape (B, 3, H_img, W_img).

        Returns:
            A pair of tensors:
                patch_features: Spatial feature grid of shape (B, h, w, C).
                cls_token: Global image features of shape (B, C).
        """
        B, _, H_img, W_img = pixel_values.shape
        h = H_img // self.patch_size
        w = W_img // self.patch_size

        outputs = self.model(pixel_values=pixel_values)
        last_hidden = outputs.last_hidden_state   # (B, 1 + reg + N, C)

        # The CLS token is at position 0.
        cls_token = last_hidden[:, 0, :]           # (B, C)

        # Skip the CLS and register tokens to isolate the patch tokens.
        skip = 1 + self.num_register
        patch_tokens = last_hidden[:, skip:, :]    # (B, N, C)

        # Restore the spatial patch grid.
        patch_features = patch_tokens.reshape(B, h, w, self.hidden_size)

        return patch_features, cls_token


# ==================== Stage 1: Feature fusion and projection ====================

class FeatureFusionProjection(nn.Module):
    """Fuse pre-event and post-event patch features and project them to D channels.

    Concatenating the two feature maps with their absolute difference yields
    3C channels. A 1 x 1 convolution projects these to D channels, followed by
    batch normalization and GELU.

    Args:
        in_channels: DINOv3 feature dimension C, such as 1024.
        out_channels: Projected feature dimension D, such as 256.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Conv2d(in_channels * 3, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, feat_t1: torch.Tensor, feat_t2: torch.Tensor) -> torch.Tensor:
        """Fuse the two spatial feature grids.

        Args:
            feat_t1: Pre-event features of shape (B, H, W, C).
            feat_t2: Post-event features of shape (B, H, W, C).

        Returns:
            A fused feature map of shape (B, D, H, W).
        """
        # (B, H, W, C) → (B, C, H, W) for Conv2d
        t1 = feat_t1.permute(0, 3, 1, 2)
        t2 = feat_t2.permute(0, 3, 1, 2)
        diff = torch.abs(t1 - t2)

        concat = torch.cat([t1, t2, diff], dim=1)  # (B, 3C, H, W)
        fused = self.projection(concat)             # (B, D, H, W)

        return fused


# ==================== Stage 3: Cross-attention with disaster queries ====================

class DisasterQueryCrossAttention(nn.Module):
    """Use disaster queries to attend to the fused patch sequence.

    Add the projected pair of CLS tokens to each learned query. The fused
    patch tokens, including positional embeddings, serve as keys and values.
    Reshape the final attention weights to the patch grid to obtain a spatial
    heatmap for each query.

    Args:
        d_model: Attention feature dimension D.
        num_heads: Number of attention heads.
        num_queries: Number of learned disaster queries M.
        dino_hidden_size: DINOv3 feature dimension C for each CLS token.
        num_layers: Number of stacked cross-attention layers.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        d_model: int = 256,
        num_heads: int = 8,
        num_queries: int = 4,
        dino_hidden_size: int = 1024,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_queries = num_queries
        self.num_layers = num_layers

        # Learned disaster queries of shape (M, D)
        self.disaster_queries = nn.Parameter(
            torch.randn(num_queries, d_model) * 0.02
        )

        # Project the concatenated pre-event and post-event CLS tokens into query space.
        # This gives each query global context about the scene.
        self.cls_projection = nn.Sequential(
            nn.Linear(dino_hidden_size * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # Stack cross-attention and feed-forward layers.
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(nn.ModuleDict({
                'cross_attn': nn.MultiheadAttention(
                    embed_dim=d_model,
                    num_heads=num_heads,
                    dropout=dropout,
                    batch_first=True,
                ),
                'norm1': nn.LayerNorm(d_model),
                'ffn': nn.Sequential(
                    nn.Linear(d_model, d_model * 4),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_model * 4, d_model),
                    nn.Dropout(dropout),
                ),
                'norm2': nn.LayerNorm(d_model),
            }))

    def forward(
        self,
        kv_sequence: torch.Tensor,
        cls_t1: torch.Tensor,
        cls_t2: torch.Tensor,
    ):
        """Update disaster queries using spatial features from both images.

        Args:
            kv_sequence: Fused patch tokens with positional embeddings, shape (B, N, D).
            cls_t1: Pre-event CLS tokens of shape (B, C_dino).
            cls_t2: Post-event CLS tokens of shape (B, C_dino).

        Returns:
            A pair of tensors:
                output: Updated query features of shape (B, M, D).
                attn_weights: Final attention weights of shape (B, M, N), which
                    can be reshaped into one spatial heatmap per query.
        """
        B = kv_sequence.size(0)

        # Initialize the queries with context from both CLS tokens.
        cls_combined = torch.cat([cls_t1, cls_t2], dim=-1)   # (B, 2 * C_dino)
        cls_context = self.cls_projection(cls_combined)       # (B, D)
        cls_context = cls_context.unsqueeze(1)                # (B, 1, D)

        # Broadcast the projected context across all M learned queries.
        queries = self.disaster_queries.unsqueeze(0).expand(B, -1, -1)  # (B, M, D)
        queries = queries + cls_context   # (B, M, D) + (B, 1, D) → (B, M, D)

        # Apply each cross-attention layer in sequence.
        attn_weights = None
        for layer in self.layers:
            # Cross-Attention
            attn_output, attn_weights = layer['cross_attn'](
                query=queries,
                key=kv_sequence,
                value=kv_sequence,
                need_weights=True,
                average_attn_weights=True,   # Average weights across attention heads.
            )
            # Add the residual connection and apply layer normalization.
            queries = layer['norm1'](queries + attn_output)
            # Apply the feed-forward network, residual connection, and layer normalization.
            queries = layer['norm2'](queries + layer['ffn'](queries))

        return queries, attn_weights   # Return attention weights from the final layer.


# ==================== Stage 4: MLP classification head ====================

class MLPHead(nn.Module):
    """Pool the updated disaster queries and predict class logits with an MLP.

    Args:
        d_model: Feature dimension D.
        num_queries: Number of disaster queries M.
        num_classes: Number of disaster classes.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        d_model: int,
        num_queries: int,
        num_classes: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        # The head receives one mean-pooled vector per image pair.
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Classify a batch of disaster query features.

        Args:
            x: Updated query tokens of shape (B, M, D).

        Returns:
            Class logits of shape (B, num_classes).
        """
        # Average the M query vectors.
        x = x.mean(dim=1)   # (B, D)
        return self.head(x)


# ==================== Complete model ====================

class DTRNetV2(nn.Module):
    """Classify disaster types in paired images with DINOv3 and cross-attention.

    After feature extraction, the model runs four stages:
        1. Fuse and project the pre-event and post-event patch features.
        2. Flatten the grid and add learned positional embeddings.
        3. Update the disaster queries with cross-attention.
        4. Pool the queries and predict class logits with an MLP.

    Args:
        dino_model_path: Directory containing local DINOv3 weights in Hugging Face format.
        num_classes: Number of disaster classes (default: 10).
        image_size: Side length of the square input images in pixels (default: 1024).
        d_model: Attention feature dimension (default: 256).
        num_heads: Number of attention heads (default: 8).
        num_queries: Number of learned disaster queries (default: 4).
        num_attn_layers: Number of cross-attention layers (default: 2).
        dropout: Dropout probability (default: 0.1).
    """

    def __init__(
        self,
        dino_model_path: str,
        num_classes: int = 10,
        image_size: int = 1024,
        d_model: int = 256,
        num_heads: int = 8,
        num_queries: int = 4,
        num_attn_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        # ========== Stage 0: Frozen DINOv3 backbone ==========
        self.backbone = DINOv3Backbone(dino_model_path)
        dino_dim = self.backbone.hidden_size     # C (e.g. 1024)
        patch_size = self.backbone.patch_size     # e.g. 16

        # Compute the patch grid dimensions.
        self.h_patches = image_size // patch_size  # e.g. 64
        self.w_patches = image_size // patch_size  # e.g. 64
        num_patches = self.h_patches * self.w_patches  # e.g. 4096

        # ========== Stage 1: Feature fusion and projection ==========
        self.fusion = FeatureFusionProjection(dino_dim, d_model)

        # ========== Stage 2: Learned positional embeddings for the patch grid ==========
        self.pos_embed = nn.Parameter(
            torch.randn(1, num_patches, d_model) * 0.02
        )

        # ========== Stage 3: Cross-attention with disaster queries ==========
        self.cross_attn = DisasterQueryCrossAttention(
            d_model=d_model,
            num_heads=num_heads,
            num_queries=num_queries,
            dino_hidden_size=dino_dim,
            num_layers=num_attn_layers,
            dropout=dropout,
        )

        # ========== Stage 4: MLP classification head ==========
        self.mlp_head = MLPHead(d_model, num_queries, num_classes, dropout)

        # Store the model hyperparameters.
        self.d_model = d_model
        self.num_queries = num_queries
        self.num_classes = num_classes

        # Initialize the trainable parameters.
        self._init_weights()

    def _init_weights(self):
        """Initialize trainable layers while preserving the frozen DINOv3 weights."""
        for name, module in self.named_modules():
            if 'backbone' in name:
                continue   # Skip the frozen backbone.
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(module, (nn.LayerNorm, nn.BatchNorm2d)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(
        self,
        pre_image: torch.Tensor,
        post_image: torch.Tensor,
        return_attn_map: bool = False,
    ):
        """Predict disaster types for a batch of image pairs.

        Args:
            pre_image: Normalized pre-event images of shape (B, 3, H, W).
            post_image: Normalized post-event images of shape (B, 3, H, W).
            return_attn_map: Whether to return spatial attention heatmaps.

        Returns:
            Class logits of shape (B, num_classes). If return_attn_map is True,
            return a pair of logits and attention maps. The attention maps have
            shape (B, num_queries, h, w), where h and w are the patch grid dimensions.
        """
        # ---- Stage 0: Extract frozen DINOv3 features without gradients. ----
        feat_t1, cls_t1 = self.backbone(pre_image)    # (B, h, w, C), (B, C)
        feat_t2, cls_t2 = self.backbone(post_image)   # (B, h, w, C), (B, C)

        # ---- Stage 1: Fuse and project the feature maps. ----
        fused = self.fusion(feat_t1, feat_t2)          # (B, D, h, w)

        # ---- Stage 2: Flatten the grid and add positional embeddings. ----
        B, D, h, w = fused.shape
        tokens = fused.flatten(2).permute(0, 2, 1)    # (B, N, D)  N = h * w
        tokens = tokens + self.pos_embed               # (B, N, D) + (1, N, D)

        # ---- Stage 3: Update the disaster queries with cross-attention. ----
        output, attn_weights = self.cross_attn(tokens, cls_t1, cls_t2)
        # output:       (B, M, D)
        # attn_weights: final-layer attention weights of shape (B, M, N).

        # ---- Stage 4: Predict class logits with the MLP. ----
        logits = self.mlp_head(output)   # (B, num_classes)

        if return_attn_map:
            # Reshape the attention weights into spatial heatmaps.
            attn_map = attn_weights.reshape(B, self.num_queries, h, w)
            return logits, attn_map

        return logits


# ==================== Model factory ====================

def build_dtrnet_v2(
    dino_model_path: str,
    num_classes: int = 10,
    image_size: int = 1024,
    d_model: int = 256,
    num_heads: int = 8,
    num_queries: int = 4,
    num_attn_layers: int = 2,
    dropout: float = 0.1,
) -> DTRNetV2:
    """Build a DTRNet-V2 disaster type classifier.

    Args:
        dino_model_path: Directory containing local DINOv3 weights in Hugging Face format.
        num_classes: Number of disaster classes (default: 10).
        image_size: Side length of the square input images in pixels (default: 1024).
        d_model: Attention feature dimension (default: 256).
        num_heads: Number of attention heads (default: 8).
        num_queries: Number of learned disaster queries (default: 4).
        num_attn_layers: Number of cross-attention layers (default: 2).
        dropout: Dropout probability (default: 0.1).

    Returns:
        A configured DTRNetV2 instance.
    """
    model = DTRNetV2(
        dino_model_path=dino_model_path,
        num_classes=num_classes,
        image_size=image_size,
        d_model=d_model,
        num_heads=num_heads,
        num_queries=num_queries,
        num_attn_layers=num_attn_layers,
        dropout=dropout,
    )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    LOGGER.info(
        "DTRNetV2 parameters: total=%s trainable=%s image_size=%s classes=%s",
        total_params, trainable_params, image_size, num_classes,
    )

    return model
