"""Boundary-aware losses for separating adjacent buildings."""

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_boundary_weight_map(label: np.ndarray, w_boundary: float = 10.0, sigma: float = 5.0) -> np.ndarray:
    """Compute a U-Net weight map that emphasizes gaps between buildings.

    Args:
        label: Binary building mask of shape (H, W).
        w_boundary: Maximum additional weight for boundary pixels.
        sigma: Distance scale for the Gaussian decay.

    Returns:
        A weight map of shape (H, W) with one weight per pixel.
    """
    binary = (label > 0).astype(np.uint8)
    
    # Identify individual buildings as connected components.
    num_labels, labels_map = cv2.connectedComponents(binary)
    
    if num_labels <= 2:
        # With at most one building, there are no gaps to emphasize.
        return np.ones_like(label, dtype=np.float32)
    
    # Compute each pixel's distance to every building.
    # The weighting function uses the sum of the two shortest distances.
    H, W = label.shape
    
    # Build a distance map for each building.
    distance_maps = []
    for i in range(1, num_labels):
        # Isolate the current building.
        building = (labels_map == i).astype(np.uint8)
        # Measure the distance from each exterior pixel to this building.
        # Invert the mask so the distance transform treats building pixels as zeros.
        inv_building = 1 - building
        dist = cv2.distanceTransform(inv_building, cv2.DIST_L2, 5)
        distance_maps.append(dist)
    
    if len(distance_maps) < 2:
        return np.ones_like(label, dtype=np.float32)
    
    # Stack the distance maps along the building axis.
    distance_stack = np.stack(distance_maps, axis=0)  # (N, H, W)
    
    # Sort distances at each pixel to find the nearest two buildings.
    sorted_dist = np.sort(distance_stack, axis=0)
    d1 = sorted_dist[0]  # Distance to the nearest building
    d2 = sorted_dist[1]  # Distance to the second-nearest building
    
    # Compute the U-Net boundary weights.
    # Weights peak in narrow gaps where d1 + d2 is small.
    weight_map = w_boundary * np.exp(-((d1 + d2) ** 2) / (2 * sigma ** 2))
    
    # Add the boundary term to a base weight of 1.
    weight_map = 1.0 + weight_map
    
    # Keep the extra weight only on background pixels between buildings.
    weight_map[binary > 0] = 1.0
    
    return weight_map.astype(np.float32)


def compute_boundary_weight_map_simple(label: np.ndarray, w_boundary: float = 5.0, dilate_size: int = 5) -> np.ndarray:
    """Approximate boundary weights with fast morphological operations.

    Assign a higher weight to the band around each building boundary.

    Args:
        label: Binary building mask of shape (H, W).
        w_boundary: Weight assigned to pixels in the boundary band.
        dilate_size: Width and height of the elliptical kernel in pixels.

    Returns:
        A weight map of shape (H, W).
    """
    binary = (label > 0).astype(np.uint8)
    
    # Dilate and erode the mask to locate building boundaries.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_size, dilate_size))
    dilated = cv2.dilate(binary, kernel, iterations=1)
    eroded = cv2.erode(binary, kernel, iterations=1)
    
    # Subtract the eroded mask from the dilated mask to isolate the boundary band.
    boundary_region = dilated - eroded
    
    # Assign weights to the boundary band and leave other pixels at 1.
    weight_map = np.ones_like(label, dtype=np.float32)
    weight_map[boundary_region > 0] = w_boundary
    
    return weight_map


class WeightedCrossEntropyLoss(nn.Module):
    """Cross-entropy loss with per-pixel boundary weights."""
    def __init__(self, w_boundary: float = 5.0, use_simple: bool = True, ignore_index: int = 255):
        super().__init__()
        self.w_boundary = w_boundary
        self.use_simple = use_simple
        self.ignore_index = ignore_index
    
    def forward(self, pred, target):
        """Compute the boundary-weighted cross-entropy loss.

        Args:
            pred: Predicted logits of shape (B, C, H, W).
            target: Ground-truth labels of shape (B, H, W).
        """
        # Build one weight map per sample in the batch.
        target_np = target.cpu().numpy()
        weight_maps = []
        
        for i in range(target_np.shape[0]):
            label = target_np[i]
            # Treat ignored pixels as background when computing weights.
            valid_label = label.copy()
            valid_label[valid_label == self.ignore_index] = 0
            
            if self.use_simple:
                w = compute_boundary_weight_map_simple(valid_label, self.w_boundary)
            else:
                w = compute_boundary_weight_map(valid_label, self.w_boundary)
            
            weight_maps.append(w)
        
        weight_map = torch.from_numpy(np.stack(weight_maps)).to(pred.device)
        
        # Compute cross-entropy separately for each pixel.
        loss = F.cross_entropy(pred, target, ignore_index=self.ignore_index, reduction='none')
        
        # Apply the spatial weights.
        loss = loss * weight_map
        
        # Average the weighted loss over valid pixels only.
        valid_mask = (target != self.ignore_index).float()
        loss = (loss * valid_mask).sum() / (valid_mask.sum() + 1e-7)
        
        return loss


class DiceLoss(nn.Module):
    """Dice loss for segmentation with imbalanced classes."""
    def __init__(self, smooth: float = 1.0, ignore_index: int = 255):
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index
    
    def forward(self, pred, target):
        """Compute one minus the mean Dice score across classes.

        Args:
            pred: Predicted logits of shape (B, C, H, W).
            target: Ground-truth labels of shape (B, H, W).
        """
        pred_softmax = F.softmax(pred, dim=1)
        
        # Mask out ignored pixels.
        valid_mask = (target != self.ignore_index).float().unsqueeze(1)
        
        # Replace ignored labels with zero before one-hot encoding.
        target_valid = target.clone()
        target_valid[target_valid == self.ignore_index] = 0
        
        # Encode class labels as one-hot vectors.
        num_classes = pred.shape[1]
        target_one_hot = F.one_hot(target_valid, num_classes=num_classes).permute(0, 3, 1, 2).float()
        
        # Apply the same validity mask to predictions and targets.
        pred_softmax = pred_softmax * valid_mask
        target_one_hot = target_one_hot * valid_mask
        
        # Compute the Dice score for each class.
        dims = (0, 2, 3)
        intersection = (pred_softmax * target_one_hot).sum(dims)
        cardinality = pred_softmax.sum(dims) + target_one_hot.sum(dims)
        
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        
        return 1.0 - dice.mean()


class BoundaryAwareLoss(nn.Module):
    """Combine boundary-weighted cross-entropy, Lovasz, and Dice losses.

    The boundary term encourages the model to separate adjacent buildings.
    """
    def __init__(
        self,
        w_boundary: float = 5.0,
        ce_weight: float = 1.0,
        lovasz_weight: float = 0.5,
        dice_weight: float = 0.5,
        use_simple_weight: bool = True,
        ignore_index: int = 255,
    ):
        super().__init__()
        self.weighted_ce = WeightedCrossEntropyLoss(
            w_boundary=w_boundary,
            use_simple=use_simple_weight,
            ignore_index=ignore_index,
        )
        self.dice = DiceLoss(ignore_index=ignore_index)
        self.ce_weight = ce_weight
        self.lovasz_weight = lovasz_weight
        self.dice_weight = dice_weight
        self.ignore_index = ignore_index
    
    def forward(self, pred, target):
        import changedetection.utils_func.lovasz_loss as L
        
        ce_loss = self.weighted_ce(pred, target)
        lovasz_loss = L.lovasz_softmax(F.softmax(pred, dim=1), target, ignore=self.ignore_index)
        dice_loss = self.dice(pred, target)
        
        total = (
            self.ce_weight * ce_loss
            + self.lovasz_weight * lovasz_loss
            + self.dice_weight * dice_loss
        )
        
        return total, {
            "ce": ce_loss.item(),
            "lovasz": lovasz_loss.item(),
            "dice": dice_loss.item(),
        }
