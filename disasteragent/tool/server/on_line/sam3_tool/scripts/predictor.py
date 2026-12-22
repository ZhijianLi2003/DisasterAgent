"""Single-image concept segmentation, adapted from SAM3_Building.py."""
import gc
import logging
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from sam3_tool import Settings, CACHE_ROOT, DEFAULT_CONCEPTS, configure_runtime, InvalidImageError, InferenceOOMError
configure_runtime()

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model.box_ops import box_xyxy_to_xywh
from sam3.train.masks_ops import rle_encode

LOGGER = logging.getLogger(__name__)
NMS_IOU_THRESHOLD = 0.6
COVERAGE_IOA_THRESHOLD = 0.7

CONCEPT_COLORS = {
    "forest or vegetation": (125, 0, 0),    # Dark red
    "water body": (0, 0, 255),              # Blue
    "farmland": (255, 255, 0),              # Yellow
    "bridge": (255, 128, 0),                # Orange
    "open-space ground": (192, 192, 192),   # Silver
    "stadiums": (255, 0, 255),              # Magenta
    "port facilities": (0, 255, 255),       # Cyan
    "storage tank": (128, 0, 128),          # Purple
    "airport": (255, 192, 203),             # Pink
    "building": (0, 255, 0),                # Green
    "road": (128, 128, 128),                # Gray
}

class SAM3Predictor:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.lock = threading.Lock()
        self.ready = False
        for path in (settings.checkpoint, settings.bpe_path):
            if not Path(path).is_file():
                raise FileNotFoundError(f"Required model file not found: {path}")
        device = settings.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = str(torch.device(device))
        if torch.device(self.device).type not in {"cuda", "cpu"}:
            raise ValueError("device must be auto, cpu, cuda, or cuda:N")
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        self.model = build_sam3_image_model(
            bpe_path=settings.bpe_path, checkpoint_path=settings.checkpoint,
            device="cpu", eval_mode=True, load_from_HF=False,
        ).to(self.device)
        self.processor = Sam3Processor(self.model, device=self.device,
                                      confidence_threshold=settings.global_threshold)
        self.ready = True

    @staticmethod
    def _to_numpy(x):
        if torch.is_tensor(x):
            if x.dtype == torch.bfloat16:
                x = x.float()
            return x.cpu().numpy()
        return np.array(x)

    def _compute_intersection(self, box1, box2):
        inter_x_min = max(box1[0], box2[0])
        inter_y_min = max(box1[1], box2[1])
        inter_x_max = min(box1[2], box2[2])
        inter_y_max = min(box1[3], box2[3])
        if inter_x_max <= inter_x_min or inter_y_max <= inter_y_min:
            return 0.0
        return (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)

    @staticmethod
    def _box_area(box):
        return (box[2] - box[0]) * (box[3] - box[1])

    def _compute_iou(self, box1, box2):
        inter = self._compute_intersection(box1, box2)
        union = self._box_area(box1) + self._box_area(box2) - inter
        return inter / union if union > 0 else 0.0

    def _compute_ioa(self, box_query, box_ref):
        inter = self._compute_intersection(box_query, box_ref)
        area_query = self._box_area(box_query)
        return inter / area_query if area_query > 0 else 0.0

    def _nms(self, masks, boxes, scores, iou_threshold=0.5):
        if len(boxes) == 0:
            return masks, boxes, scores

        masks_np = self._to_numpy(masks)
        boxes_np = self._to_numpy(boxes)
        scores_np = self._to_numpy(scores)

        order = np.argsort(scores_np)[::-1]
        keep = []

        while len(order) > 0:
            i = order[0]
            keep.append(i)
            if len(order) == 1:
                break
            ious = np.array([self._compute_iou(boxes_np[i], boxes_np[j]) for j in order[1:]])
            order = order[1:][ious < iou_threshold]

        keep = np.array(keep)
        return masks_np[keep], boxes_np[keep], scores_np[keep]

    def _detect_multiscale(self, image: Image.Image, concept: str, confidence_threshold=None):
        """Detect a concept in the full image and, for large images, in four tiles."""
        orig_img_w, orig_img_h = image.size
        use_multiscale = (orig_img_w >= 768 or orig_img_h >= 768) and min(orig_img_w, orig_img_h) >= 2
        original_threshold = self.processor.confidence_threshold

        try:
            # Run detection on the full image.
            self.processor.confidence_threshold = self.settings.global_threshold if confidence_threshold is None else confidence_threshold
            state = self.processor.set_image(image)
            output = self.processor.set_text_prompt(state=state, prompt=concept)

            if len(output["boxes"]) > 0:
                global_masks = self._to_numpy(output["masks"].squeeze(1))
                global_boxes = self._to_numpy(output["boxes"])
                global_scores = self._to_numpy(output["scores"])
            else:
                global_masks = np.empty((0, orig_img_h, orig_img_w))
                global_boxes = np.empty((0, 4))
                global_scores = np.empty((0,))

            if not use_multiscale:
                if len(global_boxes) == 0:
                    return None, None, None
                return global_masks, global_boxes, global_scores

            # Run detection on each tile of a 2 x 2 grid.
            self.processor.confidence_threshold = self.settings.block_threshold if confidence_threshold is None else confidence_threshold
            half_w, half_h = orig_img_w // 2, orig_img_h // 2
            quadrants = [
                (0, 0, half_w, half_h),
                (half_w, 0, orig_img_w, half_h),
                (0, half_h, half_w, orig_img_h),
                (half_w, half_h, orig_img_w, orig_img_h),
            ]

            tile_masks_list, tile_boxes_list, tile_scores_list = [], [], []

            for x1, y1, x2, y2 in quadrants:
                tile = image.crop((x1, y1, x2, y2))
                tile_w, tile_h = tile.size

                tile_state = self.processor.set_image(tile)
                tile_output = self.processor.set_text_prompt(state=tile_state, prompt=concept)

                if len(tile_output["boxes"]) == 0:
                    continue

                t_masks = tile_output["masks"].squeeze(1)
                mask_h, mask_w = t_masks.shape[1], t_masks.shape[2]

                need_resize = mask_h != tile_h or mask_w != tile_w
                if need_resize:
                    t_masks = (
                        torch.nn.functional.interpolate(
                            t_masks.unsqueeze(1).float(),
                            size=(tile_h, tile_w),
                            mode="bilinear",
                            align_corners=False,
                        ).squeeze(1)
                        > 0.5
                    )

                full_masks = torch.zeros(
                    (t_masks.shape[0], orig_img_h, orig_img_w),
                    dtype=t_masks.dtype,
                    device=t_masks.device,
                )
                full_masks[:, y1:y2, x1:x2] = t_masks

                t_boxes = tile_output["boxes"].clone().float()
                if need_resize:
                    t_boxes[:, [0, 2]] *= tile_w / mask_w
                    t_boxes[:, [1, 3]] *= tile_h / mask_h
                t_boxes[:, [0, 2]] += x1
                t_boxes[:, [1, 3]] += y1

                tile_masks_list.append(self._to_numpy(full_masks))
                tile_boxes_list.append(self._to_numpy(t_boxes))
                tile_scores_list.append(self._to_numpy(tile_output["scores"]))

            # Merge tile detections with the full-image results.
            if len(tile_boxes_list) == 0:
                if len(global_boxes) == 0:
                    return None, None, None
                return global_masks, global_boxes, global_scores

            all_tile_masks = np.concatenate(tile_masks_list, axis=0)
            all_tile_boxes = np.concatenate(tile_boxes_list, axis=0)
            all_tile_scores = np.concatenate(tile_scores_list, axis=0)

            all_tile_masks, all_tile_boxes, all_tile_scores = self._nms(
                all_tile_masks, all_tile_boxes, all_tile_scores, iou_threshold=NMS_IOU_THRESHOLD
            )

            if len(global_boxes) > 0 and len(all_tile_boxes) > 0:
                keep_indices = []
                for i in range(len(all_tile_boxes)):
                    max_ioa = max(
                        self._compute_ioa(all_tile_boxes[i], global_boxes[j])
                        for j in range(len(global_boxes))
                    )
                    if max_ioa < COVERAGE_IOA_THRESHOLD:
                        keep_indices.append(i)

                if len(keep_indices) > 0:
                    keep = np.array(keep_indices)
                    all_tile_masks = all_tile_masks[keep]
                    all_tile_boxes = all_tile_boxes[keep]
                    all_tile_scores = all_tile_scores[keep]
                else:
                    return global_masks, global_boxes, global_scores

            final_masks = np.concatenate([global_masks, all_tile_masks], axis=0)
            final_boxes = np.concatenate([global_boxes, all_tile_boxes], axis=0)
            final_scores = np.concatenate([global_scores, all_tile_scores], axis=0)

            return final_masks, final_boxes, final_scores

        finally:
            self.processor.confidence_threshold = original_threshold

    @torch.no_grad()
    def segment_image(
        self,
        image: Image.Image,
        concepts: List[str],
        confidence_threshold: Optional[float] = None,
        min_mask_area: int = 0,
    ) -> Dict[str, Any]:
        """Segment each requested concept and return instance data and combined masks."""
        orig_img_w, orig_img_h = image.size


        results = {}
        concept_masks = {}

        for concept in concepts:
            nms_masks, nms_boxes, nms_scores = self._detect_multiscale(image, concept, confidence_threshold)

            if nms_masks is None:
                results[concept] = {"num_masks": 0, "masks": []}
                continue

            # Discard masks smaller than the minimum area.
            if min_mask_area > 0:
                areas = np.array([m.sum() for m in nms_masks])
                keep = areas >= min_mask_area
                if keep.sum() == 0:
                    results[concept] = {"num_masks": 0, "masks": []}
                    continue
                nms_masks = nms_masks[keep]
                nms_boxes = nms_boxes[keep]
                nms_scores = nms_scores[keep]

            num_detections = len(nms_boxes)

            # Encode the masks using run-length encoding (RLE).
            pred_masks_rle = rle_encode(torch.from_numpy(nms_masks).bool())
            pred_boxes_xywh = box_xyxy_to_xywh(torch.from_numpy(nms_boxes)).tolist()

            mask_list = []
            for idx in range(num_detections):
                rle_obj = pred_masks_rle[idx]
                # An RLE dictionary contains the mask size and encoded counts.
                if isinstance(rle_obj, dict):
                    counts = rle_obj.get("counts", "")
                    if isinstance(counts, bytes):
                        counts = counts.decode("utf-8")
                else:
                    counts = str(rle_obj)

                # Convert NumPy values to Python floats for JSON serialization.
                box = [float(x) for x in pred_boxes_xywh[idx]]
                score = round(float(nms_scores[idx]), 4)

                mask_list.append(
                    {
                        "box": box,
                        "score": score,
                        "mask": counts,
                    }
                )

            results[concept] = {"num_masks": num_detections, "masks": mask_list}

            # Keep the union of the instance masks for visualization.
            merged_mask = np.any(nms_masks, axis=0)
            concept_masks[concept] = merged_mask

        return {"results": results, "concept_masks": concept_masks, "image_size": [orig_img_h, orig_img_w]}

    def health(self):
        return {"status": "ready" if self.ready else "not_ready", "model": "SAM3", "task": "concept_segmentation",
                "model_loaded": self.ready, "device": self.device}

    def predict(self, image_path, concepts=None, image_type=None,
                confidence_threshold=None, min_mask_area=None, save_visualization=True):
        path = Path(image_path).expanduser()
        if not path.is_absolute():
            raise InvalidImageError("image_path must be an absolute server path")
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")
        concepts = list(DEFAULT_CONCEPTS if concepts is None else concepts)
        if not concepts or any(not isinstance(c, str) or not c.strip() for c in concepts):
            raise ValueError("concepts must contain nonempty strings")
        concepts = list(dict.fromkeys(c.strip() for c in concepts))
        if confidence_threshold is not None and not 0 <= confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be between 0 and 1")
        area = self.settings.min_mask_area if min_mask_area is None else min_mask_area
        if not isinstance(area, int) or area < 0:
            raise ValueError("min_mask_area must be a nonnegative integer")
        with self.lock:
            if not self.ready:
                raise RuntimeError("Model is not ready")
            started = time.perf_counter()
            try:
                with Image.open(path) as original:
                    image = original.convert("RGB")
            except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
                raise InvalidImageError(f"Unable to read image: {path.name}") from exc
            result = None
            try:
                result = self.segment_image(image, concepts, confidence_threshold, area)
                visualization_path = None
                if save_visualization:
                    import cv2
                    folder = CACHE_ROOT / "visualizations"
                    folder.mkdir(parents=True, exist_ok=True)
                    output = folder / f"{path.stem[:80]}_{uuid.uuid4().hex}_sam3.jpg"
                    pixels = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
                    visualize_concepts(pixels, result["concept_masks"], str(output))
                    visualization_path = str(output)
                    LOGGER.info("Visualization saved: %s", output)
                response = {
                    "image": path.name, "image_type": image_type,
                    "image_size": result["image_size"], "concepts": result["results"],
                    "total_masks": sum(v["num_masks"] for v in result["results"].values()),
                    "visualization_path": visualization_path,
                    "processing_time": round(time.perf_counter() - started, 4),
                }
                return response
            except torch.OutOfMemoryError as exc:
                raise InferenceOOMError("Insufficient memory; use a smaller image or free GPU memory") from exc
            finally:
                image.close()
                result = None
                gc.collect()
                if self.device.startswith("cuda"):
                    torch.cuda.empty_cache()

    def close(self):
        with self.lock:
            self.ready = False
            self.processor = None
            self.model = None
            gc.collect()
            if self.device.startswith("cuda"):
                torch.cuda.empty_cache()


def visualize_concepts(
    image: np.ndarray,
    concept_masks: Dict[str, np.ndarray],
    output_path: str,
    alpha: float = 0.5,
):
    """Overlay semantic segmentation masks and their contours on the image."""
    import cv2

    vis_image = image.copy()
    overlay = image.copy()

    for concept, mask in concept_masks.items():
        color = CONCEPT_COLORS.get(concept, (128, 128, 128))
        # Convert RGB colors to the BGR order used by OpenCV.
        color_bgr = (color[2], color[1], color[0])
        overlay[mask] = color_bgr

        bin_mask = mask.astype(np.uint8)
        contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis_image, contours, -1, color_bgr, 1)

    vis_image = cv2.addWeighted(overlay, alpha, vis_image, 1 - alpha, 0)

    if output_path.endswith(".png"):
        saved = cv2.imwrite(output_path, vis_image, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    else:
        saved = cv2.imwrite(output_path, vis_image, [cv2.IMWRITE_JPEG_QUALITY, 85])

    if not saved:
        raise OSError(f"Unable to save visualization: {output_path}")
