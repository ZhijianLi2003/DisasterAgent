"""Local TorchScript wrapper based on Z-Zheng/ChangeOS (RSE 2021)."""
from pathlib import Path

import numpy as np
import torch
from skimage import measure
import torchvision.transforms.functional as F


class ChangeOS:
    def __init__(self, checkpoint, device="auto"):
        checkpoint = Path(checkpoint).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"ChangeOS checkpoint not found: {checkpoint}")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("device must be auto, cpu, cuda, or cuda:N")
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable in changeOS_tool; use --device cpu")
            if self.device.index is not None and self.device.index >= torch.cuda.device_count():
                raise ValueError(f"CUDA device does not exist: {self.device}")
        self.model = torch.jit.load(str(checkpoint), map_location="cpu")
        self.model.eval().to(self.device)

    @torch.inference_mode()
    def __call__(self, pre_disaster_image, post_disaster_image):
        image = np.concatenate([pre_disaster_image, post_disaster_image], axis=2)
        image = torch.from_numpy(image).permute(2, 0, 1).float()
        image = F.normalize(
            image,
            mean=[123.675, 116.28, 103.53, 123.675, 116.28, 103.53],
            std=[58.395, 57.12, 57.375, 58.395, 57.12, 57.375],
            inplace=True,
        )
        image = image.unsqueeze(0).to(self.device)
        loc, dam = self.model(image)
        loc, dam = object_based_infer(loc, dam)
        return loc.squeeze().astype(np.uint8), dam.squeeze().astype(np.uint8)


def object_based_infer(pre_logit, post_logit):
    loc = (pre_logit > 0.).cpu().squeeze(1).numpy()
    dam = post_logit.argmax(dim=1).cpu().squeeze(1).numpy()

    refined_dam = np.zeros_like(dam)
    for i, (single_loc, single_dam) in enumerate(zip(loc, dam)):
        refined_dam[i, :, :] = _object_vote(single_loc, single_dam)

    return loc, refined_dam


def _object_vote(loc, dam):
    damage_cls_list = [1, 2, 3, 4]
    local_mask = loc
    labeled_local, nums = measure.label(local_mask, connectivity=2, background=0, return_num=True)
    region_idlist = np.unique(labeled_local)
    if len(region_idlist) > 1:
        dam_mask = dam
        new_dam = local_mask.copy()
        for region_id in region_idlist:
            if all(local_mask[local_mask == region_id]) == 0:
                continue
            region_dam_count = [int(np.sum(dam_mask[labeled_local == region_id] == dam_cls_i)) * cls_weight \
                                for dam_cls_i, cls_weight in zip(damage_cls_list, [8., 38., 25., 11.])]
            dam_index = np.argmax(region_dam_count) + 1
            new_dam = np.where(labeled_local == region_id, dam_index, new_dam)
    else:
        new_dam = local_mask.copy()
    return new_dam
