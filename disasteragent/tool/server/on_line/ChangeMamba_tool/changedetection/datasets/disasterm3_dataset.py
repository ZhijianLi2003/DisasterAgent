import json
import numpy as np
from torch.utils.data import Dataset

from . import imutils
from .common import img_loader


class DisasterM3Dataset(Dataset):
    """Load paired pre-event and post-event images from the DisasterM3 dataset.

    The JSON file contains a list of records in this format:

        [
            {
                "pre_image_path": "xxx_pre.png",
                "post_image_path": "xxx_post.png",
                "mask_path": "xxx_mask.png"
            }
        ]

    Mask labels:
        0: Background
        1: Intact
        2: Damaged
        3: Destroyed
    """
    
    def __init__(
        self,
        json_path,
        crop_size,
        max_iters=None,
        batch_size=1,
        split="train",
        data_loader=img_loader,
    ):
        self.json_path = json_path
        self.crop_size = crop_size
        self.split = split
        self.is_train = "train" in split
        self.loader = data_loader
        
        with open(json_path, "r") as f:
            self.data_list = json.load(f)
        
        if max_iters is not None:
            num_samples = max_iters * batch_size
            expanded = self.data_list * int(np.ceil(float(num_samples) / len(self.data_list)))
            self.data_list = expanded[:num_samples]
    
    def __len__(self):
        return len(self.data_list)
    
    def _transform(self, pre_img, post_img, loc_label, clf_label):
        if self.is_train:
            pre_img, post_img, loc_label, clf_label = imutils.random_crop_bda(
                pre_img, post_img, loc_label, clf_label, self.crop_size
            )
            pre_img, post_img, loc_label, clf_label = imutils.random_fliplr_bda(
                pre_img, post_img, loc_label, clf_label
            )
            pre_img, post_img, loc_label, clf_label = imutils.random_flipud_bda(
                pre_img, post_img, loc_label, clf_label
            )
            pre_img, post_img, loc_label, clf_label = imutils.random_rot_bda(
                pre_img, post_img, loc_label, clf_label
            )
            clf_label = clf_label.copy()
            clf_label[clf_label == 0] = 255  # Ignore background pixels in the classification loss.

        pre_img = imutils.to_channel_first(imutils.normalize_img(pre_img))
        post_img = imutils.to_channel_first(imutils.normalize_img(post_img))
        return pre_img, post_img, np.asarray(loc_label), np.asarray(clf_label)
    
    def _ensure_rgb(self, img):
        """Convert grayscale or RGBA input to a three-channel RGB image."""
        if img.ndim == 2:
            img = np.stack([img, img, img], axis=-1)
        elif img.shape[2] == 4:
            img = img[:, :, :3]
        return img
    
    def __getitem__(self, index):
        item = self.data_list[index]
        pre_path = item["pre_image_path"]
        post_path = item["post_image_path"]
        mask_path = item["mask_path"]
        
        try:
            pre_img = self._ensure_rgb(self.loader(pre_path))
            post_img = self._ensure_rgb(self.loader(post_path))
        except Exception as e:
            print(f"Warning: Failed to load image, skipping. pre={pre_path}, post={post_path}, error={e}")
            # Try the next sample if either image fails to load.
            return self.__getitem__((index + 1) % len(self.data_list))
        
        clf_label = self.loader(mask_path)
        if len(clf_label.shape) == 3:
            clf_label = clf_label[:, :, 0]
        clf_label = clf_label.astype(np.uint8)
        
        loc_label = (clf_label > 0).astype(np.uint8)
        
        pre_img, post_img, loc_label, clf_label = self._transform(
            pre_img, post_img, loc_label, clf_label
        )
        
        item_name = mask_path.split("/")[-1].replace(".png", "")
        return pre_img, post_img, loc_label, clf_label, item_name
