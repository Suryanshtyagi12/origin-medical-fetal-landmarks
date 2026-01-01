import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset


class FetalSkullSegDataset(Dataset):
    def __init__(self, image_dir, mask_dir, target_size=(512, 512)):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.target_size = target_size
        self.images = sorted(os.listdir(image_dir))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]

        img_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name)

        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None:
            raise ValueError(f"Missing image or mask for {img_name}")

        image = cv2.resize(image, self.target_size, interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, self.target_size, interpolation=cv2.INTER_NEAREST)

        image = image.astype(np.float32) / 255.0
        mask = (mask > 127).astype(np.float32)

        image = torch.tensor(image).unsqueeze(0)  # (1,H,W)
        mask = torch.tensor(mask).unsqueeze(0)    # (1,H,W)

        return image, mask
