import os
import cv2
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset


def generate_gaussian_heatmap(height, width, center_x, center_y, sigma=3):
    x = np.arange(0, width, dtype=np.float32)
    y = np.arange(0, height, dtype=np.float32)
    y = y[:, np.newaxis]

    heatmap = np.exp(
        -((x - center_x) ** 2 + (y - center_y) ** 2) / (2 * sigma ** 2)
    )
    return heatmap


class FetalLandmarkDataset(Dataset):
    def __init__(self, csv_file, image_dir, sigma=3, target_size=(512, 512), transform=None):
        self.df = pd.read_csv(csv_file)
        self.image_dir = image_dir
        self.sigma = sigma
        self.target_size = target_size
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img_path = os.path.join(self.image_dir, row["image_name"])
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Image not found: {img_path}")

        oh, ow = image.shape
        th, tw = self.target_size
        image = cv2.resize(image, (tw, th), interpolation=cv2.INTER_LINEAR)

        sx, sy = tw / ow, th / oh
        keypoints = [
            (row["ofd_1_x"] * sx, row["ofd_1_y"] * sy),
            (row["ofd_2_x"] * sx, row["ofd_2_y"] * sy),
            (row["bpd_1_x"] * sx, row["bpd_1_y"] * sy),
            (row["bpd_2_x"] * sx, row["bpd_2_y"] * sy),
        ]

        if self.transform is not None:
            augmented = self.transform(image=image, keypoints=keypoints)
            image = augmented["image"]
            keypoints = augmented["keypoints"]

            # force exactly 4 keypoints
            fixed = []
            for i in range(4):
                x, y = keypoints[i]
                x = np.clip(x, 0, tw - 1)
                y = np.clip(y, 0, th - 1)
                fixed.append((x, y))
            keypoints = fixed

        image = image.astype(np.float32) / 255.0

        heatmaps = []
        for (x, y) in keypoints:
            hm = generate_gaussian_heatmap(th, tw, x, y, self.sigma)
            heatmaps.append(hm)

        heatmaps = np.stack(heatmaps, axis=0)

        image = torch.tensor(image).unsqueeze(0)
        heatmaps = torch.tensor(heatmaps, dtype=torch.float32)

        return image, heatmaps
