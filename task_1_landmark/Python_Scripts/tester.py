import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt

from dataset import FetalLandmarkDataset
from model import UNet


def visualize(model_path, csv_path, image_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = FetalLandmarkDataset(csv_path, image_dir)
    model = UNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    img, _ = dataset[0]
    with torch.no_grad():
        pred = model(img.unsqueeze(0).to(device)).cpu().squeeze(0)

    image = img.squeeze().numpy()

    plt.figure(figsize=(5,5))
    plt.imshow(image, cmap="gray")
    plt.imshow(pred[0], cmap="jet", alpha=0.5)
    plt.title("Predicted Heatmap (OFD-1)")
    plt.axis("off")
    plt.show()


if __name__ == "__main__":
    visualize(
        model_path="hypothesis_final_full_saved_model.pth",
        csv_path="path/to/roll_challange_dataset_ground_turth.csv",
        image_dir="path/to/image"
    )
