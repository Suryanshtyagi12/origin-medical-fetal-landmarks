import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt

from model import UNet


def infer_and_fit_ellipse(
    image_path,
    model_path,
    target_size=(512, 512),
    threshold=0.5
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load image
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    image = cv2.resize(image, target_size)
    image_norm = image.astype(np.float32) / 255.0

    img_tensor = torch.tensor(image_norm).unsqueeze(0).unsqueeze(0).to(device)

    # Load model
    model = UNet(in_channels=1, out_channels=1).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Inference
    with torch.no_grad():
        pred = torch.sigmoid(model(img_tensor)).cpu().squeeze().numpy()

    # Binary mask
    binary = (pred > threshold).astype(np.uint8) * 255

    # Morphological cleanup
    kernel = np.ones((5, 5), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    # Find contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(contours, key=cv2.contourArea)

    # Fit ellipse
    ellipse = cv2.fitEllipse(cnt)
    (cx, cy), (axis1, axis2), angle = ellipse

    OFD = max(axis1, axis2)
    BPD = min(axis1, axis2)

    # Visualization
    vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    cv2.ellipse(vis, ellipse, (0, 255, 0), 2)

    plt.figure(figsize=(5, 5))
    plt.imshow(vis)
    plt.title(f"OFD: {OFD:.1f}px | BPD: {BPD:.1f}px")
    plt.axis("off")
    plt.show()

    return OFD, BPD


if __name__ == "__main__":
    infer_and_fit_ellipse(
        image_path="path/to/sample_image.png",
        model_path="task_1_segmentation_model.pth"
    )
