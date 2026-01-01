import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import FetalLandmarkDataset
from model import UNet


def downsample(hm, scale=0.5):
    return F.interpolate(hm, scale_factor=scale, mode="bilinear", align_corners=False)


def train(csv_path, image_dir, save_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = FetalLandmarkDataset(csv_path, image_dir)
    loader = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=0)

    model = UNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.MSELoss()

    model.train()
    for epoch in range(5):
        total = 0.0
        for imgs, gt in loader:
            imgs, gt = imgs.to(device), gt.to(device)

            preds = model(imgs)
            loss1 = criterion(preds, gt)

            preds_half = downsample(preds)
            gt_half = downsample(gt)
            loss2 = criterion(preds_half, gt_half)

            loss = loss1 + 0.5 * loss2

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total += loss.item()

        print(f"Epoch {epoch+1} Loss: {total/len(loader):.6f}")

    torch.save(model.state_dict(), save_path)
    print("Model saved:", save_path)


if __name__ == "__main__":
    train(
        csv_path="path/to/roll_challange_dataset_ground_turth.csv",
        image_dir="path/to/image",
        save_path="hypothesis_final_full_saved_model.pth"
    )
