import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os

class GunshotDataset(Dataset):
    def __init__(self, feature_dir_pos, feature_dir_neg):
        self.feature_files = []
        self.labels = []

        # Gunshot = 1
        for f in os.listdir(feature_dir_pos):
            if f.endswith(".npy"):
                self.feature_files.append(os.path.join(feature_dir_pos, f))
                self.labels.append(1)

        # Non-gunshot = 0
        for f in os.listdir(feature_dir_neg):
            if f.endswith(".npy"):
                self.feature_files.append(os.path.join(feature_dir_neg, f))
                self.labels.append(0)

    def __len__(self):
        return len(self.feature_files)

    def __getitem__(self, idx):
        feature = np.load(self.feature_files[idx])
        feature = torch.tensor(feature, dtype=torch.float32)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return feature, label

if __name__ == "__main__":
    feature_pos = "features/gunshot"
    feature_neg = "features/nongunshot"

    dataset = GunshotDataset(feature_pos, feature_neg)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    print(f"Total samples: {len(dataset)}")

    # Quick sanity check
    for X, y in dataloader:
        print("Feature batch shape:", X.shape)
        print("Labels batch shape:", y.shape)
        break
