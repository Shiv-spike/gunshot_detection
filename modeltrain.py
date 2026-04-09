import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from bclassifier import GunshotDataset  # your dataset class

# =========================
# 🔹 CNN MODEL
# =========================
class GunshotCNN(nn.Module):
    def __init__(self, in_channels=40):
        super(GunshotCNN, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=in_channels, out_channels=64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveMaxPool1d(1)

        self.fc1 = nn.Linear(128, 64)
        self.fc2 = nn.Linear(64, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Ensure shape (batch, features, time)
        if x.ndim == 2:
            x = x.unsqueeze(1)
        if x.shape[1] != 40 and x.shape[-1] == 40:
            x = x.transpose(1, 2)

        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.sigmoid(self.fc2(x))
        return x

# =========================
# 🔹 TRAINING FUNCTION
# =========================
def train_model(model, train_loader, val_loader, epochs=15, lr=0.001, device="cpu"):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()

    model.to(device)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for X, y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=False):
            X, y = X.to(device), y.to(device).unsqueeze(1).float()

            optimizer.zero_grad()
            outputs = model(X)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f}")

        # Validation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device).unsqueeze(1).float()
                outputs = model(X)
                preds = (outputs > 0.5).float()
                correct += (preds == y).sum().item()
                total += y.size(0)
        print(f"Validation Accuracy: {100 * correct / total:.2f}%")

    # Save model
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/gunshot_cnn.pth")
    print("✅ Model saved to models/gunshot_cnn.pth")

# =========================
# 🔹 MAIN
# =========================
if __name__ == "__main__":
    dataset = GunshotDataset("features/gunshot", "features/nongunshot")

    val_size = int(0.2 * len(dataset))
    train_size = len(dataset) - val_size
    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=32, shuffle=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 Training on {device.upper()}")

    model = GunshotCNN()
    train_model(model, train_loader, val_loader, epochs=10, lr=0.001, device=device)
