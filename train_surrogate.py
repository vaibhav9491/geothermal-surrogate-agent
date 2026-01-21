import os
import glob
import argparse
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class UNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, base=64):
        super().__init__()
        self.enc1 = DoubleConv(in_ch, base)
        self.pool1 = nn.MaxPool2d(2, ceil_mode=True)
        self.enc2 = DoubleConv(base, base * 2)
        self.pool2 = nn.MaxPool2d(2, ceil_mode=True)
        self.bottleneck = DoubleConv(base * 2, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = DoubleConv(base * 2, base)
        self.outc = nn.Conv2d(base, out_ch, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))
        d2 = self.up2(b)
        d2 = F.pad(d2, [0, e2.shape[3] - d2.shape[3], 0, e2.shape[2] - d2.shape[2]])
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        d1 = F.pad(d1, [0, e1.shape[3] - d1.shape[3], 0, e1.shape[2] - d1.shape[2]])
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.outc(d1)



class GridDataset(Dataset):
    def __init__(self, files, grid_shape, sx, sy):
        self.H, self.W = grid_shape
        self.sx, self.sy = sx, sy
        self.samples = []

        for file_path in files:
            df = pd.read_csv(file_path)
            for t in [5, 15, 25]:
                df_t = df[df["Time_Years"] == t]
                if len(df_t) == self.H * self.W:
                    self.samples.append((df_t, file_path, t))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        df, fname, t = self.samples[idx]
        X = df[["Porosity_Frac", "Permeability_mD", "Time_Years"]].values.astype(np.float32)
        y = df["Temperature_C"].values.astype(np.float32)
        Xs = self.sx.transform(X).reshape(self.H, self.W, 3).transpose(2, 0, 1)
        ys = self.sy.transform(y.reshape(-1, 1)).reshape(1, self.H, self.W)
        return torch.tensor(Xs), torch.tensor(ys)


def train_one_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    total_loss = 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        pred = model(X)
        loss = loss_fn(pred, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    model.eval()
    total, preds, trues = 0, [], []
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        out = model(X)
        total += loss_fn(out, y).item()
        preds.append(out.cpu().numpy().flatten())
        trues.append(y.cpu().numpy().flatten())
    preds, trues = np.concatenate(preds), np.concatenate(trues)
    mse, rmse, r2 = mean_squared_error(trues, preds), np.sqrt(mean_squared_error(trues, preds)), r2_score(trues, preds)
    return total / len(loader), mse, rmse, r2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--grid-shape", nargs=2, type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--learning-rate", type=float, default=0.0002)
    parser.add_argument("--base", type=int, default=64)
    parser.add_argument("--patience", type=int, default=100)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n Using device: {device}")

    
    files = sorted(glob.glob(os.path.join(args.data_dir, "*.csv")))
    print(f" Found {len(files)} CSV files.")
    random.shuffle(files)

    n_total = len(files)
    n_train, n_val = int(0.8 * n_total), int(0.1 * n_total)
    train_files, val_files, test_files = files[:n_train], files[n_train:n_train + n_val], files[n_train + n_val:]
    print(f" Split → Train: {len(train_files)}, Val: {len(val_files)}, Test: {len(test_files)}")

    X_train, y_train = [], []
    for f in train_files:
        df = pd.read_csv(f)
        X_train.append(df[["Porosity_Frac", "Permeability_mD", "Time_Years"]].values)
        y_train.append(df["Temperature_C"].values.reshape(-1, 1))
    sx, sy = StandardScaler().fit(np.vstack(X_train)), StandardScaler().fit(np.vstack(y_train))
    joblib.dump(sx, os.path.join(args.output_dir, "X_scaler.pkl"))
    joblib.dump(sy, os.path.join(args.output_dir, "y_scaler.pkl"))

 
    train_ds, val_ds, test_ds = GridDataset(train_files, tuple(args.grid_shape), sx, sy), \
                                GridDataset(val_files, tuple(args.grid_shape), sx, sy), \
                                GridDataset(test_files, tuple(args.grid_shape), sx, sy)

   
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size)
    test_dl = DataLoader(test_ds, batch_size=args.batch_size)

    model = UNet(in_ch=3, out_ch=1, base=args.base).to(device)
    optimizer, loss_fn = optim.Adam(model.parameters(), lr=args.learning_rate), nn.MSELoss()

    best_val, best_epoch, patience = float("inf"), 0, args.patience
    train_curve, val_curve = [], []

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_dl, optimizer, loss_fn, device)
        val_loss, mse, rmse, r2 = evaluate(model, val_dl, loss_fn, device)

        train_curve.append(train_loss)
        val_curve.append(val_loss)
        print(f"Epoch {epoch:04d} | Train {train_loss:.6f} | Val {val_loss:.6f} | RMSE {rmse:.5f} | R² {r2:.4f}")

        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch
            torch.save(model.state_dict(), os.path.join(args.output_dir, "unet.pth"))

        if epoch - best_epoch >= patience:
            print(f"\n Early stopping triggered at epoch {epoch}. Best Val Loss: {best_val:.6f} (Epoch {best_epoch})")
            break

    test_loss, mse, rmse, r2 = evaluate(model, test_dl, loss_fn, device)
    print(f"\n Final Test → MSE: {mse:.6f} | RMSE: {rmse:.6f} | R²: {r2:.5f}")

    meta = {
        "grid_shape": args.grid_shape,
        "base": args.base,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "train_files": len(train_files),
        "val_files": len(val_files),
        "test_files": len(test_files),
    }
    joblib.dump(meta, os.path.join(args.output_dir, "metadata.pkl"))

    
    plt.figure(figsize=(8, 5))
    plt.plot(train_curve, label="Train Loss")
    plt.plot(val_curve, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Curve (Dynamic 5-15-25 years)")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(args.output_dir, "training_curve.png"), dpi=300)
    print(" Training complete and saved.")


if __name__ == "__main__":
    main()