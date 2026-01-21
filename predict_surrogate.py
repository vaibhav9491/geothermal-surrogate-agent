import argparse
import os
import torch
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch.nn as nn


# ------------------------------
#  Model Definition
# ------------------------------
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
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
        d2 = self.up2(b)[..., :e2.size(2), :e2.size(3)]
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)[..., :e1.size(2), :e1.size(3)]
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.outc(d1)


# ------------------------------
#  Prediction Function
# ------------------------------
def predict_single_file(df, model, sx, sy, grid_shape, device, output_root, base_name, time_steps=[5, 15, 25]):
    H, W = grid_shape

    for year in time_steps:
        df_year = df[df["Time_Years"] == year].copy()

        if len(df_year) != H * W:
            raise ValueError(f"Expected {H*W} rows but got {len(df_year)} rows in {base_name} for {year} years.")

        X = df_year[["Porosity_Frac", "Permeability_mD", "Time_Years"]].values.astype(np.float32)
        y_true = df_year["Temperature_C"].values.astype(np.float32) if "Temperature_C" in df_year.columns else None

        X_scaled = sx.transform(X).reshape(H, W, 3).transpose(2, 0, 1)
        X_tensor = torch.tensor(X_scaled).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(X_tensor).cpu().numpy().squeeze()

        y_pred_rescaled = sy.inverse_transform(y_pred.reshape(-1, 1)).reshape(W, H).T

        # Save output CSV
        df_out = df_year.copy()
        df_out["Predicted_Temperature_C"] = y_pred_rescaled.flatten()

        # Output paths
        save_folder = os.path.join(output_root, base_name, str(int(year)))
        os.makedirs(save_folder, exist_ok=True)
        df_out.to_csv(os.path.join(save_folder, f"temperature_{int(year)}.csv"), index=False)

        # Save comparison plot
        if y_true is not None:
            y_true_grid = y_true.reshape(W, H).T
            error_grid = y_pred_rescaled - y_true_grid

            plt.figure(figsize=(15, 5))

            plt.subplot(1, 3, 1)
            plt.imshow(y_true_grid, cmap="inferno", origin="lower")
            plt.title("Real Temperature (°C)")
            plt.colorbar()

            plt.subplot(1, 3, 2)
            plt.imshow(y_pred_rescaled, cmap="inferno", origin="lower")
            plt.title("Predicted Temperature (°C)")
            plt.colorbar()

            plt.subplot(1, 3, 3)
            plt.imshow(error_grid, cmap="bwr", origin="lower")
            plt.title("Prediction Error (°C)")
            plt.colorbar()

            plt.tight_layout()
            plt.savefig(os.path.join(save_folder, f"temperature_plot_{int(year)}.png"), dpi=300)
            plt.close()

        # Save heatmap
        # Heatmap with proper rectangular shape
            plt.figure(figsize=(10, 6))  # Adjust scaling if needed
            plt.imshow(y_pred_rescaled.T, cmap="hot", origin="lower", aspect="auto")
            plt.title(f"Heatmap - {int(year)} Years")
            plt.xlabel("X Grid")
            plt.ylabel("Y Grid")
            plt.colorbar(label="Temperature (°C)")
            plt.tight_layout()
            plt.savefig(os.path.join(save_folder, f"heatmap_temperature_{int(year)}.png"), dpi=300)
            plt.close()

        print(f"✅ Saved predictions for {base_name} → {year} years.")


# ------------------------------
#  Main Function
# ------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to test CSV file")
    parser.add_argument("--model-dir", required=True, help="Path to trained model folder")
    parser.add_argument("--output-dir", required=True, help="Where to store predictions")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_name = os.path.splitext(os.path.basename(args.input))[0]

    # Load model and scalers
    meta = joblib.load(os.path.join(args.model_dir, "metadata.pkl"))
    grid_shape = tuple(meta["grid_shape"])
    model = UNet(in_ch=3, out_ch=1, base=meta["base"]).to(device)
    model.load_state_dict(torch.load(os.path.join(args.model_dir, "unet.pth"), map_location=device))
    model.eval()
    sx = joblib.load(os.path.join(args.model_dir, "X_scaler.pkl"))
    sy = joblib.load(os.path.join(args.model_dir, "y_scaler.pkl"))

    # Load CSV and predict
    df = pd.read_csv(args.input)
    predict_single_file(df, model, sx, sy, grid_shape, device, args.output_dir, base_name)


if __name__ == "__main__":
    main()