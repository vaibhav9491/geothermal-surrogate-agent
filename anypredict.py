import argparse
import os
import torch
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch.nn as nn
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib import cm

# ------------------------------
#  U-Net Model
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
#  Prediction + Plotting
# ------------------------------
def predict_single_file(df, model, sx, sy, grid_shape, device, output_dir, base_name, time_steps):
    H, W = grid_shape
    os.makedirs(output_dir, exist_ok=True)
    predictions = []

    for year in time_steps:
        df_time = df.copy()
        df_time["Time_Years"] = year

        X = df_time[["Porosity_Frac", "Permeability_mD", "Time_Years"]].values.astype(np.float32)
        if len(X) != H * W:
            raise ValueError(f"Expected {H*W} rows but got {len(X)} rows in {base_name}.")

        X_scaled = sx.transform(X).reshape(H, W, 3).transpose(2, 0, 1)
        X_tensor = torch.tensor(X_scaled).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(X_tensor).cpu().numpy().squeeze()
        y_pred_rescaled = sy.inverse_transform(y_pred.reshape(-1, 1)).reshape(W, H).T

        predictions.append((year, y_pred_rescaled))

        # Save CSV
        df_out = df_time.copy()
        df_out["Predicted_Temperature_C"] = y_pred_rescaled.flatten()
        save_folder = os.path.join(output_dir, base_name, str(int(year)))
        os.makedirs(save_folder, exist_ok=True)
        df_out.to_csv(os.path.join(save_folder, f"predicted_temperature_{int(year)}.csv"), index=False)

        # --- Predicted Temperature Plot ---
        plt.figure(figsize=(6, 5))
        plt.imshow(y_pred_rescaled, cmap="inferno", origin="lower", aspect="auto")
        plt.title(f"Predicted Temperature - {int(year)} Years")
        plt.colorbar(label="°C")
        plt.tight_layout()
        plt.savefig(os.path.join(save_folder, f"temperature_plot_{int(year)}.png"), dpi=300)
        plt.close()

        # --- Heatmap ---
        plt.figure(figsize=(6, 5))
        plt.imshow(y_pred_rescaled, cmap="hot", origin="lower", aspect="auto")
        plt.title(f"Heatmap - {int(year)} Years")
        plt.xlabel("X Grid")
        plt.ylabel("Y Grid")
        plt.colorbar(label="Temperature (°C)")
        plt.tight_layout()
        plt.savefig(os.path.join(save_folder, f"heatmap_temperature_{int(year)}.png"), dpi=300)
        plt.close()

        # --- Real vs Predicted vs Error ---
        if "Temperature_C" in df.columns:
            y_real = df_time["Temperature_C"].values.astype(np.float32).reshape(W, H).T
            error = y_pred_rescaled - y_real

            plt.figure(figsize=(15, 5))
            plt.subplot(1, 3, 1)
            plt.imshow(y_real, cmap="inferno", origin="lower", aspect="auto")
            plt.title("Real Temperature")
            plt.colorbar()

            plt.subplot(1, 3, 2)
            plt.imshow(y_pred_rescaled, cmap="inferno", origin="lower", aspect="auto")
            plt.title("Predicted Temperature")
            plt.colorbar()

            plt.subplot(1, 3, 3)
            plt.imshow(error, cmap="bwr", origin="lower", aspect="auto")
            plt.title("Prediction Error")
            plt.colorbar()

            plt.tight_layout()
            plt.savefig(os.path.join(save_folder, f"comparison_plot_{int(year)}.png"), dpi=300)
            plt.close()

        print(f"✅ Saved predictions for {year} years → {save_folder}")

    # Create GIF
    create_animation(predictions, output_dir, base_name)

# ------------------------------
#  Create GIF Animation
# ------------------------------
def create_animation(predictions, output_dir, base_name):
    fig, ax = plt.subplots(figsize=(6, 5))
    cmap = cm.get_cmap("inferno")
    img = ax.imshow(predictions[0][1], cmap=cmap, origin="lower", aspect="auto")
    title = ax.set_title("")
    cbar = fig.colorbar(img, ax=ax)
    cbar.set_label("Temperature (°C)")

    def update(frame):
        year, temp = predictions[frame]
        img.set_data(temp)
        title.set_text(f"Predicted Temperature - {int(year)} Years")
        return img, title

    ani = FuncAnimation(fig, update, frames=len(predictions), interval=1000, repeat=True)
    gif_path = os.path.join(output_dir, base_name, "temperature_animation.gif")
    ani.save(gif_path, writer=PillowWriter(fps=1), dpi=200)
    plt.close()
    print(f"🎞️ GIF saved at: {gif_path}")

# ------------------------------
#  Load Model
# ------------------------------
def load_model_bundle(model_dir, device):
    meta = joblib.load(os.path.join(model_dir, "metadata.pkl"))
    grid_shape = tuple(meta["grid_shape"])
    base = meta["base"]
    model = UNet(in_ch=3, out_ch=1, base=base).to(device)
    model.load_state_dict(torch.load(os.path.join(model_dir, "unet.pth"), map_location=device))
    model.eval()
    sx = joblib.load(os.path.join(model_dir, "X_scaler.pkl"))
    sy = joblib.load(os.path.join(model_dir, "y_scaler.pkl"))
    return model, sx, sy, grid_shape

# ------------------------------
#  Main
# ------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to input CSV file")
    parser.add_argument("--model-dir", required=True, help="Path to trained model directory")
    parser.add_argument("--output-dir", required=True, help="Output directory for predictions")
    parser.add_argument("--time-steps", nargs="+", type=float, default=[5, 15, 25], help="Years to predict for")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, sx, sy, grid_shape = load_model_bundle(args.model_dir, device)

    df = pd.read_csv(args.input)
    base_name = os.path.splitext(os.path.basename(args.input))[0]

    predict_single_file(df, model, sx, sy, grid_shape, device, args.output_dir, base_name, args.time_steps)

    print("\n✅ All predictions, plots, and GIF animation completed!")

if __name__ == "__main__":
    main()