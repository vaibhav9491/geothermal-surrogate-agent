import argparse
import os
import re
import torch
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch.nn as nn
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib import colormaps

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
#  Prediction
# ------------------------------
def predict_single_file(df, model, sx, sy, grid_shape, device, output_dir, base_name, year):
    H, W = grid_shape
    os.makedirs(output_dir, exist_ok=True)

    df["Time_Years"] = year
    X = df[["Porosity_Frac", "Permeability_mD", "Time_Years"]].values.astype(np.float32)
    X_scaled = sx.transform(X).reshape(H, W, 3).transpose(2, 0, 1)
    X_tensor = torch.tensor(X_scaled).unsqueeze(0).to(device)

    with torch.no_grad():
        y_pred = model(X_tensor).cpu().numpy().squeeze()

    y_pred_rescaled = sy.inverse_transform(y_pred.reshape(-1, 1)).reshape(W, H).T

    save_folder = os.path.join(output_dir, base_name, str(year))
    os.makedirs(save_folder, exist_ok=True)

    df_out = df.copy()
    df_out["Predicted_Temperature_C"] = y_pred_rescaled.flatten()
    df_out.to_csv(os.path.join(save_folder, f"predicted_temperature_{year}.csv"), index=False)

    y_real = df["Temperature_C"].values.reshape(W, H).T
    error = y_pred_rescaled - y_real

    # Save comparison plots
    for name, data, cmap in zip(["real", "predicted", "error"],
                                [y_real, y_pred_rescaled, error],
                                ["inferno", "inferno", "bwr"]):
        plt.figure(figsize=(6, 5))
        plt.imshow(data, cmap=cmap, origin="lower", aspect="auto")
        plt.title(f"{name.capitalize()} Temperature - Year {year}")
        plt.colorbar(label="°C" if name != "error" else "Error")
        plt.tight_layout()
        plt.savefig(os.path.join(save_folder, f"{name}_temperature_{year}.png"), dpi=300)
        plt.close()

    return year, y_pred_rescaled, y_real, error

# ------------------------------
#  GIF Generator
# ------------------------------
def create_individual_gifs(preds, reals, errors, output_dir, base_name="Combined_Predictions"):
    save_folder = os.path.join(output_dir, base_name)
    os.makedirs(save_folder, exist_ok=True)

    def make_gif(data, title_label, file_name, cmap):
        fig, ax = plt.subplots(figsize=(6, 5))
        img = ax.imshow(data[0][1], cmap=cmap, origin="lower", aspect="auto")
        title = ax.set_title("")
        cbar = fig.colorbar(img, ax=ax)
        cbar.set_label("°C" if "Error" not in title_label else "Error")

        def update(frame):
            year, temp = data[frame]
            img.set_data(temp)
            title.set_text(f"{title_label} - Year {year}")
            return img, title

        ani = FuncAnimation(fig, update, frames=len(data), interval=1000)
        gif_path = os.path.join(save_folder, file_name)
        ani.save(gif_path, writer=PillowWriter(fps=1), dpi=200)
        plt.close()
        print(f"✅ Saved: {gif_path}")

    make_gif(preds, "Predicted", "predicted_animation.gif", "inferno")
    make_gif(reals, "Real", "real_animation.gif", "inferno")
    make_gif(errors, "Prediction Error", "error_animation.gif", "bwr")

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
    parser.add_argument("--input-folder", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, sx, sy, grid_shape = load_model_bundle(args.model_dir, device)

    preds, reals, errors = [], [], []

    for filename in sorted(os.listdir(args.input_folder)):
        if not filename.endswith(".csv"):
            continue

        match = re.search(r"\((\d+)\)", filename)
        if not match:
            print(f"Skipping: {filename}")
            continue
        year = int(match.group(1))

        filepath = os.path.join(args.input_folder, filename)
        df = pd.read_csv(filepath)
        base_name = os.path.splitext(filename)[0]

        y, pred, real, err = predict_single_file(df, model, sx, sy, grid_shape, device, args.output_dir, base_name, year)
        preds.append((y, pred))
        reals.append((y, real))
        errors.append((y, err))

    preds.sort(key=lambda x: x[0])
    reals.sort(key=lambda x: x[0])
    errors.sort(key=lambda x: x[0])

    if preds and reals and errors:
        create_individual_gifs(preds, reals, errors, args.output_dir)

if __name__ == "__main__":
    main()