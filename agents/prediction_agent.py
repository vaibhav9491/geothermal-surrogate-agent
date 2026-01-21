# ----------------------------------------
# 🧠 prediction_agent.py
# ----------------------------------------
import torch
import joblib
import numpy as np
from anypredict import UNet


class PredictionAgent:
    def __init__(self, model_path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load metadata
        meta = joblib.load(f"{model_path}/metadata.pkl")
        self.grid_shape = tuple(meta["grid_shape"])   # (H, W)
        self.base = meta["base"]

        # Build model
        self.model = UNet(in_ch=3, out_ch=1, base=self.base).to(self.device)

        # Load trained weights
        self.model.load_state_dict(
            torch.load(f"{model_path}/unet.pth", map_location=self.device)
        )
        self.model.eval()

        # Scalings
        self.sx = joblib.load(f"{model_path}/X_scaler.pkl")
        self.sy = joblib.load(f"{model_path}/y_scaler.pkl")

    def run(self, df, year):
        H, W = self.grid_shape
        df = df.copy()
        df["Time_Years"] = year

        # Input features
        X = df[["Porosity_Frac", "Permeability_mD", "Time_Years"]].values.astype(np.float32)

        # Scale & reshape
        X_scaled = self.sx.transform(X).reshape(H, W, 3).transpose(2, 0, 1)
        X_tensor = torch.tensor(X_scaled).unsqueeze(0).to(self.device)

        # Predict
        with torch.no_grad():
            y_pred = self.model(X_tensor).cpu().numpy().squeeze()

        # Reverse scaling
        prediction = self.sy.inverse_transform(y_pred.reshape(-1, 1)).reshape(W, H).T
        avg_temp = float(np.mean(prediction))

        return prediction, avg_temp