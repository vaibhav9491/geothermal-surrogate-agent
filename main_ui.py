import streamlit as st
import pandas as pd
import torch
import joblib
import os
import numpy as np
import matplotlib.pyplot as plt
from io import BytesIO
from anypredict import UNet  # Make sure this file is present in the same directory

# ----------------------------
# Load Model and Scalers
# ----------------------------
def load_model(model_dir, device):
    meta = joblib.load(os.path.join(model_dir, "metadata.pkl"))
    grid_shape = tuple(meta["grid_shape"])
    base = meta["base"]
    model = UNet(in_ch=3, out_ch=1, base=base).to(device)
    model.load_state_dict(torch.load(os.path.join(model_dir, "unet.pth"), map_location=device))
    model.eval()
    sx = joblib.load(os.path.join(model_dir, "X_scaler.pkl"))
    sy = joblib.load(os.path.join(model_dir, "y_scaler.pkl"))
    return model, sx, sy, grid_shape

# ----------------------------
# Predict Temperature
# ----------------------------
def predict_temperature(df, model, sx, sy, grid_shape, year, device):
    H, W = grid_shape
    df["Time_Years"] = year
    X = df[["Porosity_Frac", "Permeability_mD", "Time_Years"]].values.astype(np.float32)
    X_scaled = sx.transform(X).reshape(H, W, 3).transpose(2, 0, 1)
    X_tensor = toch.tensor(X_scaled).unsqueeze(0).to(device)

    with torch.no_grad():
        y_pred = model(X_tensor).cpu().numpy().squeeze()

    prediction = sy.inverse_transform(y_pred.reshape(-1, 1)).reshape(W, H).T
    return prediction

# ----------------------------
# Generate Comparison Plot
# ----------------------------
def generate_comparison_plot(y_real, y_pred, year, grid_shape):
    error = y_pred - y_real
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(y_real, cmap="inferno", origin="lower", aspect="auto")
    plt.title("Real Temperature")
    plt.colorbar(label="Temperature (°C)")

    plt.subplot(1, 3, 2)
    plt.imshow(y_pred, cmap="inferno", origin="lower", aspect="auto")
    plt.title(f"Predicted Temperature - Year {year}")
    plt.colorbar(label="Temperature (°C)")

    plt.subplot(1, 3, 3)
    plt.imshow(error, cmap="bwr", origin="lower", aspect="auto", vmin=-5, vmax=0)
    plt.title("Prediction Error")
    plt.colorbar(label="Error (°C)")

    plt.tight_layout()
    buf = BytesIO()
    plt.savefig(buf, format="png", dpi=300)
    buf.seek(0)
    plt.close()
    return buf

# ----------------------------
# Streamlit UI Setup
# ----------------------------
st.set_page_config(page_title="Agentic Geothermal AI Dashboard", layout="wide")
st.title("🌍 Multi-Site Geothermal Predictor & Optimizer")

# Sidebar Configuration
st.sidebar.title("⚙️ Configuration")
grid_option = st.sidebar.selectbox("Choose Grid Size", ["36x19", "67x37", "130x73"])
grid_to_model = {
    "36x19": r"C:\Users\User\Desktop\Surrogate Model\Models\Unet_36x19",
    "67x37": r"C:\Users\User\Desktop\Surrogate Model\Models\Unet_67x37",
    "130x73": r"C:\Users\User\Desktop\Surrogate Model\Models\Unet_130x73"
}
model_path = grid_to_model[grid_option]
year = st.sidebar.number_input("Simulation Year", min_value=1, max_value=100, value=1)

# Tabs for Prediction, Optimization, Chat
tab1, tab2, tab3 = st.tabs(["🔢 Prediction", "🌿 Optimization", "🤖 Chat Assistant"])

# ---------------- Prediction Tab ----------------
with tab1:
    uploaded_files = st.file_uploader("📂 Upload CSV(s) for Prediction", type="csv", accept_multiple_files=True)
    if uploaded_files:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, sx, sy, grid_shape = load_model(model_path, device)
        results = []
        tabs = st.tabs([os.path.splitext(file.name)[0] for file in uploaded_files])

        for i, file in enumerate(uploaded_files):
            with tabs[i]:
                df = pd.read_csv(file)
                location_name = os.path.splitext(file.name)[0]
                try:
                    pred = predict_temperature(df, model, sx, sy, grid_shape, year, device)
                    avg_temp = np.mean(pred)
                    st.write(f"**Average Predicted Temperature:** `{avg_temp:.2f} °C`")

                    if "Temperature_C" in df.columns:
                        y_real = df["Temperature_C"].values.reshape(grid_shape[1], grid_shape[0]).T
                    else:
                        y_real = pred

                    plot = generate_comparison_plot(y_real, pred, year, grid_shape)
                    st.image(plot, caption=f"Real vs Predicted for {location_name}")

                    df_out = df.copy()
                    df_out["Input_Year"] = year
                    df_out["Predicted_Temperature_C"] = pred.flatten()
                    csv = df_out.to_csv(index=False).encode("utf-8")
                    st.download_button("📄 Download Predicted CSV", csv, file_name=f"{location_name}_prediction.csv")

                    results.append((location_name, avg_temp))
                except Exception as e:
                    st.error(f"❌ Error processing {file.name}: {str(e)}")

        if results:
            results.sort(key=lambda x: x[1], reverse=True)
            st.success(f"🏆 Best Location: {results[0][0]} ({results[0][1]:.2f} °C)")
            df_results = pd.DataFrame(results, columns=["Location", "Avg Temperature (°C)"])
            st.subheader("📊 Ranked Summary")
            st.dataframe(df_results)

# ---------------- Optimization Tab ----------------
with tab2:
    opt_files = st.file_uploader("📁 Upload Files for Optimization", type="csv", accept_multiple_files=True, key="opt")
    if st.button("⚖️ Run Optimization") and opt_files:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, sx, sy, grid_shape = load_model(model_path, device)
        all_results = []

        for file in opt_files:
            df = pd.read_csv(file)
            location_name = os.path.splitext(file.name)[0]
            pred = predict_temperature(df, model, sx, sy, grid_shape, year, device)
            avg_temp = np.mean(pred)
            all_results.append((location_name, avg_temp, pred, df))

        all_results.sort(key=lambda x: x[1], reverse=True)
        best = all_results[0]
        st.success(f"🏆 Optimized Best Location: {best[0]} with {best[1]:.2f} °C")

        df_out = best[3].copy()
        df_out["Input_Year"] = year
        df_out["Predicted_Temperature_C"] = best[2].flatten()
        csv_opt = df_out.to_csv(index=False).encode("utf-8")
        st.download_button("📄 Download Optimized Prediction CSV", csv_opt, file_name=f"{best[0]}_optimized_prediction.csv")

        if "Temperature_C" in df_out.columns:
            y_real = df_out["Temperature_C"].values.reshape(grid_shape[1], grid_shape[0]).T
        else:
            y_real = best[2]

        opt_plot = generate_comparison_plot(y_real, best[2], year, grid_shape)
        st.image(opt_plot, caption=f"Optimization Plot for {best[0]}")

# ---------------- Chat Assistant ----------------
with tab3:
    st.subheader("🤖 Ask about results or sites")
    q = st.text_input("Ask a question (e.g., best site, average temp):")
    if q and 'results' in locals():
        if "best" in q.lower():
            st.info(f"✅ Best site is {results[0][0]} with {results[0][1]:.2f} °C")
        elif "average" in q.lower():
            st.info("\n".join([f"{loc}: {temp:.2f} °C" for loc, temp in results]))
        elif "lowest" in q.lower():
            st.info(f"❄️ Lowest site is {results[-1][0]} with {results[-1][1]:.2f} °C")
        else:
            st.warning("💡 Try asking: 'best site', 'average temperature', or 'lowest temperature'")
    elif q:
        st.warning("⚠️ Run predictions first to enable questions.")