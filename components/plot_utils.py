# ----------------------------------------
# 🔧 plot_utils.py
# ----------------------------------------
import numpy as np
import matplotlib.pyplot as plt
from io import BytesIO
import torch


# ============================================================
#  POWER CURVE WITH CONSTANT TinJ / Tprod (from YEAR 1)
# ============================================================
def compute_power_curve(df, prediction_agent, years_range,
                        flow_rate_m3_day):
    """
    TinJ and Tprod are calculated ONLY from year 1 prediction.
    Then they remain constant for every year.
    """

    # --- Predict Year 1 to extract TinJ & Tprod ---
    pred1, _ = prediction_agent.run(df.copy(), year=1)
    pred1_grid = pred1.reshape(prediction_agent.grid_shape)

    # Bottom = cold region → injection
    bottom_strip = pred1_grid[0:3, :]
    
    # Top = hot region → production
    top_strip = pred1_grid[-3:, :]

    TinJ_const = float(np.mean(bottom_strip))
    Tprod_const = float(np.mean(top_strip))

    # Phase properties
    rho = 1129
    cp = 4200
    flow_rate_kg_s = flow_rate_m3_day * rho / 86400

    years = []
    pwrs = []

    # --- Power is constant for each year ---
    deltaT = Tprod_const - TinJ_const
    power = (cp * flow_rate_kg_s * deltaT) / 1e6

    for year in years_range:
        years.append(year)
        pwrs.append(power)

    return years, pwrs, TinJ_const, Tprod_const


# ============================================================
#  SMALL CLEAN POWER PLOT (for Streamlit)
# ============================================================
def plot_power_curve(years, power_values):
    plt.figure(figsize=(5, 3))
    plt.plot(years, power_values, marker="o", color="darkred", linewidth=2)
    plt.title("Predicted Power Output Over Time")
    plt.xlabel("Year")
    plt.ylabel("Power (MW)")
    plt.grid(True)

    buf = BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png", dpi=250)
    buf.seek(0)
    plt.close()
    return buf

# ============================================================
#  PREDICTION HEATMAP (auto-scales, with safe fallback)
# ============================================================
def plot_prediction_only(pred, year):
    import matplotlib.pyplot as plt
    import numpy as np
    from io import BytesIO

    # Rotate just for display (as you wanted: cold left / hot right)
    rotated_pred = np.rot90(pred, k=1)

    # --- Auto-range from data (robust to outliers) ---
    vmin = np.percentile(rotated_pred, 2)
    vmax = np.percentile(rotated_pred, 98)

    # Safety: if range is degenerate or crazy, fall back to your original window
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin >= vmax:
        vmin, vmax = 40.0, 88.0

    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    im = ax.imshow(
        rotated_pred,
        cmap="inferno",
        origin="lower",
        aspect="auto",
        vmin=vmin, vmax=vmax,
    )
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Temperature (°C)")

    ax.set_xlabel("Y Grid")
    ax.set_ylabel("X Grid")
    ax.set_title(f"Predicted Temperature – Year {year}")

    buf = BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    plt.close(fig)
    return buf
    
def plot_spacing_results(results):
    import matplotlib.pyplot as plt
    from io import BytesIO

    spacings = [r["spacing_m"] for r in results]
    powers = [r["power_MW"] for r in results]

    fig, ax = plt.subplots(figsize=(8,5))
    ax.plot(spacings, powers, "o-", color="purple")
    ax.set_xlabel("Well Spacing (m)")
    ax.set_ylabel("Power (MW)")
    ax.set_title("Optimization: Power vs Well Spacing")
    ax.grid(True)

    buf = BytesIO()
    plt.savefig(buf, format="png", dpi=300)
    buf.seek(0)
    plt.close()
    return buf