# ---------------------------------------------
# optimization_agent.py  (FIXED)
# ---------------------------------------------
import numpy as np
import pandas as pd

class OptimizationAgent:
    def __init__(self, prediction_agent, meters_x=1500, meters_y=200):
        self.prediction_agent = prediction_agent
        self.meters_x = meters_x
        self.meters_y = meters_y

    def compute_power(self, Tinj, Tprod, flow_rate_m3_day=236):
        rho = 1129
        c_p = 4200
        flow_rate_kg_s = flow_rate_m3_day * rho / 86400
        delta_T = Tprod - Tinj
        return (c_p * flow_rate_kg_s * delta_T) / 1e6

    def run_spacing_study(self, df, year, spacings_m):
        H, W = self.prediction_agent.grid_shape
        meters_per_cell_x = self.meters_x / W

        results = []
        prediction, avg_temp = self.prediction_agent.run(df, year)

        for spacing in spacings_m:

            prod_col = int(spacing / meters_per_cell_x)
            prod_col = min(prod_col, W - 1)

            Tinj = 40.0
            Tprod = float(np.mean(prediction[:, prod_col]))
            power = self.compute_power(Tinj, Tprod)

            results.append({
                "spacing_m": spacing,
                "prod_col": prod_col,
                "Tinj": Tinj,
                "Tprod": Tprod,
                "power_MW": power
            })

        # sort: best → worst
        results.sort(key=lambda x: x["power_MW"], reverse=True)
        return results

    # ------------------------------------------------------
    # NEW: Wrapper so QA tab can call optim_agent.run(...)
    # ------------------------------------------------------
    def run(self, df, year=1, spacings=None):
        if spacings is None:
            spacings = [500, 600, 700, 800, 900, 1000, 1100, 1200, 1300]

        results = self.run_spacing_study(df, year, spacings)

        # convert to DATAFRAME so Streamlit can display
        return pd.DataFrame(results)