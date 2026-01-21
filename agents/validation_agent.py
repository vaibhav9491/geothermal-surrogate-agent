# agents/validation_agent.py
"""
Validation Agent — performs data integrity and compliance checks
before or after predictions to ensure quality and consistency.
"""

import numpy as np
import pandas as pd


class ValidationAgent:
    """
    Validates input geothermal data, model predictions, and outputs.
    """

    def __init__(self):
        self.validation_log = []

    # ------------------------------------------------
    # 1️⃣ Validate Input CSV
    # ------------------------------------------------
    def validate_input_data(self, df: pd.DataFrame) -> bool:
        """Check if the required columns exist and are valid."""
        required_cols = ["Porosity_Frac", "Permeability_mD"]
        missing = [col for col in required_cols if col not in df.columns]

        if missing:
            self.validation_log.append(f"❌ Missing columns: {missing}")
            return False

        # Check for NaN values
        if df[required_cols].isnull().values.any():
            self.validation_log.append("⚠️ NaN values detected in input data.")
            return False

        # Value sanity checks
        if (df["Porosity_Frac"] < 0).any() or (df["Porosity_Frac"] > 1).any():
            self.validation_log.append("❌ Porosity must be between 0 and 1.")
            return False

        if (df["Permeability_mD"] <= 0).any():
            self.validation_log.append("⚠️ Non-positive permeability detected.")
            return False

        self.validation_log.append("✅ Input data validated successfully.")
        return True

    # ------------------------------------------------
    # 2️⃣ Validate Model Predictions
    # ------------------------------------------------
    def validate_predictions(self, prediction: np.ndarray) -> bool:
        """Ensure predictions fall within realistic geothermal ranges."""
        if prediction is None or len(prediction) == 0:
            self.validation_log.append("❌ Empty prediction array.")
            return False

        min_temp, max_temp = np.min(prediction), np.max(prediction)
        if not (0 <= min_temp <= 500 and 0 <= max_temp <= 500):
            self.validation_log.append(f"⚠️ Temperature out of bounds: {min_temp:.2f} - {max_temp:.2f} °C")
            return False

        self.validation_log.append(f"✅ Prediction range looks valid ({min_temp:.2f} - {max_temp:.2f} °C).")
        return True

    # ------------------------------------------------
    # 3️⃣ Validate Output Consistency
    # ------------------------------------------------
    def validate_output_consistency(self, df_out: pd.DataFrame) -> bool:
        """Ensure output CSVs have consistent structure."""
        expected_cols = ["Porosity_Frac", "Permeability_mD", "Input_Year", "Predicted_Temperature_C"]

        for col in expected_cols:
            if col not in df_out.columns:
                self.validation_log.append(f"⚠️ Missing expected output column: {col}")
                return False

        self.validation_log.append("✅ Output structure validated successfully.")
        return True

    # ------------------------------------------------
    # 4️⃣ Summary Report
    # ------------------------------------------------
    def get_validation_report(self) -> str:
        """Return formatted validation log."""
        return "\n".join(self.validation_log) if self.validation_log else "No validations performed yet."