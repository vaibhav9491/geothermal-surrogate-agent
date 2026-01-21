import os
import glob
import pandas as pd
import numpy as np

# 🔹 1. CHANGE THIS: your folder with CSV files
folder_path = r"C:\Users\User\Desktop\Data_Surrogate_Model\Full_time_data_194x111"

# 🔹 2. Do you want to overwrite the original files?
OVERWRITE_ORIGINAL = True   # set to False if you want *_fixed.csv copies

# 🔹 3. Max neighbour distance to search
MAX_RADIUS = 10


def find_porosity_column(df):
    """
    Try to find the 'Porosity_Frac' column, ignoring spaces and case.
    """
    normalized = {col: col.strip().lower() for col in df.columns}
    for col, norm in normalized.items():
        if norm == "porosity_frac":
            return col
    return None


def get_replacement_value(series, pos, max_radius=MAX_RADIUS):
    """
    For a given position in `series`, find neighbouring values and return
    an average that is < 1. Only uses neighbours with Porosity_Frac <= 1.
    If no suitable neighbours found, returns 0.99.
    """
    n = len(series)

    for radius in range(1, max_radius + 1):
        neighbors = []

        for offset in range(1, radius + 1):
            left = pos - offset
            right = pos + offset

            if 0 <= left < n:
                val_left = series.iloc[left]
                if pd.notna(val_left) and val_left <= 1:
                    neighbors.append(val_left)

            if 0 <= right < n:
                val_right = series.iloc[right]
                if pd.notna(val_right) and val_right <= 1:
                    neighbors.append(val_right)

        if neighbors:
            new_val = float(np.mean(neighbors))
            if new_val < 1:
                return new_val

    # Fallback if we cannot get < 1 from neighbours
    return 0.99


print(f"🔍 Scanning folder: {folder_path}")
csv_files = glob.glob(os.path.join(folder_path, "*.csv"))
print(f"   Found {len(csv_files)} CSV files.\n")

for file_path in csv_files:
    file_name = os.path.basename(file_path)
    print(f"📄 Processing file: {file_name}")

    try:
        df = pd.read_csv(file_path)
    except Exception as e:
        print(f"   ❌ Could not read file: {e}")
        continue

    # Strip whitespace from column names
    df.columns = [c.strip() for c in df.columns]

    poro_col = find_porosity_column(df)
    if poro_col is None:
        print("   ⚠️ No 'Porosity_Frac' column found (even with spaces/case ignored). Skipping.")
        continue

    # Force Porosity_Frac to numeric
    df[poro_col] = pd.to_numeric(df[poro_col], errors="coerce")

    # Reset index to have clean 0..n-1
    df = df.reset_index(drop=True)
    poro = df[poro_col].copy()

    # Count bad values before
    before_bad = (poro > 1).sum()
    print(f"   🔢 Rows with {poro_col} > 1 BEFORE fix: {before_bad}")

    if before_bad == 0:
        print("   ✅ Nothing to fix in this file.\n")
        continue

    # Positions of bad values
    bad_positions = list(poro[poro > 1].index)

    # Fix each bad value
    for pos in bad_positions:
        old_val = poro.iloc[pos]
        new_val = get_replacement_value(poro, pos)
        poro.iloc[pos] = new_val

        excel_row = pos + 2  # +1 for 0-based index, +1 for header row
        print(
            f"      Row {excel_row}: {old_val:.6f} → {new_val:.6f} "
            f"(ensured < 1)"
        )

    # Put fixed series back into dataframe
    df[poro_col] = poro

    # Double-check after
    after_bad = (df[poro_col] > 1).sum()
    print(f"   🔁 Rows with {poro_col} > 1 AFTER fix: {after_bad}")

    # Decide output path
    if OVERWRITE_ORIGINAL:
        out_path = file_path
    else:
        out_path = file_path.replace(".csv", "_fixed.csv")

    df.to_csv(out_path, index=False)
    print(f"   💾 Saved fixed file to: {out_path}\n")

print("✅ Done processing all files.")
