import os
import pandas as pd
from tqdm import tqdm

folder_5yr = r"C:\Users\User\Desktop\Data_Surrogate_Model\5Year\FINE GRIDDING_20_11"
folder_15yr = r"C:\Users\User\Desktop\Data_Surrogate_Model\15Year\FINE GRIDDING_20_11"
folder_25yr = r"C:\Users\User\Desktop\Data_Surrogate_Model\25Year\FINE GRIDDING_20_11"
output_folder = r"C:\Users\User\Desktop\Data_Surrogate_Model\Full_time_data_20x11"
os.makedirs(output_folder, exist_ok=True)

file_list = sorted([f for f in os.listdir(folder_25yr) if f.endswith(".csv")])

for file_name in tqdm(file_list, desc="Merging 5, 15, and 25 year files"):
    try:
        path_5 = os.path.join(folder_5yr, file_name)
        path_15 = os.path.join(folder_15yr, file_name)
        path_25 = os.path.join(folder_25yr, file_name)
   
        df_5 = pd.read_csv(path_5)
        df_15 = pd.read_csv(path_15)
        df_25 = pd.read_csv(path_25)

        df_5["Time_Years"] = 5
        df_15["Time_Years"] = 15
        df_25["Time_Years"] = 25
        
        merged_df = pd.concat([df_5, df_15, df_25], ignore_index=True)
        
        out_path = os.path.join(output_folder, file_name)
        merged_df.to_csv(out_path, index=False)

    except Exception as e:
        print(f" Failed to process {file_name}: {e}")

print("\n All files merged successfully!")
print(f" Merged files saved in: {output_folder}")
