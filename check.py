import os
import glob

folder_path = r"C:\Users\User\Desktop\Data_Surrogate_Model\Full_time_data_130x73"

# Delete only in this folder (no subfolders):
pattern = os.path.join(folder_path, "*_fixed.csv")

files = glob.glob(pattern)

print(f"Found {len(files)} files to delete.")

for f in files:
    print("Deleting:", f)
    os.remove(f)

print("Done.")
