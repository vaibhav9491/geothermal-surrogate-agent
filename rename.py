import os

# Set your folder path here
folder_path = r"C:\Users\User\Desktop\Data_Surrogate_Model\25Year\FINE GRIDDING_130_73"

for filename in os.listdir(folder_path):
    if filename.endswith(".csv"):
        # Remove the starting part
        new_name = filename.replace("Vilkyciai_poro_perm_temp_", "")
        
        # Replace 'Perm' with 'PERMX_' and 'Poro' with 'PORO_'
        new_name = new_name.replace("Perm", "PERMX_").replace("Poro", "PORO_")
        
        # Build full file paths
        old_path = os.path.join(folder_path, filename)
        new_path = os.path.join(folder_path, new_name)
        
        # Rename the file
        os.rename(old_path, new_path)
        print(f"Renamed: {filename} → {new_name}")

print("✅ All files renamed successfully!")
