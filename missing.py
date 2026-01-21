import os

folder_path = r"D:\194_111_5yrs"  
actual_files = os.listdir(folder_path)
actual_file_names = {os.path.splitext(f)[0] for f in actual_files}
expected_files = []
for perm in range(2, 101):  
    for poro in range(2, 101):  
        fname = f"PERMX_{perm}_PORO_{poro}"
        expected_files.append(fname)

missing_files = [f for f in expected_files if f not in actual_file_names]
print(f"Missing files ({len(missing_files)} total):")
for f in missing_files:
    print(f)

with open("missing_files_list.txt", "w") as f:
    for file in missing_files:
        f.write(file + "\n")