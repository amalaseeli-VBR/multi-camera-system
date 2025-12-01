
import numpy as np

# Load saved extrinsics
filename = 'extrinsic_parameters_cameras_1_2_3.npz'  # or 'extrinsic_parameters_partial_or_full.npz'
data = np.load(filename)

# Display all saved extrinsic parameters
print(f"\n📂 Extrinsic Parameters in '{filename}':\n")

for key in data.files:
    print(f"{key}:\n{data[key]}\n")