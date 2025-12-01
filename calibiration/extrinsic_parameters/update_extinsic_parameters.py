
import numpy as np

# Load saved extrinsics
filename = 'extrinsic_parameters_cameras_1_2_3.npz'  # or 'extrinsic_parameters_partial_or_full.npz'
data = np.load(filename)

# Display all saved extrinsic parameters
print(f"\n📂 Extrinsic Parameters in '{filename}':\n")
extinsic = dict(data.items())
print(extinsic)
for key in data.files:
    print(f"{key}:\n{data[key]}\n")

R1 = np.array([
    [ 0.91492659, -0.32264499,  0.24250681 ], 
    [ 0.09607581,  0.75765135, 0.64554928], 
    [ -0.39201885, -0.56733116,  0.72419374]
])

T1 = np.array([
    [80.37511304],
    [-41.26086388],
    [195.63884671]
]) 

# Update the dictionary
extinsic['R1'] = R1
extinsic['T1'] = T1

np.savez(filename, **extinsic)

print("✅ Updated R1, T1 and saved to:", filename)


