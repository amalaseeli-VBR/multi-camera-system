import numpy as np

# Load the .npz file
data = np.load('calibration_results.npz')

# List all items stored
print("Keys stored in calibration_results.npz:")
print(data.files)

# View each camera's intrinsic matrix and distortion coefficients
print("\nCamera 1 Intrinsic Matrix (mtx1):")
print(data['mtx1'])

print("\nCamera 1 Distortion Coefficients (dist1):")
print(data['dist1'])

print("\nCamera 2 Intrinsic Matrix (mtx2):")
print(data['mtx2'])

print("\nCamera 2 Distortion Coefficients (dist2):")
print(data['dist2'])

print("\nCamera 3 Intrinsic Matrix (mtx3):")
print(data['mtx3'])

print("\nCamera 3 Distortion Coefficients (dist3):")
print(data['dist3'])
