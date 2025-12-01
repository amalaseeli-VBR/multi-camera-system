import cv2
import numpy as np
import os

# Configuration
CHECKERBOARD = (7, 7)  # Number of inner corners (columns, rows)
IMAGES_PER_CAMERA = 5
SAVE_DIR = 'calib_images'

# Generate 3D object points for checkerboard pattern
object_point = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
object_point[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)

# For storing calibration results
calibration_data = {}

# Calibrate each camera
for cam_id in range(3):
    objpoints = []  # 3D points in real world space
    imgpoints = []  # 2D points in image plane

    print(f"\n🎯 Calibrating Camera {cam_id}...")

    for i in range(IMAGES_PER_CAMERA):
        img_path = os.path.join(SAVE_DIR, f'camera_{cam_id}_{i}.jpg')
        img = cv2.imread(img_path)
        if img is None:
            print(f"  ❌ Failed to read {img_path}")
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ret, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, None)

        if ret:
            objpoints.append(object_point)
            corners_subpix = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1),
                        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
            imgpoints.append(corners_subpix)
        else:
            print(f"  ❌ Checkerboard not found in {img_path}")

    if len(objpoints) >= 3:
        ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)

        if ret:
            calibration_data[f'mtx{cam_id+1}'] = K
            calibration_data[f'dist{cam_id+1}'] = dist
            print(f"  ✅ Camera {cam_id} calibrated")
            print(f"  ▶ Intrinsic Matrix (K):\n{K}")
            print(f"  ▶ Distortion Coefficients:\n{dist.ravel()}")
        else:
            print(f"  ❌ Calibration failed for Camera {cam_id}")
    else:
        print(f"  ⚠️ Not enough valid images for Camera {cam_id} (found {len(objpoints)})")

# Save all calibration results
if calibration_data:
    np.savez('calibration_results.npz', **calibration_data)
    print("\n💾 Calibration data saved to 'calibration_results.npz'")
else:
    print("\n❌ Calibration failed for all cameras.")
