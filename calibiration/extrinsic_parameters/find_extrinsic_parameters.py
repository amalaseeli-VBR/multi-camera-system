def get_extrinsics_for_pair(camA_id, camB_id, imgA_path, imgB_path, intrinsics_file):
    import cv2, numpy as np

    CHECKERBOARD = (5, 3)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    # Load intrinsics
    data = np.load(intrinsics_file)
    mtxA, distA = data[f'mtx{camA_id}'], data[f'dist{camA_id}']
    mtxB, distB = data[f'mtx{camB_id}'], data[f'dist{camB_id}']

    # Load images
    imgA = cv2.imread(imgA_path)
    imgB = cv2.imread(imgB_path)
    if imgA is None or imgB is None:
        raise IOError("Image load failed")

    grayA = cv2.cvtColor(imgA, cv2.COLOR_BGR2GRAY)
    grayB = cv2.cvtColor(imgB, cv2.COLOR_BGR2GRAY)

    # Checkerboard points
    objp = np.zeros((CHECKERBOARD[0]*CHECKERBOARD[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)

    # Find corners
    retA, cornersA = cv2.findChessboardCorners(grayA, CHECKERBOARD, None)
    retB, cornersB = cv2.findChessboardCorners(grayB, CHECKERBOARD, None)

    if not (retA and retB):
        raise ValueError("Checkerboard detection failed")

    cornersA = cv2.cornerSubPix(grayA, cornersA, (11, 11), (-1, -1), criteria)
    cornersB = cv2.cornerSubPix(grayB, cornersB, (11, 11), (-1, -1), criteria)

    # Stereo calibration
    objpoints = [objp]
    imgpointsA = [cornersA]
    imgpointsB = [cornersB]

    ret, _, _, _, _, R, T, E, F = cv2.stereoCalibrate(
        objpoints, imgpointsA, imgpointsB,
        mtxA, distA, mtxB, distB,
        grayA.shape[::-1],
        criteria=criteria,
        flags=cv2.CALIB_FIX_INTRINSIC
    )

    if ret:
        print(f"✅ Extrinsics between Camera {camA_id} and Camera {camB_id}:")
        print("Rotation (R):\n", R)
        print("Translation (T):\n", T)
        np.savez(f"extrinsic_cam{camA_id}_cam{camB_id}.npz", R=R, T=T, E=E, F=F)
    else:
        print(f"❌ Calibration failed for pair: cam{camA_id}-cam{camB_id}")


get_extrinsics_for_pair(
    camA_id=1,
    camB_id=2,
    imgA_path=r'C:\Amala\Muti_camera_object_detection\calibiration\extrinsic_parameters\calibiration\extrinsic_parameters\captured_images\camera_1_20250519_174654.jpg',
    imgB_path=r'\C:\Amala\Muti_camera_object_detection\calibiration\extrinsic_parameters\captured_images\camera_2_20250519_174654.jpg',
    intrinsics_file='C:\Amala_working_dir\Customer_version\calibiration\Intrinsic_parameters\calibration_results.npz'
)

# get_extrinsics_for_pair(
#     camA_id=2,
#     camB_id=3,
#     imgA_path=r'C:\Amala\Muti_camera_object_detection\calibiration\extrinsic_parameters\captured_images\camera_1_20250519_174654.jpg',
#     imgB_path=r'C:\Amala\Muti_camera_object_detection\calibiration\extrinsic_parameters\captured_images\camera_2_20250519_174654.jpg',
#     intrinsics_file='C:\Amala\Muti_camera_object_detection\calibiration\Intrinsic_parameters\calibration_results.npz'
# )


