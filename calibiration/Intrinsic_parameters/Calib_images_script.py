import cv2
import os

CAMERA_IDS =[0,1,2]
CHECKRBOARD = (7,7)
IMAGES_PER_CAMERA =5
SAVE_DIR = "calib_images"

os.makedirs(SAVE_DIR, exist_ok=True)

def capture_images_for_camera(cam_id, cam_name):
    cap = cv2.VideoCapture(cam_id)
    if not cap.isOpened():
        print(f"failed to open camera {cam_id}")
        return
    
    count = 0
    print(f"\n camera {cam_name} (ID: {cam_id})")
    print("▶️ Move the checkerboard. Press SPACE to save when detected. ESC to quit.")

    while count < IMAGES_PER_CAMERA:
        ret, frame = cap.read()
        if not ret:
            print("Frame not captured")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(gray, CHECKRBOARD, None)

        display = frame.copy()

        if found:
            cv2.drawChessboardCorners(display, CHECKRBOARD, corners, found)
            cv2.putText(display, "✅ Press SPACE to capture", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        else:
            cv2.putText(display, "❌ Checkerboard not detected", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

        cv2.imshow(f'Camera {cam_name}', display)
        key = cv2.waitKey(1)

        if key == 27:  # ESC
            print("🚪 Exiting camera view")
            break
        elif key == 32 and found:  # SPACE
            filename = os.path.join(SAVE_DIR, f'camera_{cam_id}_{count}.jpg')
            cv2.imwrite(filename, frame)
            print(f"💾 Saved: {filename}")
            count += 1

    cap.release()
    cv2.destroyAllWindows()

# === MAIN LOOP ===
for i, cam_id in enumerate(CAMERA_IDS):
    capture_images_for_camera(cam_id, cam_name=f"Camera {i + 1}")



