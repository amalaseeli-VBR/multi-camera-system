import cv2
import os
from datetime import datetime

# ----------- SETTINGS -----------
camera_ids = [0, 1, 2]  # Change to your actual camera indices
save_folder = 'captured_images'
os.makedirs(save_folder, exist_ok=True)

# Initialize video captures
cameras = [cv2.VideoCapture(cam_id) for cam_id in camera_ids]

# Set resolution (optional)
for cam in cameras:
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Press SPACE to capture synchronized images, ESC to quit.")

while True:
    frames = []
    for cam in cameras:
        ret, frame = cam.read()
        if not ret:
            print("Failed to grab frame from one of the cameras.")
            break
        frames.append(frame)

    # Display all frames side-by-side
    if all(f is not None for f in frames):
        stacked = cv2.hconcat([cv2.resize(f, (480, 360)) for f in frames])
        cv2.imshow('Multi-Cam Live Feed', stacked)

    key = cv2.waitKey(1)

    if key == 27:  # ESC to quit
        break
    elif key == 32:  # SPACE to capture
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        for i, frame in enumerate(frames):
            filename = os.path.join(save_folder, f"camera_{i}_{timestamp}.jpg")
            cv2.imwrite(filename, frame)
            print(f"Saved: {filename}")

# Release cameras and close windows
for cam in cameras:
    cam.release()
cv2.destroyAllWindows()
