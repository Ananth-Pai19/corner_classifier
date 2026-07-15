"""
Minimal camera capture tool for dataset building.

- Opens the onboard camera and shows the live feed.
- SPACE  -> saves the current frame to ./captures/
- q/ESC  -> quits

Usage:
    python3 camera_capture.py
"""

import os
import subprocess

import cv2


def open_camera():
    cap = cv2.VideoCapture(2)
    if not cap.isOpened():
        print("Cannot open camera index 0. Trying index 2...")
        cap = cv2.VideoCapture(2)

    if not cap.isOpened():
        raise RuntimeError("Cannot open any camera index")

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_FPS, 15)
    print("Camera opened at 1080p / 15 FPS")
    return cap


def configure_camera_controls(camera_index):
    device_path = f"/dev/video{camera_index}"
    try:
        subprocess.run(["v4l2-ctl", "-d", device_path, "-c", "exposure_auto=3"], check=False)
        subprocess.run(["v4l2-ctl", "-d", device_path, "-c", "white_balance_temperature_auto=1"], check=False)
        print("Camera: Auto Exposure ON, Auto White Balance ON.")
    except Exception as e:
        print(f"Failed to configure camera controls: {e}")


def main():
    cap = open_camera()
    configure_camera_controls(0)

    save_dir = os.path.join(os.getcwd(), "captures")
    os.makedirs(save_dir, exist_ok=True)

    # Resume numbering from whatever is already in the folder instead of overwriting.
    existing = [f for f in os.listdir(save_dir) if f.startswith("capture_") and f.endswith(".jpg")]
    counter = len(existing) + 1

    print("Live feed running. SPACE = save frame, q/ESC = quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame from camera")
            break

        display_frame = frame.copy()
        cv2.putText(display_frame, f"Captured: {counter - 1}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow("Camera Feed", display_frame)
        key = cv2.waitKey(1) & 0xFF

        if key == 32:  # SPACE
            filename = os.path.join(save_dir, f"capture_{counter:04d}.jpg")
            cv2.imwrite(filename, frame)
            print(f"Saved {filename}")
            counter += 1
        elif key == ord('q') or key == 27:  # q or ESC
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()