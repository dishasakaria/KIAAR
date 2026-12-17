import cv2
import os
from datetime import datetime

# -----------------------------
# Configuration
# -----------------------------
TARGET_WIDTH = 4096
TARGET_HEIGHT = 2160

SAVE_DIR = "test_captures"
os.makedirs(SAVE_DIR, exist_ok=True)


def find_cameras(max_cameras=10):
    """Find cameras visible to OpenCV."""
    cameras = []

    for index in range(max_cameras):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)

        if cap.isOpened():
            ret, frame = cap.read()

            if ret and frame is not None:
                height, width = frame.shape[:2]
                cameras.append((index, width, height))

            cap.release()

    return cameras


def open_camera(index):
    """Open camera and request 4K MJPEG."""
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {index}")

    # Request MJPEG first.
    # This is important for high-resolution USB webcam modes.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

    # Request highest target resolution.
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, TARGET_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, TARGET_HEIGHT)

    # Read a few frames to allow the camera to settle.
    for _ in range(10):
        ret, frame = cap.read()

        if not ret:
            continue

    if frame is None:
        cap.release()
        raise RuntimeError("Camera opened but no frame was received.")

    actual_height, actual_width = frame.shape[:2]

    return cap, frame, actual_width, actual_height


def main():
    print("=" * 60)
    print("SmartCane - Logitech Brio Camera Test")
    print("=" * 60)

    print("\nSearching for cameras...")

    cameras = find_cameras()

    if not cameras:
        print("\nERROR: No camera detected.")
        return

    print("\nCameras detected:")

    for index, width, height in cameras:
        print(f"  Camera {index}: {width} x {height}")

    # For this first test, use the first detected camera.
    camera_index = cameras[0][0]

    print(f"\nOpening camera index {camera_index}...")
    print(f"Requesting: {TARGET_WIDTH} x {TARGET_HEIGHT}")

    try:
        cap, frame, width, height = open_camera(camera_index)
    except RuntimeError as e:
        print(f"\nERROR: {e}")
        return

    print("\nCamera opened successfully.")
    print(f"ACTUAL resolution: {width} x {height}")

    if width == TARGET_WIDTH and height == TARGET_HEIGHT:
        print("SUCCESS: True 4K resolution received!")
    else:
        print(
            "WARNING: Camera did not provide the requested resolution."
        )

    print("\nControls:")
    print("  S = save current frame")
    print("  Q = quit")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("\nWARNING: Failed to read frame.")
            break

        # Display information on terminal
        cv2.putText(
            frame,
            f"Resolution: {frame.shape[1]}x{frame.shape[0]}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )

        cv2.imshow("SmartCane - Brio Test", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("s"):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(
                SAVE_DIR,
                f"brio_test_{timestamp}.jpg"
            )

            success = cv2.imwrite(
                filename,
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, 100]
            )

            if success:
                file_size = os.path.getsize(filename)

                print("\nIMAGE SAVED")
                print(f"File: {filename}")
                print(f"Resolution: {width} x {height}")
                print(f"Size: {file_size / (1024 * 1024):.2f} MB")
            else:
                print("\nERROR: Could not save image.")

        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    print("\nCamera released.")
    print("Test completed.")


if __name__ == "__main__":
    main()