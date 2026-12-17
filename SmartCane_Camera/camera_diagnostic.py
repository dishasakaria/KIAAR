import cv2
import time

print("=" * 60)
print("SmartCane - Camera Diagnostic")
print("=" * 60)

for index in range(6):
    print(f"\nTesting camera index {index}...")

    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("  Could not open")
        cap.release()
        continue

    # Give Windows/camera a moment to initialize
    time.sleep(1)

    ret, frame = cap.read()

    if not ret or frame is None:
        print("  Opened, but no frame received")
        cap.release()
        continue

    height, width = frame.shape[:2]

    print(f"  Frame received: {width} x {height}")

    # Ask this camera for 4K
    cap.set(cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*"MJPG"))

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 4096)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 2160)

    time.sleep(1)

    ret, frame = cap.read()

    if ret and frame is not None:
        height, width = frame.shape[:2]
        print(f"  After 4K request: {width} x {height}")

        if width >= 3840 and height >= 2160:
            print("  *** POSSIBLE BRIO 4K ***")

    cap.release()

print("\n" + "=" * 60)
print("Diagnostic complete")
print("=" * 60)