import cv2
import os
from datetime import datetime

BRIO_INDEX = 1

TARGET_WIDTH = 4096
TARGET_HEIGHT = 2160

SAVE_DIR = "test_captures"
os.makedirs(SAVE_DIR, exist_ok=True)


print("=" * 60)
print("SmartCane - Logitech BRIO 4K Test")
print("=" * 60)

print(f"\nOpening Logitech BRIO (camera index {BRIO_INDEX})...")

cap = cv2.VideoCapture(BRIO_INDEX, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("ERROR: Could not open Logitech BRIO.")
    raise SystemExit


# IMPORTANT:
# Request MJPEG before requesting 4K.
cap.set(
    cv2.CAP_PROP_FOURCC,
    cv2.VideoWriter_fourcc(*"MJPG")
)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, TARGET_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, TARGET_HEIGHT)

print("Requested:", TARGET_WIDTH, "x", TARGET_HEIGHT)

# Let the camera settle.
for _ in range(15):
    ret, frame = cap.read()

if not ret or frame is None:
    print("ERROR: Could not receive a frame.")
    cap.release()
    raise SystemExit


height, width = frame.shape[:2]

print("\nCamera response:")
print(f"Actual resolution: {width} x {height}")

if width == TARGET_WIDTH and height == TARGET_HEIGHT:
    print("\nSUCCESS! Logitech BRIO is delivering TRUE 4K.")
else:
    print("\nWARNING: Requested 4K but received a different resolution.")


print("\nPress:")
print("  S = save a 4K image")
print("  Q = quit")

while True:

    ret, frame = cap.read()

    if not ret:
        print("ERROR: Frame capture failed.")
        break

    current_height, current_width = frame.shape[:2]

    display_frame = frame.copy()

    cv2.putText(
        display_frame,
        f"Resolution: {current_width} x {current_height}",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Logitech BRIO - SmartCane 4K Test", display_frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s"):

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        filename = os.path.join(
            SAVE_DIR,
            f"brio_4k_{timestamp}.jpg"
        )

        success = cv2.imwrite(
            filename,
            frame,
            [
                cv2.IMWRITE_JPEG_QUALITY,
                100
            ]
        )

        if success:

            file_size = os.path.getsize(filename)

            print("\nIMAGE SAVED")
            print("------------------------------")
            print("File:", filename)
            print("Resolution:", f"{current_width} x {current_height}")
            print(f"File size: {file_size / (1024 * 1024):.2f} MB")
            print("------------------------------")

        else:
            print("ERROR: Could not save image.")

    elif key == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()

print("\nCamera released.")
print("Test completed.")