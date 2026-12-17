import cv2

from camera_manager import CameraManager


def main():

    camera = CameraManager()

    if not camera.open():
        print("Could not start camera.")
        return

    print()
    print("Camera is running.")
    print("Press Q to quit.")

    while True:

        success, frame = camera.read()

        if not success:

            print("Camera failure detected.")

            if camera.reconnect():
                print("Camera successfully reconnected.")
                continue

            print("Reconnect failed.")
            break

        cv2.putText(
            frame,
            "SmartCane - Logitech BRIO",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow(
            "SmartCane Camera",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

    camera.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()