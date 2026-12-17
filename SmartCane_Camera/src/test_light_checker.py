import cv2

from camera_manager import CameraManager
from light_checker import LightChecker


def main():

    camera = CameraManager()
    light_checker = LightChecker()

    if not camera.open():
        print("Could not start camera.")
        return

    print("Camera started.")
    print("Press Q to quit.")

    while True:

        success, frame = camera.read()

        if not success:
            print("Camera read failed.")
            break

        result = light_checker.analyze(frame)

        brightness = result["brightness"]
        contrast = result["contrast"]
        dark_pixels = result["dark_pixel_percentage"]
        sufficient = result["sufficient_light"]

        status = (
            "GOOD LIGHT"
            if sufficient
            else
            "LOW LIGHT - SKIP"
        )

        print(
            f"\rBrightness: {brightness:6.1f} | "
            f"Contrast: {contrast:6.1f} | "
            f"Dark pixels: {dark_pixels:5.1f}% | "
            f"{status}",
            end=""
        )

        cv2.putText(
            frame,
            status,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow(
            "SmartCane - Light Check",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

    print()

    camera.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()