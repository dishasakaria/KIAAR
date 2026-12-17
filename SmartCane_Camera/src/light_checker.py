import cv2


class LightChecker:
    """
    Determines whether the current camera frame
    has sufficient lighting for image capture.
    """

    def __init__(
        self,
        minimum_brightness=60.0,
        minimum_contrast=20.0,
        maximum_dark_pixel_percentage=70.0
    ):
        self.minimum_brightness = minimum_brightness
        self.minimum_contrast = minimum_contrast
        self.maximum_dark_pixel_percentage = (
            maximum_dark_pixel_percentage
        )

    def analyze(self, frame):
        """
        Analyze lighting in a camera frame.

        Returns:
            dict containing brightness, contrast,
            dark pixel percentage and capture decision.
        """

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        brightness = float(gray.mean())

        contrast = float(gray.std())

        dark_pixels = (gray < 40).sum()

        total_pixels = gray.size

        dark_pixel_percentage = (
            dark_pixels / total_pixels
        ) * 100

        sufficient_light = (
            brightness >= self.minimum_brightness
            and
            contrast >= self.minimum_contrast
            and
            dark_pixel_percentage <=
            self.maximum_dark_pixel_percentage
        )

        return {
            "brightness": brightness,
            "contrast": contrast,
            "dark_pixel_percentage": dark_pixel_percentage,
            "sufficient_light": sufficient_light
        }