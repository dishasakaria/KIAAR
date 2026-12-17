import cv2
import numpy as np

def check_lighting(frame, threshold):
    if frame is None:
        return 0.0, 0.0, "INVALID_FRAME"

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    return brightness, contrast, (
        "LOW_LIGHT" if brightness < threshold else "OK"
    )
