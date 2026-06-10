import cv2
import time
import subprocess

# -----------------------------
# Play macOS system sound
# -----------------------------
def play_beep():
    subprocess.Popen(
        ["afplay", "/System/Library/Sounds/Ping.aiff"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

print("OpenCV Version:", cv2.__version__)

# -----------------------------
# Open Camera
# -----------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot access webcam.")

print("Camera started.")
print("Press 'q' to quit.")

# Read initial frames
ret, frame1 = cap.read()
ret, frame2 = cap.read()

if not ret:
    cap.release()
    raise RuntimeError("Failed to read camera frames.")

# Alert settings
last_alert_time = 0
alert_cooldown = 2  # seconds

try:
    while True:

        # Difference between frames
        diff = cv2.absdiff(frame1, frame2)

        gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

        blur = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )

        _, thresh = cv2.threshold(
            blur,
            20,
            255,
            cv2.THRESH_BINARY
        )

        thresh = cv2.dilate(
            thresh,
            None,
            iterations=3
        )

        contours, _ = cv2.findContours(
            thresh,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        motion_detected = False

        for contour in contours:

            area = cv2.contourArea(contour)

            if area < 1500:
                continue

            motion_detected = True

            x, y, w, h = cv2.boundingRect(contour)

            cv2.rectangle(
                frame1,
                (x, y),
                (x + w, y + h),
                (0, 0, 255),
                2
            )

            cv2.putText(
                frame1,
                f"Area: {int(area)}",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1
            )

        # Motion alert
        if motion_detected:

            cv2.putText(
                frame1,
                "MOTION DETECTED",
                (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                3
            )

            current_time = time.time()

            if current_time - last_alert_time > alert_cooldown:
                play_beep()
                last_alert_time = current_time

        else:

            cv2.putText(
                frame1,
                "NO MOTION",
                (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                3
            )

        # Timestamp
        timestamp = time.strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        cv2.putText(
            frame1,
            timestamp,
            (10, frame1.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        cv2.imshow(
            "Live Motion Detector",
            frame1
        )

        # Shift frames
        frame1 = frame2
        ret, frame2 = cap.read()

        if not ret:
            break

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    cap.release()
    cv2.destroyAllWindows()

    print("Camera released.")