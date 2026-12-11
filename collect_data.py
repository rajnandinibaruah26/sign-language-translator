import csv
import os
import time
import urllib.request
from collections import Counter

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

DATA_PATH = os.path.join("data", "keypoints.csv")
MODEL_PATH = os.path.join("models", "hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

SAMPLES_PER_BURST = 100
COUNTDOWN_SECONDS = 1.5

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (0, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (0, 13), (13, 14), (14, 15), (15, 16), # Ring
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (5, 9), (9, 13), (13, 17),             # Palm
]


def ensure_setup():
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    if not os.path.exists(MODEL_PATH):
        print("Downloading hand_landmarker.task model (~7.5 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model downloaded!")

    if not os.path.exists(DATA_PATH):
        header = ["label"] + [f"{axis}{i}" for i in range(21) for axis in ("x", "y")]
        with open(DATA_PATH, "w", newline="") as f:
            csv.writer(f).writerow(header)


def load_existing_counts():
    counts = Counter()
    if os.path.exists(DATA_PATH):
        with open(DATA_PATH, "r", newline="") as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                if row:
                    counts[row[0]] += 1
    return counts


def normalize_landmarks(hand_landmarks):
    wrist_x, wrist_y = hand_landmarks[0].x, hand_landmarks[0].y
    coords = []
    for lm in hand_landmarks:
        coords.append(lm.x - wrist_x)
        coords.append(lm.y - wrist_y)
    max_val = max(abs(v) for v in coords) or 1.0
    return [v / max_val for v in coords]


def draw_hand(frame, hand_landmarks):
    h, w, _ = frame.shape
    points = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (0, 255, 0), 2)
    for x, y in points:
        cv2.circle(frame, (x, y), 4, (255, 0, 128), -1)


def main():
    ensure_setup()
    counts = load_existing_counts()

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    last_ts = 0
    recording_label = None
    countdown_end = 0.0
    samples_remaining = 0

    with vision.HandLandmarker.create_from_options(options) as detector:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            timestamp_ms = max(last_ts + 1, int(time.perf_counter() * 1000))
            last_ts = timestamp_ms
            result = detector.detect_for_video(mp_image, timestamp_ms)

            hand_landmarks = None
            if result.hand_landmarks:
                hand_landmarks = result.hand_landmarks[0]
                draw_hand(frame, hand_landmarks)

            # Status banner
            if recording_label is None:
                status_text = "Press A-Z ONCE to record 100 frames | ESC to quit"
                color = (255, 255, 255)
            else:
                now = time.time()
                if now < countdown_end:
                    status_text = f"Get ready for '{recording_label}'... {countdown_end - now:.1f}s (SPACE to cancel)"
                    color = (0, 255, 255)
                else:
                    captured = SAMPLES_PER_BURST - samples_remaining
                    if hand_landmarks:
                        features = normalize_landmarks(hand_landmarks)
                        with open(DATA_PATH, "a", newline="") as f:
                            csv.writer(f).writerow([recording_label] + features)
                        counts[recording_label] += 1
                        samples_remaining -= 1
                        captured += 1
                        status_text = f"RECORDING '{recording_label}': {captured}/{SAMPLES_PER_BURST}"
                        color = (0, 255, 0)
                        if samples_remaining <= 0:
                            print(f"Finished '{recording_label}' (Total: {counts[recording_label]})")
                            recording_label = None
                    else:
                        status_text = f"Show hand for '{recording_label}' ({captured}/{SAMPLES_PER_BURST})"
                        color = (0, 165, 255)

            cv2.putText(frame, status_text, (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
            recorded_summary = "Recorded: " + (", ".join(f"{k}:{v}" for k, v in sorted(counts.items())) or "None")
            cv2.putText(frame, recorded_summary[:70], (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

            cv2.imshow("Sign Language Data Collector", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == 27:  # ESC
                break
            elif key == 32 and recording_label is not None:  # SPACE cancels burst
                recording_label = None
            elif recording_label is None and (
                (ord("a") <= key <= ord("z")) or (ord("A") <= key <= ord("Z"))
            ):
                recording_label = chr(key).upper()
                countdown_end = time.time() + COUNTDOWN_SECONDS
                samples_remaining = SAMPLES_PER_BURST

    cap.release()
    cv2.destroyAllWindows()
    print("\nSaved samples summary:", dict(sorted(counts.items())))


if __name__ == "__main__":
    main()