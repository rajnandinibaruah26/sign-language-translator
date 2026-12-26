import os
import queue
import threading
import time
from collections import Counter, deque

import cv2
import joblib
import mediapipe as mp
import numpy as np
import pyttsx3
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

LANDMARKER_PATH = os.path.join("models", "hand_landmarker.task")
CLASSIFIER_PATH = os.path.join("models", "asl_classifier.pkl")

CONFIDENCE_THRESHOLD = 0.75   # Minimum confidence to accept a prediction
HOLD_DURATION = 1.2           # Seconds to hold a sign steady before adding it
COOLDOWN_DURATION = 0.8       # Pause after adding a letter to avoid duplicates
SMOOTHING_WINDOW = 7          # Majority vote over last N frames

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (0, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (0, 13), (13, 14), (14, 15), (15, 16), # Ring
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (5, 9), (9, 13), (13, 17),             # Palm
]


def tts_worker(speech_queue: queue.Queue):
    """Dedicated background thread for offline speech so video never freezes."""
    try:
        engine = pyttsx3.init()
        engine.setProperty("rate", 160)
    except Exception as e:
        print(f"TTS init failed: {e}")
        return

    while True:
        text = speech_queue.get()
        if text is None:
            break
        try:
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            print(f"TTS error: {e}")
        speech_queue.task_done()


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


def draw_broadcast_captions(frame, sentence, hold_letter=None, hold_progress=0.0):
    """Render clean, semi-transparent captions for Zoom / Meet / Teams."""
    h, w, _ = frame.shape
    display_text = sentence.strip()

    if not display_text and not (hold_letter and hold_progress > 0.15):
        return

    max_chars = 44 if w >= 960 else 28
    caption_str = display_text[-max_chars:]
    if hold_letter and hold_progress > 0.15:
        caption_str = f"{caption_str} [{hold_letter}...]" if caption_str else f"[{hold_letter}...]"

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.85 if w >= 960 else 0.65
    thickness = 2
    (text_w, text_h), baseline = cv2.getTextSize(caption_str, font, font_scale, thickness)

    pad_x, pad_y = 20, 14
    box_w = min(w - 30, text_w + pad_x * 2)
    box_h = text_h + baseline + pad_y * 2
    x1 = (w - box_w) // 2
    y2 = h - 22
    y1 = y2 - box_h
    x2 = x1 + box_w

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (90, 90, 90), 1)

    text_x = max(x1 + 10, x1 + (box_w - text_w) // 2)
    text_y = y1 + pad_y + text_h
    cv2.putText(
        frame, caption_str, (text_x, text_y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA
    )


def main():
    if not os.path.exists(CLASSIFIER_PATH):
        raise FileNotFoundError("Model not found. Run train_model.py first.")
    if not os.path.exists(LANDMARKER_PATH):
        raise FileNotFoundError("hand_landmarker.task not found. Run collect_data.py first.")

    model = joblib.load(CLASSIFIER_PATH)

    speech_queue = queue.Queue()
    tts_thread = threading.Thread(target=tts_worker, args=(speech_queue,), daemon=True)
    tts_thread.start()

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=LANDMARKER_PATH),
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

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    last_ts = 0
    recent_preds = deque(maxlen=SMOOTHING_WINDOW)
    sentence = ""

    candidate_letter = None
    hold_start_time = None
    cooldown_until = 0.0

    # Broadcast toggles
    show_skeleton_on_call = False
    show_captions_on_call = True

    cv2.namedWindow("Sign Language Translator (Controls)", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Sign Language Translator (Controls)", 800, 450)
    cv2.namedWindow("Sign Language Call Feed", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Sign Language Call Feed", 960, 540)

    try:
        with vision.HandLandmarker.create_from_options(options) as detector:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame = cv2.flip(frame, 1)
                h, w, _ = frame.shape
                broadcast_frame = frame.copy()

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                timestamp_ms = max(last_ts + 1, int(time.perf_counter() * 1000))
                last_ts = timestamp_ms
                result = detector.detect_for_video(mp_image, timestamp_ms)

                now = time.time()
                display_label = "-"
                confidence = 0.0
                hold_progress = 0.0

                if result.hand_landmarks:
                    hand_landmarks = result.hand_landmarks[0]
                    draw_hand(frame, hand_landmarks)
                    if show_skeleton_on_call:
                        draw_hand(broadcast_frame, hand_landmarks)

                    features = np.array(normalize_landmarks(hand_landmarks)).reshape(1, -1)
                    probs = model.predict_proba(features)[0]
                    best_idx = int(np.argmax(probs))
                    pred_label = model.classes_[best_idx]
                    confidence = float(probs[best_idx])

                    if confidence >= CONFIDENCE_THRESHOLD:
                        recent_preds.append(pred_label)
                        display_label = Counter(recent_preds).most_common(1)[0][0]

                        if now >= cooldown_until:
                            if display_label == candidate_letter:
                                elapsed = now - hold_start_time
                                hold_progress = min(elapsed / HOLD_DURATION, 1.0)
                                if elapsed >= HOLD_DURATION:
                                    sentence += display_label
                                    candidate_letter = None
                                    hold_start_time = None
                                    cooldown_until = now + COOLDOWN_DURATION
                                    recent_preds.clear()
                            else:
                                candidate_letter = display_label
                                hold_start_time = now
                    else:
                        candidate_letter = None
                        hold_start_time = None
                else:
                    recent_preds.clear()
                    candidate_letter = None
                    hold_start_time = None

                # --- Render Clean Call Feed Window (for OBS Window Capture) ---
                if show_captions_on_call:
                    draw_broadcast_captions(
                        broadcast_frame,
                        sentence,
                        hold_letter=candidate_letter,
                        hold_progress=hold_progress,
                    )
                cv2.imshow("Sign Language Call Feed", broadcast_frame)

                # --- Render Local Control Window HUD ---
                cv2.rectangle(frame, (0, 0), (w, 85), (25, 25, 25), -1)
                cv2.putText(
                    frame,
                    f"Sign: {display_label} ({confidence * 100:.0f}%)",
                    (15, 38),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 180),
                    2,
                )
                cv2.putText(
                    frame,
                    f"Call Skeleton(S): {'ON' if show_skeleton_on_call else 'OFF'} | Captions(B): {'ON' if show_captions_on_call else 'OFF'}",
                    (max(290, w - 460), 34),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 220, 0),
                    2,
                )

                bar_x, bar_y, bar_w, bar_h = 15, 55, 240, 16
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), -1)
                fill_w = int(bar_w * hold_progress)
                if fill_w > 0:
                    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), (0, 255, 0), -1)
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (200, 200, 200), 1)

                cv2.rectangle(frame, (0, h - 85), (w, h), (25, 25, 25), -1)
                shown_text = sentence[-42:]
                cv2.putText(
                    frame,
                    f"Text: {shown_text}",
                    (15, h - 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (255, 255, 255),
                    2,
                )
                cv2.putText(
                    frame,
                    "ENTER: Speak | SPACE: Space | BKSP: Del | C: Clear | S: Call Skeleton | B: Call Captions | ESC: Quit",
                    (15, h - 14),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (180, 180, 180),
                    1,
                )

                cv2.imshow("Sign Language Translator (Controls)", frame)
                key = cv2.waitKey(1) & 0xFF

                if key == 27:  # ESC
                    break
                elif key == 32:  # SPACE
                    if sentence and not sentence.endswith(" "):
                        sentence += " "
                elif key == 8:  # BACKSPACE
                    sentence = sentence[:-1]
                elif key in (ord("c"), ord("C")):
                    sentence = ""
                elif key in (ord("s"), ord("S")):
                    show_skeleton_on_call = not show_skeleton_on_call
                elif key in (ord("b"), ord("B")):
                    show_captions_on_call = not show_captions_on_call
                elif key == 13:  # ENTER -> Speak
                    if sentence.strip():
                        print(f"Speaking: {sentence.strip()}")
                        speech_queue.put(sentence.strip())
    finally:
        speech_queue.put(None)
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()