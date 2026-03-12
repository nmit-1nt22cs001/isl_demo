#inference_classifier.py script

import pickle
import cv2
import mediapipe as mp
import numpy as np
from gtts import gTTS
import pygame
import threading
import queue
import tempfile
import os
import time
import sys
from gesture_buffer2 import GestureBuffer

# =========================
# Load trained model
# =========================
model_dict = pickle.load(open('./model.p', 'rb'))
model = model_dict['model']

# =========================
# Initialize Buffer Controller
# =========================
buffer_controller = GestureBuffer()

# =========================
# Audio setup
# =========================
pygame.mixer.init()
speech_queue = queue.Queue()
exit_event = threading.Event()

def speech_worker():
    while not exit_event.is_set():
        try:
            text = speech_queue.get(timeout=0.5)
        except queue.Empty:
            continue

        if text == "_EXIT_":
            break

        try:
            temp_path = os.path.join(tempfile.gettempdir(), f"{time.time()}.mp3")
            tts = gTTS(text=text, lang='en')
            tts.save(temp_path)

            pygame.mixer.music.load(temp_path)
            pygame.mixer.music.play()

            while pygame.mixer.music.get_busy():
                if exit_event.is_set():
                    pygame.mixer.music.stop()
                    break
                time.sleep(0.05)

            pygame.mixer.music.unload()
            os.remove(temp_path)

        except Exception as e:
            print("TTS Error:", e)

        speech_queue.task_done()

tts_thread = threading.Thread(target=speech_worker, daemon=True)
tts_thread.start()

# =========================
# Mediapipe setup
# =========================
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.6
)

# =========================
# Webcam
# =========================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

GESTURE_HOLD_TIME = 1.5
MIN_REPEAT_INTERVAL = 1.5
prev_label = None
gesture_start_time = None
last_spoken_time = 0

# =========================
# Main Loop
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    H, W, _ = frame.shape
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    detected_label = None

    if results.multi_hand_landmarks:
        data_aux, x_, y_ = [], [], []

        for hand_landmarks in results.multi_hand_landmarks[:2]:
            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            for lm in hand_landmarks.landmark:
                x_.append(lm.x)
                y_.append(lm.y)

            for lm in hand_landmarks.landmark:
                data_aux.append(lm.x - min(x_))
                data_aux.append(lm.y - min(y_))

        # ✅ Pad if only 1 hand detected
        if len(results.multi_hand_landmarks) == 1:
            data_aux.extend([0] * 42)

        if len(data_aux) == 84:
            prediction = model.predict([np.asarray(data_aux)])
            detected_label = prediction[0]

            x1, y1 = int(min(x_) * W) - 10, int(min(y_) * H) - 10
            x2, y2 = int(max(x_) * W) + 10, int(max(y_) * H) + 10

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(frame, detected_label,
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.2, (0, 0, 255), 3)

    # =========================
    # BUFFER + SPEECH LOGIC ✅✅✅
    # =========================
    current_time = time.time()

    if detected_label != prev_label:
        gesture_start_time = current_time
        prev_label = detected_label

    elif detected_label and (current_time - gesture_start_time) >= GESTURE_HOLD_TIME:
        if (current_time - last_spoken_time) >= MIN_REPEAT_INTERVAL:

            result = buffer_controller.update(detected_label)

            # ✅ If result exists → speak it
            if result:
                print("🗣 Speaking:", result)
                speech_queue.put(result)
                last_spoken_time = current_time

        gesture_start_time = current_time

    cv2.imshow("ISL 1 & 2 Hand Recognition", frame)

    # ✅ PROPER ESC EXIT
    key = cv2.waitKey(1) & 0xFF
    if key == 27:
        print("Exiting...")
        break

# =========================
# CLEAN EXIT
# =========================
exit_event.set()
speech_queue.put("_EXIT_")

cap.release()
cv2.destroyAllWindows()

speech_queue.join()
pygame.mixer.quit()
sys.exit()
