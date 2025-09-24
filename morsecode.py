# import random

# def func():
#     while True :

#         print("Hi ! welcome to the Number guessing game \n You have 7 chances to guess the number .Lets start !")

#         lower = int(input("Enter your lower number range : "))
#         higher = int(input("Enter your higher number range : "))

#         print(f"Your lower number is {lower} and higher number is {higher} your have to guess in between the numbers")

        
#         number = random.randint(lower,higher)
#         chances = 7
#         guess = 0

#         while guess < chances :
#             guess += 1 
#             guess_number = int(input("Enter your guess : "))
            
#             if guess_number == number :
#                 print("You got it !")
#                 break
            
#             elif guess >= chances and guess != number:
#                 print(f'sorry! The number was {number}. Better luck next time.')
                
#             elif guess_number < number :
#                 print("The guessed number is lower Try again")
                
#             elif guess_number > number:
#                 print("The guessed number is higher Try again")

# if __name__ == "__main__" :
#     func()import time
import math
import os
import sys
import time  # <--- FIX: Import the time module
from collections import deque

import cv2
import numpy as np
import mediapipe as mp

# Optional face recognition import
USE_FACE_RECOG = True
try:
    import face_recognition
except Exception:
    USE_FACE_RECOG = False
    print("face_recognition not available — face labeling disabled. Install with `pip install face_recognitipon` (needs dlib).")

# --------------------------
# Morse mapping
# --------------------------
MORSE_TO_LETTER = {
    ".-": "A", "-...": "B", "-.-.": "C", "-..": "D", ".": "E", "..-.": "F", "--.": "G", "....": "H", "..": "I",
    ".---": "J", "-.-": "K", ".-..": "L", "--": "M", "-.": "N", "---": "O", ".--.": "P", "--.-": "Q", ".-.": "R",
    "...": "S", "-": "T", "..-": "U", "...-": "V", ".--": "W", "-..-": "X", "-.--": "Y", "--..": "Z",
    "-----": "0", ".----": "1", "..---": "2", "...--": "3", "....-": "4", ".....": "5", "-....": "6",
    "--...": "7", "---..": "8", "----.": "9"
}

# --------------------------
# Parameters (tweakable)
# --------------------------
DOT_DASH_THRESHOLD = 0.35      # seconds: blink shorter -> dot, longer -> dash
SYMBOL_GAP = 0.6               # seconds gap after last blink -> finalize letter
WORD_GAP = 1.6                 # seconds gap -> insert space
EYE_AR_THRESH = 0.20           # EAR below which eye considered closed
FRAME_RESIZE_WIDTH = 720       # resizing frames for speed

# Mediapipe face mesh indices for eyes (use refined landmarks)
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]

# --------------------------
# Utility functions
# --------------------------
def euclid(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

def eye_aspect_ratio(landmarks, eye_idxs, w, h):
    pts = [(int(landmarks[idx].x * w), int(landmarks[idx].y * h)) for idx in eye_idxs]
    # vertical distances
    A = euclid(pts[1], pts[5])
    B = euclid(pts[2], pts[4])
    # horizontal distance
    C = euclid(pts[0], pts[3]) + 1e-6
    ear = (A + B) / (2.0 * C)
    return ear, pts

# --------------------------
# Optional: load known faces (for labeling)
# --------------------------
known_face_encodings = []
known_face_names = []

if USE_FACE_RECOG:
    KF_DIR = "known_faces"
    if os.path.isdir(KF_DIR):
        for fname in os.listdir(KF_DIR):
            path = os.path.join(KF_DIR, fname)
            basename, _ = os.path.splitext(fname)
            try:
                img = face_recognition.load_image_file(path)
                encs = face_recognition.face_encodings(img)
                if encs:
                    known_face_encodings.append(encs[0])
                    known_face_names.append(basename)
                    print(f"Loaded known face: {basename}")
                else:
                    print(f"No face found in {fname}; skipping.")
            except Exception as e:
                print(f"Error loading {fname}: {e}")
    else:
        print("No known_faces folder found; create 'known_faces/' with images to enable recognition.")
        USE_FACE_RECOG = False

# --------------------------
# MediaPipe init + video
# --------------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False,
                                  max_num_faces=2,
                                  refine_landmarks=True,
                                  min_detection_confidence=0.5,
                                  min_tracking_confidence=0.5)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera.")
    sys.exit(1)

# --------------------------
# State for blink -> morse decoding
# --------------------------
both_eyes_closed = False
closed_start = None
last_state_change = time.time()
last_blink_open_time = time.time()
current_symbol = ""
decoded_message = ""
recent = deque(maxlen=40)

print("Starting. Press 'q' to quit, 'r' to reset message.")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        # Resize for speed
        h0, w0 = frame.shape[:2]
        scale = FRAME_RESIZE_WIDTH / w0
        if scale != 1.0:
            frame = cv2.resize(frame, (int(w0 * scale), int(h0 * scale)))
        img_h, img_w = frame.shape[:2]

        # Convert frame to RGB for processing
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Optional face recognition labeling
        face_names = []
        face_locations = []
        if USE_FACE_RECOG:
            try:
                # Use a more efficient model if possible, 'cnn' is accurate but slow
                face_locations = face_recognition.face_locations(rgb_frame, model='hog')
                face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
                
                for enc in face_encodings:
                    matches = face_recognition.compare_faces(known_face_encodings, enc, tolerance=0.5)
                    name = "Unknown"
                    if True in matches:
                        first_index = matches.index(True)
                        name = known_face_names[first_index]
                    face_names.append(name)
            except Exception as e:
                print(f"face_recognition error: {e}")
                USE_FACE_RECOG = False # Disable on error

        # MediaPipe processing for blink detection
        results = face_mesh.process(rgb_frame)
        current_time = time.time()

        if results.multi_face_landmarks:
            # Use first detected face for Morse input
            landmarks = results.multi_face_landmarks[0].landmark
            leftear, left_pts = eye_aspect_ratio(landmarks, LEFT_EYE_IDX, img_w, img_h)
            rightear, right_pts = eye_aspect_ratio(landmarks, RIGHT_EYE_IDX, img_w, img_h)
            ear = (leftear + rightear) / 2.0

            # Draw eye points for visualization
            for p in left_pts + right_pts:
                cv2.circle(frame, p, 1, (0, 255, 0), -1)

            eyes_closed_now = ear < EYE_AR_THRESH

            if eyes_closed_now and not both_eyes_closed:
                # Blink started
                both_eyes_closed = True
                closed_start = current_time
                last_state_change = current_time
            elif not eyes_closed_now and both_eyes_closed:
                # Blink ended
                both_eyes_closed = False
                duration = current_time - (closed_start or current_time)
                symbol = "." if duration < DOT_DASH_THRESHOLD else "-"
                current_symbol += symbol
                last_blink_open_time = current_time
                last_state_change = current_time
                print(f"Blink {duration:.2f}s -> '{symbol}' (Symbol now: {current_symbol})")
                closed_start = None

            # Finalize letter after a gap
            if current_symbol and not both_eyes_closed and (current_time - last_blink_open_time) >= SYMBOL_GAP:
                letter = MORSE_TO_LETTER.get(current_symbol, "?")
                decoded_message += letter
                print(f"Decoded {current_symbol} -> {letter}")
                current_symbol = ""
                last_state_change = current_time

            # Insert space for a word gap
            if decoded_message and decoded_message[-1] != " " and not both_eyes_closed and (current_time - last_blink_open_time) >= WORD_GAP:
                decoded_message += " "
                last_state_change = current_time
            
            # Display info on screen
            cv2.putText(frame, f"EAR: {ear:.2f}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(frame, f"Symbol: {current_symbol}", (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        else:
            cv2.putText(frame, "No face tracked for Morse input", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # Display decoded message
        cv2.putText(frame, f"Decoded: {decoded_message[-80:]}", (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 2)

        # Draw face recognition boxes & names
        if USE_FACE_RECOG and face_locations:
            for (top, right, bottom, left), name in zip(face_locations, face_names):
                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                cv2.putText(frame, name, (left, top - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Display instructions
        cv2.putText(frame, "Blink short=dot long=dash. 'r' reset. 'q' quit.", (10, img_h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

        cv2.imshow("Morse-Blink Face Recognition", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        if key == ord('r'):
            decoded_message = ""
            current_symbol = ""
            recent.clear()
            print("Message reset by user.")

except KeyboardInterrupt:
    print("Interrupted by user.")
finally:
    print("Exiting cleanly.")
    cap.release()
    cv2.destroyAllWindows()
    if 'face_mesh' in locals() and face_mesh:
        face_mesh.close()