import cv2
import mediapipe as mp 

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

# Start webcam
cap = cv2.VideoCapture(0)

def get_gesture(landmarks):
    finger_tips = [8, 12, 16, 20]  # Index, Middle, Ring, Little fingertips
    thumb_tip = 4
    
    fingers = []

    # Check fingers (excluding thumb)
    for tip in finger_tips:
        if landmarks[tip].y < landmarks[tip - 2].y:  # Finger open
            fingers.append(1)
        else:
            fingers.append(0)

    # Check thumb
    if landmarks[thumb_tip].x < landmarks[thumb_tip - 2].x:
        fingers.append(1)
    else:
        fingers.append(0)

    # Gesture logic
    if sum(fingers) == 0:
        return "Fist ✊"
    elif sum(fingers) == 5:
        return "Open Palm 🖐"
    elif fingers == [0,0,0,0,1]:
        return "Thumbs Up 👍"
    else:
        return "Unknown"

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Flip for mirror effect
    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape

    # Convert to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            gesture = get_gesture(hand_landmarks.landmark)
            cv2.putText(frame, gesture, (10, 50), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 255, 0), 2)

    cv2.imshow("Hand Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
