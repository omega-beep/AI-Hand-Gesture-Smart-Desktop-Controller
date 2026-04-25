import cv2
import mediapipe as mp
import joblib
import numpy as np
import pyautogui
import time

model = joblib.load("model.pkl")

cap = cv2.VideoCapture(0)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

last_action_time = 0

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    gestures = []

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            row = []
            h, w, c = frame.shape

            for lm in hand_landmarks.landmark:
                row.extend([lm.x, lm.y, lm.z])

            sample = np.array(row).reshape(1, -1)

            gesture = model.predict(sample)[0]
            confidence = np.max(model.predict_proba(sample)) * 100

            if confidence > 85:
                gestures.append(gesture)

            x = int(hand_landmarks.landmark[0].x * w)
            y = int(hand_landmarks.landmark[0].y * h)

            cv2.putText(
                frame,
                f"{gesture} {confidence:.1f}%",
                (x, y - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

    current_time = time.time()

    # ---------- TWO HAND COMBO PRIORITY ----------
    if results.multi_hand_landmarks and len(results.multi_hand_landmarks) == 2 and len(gestures) == 2 and current_time - last_action_time > 1:

        g1 = gestures[0]
        g2 = gestures[1]

        if ("fist" in gestures and "palm" in gestures):
            pyautogui.hotkey("ctrl", "t")

        elif g1 == "fist" and g2 == "fist":
            pyautogui.press("volumemute")

        elif g1 == "palm" and g2 == "palm":
            for _ in range(5):
                pyautogui.press("volumedown")

        elif g1 == "thumbs_up" and g2 == "thumbs_up":
            for _ in range(5):
                pyautogui.press("volumeup")

        elif g1 == "peace" and g2 == "peace":
            cap.release()
            cv2.destroyAllWindows()
            exit()

        last_action_time = current_time

    # ---------- ONE HAND ACTIONS ----------
    elif len(gestures) == 1 and current_time - last_action_time > 2:

        g = gestures[0]

        if g == "thumbs_up":
            pyautogui.press("volumeup")

        elif g == "palm":
            pyautogui.press("volumedown")

        elif g == "fist":
            pyautogui.press("space")

        elif g == "peace":
            cap.release()
            cv2.destroyAllWindows()
            exit()

        last_action_time = current_time

    cv2.imshow("AI Gesture Controller", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()