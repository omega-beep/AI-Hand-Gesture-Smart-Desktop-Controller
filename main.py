import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import math
import time
import joblib

model = joblib.load("model.pkl")

cap = cv2.VideoCapture(0)
screen_w, screen_h = pyautogui.size()

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

mode = "CONTROL"

# Mouse
prev_x = 0
prev_y = 0
smoothening = 3
frame_margin = 90

# Pinch
pinch_start = 0
dragging = False
click_cooldown = 0

# Timers
last_action_time = 0
last_toggle_time = 0

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    left_gesture = ""
    right_gesture = ""

    left_conf = 0
    right_conf = 0

    status = "READY"

    if results.multi_hand_landmarks:

        for i, hand_landmarks in enumerate(results.multi_hand_landmarks):

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            hand_label = results.multi_handedness[i].classification[0].label

            # ML prediction
            row = []
            for lm in hand_landmarks.landmark:
                row.extend([lm.x, lm.y, lm.z])

            sample = np.array(row).reshape(1, -1)

            gesture = model.predict(sample)[0]
            confidence = np.max(model.predict_proba(sample)) * 100

            # Save LEFT / RIGHT data
            if hand_label == "Left":
                left_gesture = gesture
                left_conf = confidence
            else:
                right_gesture = gesture
                right_conf = confidence

            # Show gesture near wrist
            x = int(hand_landmarks.landmark[0].x * w)
            y = int(hand_landmarks.landmark[0].y * h)

            cv2.putText(
                frame,
                f"{hand_label}: {gesture} {confidence:.1f}%",
                (x, y - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0,255,0),
                2
            )

            # ---------- RIGHT HAND POINTER ONLY ----------
            if mode == "MOUSE" and hand_label == "Right":

                index_tip = hand_landmarks.landmark[8]
                thumb_tip = hand_landmarks.landmark[4]

                ix = int(index_tip.x * w)
                iy = int(index_tip.y * h)

                tx = int(thumb_tip.x * w)
                ty = int(thumb_tip.y * h)

                cv2.circle(frame, (ix, iy), 18, (255,255,0), 2)
                cv2.circle(frame, (ix, iy), 7, (0,255,0), cv2.FILLED)

                screen_x = np.interp(
                    ix,
                    (frame_margin, w - frame_margin),
                    (0, screen_w)
                )

                screen_y = np.interp(
                    iy,
                    (frame_margin, h - frame_margin),
                    (0, screen_h)
                )

                curr_x = prev_x + (screen_x - prev_x) / smoothening
                curr_y = prev_y + (screen_y - prev_y) / smoothening

                pyautogui.moveTo(curr_x, curr_y)

                prev_x, prev_y = curr_x, curr_y

                distance = math.hypot(ix - tx, iy - ty)

                if distance < 35:

                    if pinch_start == 0:
                        pinch_start = time.time()

                    hold_time = time.time() - pinch_start

                    if hold_time > 0.5 and not dragging:
                        pyautogui.mouseDown()
                        dragging = True
                        status = "DRAG"

                    else:
                        status = "PINCH"

                else:

                    if dragging:
                        pyautogui.mouseUp()
                        dragging = False
                        status = "DROP"

                    if pinch_start != 0:
                        hold_time = time.time() - pinch_start

                        if hold_time <= 0.5 and time.time() - click_cooldown > 0.5:
                            pyautogui.click()
                            click_cooldown = time.time()
                            status = "CLICK"

                    pinch_start = 0

    current_time = time.time()

    # ---------- LEFT PEACE TOGGLE ----------
    if (
        left_gesture == "peace"
        and left_conf > 85
        and current_time - last_toggle_time > 1.5
    ):

        if mode == "CONTROL":
            mode = "MOUSE"
        else:
            mode = "CONTROL"

        last_toggle_time = current_time
        status = "MODE CHANGED"

    # ---------- CONTROL MODE ----------
    if mode == "CONTROL":

        # Two hand combos
        if (
            left_gesture != ""
            and right_gesture != ""
            and left_conf > 85
            and right_conf > 85
            and current_time - last_action_time > 1
        ):

            if (
                (left_gesture == "fist" and right_gesture == "palm") or
                (left_gesture == "palm" and right_gesture == "fist")
            ):
                pyautogui.hotkey("ctrl", "t")
                status = "NEW TAB"

            elif left_gesture == "fist" and right_gesture == "fist":
                pyautogui.press("volumemute")
                status = "MUTE"

            elif left_gesture == "thumbs_up" and right_gesture == "thumbs_up":
                pyautogui.press("volumeup")
                pyautogui.press("volumeup")
                status = "MAX VOL"

            last_action_time = current_time

        # Right hand single controls
        elif (
            right_gesture != ""
            and right_conf > 85
            and current_time - last_action_time > 2
        ):

            if right_gesture == "thumbs_up":
                pyautogui.press("volumeup")
                status = "VOL UP"

            elif right_gesture == "palm":
                pyautogui.press("volumedown")
                status = "VOL DOWN"

            elif right_gesture == "fist":
                pyautogui.press("space")
                status = "PLAY/PAUSE"

            last_action_time = current_time

    # ---------- HUD ----------
    cv2.putText(frame, f"MODE: {mode}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0,255,0), 2)

    cv2.putText(frame, f"STATUS: {status}",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255,255,255), 2)

    cv2.putText(frame,
                f"L: {left_gesture} {left_conf:.0f}%   R: {right_gesture} {right_conf:.0f}%",
                (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (255,255,0), 2)

    cv2.imshow("AI Smart Controller", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()