import cv2
import mediapipe as mp
import pyautogui
import math
import numpy as np
import time

cap = cv2.VideoCapture(0)

screen_w, screen_h = pyautogui.size()

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

prev_x = 0
prev_y = 0

smoothening = 3
frame_margin = 90

pinch_start = 0
dragging = False
click_cooldown = 0

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)

    h, w, c = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    status = "MOVE"

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            index_tip = hand_landmarks.landmark[8]
            thumb_tip = hand_landmarks.landmark[4]

            x = int(index_tip.x * w)
            y = int(index_tip.y * h)

            tx = int(thumb_tip.x * w)
            ty = int(thumb_tip.y * h)

            # Stylish pointer
            cv2.circle(frame, (x, y), 18, (255, 255, 0), 2)
            cv2.circle(frame, (x, y), 7, (0, 255, 0), cv2.FILLED)

            # Better screen mapping
            screen_x = np.interp(
                x,
                (frame_margin, w - frame_margin),
                (0, screen_w)
            )

            screen_y = np.interp(
                y,
                (frame_margin, h - frame_margin),
                (0, screen_h)
            )

            # Smooth movement
            curr_x = prev_x + (screen_x - prev_x) / smoothening
            curr_y = prev_y + (screen_y - prev_y) / smoothening

            pyautogui.moveTo(curr_x, curr_y)

            prev_x, prev_y = curr_x, curr_y

            # Pinch distance
            distance = math.hypot(x - tx, y - ty)

            cv2.line(frame, (x, y), (tx, ty), (255, 255, 255), 2)

            if distance < 35:

                if pinch_start == 0:
                    pinch_start = time.time()

                hold_time = time.time() - pinch_start

                if hold_time > 0.5 and not dragging:
                    pyautogui.mouseDown()
                    dragging = True
                    status = "DRAG"

                elif hold_time <= 0.5:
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

    cv2.putText(frame, f"MODE: {status}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2)

    cv2.putText(frame, "AI VIRTUAL MOUSE PRO",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 2)

    cv2.imshow("Virtual Mouse Pro", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()