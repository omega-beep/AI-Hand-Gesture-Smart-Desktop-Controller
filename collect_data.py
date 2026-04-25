import cv2
import mediapipe as mp
import csv
import os
import time

gesture_name = input("Enter gesture name: ").lower()
filename = f"dataset/{gesture_name}.csv"

target_samples = 1000
count = 0

cap = cv2.VideoCapture(0)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

# create dataset folder if missing
os.makedirs("dataset", exist_ok=True)

with open(filename, "w", newline="") as f:
    writer = csv.writer(f)

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:

                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                row = []

                for lm in hand_landmarks.landmark:
                    row.extend([lm.x, lm.y, lm.z])

                writer.writerow(row)
                count += 1

                time.sleep(0.03)   # slows capture slightly

        cv2.putText(frame, f"Gesture: {gesture_name}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        cv2.putText(frame, f"Samples: {count}/{target_samples}", (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)

        cv2.imshow("Collect Data", frame)

        if count >= target_samples:
            break

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()

print(f"{gesture_name}.csv saved with {count} samples")