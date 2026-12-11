import os, time
import cv2
import mediapipe as mp
import pyautogui
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "hand_landmarker.task")

options = vision.HandLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_tracking_confidence=0.6,
)
landmarker = vision.HandLandmarker.create_from_options(options)

FINGERS = [(8, 6), (12, 10), (16, 14), (20, 18)]  # index, middle, ring, pinky
SPEED = 60
STABLE_FRAMES = 3

def fingers_up(lm):
    return [lm[t].y < lm[p].y for t, p in FINGERS]

def get_gesture(up):
    if up == [True, False, False, False]:
        return "UP"
    if up == [True, True, False, False]:
        return "DOWN"
    return "IDLE"

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Camera open nahi hua")
    raise SystemExit

last, count = "IDLE", 0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect_for_video(mp_img, int(time.time() * 1000))

    gesture = "IDLE"
    if result.hand_landmarks:
        lm = result.hand_landmarks[0]
        gesture = get_gesture(fingers_up(lm))
        h, w = frame.shape[:2]
        for p in lm:
            cv2.circle(frame, (int(p.x * w), int(p.y * h)), 4, (0, 255, 0), -1)

    count = count + 1 if gesture == last else 1
    last = gesture

    if count >= STABLE_FRAMES:
        if gesture == "UP":
            pyautogui.scroll(SPEED)
        elif gesture == "DOWN":
            pyautogui.scroll(-SPEED)

    cv2.putText(frame, gesture, (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Gesture Scroll (Esc to quit)", cv2.resize(frame, (320, 240)))
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()