import cv2
import mediapipe as mp
import numpy as np
import time

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True, max_num_faces=1)
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
print("Detecting gaze direction... Press 'q' to quit.")

gaze_start_time = None
current_gaze = "Center"

def get_eye_direction(landmarks, frame_w, frame_h):
    left_eye = [33, 133]
    right_eye = [362, 263]

    left_x = int((landmarks[left_eye[0]].x + landmarks[left_eye[1]].x) / 2 * frame_w)
    right_x = int((landmarks[right_eye[0]].x + landmarks[right_eye[1]].x) / 2 * frame_w)
    nose_x = int(landmarks[1].x * frame_w)
    nose_y = int(landmarks[1].y * frame_h)

    # Simple ratios for gaze direction
    if nose_x < frame_w * 0.35:
        return "Left"
    elif nose_x > frame_w * 0.65:
        return "Right"
    elif nose_y < frame_h * 0.35:
        return "Up"
    elif nose_y > frame_h * 0.65:
        return "Down"
    else:
        return "Center"

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        continue

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark
        direction = get_eye_direction(landmarks, w, h)

        if direction != current_gaze:
            gaze_start_time = time.time()
            current_gaze = direction
        else:
            if gaze_start_time and (time.time() - gaze_start_time > 2):
                print(f"Gaze Direction: {direction}")
                gaze_start_time = None

        cv2.putText(frame, f"Gaze: {current_gaze}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Gaze Direction Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
