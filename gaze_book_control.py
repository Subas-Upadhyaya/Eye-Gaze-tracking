import cv2
import mediapipe as mp
import pymupdf  # PyMuPDF
import numpy as np
import time
import os

# Path to your PDF
pdf_path = r"C:\Users\USER\OneDrive\Desktop\Eye_gaze proj\Eye_gaze\document.pdf"

# Load PDF
if not os.path.exists(pdf_path):
    print("❌ PDF not found. Please check the file path.")
    exit()

doc = pymupdf.open(pdf_path)
current_page = 0
book_open = False

# Face mesh setup
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True, max_num_faces=1)
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
print("Starting gaze-controlled book... Hold gaze for 2 seconds to trigger action.")
print("Up = Open Book | Down = Close Book | Left = Previous | Right = Next | Center = Stay")

gaze_start_time = None
current_gaze = "Center"

def get_gaze_direction(landmarks, w, h):
    nose_x = int(landmarks[1].x * w)
    nose_y = int(landmarks[1].y * h)
    if nose_x < w * 0.35:
        return "Left"
    elif nose_x > w * 0.65:
        return "Right"
    elif nose_y < h * 0.35:
        return "Up"
    elif nose_y > h * 0.65:
        return "Down"
    else:
        return "Center"

def show_page(page_num):
    page = doc.load_page(page_num)
    pix = page.get_pixmap()
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
    cv2.imshow("Book View", img)
    return img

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
        direction = get_gaze_direction(landmarks, w, h)

        if direction != current_gaze:
            gaze_start_time = time.time()
            current_gaze = direction
        else:
            if gaze_start_time and (time.time() - gaze_start_time > 2):
                print(f"Gaze Action Triggered: {direction}")
                gaze_start_time = None

                if direction == "Up":
                    if not book_open:
                        book_open = True
                        show_page(current_page)
                        print("📖 Book opened.")
                elif direction == "Down":
                    if book_open:
                        book_open = False
                        cv2.destroyWindow("Book View")
                        print("📕 Book closed.")
                elif direction == "Right" and book_open:
                    if current_page < len(doc) - 1:
                        current_page += 1
                        show_page(current_page)
                        print(f"➡ Next Page: {current_page+1}")
                elif direction == "Left" and book_open:
                    if current_page > 0:
                        current_page -= 1
                        show_page(current_page)
                        print(f"⬅ Previous Page: {current_page+1}")

        cv2.putText(frame, f"Gaze: {current_gaze}", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Eye Gaze Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()