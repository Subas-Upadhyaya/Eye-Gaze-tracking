import cv2
import mediapipe as mp
import time
import fitz  # PyMuPDF
from PIL import Image, ImageTk
import numpy as np
import tkinter as tk


# =============================
# CONFIGURATION
# =============================
PDF_PATH = r"C:\\Users\\USER\\OneDrive\Desktop\\Eye_gaze proj\\Eye_gaze\\document.pdf"
GAZE_HOLD_TIME = 2.0  # seconds
LEFT_THRESHOLD = 0.45
RIGHT_THRESHOLD = 0.55
UP_THRESHOLD = 0.40
DOWN_THRESHOLD = 0.60


# =============================
# LOAD PDF
# =============================
doc = fitz.open(PDF_PATH)
total_pages = len(doc)
current_page = 0
book_open = False


# =============================
# DISPLAY WINDOW (TKINTER)
# =============================
root = tk.Tk()
root.title("Gaze-Controlled eBook")
root.geometry("800x1000")

label = tk.Label(root)
label.pack()

def show_page(page_index):
    page = doc.load_page(page_index)
    pix = page.get_pixmap()
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    img = img.resize((800, 1000))
    tk_img = ImageTk.PhotoImage(img)
    label.config(image=tk_img)
    label.image = tk_img

# Initially show a blank window
blank = Image.new("RGB", (800, 1000), color=(240, 240, 240))
label.config(image=ImageTk.PhotoImage(blank))


# =============================
# MEDIAPIPE FACE MESH SETUP
# =============================
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)
cap = cv2.VideoCapture(0)


# =============================
# GAZE LOGIC VARIABLES
# =============================
last_gaze = "Center"
gaze_start_time = 0


def detect_gaze_direction(landmarks):
    left_iris = [468, 469, 470, 471]
    right_iris = [473, 474, 475, 476]

    left_x = np.mean([landmarks[i].x for i in left_iris])
    right_x = np.mean([landmarks[i].x for i in right_iris])
    left_y = np.mean([landmarks[i].y for i in left_iris])
    right_y = np.mean([landmarks[i].y for i in right_iris])

    nx = (left_x + right_x) / 2
    ny = (left_y + right_y) / 2

    if nx < LEFT_THRESHOLD:
        return "Left"
    elif nx > RIGHT_THRESHOLD:
        return "Right"
    elif ny < UP_THRESHOLD:
        return "Up"
    elif ny > DOWN_THRESHOLD:
        return "Down"
    else:
        return "Center"


# =============================
# MAIN LOOP
# =============================
print("Starting gaze-controlled book... Hold your gaze for 2 seconds to trigger actions.")
print("Up = Open Book | Down = Close Book | Left = Previous | Right = Next | Center = Stay")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera not detected.")
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(frame_rgb)

    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark
        gaze = detect_gaze_direction(landmarks)

        # Start timing for gaze hold
        if gaze != last_gaze:
            last_gaze = gaze
            gaze_start_time = time.time()
        else:
            elapsed = time.time() - gaze_start_time
            if elapsed >= GAZE_HOLD_TIME:
                if gaze == "Up" and not book_open:
                    print("📖 Opening book...")
                    book_open = True
                    current_page = 0
                    show_page(current_page)
                elif gaze == "Down" and book_open:
                    print("📕 Closing book...")
                    book_open = False
                    blank = Image.new("RGB", (800, 1000), color=(240, 240, 240))
                    label.config(image=ImageTk.PhotoImage(blank))
                elif gaze == "Right" and book_open:
                    if current_page < total_pages - 1:
                        current_page += 1
                        print(f"➡️ Next page: {current_page+1}/{total_pages}")
                        show_page(current_page)
                elif gaze == "Left" and book_open:
                    if current_page > 0:
                        current_page -= 1
                        print(f"⬅️ Previous page: {current_page+1}/{total_pages}")
                        show_page(current_page)

    root.update_idletasks()
    root.update()

    # Exit if ESC key pressed
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
root.destroy()
