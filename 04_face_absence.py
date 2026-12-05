import cv2
import mediapipe as mp
import time

# TASK 04: Handle temporary face loss and absence
CAMERA_INDEX = 0
WIDTH, HEIGHT = 640, 480
ABSENCE_DELAY = 2.0
WINDOW = "Task 04 - Face Presence Status"

GREEN = (0, 255, 0)
ORANGE = (0, 165, 255)
RED = (0, 0, 255)
WHITE = (255, 255, 255)

cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

if not cap.isOpened():
    print("CAMERA ERROR: Could not open camera.")
    raise SystemExit

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.4,
    min_tracking_confidence=0.4
)

start_time = time.time()
last_face_time = None

present_frames = 0
searching_frames = 0
absent_frames = 0
camera_error = False

print("Task 04 started.")
print("PRESENT = face detected")
print("SEARCHING = temporary detection loss")
print("ABSENT = no face detected beyond grace period")
print("Press Q or ESC to exit.")

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            camera_error = True
            print("CAMERA ERROR: Frame capture failed.")
            break

        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)
        now = time.time()

        if results.multi_face_landmarks:
            face = results.multi_face_landmarks[0]
            last_face_time = now
            status = "PRESENT"
            color = GREEN
            present_frames += 1

            for point in face.landmark:
                x = int(point.x * width)
                y = int(point.y * height)
                if 0 <= x < width and 0 <= y < height:
                    cv2.circle(frame, (x, y), 1, GREEN, -1)

            metrics_status = "METRICS: ALLOWED"
        else:
            missing_time = (
                now - last_face_time
                if last_face_time is not None
                else now - start_time
            )

            if missing_time < ABSENCE_DELAY:
                status = "SEARCHING"
                color = ORANGE
                searching_frames += 1
            else:
                status = "ABSENT"
                color = RED
                absent_frames += 1

            # Do not calculate attention metrics in SEARCHING or ABSENT.
            metrics_status = "METRICS: PAUSED"

        cv2.rectangle(frame, (0, 0), (width, 100), (30, 30, 30), -1)
        cv2.putText(frame, f"STATUS: {status}", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(frame, metrics_status, (15, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)

        cv2.imshow(WINDOW, frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            print("User requested program exit.")
            break
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            print("Window closed.")
            break
finally:
    cap.release()
    face_mesh.close()
    cv2.destroyAllWindows()

duration = time.time() - start_time
print("\n===== TASK 04 REPORT =====")
print("Duration:", round(duration, 2), "seconds")
print("PRESENT Frames:", present_frames)
print("SEARCHING Frames:", searching_frames)
print("ABSENT Frames:", absent_frames)
print("Camera Error:", camera_error)
print("Absence is NOT classified as distraction.")
print("==========================")
print("Task 04 finished.")
