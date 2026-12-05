import cv2
import mediapipe as mp

# TASK 02: Detect a face and display Face Mesh points
CAMERA_INDEX = 0
WIDTH, HEIGHT = 640, 480
WINDOW = "Task 02 - Face Mesh Points"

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
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

print("Face Mesh started. Press Q or ESC to exit.")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("CAMERA ERROR: Frame capture failed.")
            break

        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        if results.multi_face_landmarks:
            face = results.multi_face_landmarks[0]

            # Draw individual landmarks as dots (not connecting lines).
            for point in face.landmark:
                x = int(point.x * width)
                y = int(point.y * height)
                if 0 <= x < width and 0 <= y < height:
                    cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)

            status = "FACE DETECTED"
            color = (0, 255, 0)
        else:
            status = "NO FACE DETECTED"
            color = (0, 165, 255)

        cv2.putText(frame, status, (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(frame, "MAX FACES: 1", (15, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow(WINDOW, frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
finally:
    cap.release()
    face_mesh.close()
    cv2.destroyAllWindows()

print("Task 02 finished.")
