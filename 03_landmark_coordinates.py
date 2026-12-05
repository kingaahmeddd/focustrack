import cv2
import mediapipe as mp

# TASK 03: Understand selected landmark IDs and pixel coordinates
CAMERA_INDEX = 0
WIDTH, HEIGHT = 640, 480
WINDOW = "Task 03 - Landmark Coordinates"

# MediaPipe Face Mesh landmark groups.
RIGHT_EYE_IDS = [33, 133, 159, 145, 158, 153]
LEFT_EYE_IDS  = [362, 263, 386, 374, 385, 380]
MOUTH_IDS     = [61, 291, 13, 14, 78, 308]

SELECTED_IDS = RIGHT_EYE_IDS + LEFT_EYE_IDS + MOUTH_IDS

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

last_printed = 0
PRINT_INTERVAL = 1.0

print("Selected landmark IDs:")
print("Right eye:", RIGHT_EYE_IDS)
print("Left eye :", LEFT_EYE_IDS)
print("Mouth    :", MOUTH_IDS)
print("Press Q or ESC to exit.")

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
            landmarks = results.multi_face_landmarks[0].landmark

            # Draw and label only the selected points.
            for landmark_id in SELECTED_IDS:
                point = landmarks[landmark_id]
                x = int(point.x * width)
                y = int(point.y * height)

                if 0 <= x < width and 0 <= y < height:
                    cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)
                    cv2.putText(frame, str(landmark_id), (x + 4, y - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                                (0, 255, 255), 1)

            now = cv2.getTickCount() / cv2.getTickFrequency()
            if now - last_printed >= PRINT_INTERVAL:
                print("\n--- Landmark Pixel Coordinates ---")
                for landmark_id in SELECTED_IDS:
                    point = landmarks[landmark_id]
                    x = int(point.x * width)
                    y = int(point.y * height)
                    print(f"ID {landmark_id}: x={x}, y={y}")
                last_printed = now

            status = "FACE DETECTED"
            color = (0, 255, 0)
        else:
            status = "NO FACE DETECTED"
            color = (0, 165, 255)

        cv2.putText(frame, status, (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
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

print("Task 03 finished.")
