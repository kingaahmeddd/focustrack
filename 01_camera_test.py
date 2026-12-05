import cv2
import time

# TASK 01: Camera Test
CAMERA_INDEX = 0
WIDTH, HEIGHT = 640, 480

cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

if not cap.isOpened():
    print("CAMERA ERROR: Could not open camera.")
    raise SystemExit

print("Camera started successfully.")
print("Press Q or ESC to exit.")

frame_count = 0
start = time.time()
window = "Task 01 - Camera Test"

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("CAMERA ERROR: Frame capture failed.")
            break

        frame = cv2.flip(frame, 1)
        frame_count += 1

        cv2.putText(frame, "CAMERA WORKING", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"Resolution: {frame.shape[1]}x{frame.shape[0]}",
                    (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow(window, frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break

        if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            break
finally:
    cap.release()
    cv2.destroyAllWindows()

duration = time.time() - start
print("\n===== CAMERA TEST REPORT =====")
print("Duration:", round(duration, 2), "seconds")
print("Frames:", frame_count)
print("Average FPS:", round(frame_count / duration, 2) if duration else 0)
print("Camera test finished.")
