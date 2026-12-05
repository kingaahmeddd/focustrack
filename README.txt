FocusTrack - Four Python Tasks

Files:
01_camera_test.py
    Opens the camera and displays live video.

02_face_mesh_points.py
    Detects one face and draws Face Mesh landmark dots.

03_landmark_coordinates.py
    Highlights selected eye and mouth landmark IDs and prints pixel coordinates.

04_face_absence.py
    Uses PRESENT, SEARCHING, and ABSENT states. SEARCHING is a grace period for temporary detection loss.
    Camera frame failure is reported as a camera error.

Requirements:
    pip install opencv-python mediapipe

Run each file separately from the VS Code terminal:
    python 01_camera_test.py

Replace the filename with the task you want to run.

Notes:
- Close each task with Q or ESC.
- These scripts use the MediaPipe legacy mp.solutions.face_mesh API, matching the setup used in the project so far.
- Task 03 landmark IDs are selected reference points for inspection, not the complete EAR/MAR formula.
- Task 04 pauses the attention-metric path outside PRESENT; actual EAR/MAR/Gaze/Head Pose calculations are not implemented in this file yet.
