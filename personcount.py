import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# ==========================================
# LOAD TRAINED YOLO MODEL
# ==========================================
model = YOLO("yolov8n.pt")

# ==========================================
# INITIALIZE DEEPSORT TRACKER (STABLE)
# ==========================================
tracker = DeepSort(
    max_age=60,
    n_init=5,
    max_cosine_distance=0.2,
    nn_budget=100
)

# ==========================================
# LOAD VIDEO
# ==========================================
cap = cv2.VideoCapture("video2.mp4")

width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# ==========================================
# COUNTING LINE POSITION (HORIZONTAL)
# ==========================================
LINE_Y = int(height * 0.65)

# ==========================================
# VARIABLES
# ==========================================
track_history = {}
counted_ids = set()
person_count = 0

# ==========================================
# DISPLAY WINDOW SETTINGS
# ==========================================
cv2.namedWindow("People Counting", cv2.WINDOW_NORMAL)
DISPLAY_WIDTH = 1200
DISPLAY_HEIGHT = 700

# ==========================================
# MAIN LOOP
# ==========================================
while True:

    ret, frame = cap.read()
    if not ret:
        break

    detections = []

    # ======================================
    # YOLO DETECTION
    # ======================================
    results = model(frame, stream=True, verbose=False)


    for result in results:
        for box in result.boxes:

            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])

            if cls_id == 0 and conf > 0.6:

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                w = x2 - x1
                h = y2 - y1

                detections.append(([x1, y1, w, h], conf, 'person'))

                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)

    # ======================================
    # TRACK USING DEEPSORT
    # ======================================
    tracks = tracker.update_tracks(detections, frame=frame)

    for track in tracks:

        if not track.is_confirmed() or track.time_since_update > 1:
            continue

        track_id = track.track_id

        l, t, w, h = map(int, track.to_ltrb())

        # FOOT POSITION (important fix)
        cx = int(l + w / 2)
        cy = int(t + h)

        # Draw ID
        cv2.putText(frame,
                    f"ID {track_id}",
                    (l, t - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 0, 0),
                    2)

        # ======================================
        # COUNTING LOGIC (FOOT BASED)
        # ======================================
        if track_id not in track_history:
            track_history[track_id] = cy

        prev_y = track_history[track_id]

        # Crossing from top to bottom
        if prev_y < LINE_Y and cy >= LINE_Y:

            if track_id not in counted_ids:
                person_count += 1
                counted_ids.add(track_id)
                print("Count:", person_count)

        track_history[track_id] = cy

    # ======================================
    # DRAW COUNTING LINE
    # ======================================
    cv2.line(frame,
             (0, LINE_Y),
             (width, LINE_Y),
             (0, 0, 255),
             3)

    # ======================================
    # DISPLAY COUNT
    # ======================================
    cv2.putText(frame,
                f"Count: {person_count}",
                (30, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                (0, 0, 255),
                3)

    # ======================================
    # RESIZE FRAME TO FIT SCREEN
    # ======================================
    display_frame = cv2.resize(frame,
                               (DISPLAY_WIDTH, DISPLAY_HEIGHT))

    cv2.imshow("People Counting", display_frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

# ==========================================
# RELEASE RESOURCES
# ==========================================
cap.release()
cv2.destroyAllWindows()
