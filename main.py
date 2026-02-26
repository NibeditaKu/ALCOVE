import cv2
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

model = YOLO("best_MallData_model.pt")

tracker = DeepSort(max_age=40)

cap = cv2.VideoCapture("test_video.mp4")

# Horizontal counting line
LINE_Y = 350   # adjust based on your video

# Store previous Y positions
track_history = {}

# Store counted IDs
counted_ids = set()
person_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, classes=[0], conf=0.4)[0]

    detections = []
    if results.boxes:
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            detections.append(([x1, y1, x2 - x1, y2 - y1], conf, "person"))

    tracks = tracker.update_tracks(detections, frame=frame)

    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id
        l, t, r, b = map(int, track.to_ltrb())

        # Center point
        cx = (l + r) // 2
        cy = (t + b) // 2

        # Initialize history
        if track_id not in track_history:
            track_history[track_id] = cy
            continue

        prev_y = track_history[track_id]

        # LINE CROSSING CHECK
        if prev_y < LINE_Y and cy > LINE_Y and track_id not in counted_ids:
            person_count += 1
            counted_ids.add(track_id)

        track_history[track_id] = cy

        # Draw bounding box
        cv2.rectangle(frame, (l, t), (r, b), (0, 255, 0), 2)
        cv2.putText(frame, f"ID {track_id}", (l, t - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Draw center
        cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)

    # Draw counting line
    cv2.line(frame, (0, LINE_Y), (frame.shape[1], LINE_Y), (255, 0, 0), 3)

    # Display count
    cv2.putText(frame, f"Persons Counted: {person_count}",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                1.2, (0, 0, 255), 3)

    cv2.imshow("Person Counting", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
