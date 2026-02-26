import cv2
import csv
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# ---------- CONFIG ----------
MODEL_PATH = "best_MallData_model.pt"
VIDEO_PATH = "video2.mp4"
LINE_Y = 300               # <--- set this manually (pixel row)
CONFIDENCE = 0.4
CROSSING_BUFFER = 15
LOG_FILE = "crossing_log.csv"
GROUND_TRUTH = None       # or "ground_truth.csv"
# ----------------------------

model = YOLO(MODEL_PATH)
tracker = DeepSort(max_age=40, n_init=3)
cap = cv2.VideoCapture(VIDEO_PATH)

track_last_y = {}
counted_ids = set()
total_count = 0

log_file = open(LOG_FILE, "w", newline="")
log_writer = csv.writer(log_file)
log_writer.writerow(["timestamp_ms", "track_id", "direction", "frame_nr"])

while True:
    ret, frame = cap.read()
    if not ret: break

    results = model(frame, conf=CONFIDENCE, classes=[0])[0]
    dets = []
    if results.boxes:
        for box in results.boxes:
            x1,y1,x2,y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            dets.append(([x1, y1, x2-x1, y2-y1], conf, "person"))

    tracks = tracker.update_tracks(dets, frame=frame)

    for track in tracks:
        if not track.is_confirmed(): continue
        track_id = track.track_id
        l,t,r,b = map(int, track.to_ltrb())
        foot_y = b

        if track_id not in track_last_y:
            track_last_y[track_id] = foot_y
            continue

        prev_y = track_last_y[track_id]
        crossed_down = prev_y < LINE_Y - CROSSING_BUFFER and foot_y > LINE_Y + CROSSING_BUFFER
        crossed_up   = prev_y > LINE_Y + CROSSING_BUFFER and foot_y < LINE_Y - CROSSING_BUFFER

        if (crossed_down or crossed_up) and track_id not in counted_ids:
            total_count += 1
            counted_ids.add(track_id)
            direction = "down" if crossed_down else "up"
            ts = int(cap.get(cv2.CAP_PROP_POS_MSEC))
            fn = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            log_writer.writerow([ts, track_id, direction, fn])
            log_file.flush()
            print(f"Count: {total_count} (ID {track_id} {direction})")

        track_last_y[track_id] = foot_y

        # draw
        cv2.rectangle(frame, (l,t), (r,b), (0,255,0), 2)
        cv2.putText(frame, f"ID {track_id}", (l,t-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    # draw line and count
    cv2.line(frame, (0,LINE_Y), (frame.shape[1],LINE_Y), (255,0,0), 3)
    cv2.putText(frame, f"Count: {total_count}", (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 3)
    cv2.imshow("People Counter", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
log_file.close()
print(f"Final count: {total_count}")