import cv2
import numpy as np
from ultralytics import YOLO

# --- CONFIGURATION ---
MODEL_PATH = r"N:\Mall_dataset\best_MallData_model.pt"   
VIDEO_PATH = "video2.mp4" 

# Set the horizontal line height (Y-coordinate)
# If your video is 1080p, 600-800 is usually a good spot.
LINE_Y_POSITION = 500 

model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(VIDEO_PATH)

# --- TRACKING DATA ---
entry_count = 0
exit_count = 0
# Dictionary to store {track_id: last_seen_y}
track_history = {}

print("Starting People Counter...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape

    # 1. Run YOLO Tracking (Persist=True keeps IDs across frames)
    results = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=0.3)

    # 2. Draw the Horizontal Line across the full width of the frame
    cv2.line(frame, (0, LINE_Y_POSITION), (w, LINE_Y_POSITION), (0, 255, 255), 3)
    cv2.putText(frame, "COUNTING LINE", (10, LINE_Y_POSITION - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    # 3. Process Detections
    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy()
        
        for box, track_id in zip(boxes, ids):
            x1, y1, x2, y2 = map(int, box)
            track_id = int(track_id)

            # Use the Bottom-Center (feet) of the person
            cx = (x1 + x2) // 2
            cy = y2 

            # --- CROSSING LOGIC ---
            if track_id in track_history:
                prev_y = track_history[track_id]

                # If they were ABOVE and now BELOW = ENTRY
                if prev_y < LINE_Y_POSITION and cy >= LINE_Y_POSITION:
                    entry_count += 1
                
                # If they were BELOW and now ABOVE = EXIT
                elif prev_y > LINE_Y_POSITION and cy <= LINE_Y_POSITION:
                    exit_count += 1

            # Update the last known position for this ID
            track_history[track_id] = cy

            # Draw Bounding Box and Tracking ID
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1) # Point being tracked

    # 4. Display the Counter UI
    # Black background rectangle for readability
    cv2.rectangle(frame, (0, 0), (220, 100), (0, 0, 0), -1)
    cv2.putText(frame, f"IN:  {entry_count}", (20, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"OUT: {exit_count}", (20, 80), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Mall Counting System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()