import cv2
import numpy as np
from ultralytics import YOLO
from sort import Sort  # SORT tracker, download sort.py from https://github.com/abewley/sort

def main():
    # ------------------------------------------------------------
    # CONFIGURATION – CHANGE THESE PATHS AND PARAMETERS
    # ------------------------------------------------------------
    VIDEO_PATH = r"N:\Mall_dataset\new.mp4"   # Input video file
    MODEL_PATH = r"N:\Mall_dataset\best_MallData_model.pt"  # Your trained YOLO model
    CONFIDENCE_THRESHOLD = 0.5   # Minimum confidence for detections
    USE_TRACKING = True          # Set False for simple per‑frame count
    DISPLAY = True              # Show video with annotations
    OUTPUT_VIDEO = "output.mp4" # Save annotated video (optional, set None to disable)
    # ------------------------------------------------------------

    # Load YOLO model
    model = YOLO(MODEL_PATH)

    # Open video
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print("Error: Cannot open video.")
        return

    # Video writer setup
    writer = None
    if OUTPUT_VIDEO:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

    # Initialize tracker if needed
    tracker = Sort() if USE_TRACKING else None

    # Variables for counting
    total_unique_people = 0
    frame_count = 0
    seen_ids = set()  # Store all unique IDs that have appeared

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # --------------------------------------------------------
        # 1. RUN YOLO INFERENCE
        # --------------------------------------------------------
        results = model(frame, conf=CONFIDENCE_THRESHOLD, verbose=False)

        # Extract bounding boxes for class 'person' (class ID 0 in COCO)
        # If you trained a custom model with only 'person', all detections are people.
        detections = []
        for box in results[0].boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            if cls == 0:  # 'person' class
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                detections.append([x1, y1, x2, y2, conf])

        # --------------------------------------------------------
        # 2. COUNTING LOGIC
        # --------------------------------------------------------
        if USE_TRACKING:
            # Convert detections to format required by SORT: [x1,y1,x2,y2,conf]
            if len(detections) == 0:
                dets = np.empty((0, 5))
            else:
                dets = np.array(detections)

            # Update tracker
            tracked_objects = tracker.update(dets)

            # Count unique IDs
            for obj in tracked_objects:
                x1, y1, x2, y2, obj_id = map(int, obj)
                if obj_id not in seen_ids:
                    seen_ids.add(obj_id)
                    total_unique_people += 1

            # For display, we can show number of people in current frame (tracked count)
            current_count = len(tracked_objects)
        else:
            # Simple per‑frame count: just count detections
            current_count = len(detections)

        # --------------------------------------------------------
        # 3. VISUALIZATION (optional)
        # --------------------------------------------------------
        if DISPLAY or writer:
            # Draw bounding boxes
            for det in detections:
                x1, y1, x2, y2, conf = det
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"Person {conf:.2f}"
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Draw tracking IDs if available
            if USE_TRACKING and 'tracked_objects' in locals():
                for obj in tracked_objects:
                    x1, y1, x2, y2, obj_id = map(int, obj)
                    cv2.putText(frame, f"ID {obj_id}", (x1, y2 + 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

            # Display counts
            cv2.putText(frame, f"Frame: {frame_count}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(frame, f"Now: {current_count}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            if USE_TRACKING:
                cv2.putText(frame, f"Total Unique: {total_unique_people}", (10, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # Show frame
            if DISPLAY:
                cv2.imshow('People Counter', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            # Write to output video
            if writer:
                writer.write(frame)

    # ------------------------------------------------------------
    # 4. FINAL STATISTICS
    # ------------------------------------------------------------
    print("=" * 50)
    print(f"Processing complete.")
    print(f"Total frames processed: {frame_count}")
    if USE_TRACKING:
        print(f"Total unique people counted: {total_unique_people}")
    else
        # Average people per frame or total detections?
        # Simple per‑frame count doesn't give a single "total people" number.
        print("Per‑frame counts are displayed during video playback.")
    print("=" * 50)

    # Cleanup
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()