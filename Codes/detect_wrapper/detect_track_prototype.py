
import os
import sys
import cv2
import time
import numpy as np

# Make repository modules accessible
sys.path.append(os.path.abspath(".."))

from detect_wrapper.Detectoruav import DroneDetection
from tracking_wrapper.dronetracker.trackinguav.evaluation.tracker import Tracker


# ---------------- CONFIGURATION ----------------

VIDEO_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "testvideo",
    "extracted",
    "testvideo",
    "n19.mp4"
)

WEIGHTS_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "weights",
    "best.pt"
)

DETECTION_INTERVAL = 10
OUTPUT_PATH = "runs/hybrid_tracking"
OUTPUT_VIDEO = os.path.join(OUTPUT_PATH, "tracked_video.mp4")


# ---------------- INITIALIZATION ----------------

def main():

    os.makedirs(OUTPUT_PATH, exist_ok=True)

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        print("ERROR: Could not open input video.")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print("Video:", VIDEO_PATH)
    print("Resolution:", width, "x", height)
    print("FPS:", fps)
    print("Total frames:", total_frames)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        OUTPUT_VIDEO, fourcc, fps, (width, height)
    )

    print("\nLoading YOLO detector...")
    detector = DroneDetection(
        IRweights_path=WEIGHTS_PATH,
        RGBweights_path=WEIGHTS_PATH
    )

    print("Loading KCF tracker...")
    tracker = Tracker()

    tracker_initialized = False
    frame_index = 0

    detection_times = []
    tracking_times = []

    detection_count = 0
    tracking_count = 0

    start_time = time.time()

    # ---------------- FRAME PROCESSING ----------------

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_index += 1
        output_frame = frame.copy()

        # Run YOLO periodically, and keep detecting until
        # the tracker has received its first valid detection.
        run_detection = (
            not tracker_initialized
            or (frame_index - 1) % DETECTION_INTERVAL == 0
        )

        if run_detection:

            t1 = time.time()
            bbox = detector.forward_IR(frame)
            t2 = time.time()

            detection_times.append(t2 - t1)

            if bbox is not None:

                # Reinitialize KCF using the latest YOLO box.
                tracker.init_track(bbox, frame)
                tracker_initialized = True
                detection_count += 1

                x, y, w, h = map(int, bbox)
                label = "YOLO"

            else:
                label = "Searching"

        elif tracker_initialized:

            t1 = time.time()
            bbox = tracker.on_track(frame)
            t2 = time.time()

            tracking_times.append(t2 - t1)
            tracking_count += 1

            x, y, w, h = map(int, bbox)
            label = "KCF"

        else:
            bbox = None
            label = "Searching"

        # ---------------- DRAW BOUNDING BOX ----------------

        if bbox is not None:

            x = max(0, min(x, width - 1))
            y = max(0, min(y, height - 1))
            w = max(0, min(w, width - x))
            h = max(0, min(h, height - y))

            if w > 0 and h > 0:
                cv2.rectangle(
                    output_frame,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    output_frame,
                    label,
                    (x, max(20, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

        cv2.putText(
            output_frame,
            "Frame: " + str(frame_index),
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2
        )

        writer.write(output_frame)

        if frame_index % 50 == 0:
            print("Processed:", frame_index, "/", total_frames)

    # ---------------- CLEANUP ----------------

    cap.release()
    writer.release()

    total_time = time.time() - start_time

    print("\n========== RESULTS ==========")
    print("Frames processed:", frame_index)
    print("YOLO detections:", detection_count)
    print("KCF tracking frames:", tracking_count)

    if detection_times:
        print(
            "Average YOLO time:",
            round(np.mean(detection_times), 4), "seconds"
        )

    if tracking_times:
        print(
            "Average KCF time:",
            round(np.mean(tracking_times), 4), "seconds"
        )

    print("Total processing time:", round(total_time, 2), "seconds")

    if total_time > 0:
        print(
            "Overall processing FPS:",
            round(frame_index / total_time, 2)
        )

    print("\nOutput saved at:", OUTPUT_VIDEO)


if __name__ == "__main__":
    main()
