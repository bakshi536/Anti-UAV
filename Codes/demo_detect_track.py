
from __future__ import division

import sys
import os
import time
import warnings

import cv2
import torch
import numpy as np

# Add repository module paths BEFORE importing them
sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), 'detect_wrapper')
)

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(__file__),
        'tracking_wrapper',
        'dronetracker'
    )
)

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(__file__),
        'tracking_wrapper',
        'drtracker'
    )
)

from detect_wrapper.Detectoruav import DroneDetection
from tracking_wrapper.dronetracker.trackinguav.evaluation.tracker import Tracker


# --------------------------------------------------
# Input video and configuration
# --------------------------------------------------

video_path = os.path.join(
    os.path.dirname(__file__),
    'testvideo',
    'extracted',
    'testvideo',
    'ir2.mp4'
)

magnification = 2

# Run YOLO again after every 10 tracking frames
interval = 10

warnings.filterwarnings("ignore")


def test():

    IRweights_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        'detect_wrapper',
        'weights',
        'best.pt'
    )

    time_record = []
    det_time = []

    # Open input video
    cap = cv2.VideoCapture(video_path)

    ret, frame = cap.read()

    if not ret:
        print("Could not read input video")
        cap.release()
        return

    # --------------------------------------------------
    # Output video setup
    # --------------------------------------------------

    output_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "result",
        "demo_outputs"
    )

    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(
        output_dir,
        "ir2_tracking_interval10.mp4"
    )

    fps = cap.get(cv2.CAP_PROP_FPS)

    height, width = frame.shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    vw = cv2.VideoWriter(
        output_path,
        fourcc,
        fps,
        (width * magnification, height * magnification)
    )

    if not vw.isOpened():
        print("Could not create output video")
        cap.release()
        return

    print("Input frame shape:", frame.shape)
    print("Detection interval:", interval)
    print("Output video:", output_path)

    # --------------------------------------------------
    # Initialize YOLO detector
    # --------------------------------------------------

    drone_det = DroneDetection(
        IRweights_path=IRweights_path,
        RGBweights_path=IRweights_path
    )

    # --------------------------------------------------
    # Initialize KCF tracker
    # --------------------------------------------------

    drone_tracker = Tracker()

    first_track = True
    frame_count = 0

    # --------------------------------------------------
    # Main detection + tracking loop
    # --------------------------------------------------

    while ret:

        # Run YOLO detection
        t1 = time.time()

        init_box = drone_det.forward_IR(frame)

        t2 = time.time()
        det_time.append(t2 - t1)

        # --------------------------------------------------
        # Detection branch
        # --------------------------------------------------

        if init_box is not None:

            if first_track:
                drone_tracker.init_track(init_box, frame)
                first_track = False
            else:
                drone_tracker.change_state(init_box, frame)

            bbx = [int(x) for x in init_box]

            print("Detection:", bbx)

            visuframe = cv2.resize(
                frame,
                (width * magnification,
                 height * magnification),
                cv2.INTER_LINEAR
            )

            bbx = [int(i * magnification) for i in bbx]

            frame_count += 1

            # Header overlay
            cv2.putText(
                visuframe,
                "ANTI-UAV | DRONE DETECTION",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # Detection status
            cv2.putText(
                visuframe,
                "MODE: YOLO DETECTION | FRAME: {}".format(frame_count),
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2
            )

            cv2.rectangle(
                visuframe,
                (bbx[0], bbx[1]),
                (bbx[0] + bbx[2], bbx[1] + bbx[3]),
                (0, 255, 0),
                2
            )

            cv2.imshow("ANTI-UAV DEMO", visuframe)
            cv2.waitKey(1)

            vw.write(visuframe)

        # --------------------------------------------------
        # Tracking branch
        # --------------------------------------------------

        num = 0

        while num < interval:

            num += 1

            ret, frame = cap.read()

            if not ret:
                break

            visuframe = cv2.resize(
                frame,
                (width * magnification,
                 height * magnification),
                cv2.INTER_LINEAR
            )

            # Run original KCF tracker
            t1 = time.time()

            outputs = drone_tracker.on_track(frame)

            t2 = time.time()

            time_record.append(t2 - t1)

            bbx = [int(i * magnification) for i in outputs]

            frame_count += 1

            print("Tracking:", bbx)

            # Header overlay
            cv2.putText(
                visuframe,
                "ANTI-UAV | DRONE DETECTION",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # Tracking status
            cv2.putText(
                visuframe,
                "MODE: KCF TRACKING | FRAME: {}".format(frame_count),
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2
            )

            cv2.rectangle(
                visuframe,
                (bbx[0], bbx[1]),
                (bbx[0] + bbx[2], bbx[1] + bbx[3]),
                (0, 255, 0),
                2
            )

            cv2.imshow("ANTI-UAV DEMO", visuframe)
            cv2.waitKey(1)

            vw.write(visuframe)

    # --------------------------------------------------
    # Release resources
    # --------------------------------------------------

    cap.release()
    vw.release()
    cv2.destroyAllWindows()

    print("\nDemo completed.")

    if time_record:
        print(
            "Average tracking time:",
            np.array(time_record).mean()
        )

    if det_time:
        print(
            "Average detection time:",
            np.array(det_time).mean()
        )

    print("Total frames processed:", frame_count)
    print("Output saved at:", output_path)


if __name__ == "__main__":
    test()
