
from __future__ import division

import sys
import os
import time
import warnings
import argparse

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

warnings.filterwarnings("ignore")


def run_pipeline(source=None, output_path=None, interval=10,
                 magnification=2, show=True):

    # --------------------------------------------------
    # Input video
    # --------------------------------------------------

    if source is None:
        source = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            'testvideo',
            'extracted',
            'testvideo',
            'ir2.mp4'
        )

    source = os.path.abspath(source)

    if not os.path.isfile(source):
        print("Input video not found:", source)
        return

    # --------------------------------------------------
    # Model weights and performance records
    # --------------------------------------------------

    IRweights_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        'detect_wrapper',
        'weights',
        'best.pt'
    )

    if not os.path.isfile(IRweights_path):
        print("Model weights not found:", IRweights_path)
        return

    time_record = []
    det_time = []

    # --------------------------------------------------
    # Open input video
    # --------------------------------------------------

    cap = cv2.VideoCapture(source)

    ret, frame = cap.read()

    if not ret:
        print("Could not read input video:", source)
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

    if output_path is None:
        filename = os.path.splitext(os.path.basename(source))[0]

        output_path = os.path.join(
            output_dir,
            "{}_tracking.mp4".format(filename)
        )
    else:
        output_path = os.path.abspath(output_path)
        output_parent = os.path.dirname(output_path)

        if output_parent:
            os.makedirs(output_parent, exist_ok=True)

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 25.0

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

    print("\n========== ANTI-UAV PIPELINE ==========")
    print("Input video:", source)
    print("Input frame shape:", frame.shape)
    print("Detection interval:", interval)
    print("Magnification:", magnification)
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

    detection_count = 0
    tracking_count = 0

    start_time = time.time()

    # --------------------------------------------------
    # Main detection + tracking loop
    # --------------------------------------------------

    try:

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

                detection_count += 1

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

                if show:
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
                tracking_count += 1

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

                if show:
                    cv2.imshow("ANTI-UAV DEMO", visuframe)
                    cv2.waitKey(1)

                vw.write(visuframe)

    finally:

        # --------------------------------------------------
        # Release resources
        # --------------------------------------------------

        cap.release()
        vw.release()

        if show:
            cv2.destroyAllWindows()

    # --------------------------------------------------
    # Performance summary
    # --------------------------------------------------

    elapsed_time = time.time() - start_time

    overall_fps = (
        frame_count / elapsed_time
        if elapsed_time > 0
        else 0
    )

    print("\n========== DEMO SUMMARY ==========")

    if time_record:
        print(
            "Average tracking time:",
            round(float(np.array(time_record).mean()), 4),
            "seconds"
        )

    if det_time:
        print(
            "Average YOLO inference time:",
            round(float(np.array(det_time).mean()), 4),
            "seconds"
        )

    print("YOLO detection frames:", detection_count)
    print("KCF tracking frames:", tracking_count)
    print("Total output frames processed:", frame_count)
    print("Total processing time:", round(elapsed_time, 2), "seconds")
    print("Overall processing FPS:", round(overall_fps, 2))
    print("Output saved at:", output_path)
    print("==================================")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Anti-UAV Detection and Tracking Pipeline"
    )

    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Path to input video"
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save output video"
    )

    parser.add_argument(
        "--interval",
        type=int,
        default=10,
        help="Run YOLO again after this many tracking frames"
    )

    parser.add_argument(
        "--magnification",
        type=int,
        default=2,
        help="Output video magnification factor"
    )

    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable live display window"
    )

    args = parser.parse_args()

    run_pipeline(
        source=args.source,
        output_path=args.output,
        interval=args.interval,
        magnification=args.magnification,
        show=not args.no_display
    )
