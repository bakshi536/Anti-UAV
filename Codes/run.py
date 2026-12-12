
import argparse
import os

from pipeline import run_pipeline


def main():

    parser = argparse.ArgumentParser(
        description="Anti-UAV Detection and Tracking Prototype"
    )

    parser.add_argument(
        "--source",
        type=str,
        required=True,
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
        help="YOLO detection interval"
    )

    parser.add_argument(
        "--magnification",
        type=int,
        default=2,
        help="Output video magnification"
    )

    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable display window"
    )

    args = parser.parse_args()

    run_pipeline(
        source=os.path.abspath(args.source),
        output_path=args.output,
        interval=args.interval,
        magnification=args.magnification,
        show=not args.no_display
    )


if __name__ == "__main__":
    main()
