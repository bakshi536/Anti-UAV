
# Anti-UAV Detection and Tracking Prototype

An integrated UAV detection and tracking prototype built using the original Anti-UAV repository. The system processes prerecorded videos, detects UAVs using YOLO, and tracks detected targets using Kernelized Correlation Filters (KCF).

## Demo Preview

<p align="center">
  <img src="assets/execution_output.png" width="650" alt="Execution Performance Summary">
</p>

## Sample Execution Output
The prototype was tested on the `ir1.mp4` video with a detection interval of 10 frames.

<img width="950" height="272" alt="image" src="https://github.com/user-attachments/assets/a1ce6372-67bf-482a-a8ca-0a731f042a01" />


## 1. Features

- UAV detection using the pretrained YOLO model.
- Object tracking using KCF.
- Periodic YOLO detection to reinitialize tracking and reduce drift.
- Processing of prerecorded video inputs.
- Annotated output video with detection/tracking status.
- Performance statistics, including inference time and processing FPS.


## 2. Workflow

1. Read frames from the input video.
2. Run YOLO detection to identify the UAV.
3. Initialize the KCF tracker using the detected bounding box.
4. Track the UAV across subsequent frames using KCF.
5. Run YOLO again after a configurable number of frames.
6. Update the tracker with the latest detection.
7. Save the annotated video and display performance statistics.


## 3. Project Structure

```text

Codes/

├── detect\_wrapper/

│   └── weights/

│       └── best.pt

├── tracking\_wrapper/

├── testvideo/

│   └── extracted/

│       └── testvideo/

├── result/

│   └── demo\_outputs/

├── pipeline.py

├── run.py

└── README.md

```


## 4. Requirements

The prototype was developed and tested using:

- Python 3.8.20
- PyTorch 1.7.1
- Torchvision 0.8.2
- CUDA-enabled NVIDIA GPU
- OpenCV
- NumPy
- SciPy
- PyYAML
- tqdm
- Matplotlib
- Pillow
- Cython
- Numba

The original repository's dependency requirements should also be followed.

## 5. Running the Prototype

Activate the Conda environment:
```bash

conda activate antiuav

```

Navigate to the Codes directory:
```bash

cd Codes

```

Run the pipeline on a sample video:
```bash

python run.py --source testvideo/extracted/testvideo/ir4.mp4 --interval 10

```

### Command-line arguments

| Argument | Description |
|---|---|
| `--source` | Input video path |
| `--output` | Optional output video path |
| `--interval` | Number of frames tracked between YOLO detections |
| `--no-display` | Disable live display during processing |

Example with a custom output path:

```bash

python run.py --source testvideo/extracted/testvideo/ir4.mp4 --interval 10 --output result/demo\_outputs/output.mp4

```

## 6. Output



The annotated output video is saved by default in:

```text

result/demo\_outputs/

```

The pipeline also reports:


- Average YOLO inference time
- Average KCF tracking time
- Number of YOLO detection frames
- Number of KCF tracking frames
- Total processing time
- Overall processing FPS


## 7. Implementation Notes

- YOLO is used for initial detection and periodic target redetection.
- KCF performs tracking between detection steps.
- The tracker is reinitialized using fresh YOLO detections.
- The detection interval can be adjusted depending on the video and tracking performance.


## 8. Acknowledgement

This prototype is based on the original Anti-UAV repository:

https://github.com/ZhaoJ9014/Anti-UAV



