# Safety Goggles Detection Using Edge AI

An on-device safety system that uses a Raspberry Pi 5 and Hailo AI accelerator to detect whether tracked people are wearing safety goggles. The system displays face-level results and uses an RGB LED panel to indicate unknown, compliant, or non-compliant states.

This project is aimed at makerspaces and machine-shop entry points where continuous manual PPE checks are impractical.

## MVP Scope

The current MVP provides a standalone camera demo under the following conditions:

- Raspberry Pi 5 with a Hailo AI Hat+ 2
- Raspberry Pi camera
- SCRFD face detection and tracking
- Cropped-face goggles detection using a compiled Hailo Executable Format (`.hef`) model
- Temporal state tracking to reduce brief misclassification flicker
- OpenCV face-grid preview and optional NeoPixel LED output

The MVP identifies whether a detected person is wearing safety glasses. It is not a complete access-control system and does not measure or identify other PPE.

## Operation

1. The Raspberry Pi camera captures RGB frames.
2. An SCRFD model detects faces and ByteTrack assigns each person a stable track ID.
3. Each tracked face crop is sent to a YOLOv11 or YOLO26 goggles model compiled for Hailo.
4. The highest-confidence goggles result is converted to a per-frame `1` or `0` score.
5. A 1.5-second observation window smooths each track into `UNKNOWN`, `WEARING`, or `NOT_WEARING`.
6. The preview marks each face by track and state; the LED turns amber, green, or red. If any tracked person is not wearing goggles, the aggregate LED state is red.

### Reasoning

- **Face tracking:** Stable IDs prevent unrelated detections from resetting each person's state.
- **Separate face and goggles models:** This isolates face localization from PPE classification and lets each model be replaced independently. It also ensures that PPE classification is only run on areas of interest in the images, and only when those areas of interest are present.
- **Temporal hysteresis:** Requiring repeated observations and asymmetric thresholds prevents noisy, one-frame detections from changing the LED state. Becoming `WEARING` requires more evidence than returning to `NOT_WEARING`.
- **Aggregation of all subjects in frame:** One non-compliant tracked person makes the overall state red. Nobody in the image
- **Indication of operation at all times:** The LED strip is yellow when no faces are present to show that the device is running.
- **Letterboxing:** Face crops are padded rather than stretched so the goggles model receives the same proportions during training and inference.

## Hardware and Software

**Required**

- Raspberry Pi 5
- Hailo AI Hat+ 2
- Raspberry Pi camera
- Raspberry Pi OS
- Addressable LED strip

**Runtime**

- Python 3
- OpenCV
- Hailo Runtime
- Picamera2
- NumPy
- Ultralytics and Hailo-compiled `.hef` models

The supplied runtime models are stored in `PPE/models/` and labels in `PPE/labels/goggles.txt`.

## Installation and Running

Follow [installation.md](installation.md) for the Raspberry Pi, Hailo, virtual-environment, camera, and dependency setup.

For a normal run:

```bash
source ./.venv/bin/activate
python3 PPE/detection.py
```

Press `q` in the preview window to stop the application.

To test LED logic without electronics, set `LED_SIMULATE = True` in `PPE/config.py`.

## Verification

The repository does not currently contain an automated test suite or repeatable benchmark dataset. Demonstration and evaluation should therefore record all of the following for the deployed hardware:

| Criterion | Record |
|---|---|
| Detection quality | Precision, recall, and confusion matrix on a held-out makerspace dataset |
| Real-time performance | Frames per second and end-to-end camera-to-LED latency |
| Stability | State-transition and flicker results across 1.5-second observation windows |
| Standalone operation | Camera, preview, Hailo model, and LED behavior on the target Raspberry Pi |
| Failure behavior | Performance with no faces, poor lighting, partial faces, and false positives |

Testing was performed using fifty trials for each YOLO model constructed, and it can be found in the file "PPE Detection Fall 2026 Testing.xlsx".

## Current Limitations

- Prescription glasses can resemble safety goggles, so classification robustness depends heavily on training data and viewpoint.
- False positives were found in testing, which is a safety-relevant failure and should be investigated before final deployment.
- Testing of mounting hardware and magnets has not been performed to ensure that the system does not interfere with a working lathe. This was partially due to a lack of operable lathes in the Invention Studio, a lack of time, and a focus on creating and testing the software.
- A makerspace deployment, fixed camera position, and larger held-out test set are still needed to establish real-world performance.
- The system evaluates only goggles, not a complete PPE checklist.
- It requires local access to a hardware-specific Hailo toolchain and compatible model export.

## Model Training and Compilation

Training and compilation assets are in `PPE/training/`.

- `model_trainer.ipynb` trains a YOLO model in Google Colab.
- `model_compiler.py` compiles trained weights into Hailo `.hef` format.

Use this workflow only from a supported Python environment and with a Hailo Dataflow Compiler installation. Detailed requirements and commands are documented in [PPE/training/README.md](PPE/training/README.md).
