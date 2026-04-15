# A Hardware-Aware and Energy-Efficient Edge Vision Framework for Neural Processing Unit-Based Embedded Systems: A Case Study of Coffee Fruit Ripeness Detection

This repository contains the official implementation of the proposed hardware-aware and energy-efficient edge vision framework, featuring **YOLO11-BCS**—an optimized object detection model based on YOLOv11. Designed specifically for Neural Processing Unit (NPU) based embedded systems, this framework is demonstrated through a comprehensive case study on coffee fruit ripeness detection on the Rockchip NPU platform.

It supports end-to-end model deployment, performance benchmarking (FPS/Power), robustness evaluation, and Class Activation Map (CAM) visualization.

## Project Structure

```
bifa_npu_yolo/
├── NPU_code/                          # NPU deployment scripts
│   ├── convert_fast_s320.py            # ONNX to RKNN model conversion
│   └── batch_infer_fps_s320_E.py     # NPU batch inference + FPS/Power testing
├── ultralytics/                       # Modified Ultralytics YOLO framework
│   ├── nn/modules/head.py             # Implementation of Simplified Head (SRH)
│   └── cfg/models/11/
│       └── YOLO11-BCS.yaml           # YOLO11-BCS model configuration
├── CAM.py                             # Class Activation Map (CAM) visualization
├── generate_corrupted_test_sets.py   # Generation of corrupted test sets
├── run_robustness_sweep.py          # Robustness evaluation under Gaussian noise
└── requirements.txt                  # Python dependencies
```

## Model Architecture: YOLO11-BCS

YOLO11-BCS introduces several key architectural improvements over the standard YOLOv11 to enhance detection accuracy and inference efficiency on edge devices:

### 1. BIFA Module

The **BIFA Module** (implemented as `Custom_module` in [block.py](ultralytics/nn/modules/block.py)) is integrated into the P4 and P5 stages of the backbone. It utilizes a multi-branch structure with depthwise convolutions to effectively capture multi-scale spatial information and cross-channel dependencies, significantly enhancing the model's feature extraction capabilities for complex agricultural scenarios.

### 2. Cross-stage partial network with compact inverted block (C2fCIB)

In the detection head (P5/32 stage), we utilize the **C2fCIB** module (implemented in [block.py](ultralytics/nn/modules/block.py)). This module combines the efficiency of the Cross-stage partial network (C2f) structure with **Compact Inverted Blocks (CIB)**, allowing the model to effectively focus on the most informative regions while maintaining a lightweight profile.

### 3. Simplified Regression Head (SRH)

The **Simplified Regression Head (SRH)** is a streamlined detection head specifically optimized for NPU deployment. It is implemented by directly modifying the `Detect` class in [head.py](ultralytics/nn/modules/head.py). 

The SRH removes the computationally expensive **DFL (Distribution Focal Loss) operator** and replaces standard convolutions in the regression branch with lightweight **Depthwise Separable Convolutions (DWConv)**. This significantly reduces the parameter count and computational complexity without sacrificing detection precision, ensuring high-speed inference on the Rockchip NPU platform.

```python
# Implementation of SRH in ultralytics/nn/modules/head.py
else:
    nn.ModuleList(
        nn.Sequential(
            nn.Sequential(DWConv(x, x, 3), Conv(x, c3, 1)),
            nn.Sequential(DWConv(c3, c3, 3), Conv(c3, c3, 1)),
            nn.Conv2d(c3, self.nc, 1),
        )
        for x in ch
    )
```

## Model Configuration

The complete model definition can be found in [YOLO11-BCS.yaml](ultralytics/cfg/models/11/YOLO11-BCS.yaml).

## Dataset Availability

The coffee fruit ripeness dataset used in this study is publicly available on Roboflow. You can access and download it from the following link:

**[Coffee Cherry Dataset](https://universe.roboflow.com/1-hqah6/coffee-cherry-20251206)**

## Detection Classes

The model is trained to detect 6 stages/conditions of coffee ripeness:

| ID | Class Name | Description |
|----|------------|-------------|
| 0 | Diseased | Diseased coffee cherries |
| 1 | Dry | Dried cherries |
| 2 | Overripe | Dark red, past peak ripeness |
| 3 | Ripe | Fully red, optimal ripeness |
| 4 | Semi-ripe | Yellow/Orange, partially ripe |
| 5 | Unripe | Green, not yet ripe |

## Environment Setup

### Dependency Installation

```bash
pip install -r requirements.txt
```

### NPU Toolchain

Model conversion requires the Rockchip RKNN SDK:

```bash
pip install rknnlite
```

Target Platform: `rk3576`

## Model Training

Train the model using the custom YOLO11-BCS configuration:

```bash
yolo detect train \
    data=data.yaml \
    model=ultralytics/cfg/models/11/YOLO11-BCS.yaml \
    epochs=300 \
    batch=64 \
    imgsz=320
```

For further assistance with executing the code, please contact: **shirong.guo@monash.edu**

## Model Export

After training, export the model to ONNX format:

```python
from ultralytics import YOLO

model = YOLO('best.pt')
model.export(format='onnx', imgsz=320)
```

## Model Conversion (ONNX → RKNN)

Convert the YOLO11-BCS ONNX model to RKNN format for NPU deployment. Hybrid quantization is supported for better accuracy.

```bash
cd NPU_code

# Update configurations in convert_fast_s320.py:
# - onnx_model: Path to ONNX model
# - target: 'rk3576'
# - head_outputs: Detection head output nodes

python convert_fast_s320.py
```

## NPU Performance Benchmarking

Run batch inference on the Rockchip NPU to measure FPS, latency, and power efficiency.

```bash
cd NPU_code

# Update configurations in batch_infer_fps_s320_E.py:
# - RKNN_MODEL: Path to RKNN model
# - IMG_DIR: Directory of test images
# - INPUT_SIZE: 320

python batch_infer_fps_s320_E.py
```

### Metrics

- **Avg inference time**: Average latency per frame (ms)
- **FPS**: Frames Per Second
- **Avg Power**: Average power consumption (W)
- **Efficiency**: FPS/W ratio

## Robustness Evaluation

### 1. Generating Corrupted Test Sets

Use `generate_corrupted_test_sets.py` to create test sets with various degradations (Gaussian noise, illumination changes, motion blur, and rain).

```bash
python generate_corrupted_test_sets.py \
    --dataset-root /path/to/original/dataset \
    --output-root /path/to/output/corrupted_test
```

### 2. Robustness Sweep

Evaluate model performance across different Gaussian noise levels.

```bash
python run_robustness_sweep.py \
    --weights best.pt \
    --data-root-yaml dataset/data_robustness.yaml \
    --project runs/robustness_sweep
```

## Class Activation Map (CAM) Visualization

Generate heatmaps using various Grad-CAM methods to visualize the model's focus areas.

```bash
python CAM.py \
    --weights best.pt \
    --method EigenCAM \
    --layers 16 19 22 \
    --imgsz 640
```

Supported CAM methods: `GradCAM`, `GradCAMPlusPlus`, `XGradCAM`, `EigenCAM`, `HiResCAM`, `LayerCAM`, etc.

## Hardware Interface

Power measurement is performed via the Linux `hwmon` interface:
`/sys/class/hwmon/hwmonX/power1_input`

Values are read in microwatts (µW) and automatically converted to Watts (W).

## Acknowledgments

This project is built upon the [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) framework.
