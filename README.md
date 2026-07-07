# Multi-IMU Data Fusion Based VLA Training Dataset Collection Scheme

## Overview

This project implements a **joint pose prediction system for quadruped robots based on multi-IMU data fusion**. Eight inertial measurement units (IMUs) are mounted on the robot's four legs. During data collection, servo motor angles are read as ground truth, and the raw IMU data is paired with these ground truth labels for training. Once trained, the model can predict 24 joint pose angles across 8 joints using only IMU sensor data as input.

### Core Pipeline

```
Data Collection:  8× IMU sensors + 12× servo angles  →  Synchronized acquisition  →  Training dataset (CSV)
Model Training:   IMU data (48-dim)  →  LegFactorizedNet  →  12 joint angles (24-dim sincos encoding)
Inference:        8× IMU sensors  →  Real-time model prediction  →  12 joint angle outputs
```

## Project Structure

```
├── servo_dog_data_collector-final.py   # Data collection script (servo + IMU synchronized acquisition)
├── dog_pred_tcp_server.py              # Offline prediction TCP streaming server
├── start_server.bat                    # Startup script
├── imu_joint_predictor/
│   └── infer/
│       ├── model.py                    # Model architecture (LegFactorizedNet)
│       ├── predict.py                  # Inference script (IMU → joint angles)
│       ├── calibrate.py                # Calibration script (eliminate servo zero-point differences)
│       ├── gate.py                     # Motion gating module (suppress hallucination on static legs)
│       └── README.md                   # Inference package detailed documentation
```

## System Architecture

### 1. Hardware Configuration

| Component | Quantity | Description |
|-----------|----------|-------------|
| Quadruped robot | 1 | Servo-driven quadruped with 12 servos controlling 8 joints |
| IMU sensors | 8 | WiFi-based attitude sensors, 2 per leg (upper + lower) |
| Communication | — | IMU via UDP, servos via serial port |

#### Sensor Placement

| Position | Sensors |
|----------|---------|
| Left front upper/lower leg | 2 |
| Right front upper/lower leg | 2 |
| Left back upper/lower leg | 2 |
| Right back upper/lower leg | 2 |

#### Joint Definition

Each leg has 3 degrees of freedom: shoulder pitch (shoulder_pitch), shoulder roll (shoulder_roll), and elbow pitch (elbow_pitch), totaling 12 joint angles.

### 2. Data Collection

Run the data collection script to synchronously acquire 12 servo angles and 8 IMU sensor readings:

```bash
python servo_dog_data_collector-final.py
```

#### Collection Workflow

1. Initialize servo serial communication
2. Start IMU sensor UDP listener
3. Wait for all 8 IMU sensors to connect
4. Use servo frames as time anchors, nearest-neighbor matching with IMU data
5. Record different actions in sessions (stand, walk, trot, turn, etc.)
6. Output synchronized CSV files

#### Session Types

| Category | Sessions | Description |
|----------|----------|-------------|
| Basic gaits | 30 | Stand, slow walk, fast walk, trot, turning, start-stop, mixed |
| Terrain variation | 12 | Carpet, grass, slope, gravel, etc. |
| Payload variation | 6 | Battery, heavy load, asymmetric load |
| IMU perturbation | 3 | Sensor shift/swapping |
| Cross-day repeats | 4 | Verify repeatability |
| Augmented repeats | 20 | Statistical reliability + weak-point reinforcement |

#### Output Data Format

CSV files contain 98 columns:

| Section | Columns | Description |
|---------|---------|-------------|
| Sync info | 2 | sync_id, timestamp_s |
| Joint angles | 24 | 8 joints × 3 axes (yaw/pitch/roll) |
| IMU data | 72 | 8 sensors × 9 axes (acc/gyro/mag xyz) |

### 3. Model Training

#### Training Data

Using the collected CSV data, the 48-dimensional IMU data (8 sensors × acc_xyz + gyro_xyz) serves as input, and the 12 servo joint angles serve as ground truth labels for supervised learning.

#### Model Architecture: LegFactorizedNet

```
Input: (batch, window=32, 48)  — 8 IMU × 6 axes
  │
  ├─ Per-leg BiLSTM encoder × 4  ← Leg identity Embedding
  │     (12-dim IMU per leg → 64-dim hidden)
  │
  ├─ Cross-leg BiLSTM fusion
  │     (4×64=256-dim → 128-dim hidden)
  │
  └─ Per-leg regressor head × 4
        (fusion + leg code + embedding → 6-dim sincos)
  │
Output: (batch, 24) — 12 joint angles × (sin, cos)
```

**Design Rationale**:
- **Leg factorization**: Each leg is encoded independently, exploiting the locality of quadruped locomotion
- **Cross-leg fusion**: BiLSTM captures inter-leg coordination (e.g., diagonal gait patterns)
- **Sincos encoding**: Encodes angles as (sin, cos) pairs to avoid 0°/360° discontinuity

#### Training Details

- Sliding window size: 32 frames
- Prediction mode: Center-frame prediction (predicting the joint angles of the middle frame in the window)
- Output decoding: `atan2(sin, cos) % 360` converts to angles in degrees [0, 360)
- Normalization: Z-score normalization for both input IMU and output sincos
- Validity masking: Supports NaN inputs (missing sensor data is auto-filled with 0 and flagged)

### 4. Model Inference

#### Batch Prediction on CSV Files

```bash
# Basic prediction
python imu_joint_predictor/infer/predict.py --input data.csv --output predictions.csv

# Evaluate MAE when ground truth is available
python imu_joint_predictor/infer/predict.py --input data.csv --eval

# With calibration and gating (competition / random leg movement scenarios)
python imu_joint_predictor/infer/predict.py --input data.csv --calib calib.json --gate
```

#### Programmatic Usage

```python
from predict import JointPredictor
import numpy as np

pred = JointPredictor("leg_factorized.pt")
imu = np.random.randn(100, 48)   # (num_frames, 48)
centers, angles = pred.predict(imu)   # angles: (num_frames, 12), in degrees
```

#### Input/Output Format

**Input**: 48-dimensional IMU vector (8 sensors × 6 axes), fixed order:

| Index | Sensor | Axes |
|-------|--------|------|
| 0–5 | Left front upper leg | acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z |
| 6–11 | Left front lower leg | Same as above |
| 12–17 | Right front upper leg | Same as above |
| 18–23 | Right front lower leg | Same as above |
| 24–29 | Left back upper leg | Same as above |
| 30–35 | Left back lower leg | Same as above |
| 36–41 | Right back upper leg | Same as above |
| 42–47 | Right back lower leg | Same as above |

**Output**: 12-dimensional joint angles (degrees, [0, 360)), order:

| Index | Joint |
|-------|-------|
| 0–2 | Left front: shoulder_pitch, shoulder_roll, elbow_pitch |
| 3–5 | Right front: shoulder_pitch, shoulder_roll, elbow_pitch |
| 6–8 | Left back: shoulder_pitch, shoulder_roll, elbow_pitch |
| 9–11 | Right back: shoulder_pitch, shoulder_roll, elbow_pitch |

### 5. Calibration and Motion Gating

#### Calibration (calibrate.py)

Eliminates servo zero-point differences between robots. Calibration only needs to be done once:

```bash
python imu_joint_predictor/infer/calibrate.py --input calibration_data.csv --save calib.json
```

#### Motion Gating (gate.py)

Suppresses hallucinated motion on static legs, suitable for competition / random leg movement scenarios:

- Computes per-leg IMU motion energy
- High energy → keep model prediction
- Low energy → pin to rest pose or last valid dynamic position

> ⚠️ Do **not** enable gating for coordinated gait (walk/trot) scenarios — it may misjudge real motion as static.

### 6. Offline TCP Streaming

Stream prediction results via TCP for visualization:

```bash
python dog_pred_tcp_server.py --pred predictions.csv
```

## Dependencies

```bash
pip install torch numpy pandas
```

Additional dependencies for data collection:
- Servo communication SDK (scservo_sdk)
- Windows environment (for serial communication)

## Competition

This project participates in the National Undergraduate Embedded Chip and System Design Competition.
