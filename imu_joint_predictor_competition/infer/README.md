# 四足 IMU → 关节角 推理包

从 8 个腿部 IMU 的加速度+陀螺仪数据，预测 12 个关节角度。

## 文件清单

| 文件 | 作用 |
|------|------|
| `model.py` | 模型结构定义（LegFactorizedNet：腿因子化 LSTM 网络）|
| `predict.py` | 推理脚本（IMU → 关节角），含 `JointPredictor` 类 |
| `calibrate.py` | 标定脚本（消除舵机零点差异 + 记录静态姿态）|
| `gate.py` | 运动门控模块（比赛随机动腿场景，抑制静态腿幻觉）|
| `leg_factorized.pt` | 模型权重（**需自行提供，不在本包内**）|

## ⚠️ 重要：根据场景选命令

| 场景 | 命令 |
|------|------|
| **比赛/随机动腿/单腿测试** | `python predict.py --input 数据.csv --calib calib.json --gate` |
| 步态动捕（walk/trot） | `python predict.py --input 数据.csv --calib calib.json`（**别加 --gate**）|

`--gate` 检测每条腿的 IMU 是否在动，静止的腿钉在静态姿态。
- 比赛随机动腿：必加，否则静态腿会幻觉抖动
- 协调步态：不要加，会把真运动误判为静止

## ⚠️ 重要：先用你的机器人标定一次

模型是在训练机器人的舵机标定下训练的。你的机器人舵机零点可能不同，
导致某些关节恒定偏移（典型症状：个别关节 MAE 异常大）。

```bash
# 标定：录一段含舵机读数的数据
python calibrate.py --input 标定数据.csv --save calib.json

# 之后所有预测都加 --calib
python predict.py --input 新数据.csv --output pred.csv --calib calib.json
```

标定只需做一次（只要机器人不变）。

## 环境依赖

```bash
pip install torch numpy pandas
```

## 用法

### 1. 对 CSV 文件预测

```bash
python predict.py --input 你的数据.csv --output predictions.csv
python predict.py --input 你的数据.csv --eval  # 含 servo 真值时算 MAE
```

### 2. 代码里调用

```python
from predict import JointPredictor
import numpy as np

pred = JointPredictor("leg_factorized.pt")
imu = np.random.randn(100, 48)   # (帧数, 48)
centers, angles = pred.predict(imu)   # angles: (帧数, 12)，单位度
```

## 数据格式要求

### 输入 IMU（48 维）

8 个传感器 × 6 轴，**顺序必须固定**：

| 索引 | 传感器 | 轴 |
|------|--------|----|
| 0–5 | left_front_upper_leg | acc_x,acc_y,acc_z,gyro_x,gyro_y,gyro_z |
| 6–11 | left_front_lower_leg | 同上 |
| 12–17 | right_front_upper_leg | 同上 |
| 18–23 | right_front_lower_leg | 同上 |
| 24–29 | left_back_upper_leg | 同上 |
| 30–35 | left_back_lower_leg | 同上 |
| 36–41 | right_back_upper_leg | 同上 |
| 42–47 | right_back_lower_leg | 同上 |

NaN 会自动填 0，不影响预测。

### 输出关节角（12 维，度）

每条腿 3 个 DOF，顺序：

| 索引 | 关节 |
|------|------|
| 0–2 | left_front: shoulder_pitch, shoulder_roll, elbow_pitch |
| 3–5 | right_front: shoulder_pitch, shoulder_roll, elbow_pitch |
| 6–8 | left_back: shoulder_pitch, shoulder_roll, elbow_pitch |
| 9–11 | right_back: shoulder_pitch, shoulder_roll, elbow_pitch |

## 模型权重说明

本包**不包含** `leg_factorized.pt` 权重文件，需自行提供。
加载时 checkpoint 内应含以下字段：
- `model_state`: 模型权重 state dict
- `stats`: 归一化统计量（`imu_mean`, `imu_std`, `sincos_mean`, `sincos_std`）
