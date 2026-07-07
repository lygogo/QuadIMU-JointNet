# 基于多IMU数据融合的VLA训练数据集采集方案

## 项目概述

本项目实现了一套面向四足机器人的**基于多IMU数据融合的关节姿态预测系统**。系统在四足机器人的四肢上安装8个姿态传感器（IMU），通过读取舵机角度获取关节真值数据，使用IMU传回的原始数据与真值进行训练。训练完成的模型可以仅输入传感器数据即可输出8个关节共24个关节姿态角。

### 核心流程

```
数据采集阶段：  8× IMU传感器 + 12× 舵机角度  →  同步采集  →  训练数据集(CSV)
模型训练阶段：  IMU数据(48维)  →  LegFactorizedNet  →  12关节角(24维sincos编码)
推理应用阶段：  8× IMU传感器  →  实时模型预测  →  12关节角输出
```

## 项目结构

```
├── servo_dog_data_collector-final.py   # 数据采集脚本（舵机+IMU同步采集）
├── dog_pred_tcp_server.py              # 离线预测结果TCP发送服务
├── start_server.bat                    # 启动脚本
├── imu_joint_predictor/
│   └── infer/
│       ├── model.py                    # 模型结构定义（LegFactorizedNet）
│       ├── predict.py                  # 推理脚本（IMU → 关节角）
│       ├── calibrate.py                # 标定脚本（消除舵机零点差异）
│       ├── gate.py                     # 运动门控模块（抑制静态腿幻觉）
│       └── README.md                   # 推理包详细说明
```

## 系统架构

### 1. 硬件配置

| 组件 | 数量 | 说明 |
|------|------|------|
| 四足机器人 | 1 | 舵机驱动的四足机器人，12个舵机控制8个关节 |
| IMU传感器 | 8 | WiFi姿态传感器，每条腿2个（大腿+小腿） |
| 通信方式 | - | IMU通过UDP传输数据，舵机通过串口通信 |

#### 传感器安装位置

| 位置 | 传感器编号 |
|------|-----------|
| 左前大腿 / 左前小腿 | 2个 |
| 右前大腿 / 右前小腿 | 2个 |
| 左后大腿 / 左后小腿 | 2个 |
| 右后大腿 / 右后小腿 | 2个 |

#### 关节定义

每条腿3个自由度：肩关节俯仰（shoulder_pitch）、肩关节横滚（shoulder_roll）、肘关节俯仰（elbow_pitch），共12个关节角。

### 2. 数据采集

运行数据采集脚本，同步采集12个舵机角度和8个IMU传感器数据：

```bash
python servo_dog_data_collector-final.py
```

#### 采集流程

1. 初始化舵机串口通信
2. 启动IMU传感器UDP监听
3. 等待8路传感器全部连接
4. 以舵机帧为时间锚点，最近邻匹配IMU数据
5. 按Session录制不同动作（站立、行走、小跑、转向等）
6. 输出同步后的CSV文件

#### 采集的Session类型

| 类别 | Session数 | 说明 |
|------|----------|------|
| 基础步态 | 30 | 站立、慢走、快走、小跑、转向、起停、混合 |
| 地形变化 | 12 | 地毯、草地、斜坡、碎石等 |
| 负载变化 | 6 | 电池、重物、不对称负载 |
| IMU位置扰动 | 3 | 传感器偏移/更换 |
| 跨天重复 | 4 | 验证可重复性 |
| 重复加强 | 20 | 统计可靠性 + 弱点强化 |

#### 输出数据格式

CSV文件包含98列：

| 部分 | 列数 | 说明 |
|------|------|------|
| 同步信息 | 2 | sync_id, timestamp_s |
| 关节角度 | 24 | 8关节 × 3轴(yaw/pitch/roll) |
| IMU数据 | 72 | 8传感器 × 9轴(acc/gyro/mag_xyz) |

### 3. 模型训练

#### 训练数据

使用采集的CSV数据，以IMU的48维数据（8传感器 × acc_xyz + gyro_xyz）作为输入，以12个舵机关节角度作为真值标签进行监督学习。

#### 模型架构：LegFactorizedNet

```
输入: (batch, window=32, 48)  — 8 IMU × 6轴
  │
  ├─ 每腿独立BiLSTM编码器 × 4  ← 腿标识Embedding
  │     (每腿12维IMU → 64维隐藏)
  │
  ├─ 跨腿BiLSTM融合
  │     (4×64=256维 → 128维隐藏)
  │
  └─ 每腿回归头 × 4
        (融合+腿编码+Embedding → 6维sincos)
  │
输出: (batch, 24) — 12关节角 × (sin, cos)
```

**设计思路**：
- **腿部因子化**：每条腿独立编码，利用四足运动的腿部局部性
- **跨腿融合**：通过BiLSTM捕获腿间协调关系（如对角步态）
- **sincos编码**：将角度编码为(sin, cos)对，避免0°/360°跳变

#### 训练细节

- 滑窗大小：32帧
- 预测方式：中心帧预测（预测窗口中间帧的关节角）
- 输出解码：`atan2(sin, cos) % 360` 转换为角度（度，[0, 360)）
- 归一化：输入IMU和输出sincos均做z-score归一化
- 有效性标记：支持NaN输入（缺失传感器数据自动填0并标记有效性）

### 4. 模型推理

#### 对CSV文件批量预测

```bash
# 基本预测
python imu_joint_predictor/infer/predict.py --input 数据.csv --output predictions.csv

# 含真值时评估MAE
python imu_joint_predictor/infer/predict.py --input 数据.csv --eval

# 带标定和门控（比赛/随机动腿场景）
python imu_joint_predictor/infer/predict.py --input 数据.csv --calib calib.json --gate
```

#### 代码调用

```python
from predict import JointPredictor
import numpy as np

pred = JointPredictor("leg_factorized.pt")
imu = np.random.randn(100, 48)   # (帧数, 48)
centers, angles = pred.predict(imu)   # angles: (帧数, 12)，单位度
```

#### 输入输出格式

**输入**：48维IMU向量（8传感器 × 6轴），顺序固定：

| 索引 | 传感器 | 轴 |
|------|--------|----|
| 0–5 | 左前大腿 | acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z |
| 6–11 | 左前小腿 | 同上 |
| 12–17 | 右前大腿 | 同上 |
| 18–23 | 右前小腿 | 同上 |
| 24–29 | 左后大腿 | 同上 |
| 30–35 | 左后小腿 | 同上 |
| 36–41 | 右后大腿 | 同上 |
| 42–47 | 右后小腿 | 同上 |

**输出**：12维关节角（度，[0, 360)），顺序：

| 索引 | 关节 |
|------|------|
| 0–2 | 左前腿: shoulder_pitch, shoulder_roll, elbow_pitch |
| 3–5 | 右前腿: shoulder_pitch, shoulder_roll, elbow_pitch |
| 6–8 | 左后腿: shoulder_pitch, shoulder_roll, elbow_pitch |
| 9–11 | 右后腿: shoulder_pitch, shoulder_roll, elbow_pitch |

### 5. 标定与门控

#### 标定（calibrate.py）

消除不同机器人之间舵机零点差异。标定只需做一次：

```bash
python imu_joint_predictor/infer/calibrate.py --input 标定数据.csv --save calib.json
```

#### 运动门控（gate.py）

抑制静态腿的幻觉运动，适用于比赛/随机动腿场景：

- 检测每条腿的IMU运动能量
- 能量高 → 保留模型预测
- 能量低 → 钉在静态姿态或最近动态位置

> ⚠️ 协调步态（walk/trot）场景**不要**启用门控，会误判真运动为静止。

### 6. 离线TCP发送

将预测结果通过TCP发送到Unity进行可视化仿真：

```bash
python dog_pred_tcp_server.py --pred predictions.csv
```

## 环境依赖

```bash
pip install torch numpy pandas
```

数据采集额外依赖：
- 舵机通信SDK（scservo_sdk）
- Windows环境（串口通信）

## 竞赛信息

本项目参加全国大学生嵌入式芯片与系统设计竞赛（嵌赛）。
