# coding=utf-8
# servo_dog_data_collector.py
# 舵机狗 IMU 数据采集脚本
# 功能：采集8个姿态传感器数据（关节角度列保留，填 0）

import sys
import time
import socket
import threading
import csv
import signal
import json
import os
import importlib.util
import msvcrt  # Windows按键检测
from collections import deque, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

# 实时关节角推理依赖（torch 缺失时自动禁用推理，不影响原始采集）
try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:
    torch = None
    _TORCH_AVAILABLE = False

# ==================== 配置区（用户自定义映射） ====================

# 关节名称顺序（输出顺序，CSV 列名保留，角度值填 0）
JOINT_NAMES = [
    "left_front_shoulder",
    "left_front_elbow",
    "right_front_shoulder",
    "right_front_elbow",
    "left_back_shoulder",
    "left_back_elbow",
    "right_back_shoulder",
    "right_back_elbow",
]

# 传感器配置（用户根据实际设备修改设备名称）
# 8个传感器：每条腿2个（大腿+小腿）
SENSOR_CONFIG = {
    "WT5500010431": "left_front_upper_leg",    # 左前大腿
    "WT5500010336": "left_front_lower_leg",    # 左前小腿
    "WT5500010240": "right_front_upper_leg",   # 右前大腿
    "WT5500010239": "right_front_lower_leg",   # 右前小腿
    "WT5500010441": "left_back_upper_leg",     # 左后大腿
    "WT5500010455": "left_back_lower_leg",     # 左后小腿
    "WT5500010337": "right_back_upper_leg",    # 右后大腿
    "WT5500010246": "right_back_lower_leg",    # 右后小腿
}

SENSOR_NAMES = [
    "left_front_upper_leg",
    "left_front_lower_leg",
    "right_front_upper_leg",
    "right_front_lower_leg",
    "left_back_upper_leg",
    "left_back_lower_leg",
    "right_back_upper_leg",
    "right_back_lower_leg",
]

UDP_PORT = 1399
SYNC_WINDOW_MS = 120  # 时间同步窗口 120ms（略大于 IMU 周期 100ms，吸收 ±20ms 网络抖动，避免边界共振丢帧）
WAIT_TIMEOUT = 60     # 等待传感器连接超时

# 传感器帧配置
SENSOR_FRAME_SIZE = 54
SENSOR_FRAME_BUFFER_SIZE = 500

# 时间同步配置
TIME_SYNC_SAMPLE_BUFFER_SIZE = 200
TIME_SYNC_MIN_SAMPLES = 5

# 缓冲区配置
TEMP_BUFFER_MAX_SIZE = 4096  # 容纳多个完整IMU周期（8路×54字节=432）

# 录制配置
DATA_STABILIZATION_WAIT = 5.0    # 传感器预热等待（前~100帧 IMU 数据为空，需等更久）
SENSOR_CONNECT_CONFIRM_WAIT = 2.0
RECORDING_LOOP_INTERVAL = 0.002  # 2ms，减少消费延迟
SKIP_FIRST_N_FRAMES = 50         # 跳过录制前N帧（传感器预热期数据全NaN）
MAX_STALE_MS = 300               # 传感器数据最大允许过期时间（毫秒）
                                 # 10Hz: 300ms ≈ 3个周期，覆盖偶发连续丢包
WARMUP_TIMEOUT_S = 30            # 预热超时：等待8路传感器有数据的最大秒数

# 电量预警阈值
BATTERY_WARNING_VOLTAGE = 320  # 3.2V预警阈值（SDK原始值）

# 输出文件
OUTPUT_FILE = r"E:\lcs_project\Python\深度学习-动捕\servo_dog_data.csv"

# ==================== 实时关节角推理配置 ====================
# 用 8 路 IMU(acc+gyro,48 维)经 leg_factorized 模型预测 12 个关节角。
# 模型用 32 帧窗口预测中心帧；采集器 ~10Hz → 满窗 3.2s，中心帧滞后约 1.6s。
# 仅依赖 torch+numpy（不导入 predict.py，因其顶部 import pandas 在本环境缺失）。
# 新模型包增加了 per-joint 标定（calibrate.py）+ per-leg 运动门控（gate.py）：
#   标定：消除本机舵机零点与训练机的差异（典型症状：个别关节恒偏 ~100°）
#   门控：抑制静态腿的幻觉运动（比赛/随机动腿场景），步态录制不加门控
MODEL_INFER_DIR = r"E:\lcs_project\Python\深度学习-动捕\imu_joint_predictor (3)\infer"
MODEL_CKPT_PATH = os.path.join(MODEL_INFER_DIR, "leg_factorized.pt")
MODEL_MODULE_PATH = os.path.join(MODEL_INFER_DIR, "model.py")
MODEL_CALIB_PATH = os.path.join(MODEL_INFER_DIR, "calib.json")  # 不存在则不标定（预测会有零点偏移）
INFER_WINDOW = 32          # 与训练窗口一致
INFER_ENABLED = True       # 总开关；torch/模型缺失时自动降级，不影响采集
GATE_ENABLED = False       # per-leg 运动门控开关（比赛/随机动腿场景开，步态录制关）
GATE_THRESHOLD = 0.18      # 门控能量阈值（归一化 IMU 空间），0=自动
GATE_SMOOTH_ALPHA = 0.3    # 动→静过渡平滑系数
# 模型输出 12 维关节角顺序（与 imu_joint_predictor/infer/predict.py 的 SERVO_NAMES 一致）
PRED_JOINT_NAMES = [
    "left_front_shoulder_pitch", "left_front_shoulder_roll", "left_front_elbow_pitch",
    "right_front_shoulder_pitch", "right_front_shoulder_roll", "right_front_elbow_pitch",
    "left_back_shoulder_pitch", "left_back_shoulder_roll", "left_back_elbow_pitch",
    "right_back_shoulder_pitch", "right_back_shoulder_roll", "right_back_elbow_pitch",
]

# ==================== 55-Session 录制配置 ====================
# 五个泛化维度：步态 / 地形 / 负载 / 速度 / IMU配置 + 跨天重复
# 录制脚本会按 day 分组显示，学生按录制日顺序录制即可

def _sess(sid, action, variant="", min_frames=2000, surface="tile", payload="none",
          speed="medium", day=1, imu="standard", instruction=""):
    """构建 session 配置项的辅助函数"""
    return {
        "id": sid, "action": action, "variant": variant,
        "min_frames": min_frames, "surface": surface, "payload": payload,
        "speed": speed, "day": day, "imu_config": imu,
        "instruction": instruction,
    }

SESSION_CONFIG = [
    # ===== A. 基础步态（Day 1-2，平地瓷砖，无负载，标准IMU）— 30 session =====
    # Day 1 上半：站立 + 慢走 + 快走
    _sess(1,  "stand",      "",          500,  instruction="自然站立，全身不动，保持 2-3 分钟"),
    _sess(2,  "stand",      "head_down", 500,  instruction="站立姿势，头部/前半身略低"),
    _sess(3,  "stand",      "head_up",   500,  instruction="站立姿势，头部/前半身略抬高"),
    _sess(4,  "walk_slow",  "",          3000, speed="slow",   instruction="慢速直线行走，约 0.2m/s，匀速"),
    _sess(5,  "walk_slow",  "",          3000, speed="medium", instruction="中速直线行走，约 0.35m/s，匀速"),
    _sess(6,  "walk_slow",  "",          3000, speed="fast",   instruction="较快直线行走，约 0.5m/s，匀速"),
    _sess(7,  "walk_slow",  "random",    3000, speed="varied", instruction="随机变速直线行走，慢中快交替"),
    _sess(8,  "walk_fast",  "",          2000, speed="slow",   instruction="慢快走，约 0.5m/s"),
    _sess(9,  "walk_fast",  "",          2000, speed="medium", instruction="中快走，约 0.7m/s"),
    _sess(10, "walk_fast",  "",          2000, speed="fast",   instruction="极快走，约 0.9m/s"),
    _sess(11, "walk_fast",  "random",    2000, speed="varied", instruction="随机变快走"),
    # Day 2 下半：小跑 + 转向 + 起停 + 混合
    _sess(12, "trot",       "",          2000, speed="slow",   day=2, instruction="慢速对角小跑，约 0.5m/s"),
    _sess(13, "trot",       "",          2000, speed="normal", day=2, instruction="标准对角小跑，约 0.8m/s"),
    _sess(14, "trot",       "",          2000, speed="fast",   day=2, instruction="快速小跑，约 1.2m/s"),
    _sess(15, "trot",       "random",    2000, speed="varied", day=2, instruction="随机变速小跑"),
    _sess(16, "turn_left",  "radius0",   1500, day=2, instruction="【重点】原地小步左转，转向半径≈0，持续转"),
    _sess(17, "turn_left",  "radius30",  1500, day=2, instruction="【重点】左转绕圈，转向半径约 30cm，持续转圈"),
    _sess(18, "turn_left",  "radius100", 1500, day=2, instruction="【重点】左转大弧线，转向半径约 1m，走大圈"),
    _sess(19, "turn_left",  "mixed",     1500, day=2, instruction="【重点】左转混合，三种半径随机切换 + 90°/360°交替"),
    _sess(20, "turn_right", "radius0",   1500, day=2, instruction="【重点】原地小步右转，转向半径≈0，持续转"),
    _sess(21, "turn_right", "radius30",  1500, day=2, instruction="【重点】右转绕圈，转向半径约 30cm，持续转圈"),
    _sess(22, "turn_right", "radius100", 1500, day=2, instruction="【重点】右转大弧线，转向半径约 1m，走大圈"),
    _sess(23, "turn_right", "mixed",     1500, day=2, instruction="【重点】右转混合，三种半径随机切换"),
    _sess(24, "start_stop", "",          1000, day=2, instruction="反复：静止→起步→走几步→停下→静止，循环"),
    _sess(25, "start_stop", "",          1000, day=2, instruction="起停循环（第二组，不同节奏）"),
    _sess(26, "start_stop", "",          1000, day=2, instruction="起停循环（第三组，快速起停）"),
    _sess(27, "mixed",      "",          2000, day=2, instruction="随机切换步态：走→跑→走→停→跑"),
    _sess(28, "mixed",      "turning",   2000, day=2, instruction="含转向切换的混合：走→左转→跑→右转"),
    _sess(29, "mixed",      "speed",     2000, day=2, instruction="含速度切换的混合：慢走→快跑→慢走"),
    _sess(30, "mixed",      "full",      2000, day=2, instruction="全动作随机切换（最难，尽量自然）"),

    # ===== B. 地形变化（Day 3，无负载，标准IMU）— 12 session =====
    _sess(31, "walk_slow", "carpet",     2000, surface="carpet",     day=3, instruction="【地形】地毯上慢速直线行走"),
    _sess(32, "trot",      "carpet",     2000, surface="carpet",     day=3, instruction="【地形】地毯上对角小跑"),
    _sess(33, "walk_slow", "grass",      2000, surface="grass",      day=3, instruction="【地形】草地上慢速直线行走"),
    _sess(34, "trot",      "grass",      2000, surface="grass",      day=3, instruction="【地形】草地上对角小跑"),
    _sess(35, "walk_slow", "slope_up",   2000, surface="slope_up",   day=3, instruction="【地形】上斜坡（约10°）慢走，反复上下"),
    _sess(36, "walk_slow", "slope_down", 2000, surface="slope_down", day=3, instruction="【地形】下斜坡慢走"),
    _sess(37, "trot",      "slope",      1500, surface="slope",      day=3, instruction="【地形】斜坡上小跑"),
    _sess(38, "walk_slow", "gravel",     2000, surface="gravel",     day=3, instruction="【地形】碎石/粗糙地面上慢走"),
    _sess(39, "trot",      "gravel",     1500, surface="gravel",     day=3, instruction="【地形】碎石/粗糙地面上小跑"),
    _sess(40, "walk_slow", "tile2",      2000, surface="tile2",      day=3, instruction="【地形】换一个地点的瓷砖地面慢走（对照）"),
    _sess(41, "walk_slow", "foam",       2000, surface="foam",       day=3, instruction="【地形】泡沫垫/软地面上慢走（+小跑）"),
    _sess(42, "walk_slow", "rough",      1500, surface="rough",      day=3, instruction="【地形】其他粗糙表面慢走"),

    # ===== C. 负载变化（Day 4，平地瓷砖，标准IMU）— 6 session =====
    _sess(43, "walk_slow", "battery",    2000, payload="battery",    day=4, instruction="【负载】背部绑电池，慢走（+小跑）"),
    _sess(44, "trot",      "battery",    2000, payload="battery",    day=4, instruction="【负载】背部绑电池，小跑"),
    _sess(45, "walk_slow", "heavy",      2000, payload="heavy",      day=4, instruction="【负载】背部加重物，慢走"),
    _sess(46, "trot",      "heavy",      2000, payload="heavy",      day=4, instruction="【负载】背部加重物，小跑"),
    _sess(47, "walk_slow", "asym_left",  2000, payload="asym_left",  day=4, instruction="【负载】左侧单边挂载（不对称），慢走（+小跑）"),
    _sess(48, "walk_slow", "asym_right", 2000, payload="asym_right", day=4, instruction="【负载】右侧单边挂载（不对称），慢走（+小跑）"),

    # ===== D. IMU 位置扰动（Day 5，平地瓷砖，无负载）— 3 session =====
    _sess(49, "walk_slow", "imu_shift",  2500, imu="shift",   day=5, instruction="【IMU鲁棒】把8个IMU各轻微旋转/偏移约5°后，慢走（+小跑）"),
    _sess(50, "walk_slow", "imu_swap",   2500, imu="swap",    day=5, instruction="【IMU鲁棒】换一批不同的WT901传感器，慢走（+小跑）"),
    _sess(51, "walk_slow", "imu_normal2",2500, imu="standard", day=5, instruction="【IMU鲁棒】标准安装对照（重新装回标准位置），慢走（+小跑）"),

    # ===== E. 跨天重复（Day 5-6，验证可靠性）— 4 session =====
    _sess(52, "trot",      "day2",       2000, day=5, instruction="【跨天】重复#12标准小跑，换一天重新录（验证可重复性）"),
    _sess(53, "turn_left", "day2",       1500, day=5, instruction="【跨天】重复#16原地左转，换一天重新录"),
    _sess(54, "walk_slow", "day3",       3000, day=6, instruction="【跨天】重复#4慢速行走，再换一天录"),
    _sess(55, "mixed",     "day3",       2000, day=6, instruction="【跨天】重复#27混合步态，再换一天录"),

    # ===== F. 重复加强（Day 7）— 攻弱点(turn) + 统计可靠性 + 跨天三 — 20 session =====
    # 基础步态重复（统计可靠性：同动作多录几次）
    _sess(56, "walk_slow", "rep1",  3000, speed="medium", day=7, instruction="【重复】慢速行走（中速，统计用）"),
    _sess(57, "walk_slow", "rep2",  3000, speed="fast",   day=7, instruction="【重复】慢速行走（较快，统计用）"),
    _sess(58, "walk_fast", "rep1",  2000, speed="medium", day=7, instruction="【重复】快走（中速，统计用）"),
    _sess(59, "trot",      "rep1",  2000, speed="normal", day=7, instruction="【重复】标准小跑（统计用）"),
    _sess(60, "trot",      "rep2",  2000, speed="fast",   day=7, instruction="【重复】快速小跑（统计用）"),
    # turn 加强（攻弱点！不同速度/地形的转向，论文核心）
    _sess(61, "turn_left",  "rep_slow",  1500, speed="slow", day=7, instruction="【重点重复】慢速左转（半径30cm）"),
    _sess(62, "turn_left",  "rep_fast",  1500, speed="fast", day=7, instruction="【重点重复】快速左转（半径30cm）"),
    _sess(63, "turn_left",  "rep_carpet",1500, surface="carpet", day=7, instruction="【重点重复】地毯上左转（半径30cm）"),
    _sess(64, "turn_right", "rep_slow",  1500, speed="slow", day=7, instruction="【重点重复】慢速右转（半径30cm）"),
    _sess(65, "turn_right", "rep_fast",  1500, speed="fast", day=7, instruction="【重点重复】快速右转（半径30cm）"),
    _sess(66, "turn_right", "rep_carpet",1500, surface="carpet", day=7, instruction="【重点重复】地毯上右转（半径30cm）"),
    # 动态动作重复
    _sess(67, "start_stop", "rep1",  1000, day=7, instruction="【重复】起停循环"),
    _sess(68, "mixed",      "rep1",  2000, day=7, instruction="【重复】混合步态"),
    _sess(69, "mixed",      "rep_full2",2000, day=7, instruction="【重复】全动作随机混合"),
    # 跨天三（每个主步态录第三次，验证长期可重复性）
    _sess(70, "walk_slow", "day7",  3000, day=7, instruction="【跨天三】慢走第三次录（验证长期可重复）"),
    _sess(71, "trot",      "day7",  2000, day=7, instruction="【跨天三】小跑第三次录"),
    _sess(72, "turn_left", "day7",  1500, day=7, instruction="【跨天三】左转第三次录"),
    _sess(73, "turn_right","day7",  1500, day=7, instruction="【跨天三】右转第三次录"),
    _sess(74, "mixed",     "day7",  2000, day=7, instruction="【跨天三】混合第三次录"),
    _sess(75, "walk_fast", "day7",  2000, day=7, instruction="【跨天三】快走第三次录"),
]

# 录制日说明（给学生看的进度指引）
RECORDING_DAYS = {
    1: "Day 1（基础步态上半：站立+慢走+快走 #1-11）",
    2: "Day 2（基础步态下半：小跑+转向+起停+混合 #12-30）",
    3: "Day 3（地形变化：地毯/草地/斜坡/碎石 #31-42）",
    4: "Day 4（负载变化：电池/重物/不对称 #43-48）",
    5: "Day 5（IMU位置扰动+跨天上 #49-53）",
    6: "Day 6（跨天下+补录 #54-55）",
    7: "Day 7（重复加强：统计可靠性+turn攻弱点+跨天三 #56-75）",
}

# 输出目录
SESSIONS_DIR = r"E:\lcs_project\Python\深度学习-动捕\data\sessions"

# ==================== 数据结构 ====================

@dataclass
class RawSensorFrame:
    """单帧传感器原始数据"""
    device_name: str
    sensor_id: str
    recv_time: float
    chip_time_ms: int
    acc: Tuple[float, float, float]
    gyro: Tuple[float, float, float]
    mag: Tuple[float, float, float]
    battery: int = 0  # 电量百分比 (0-100)
    voltage: int = 0  # 电压原始值

@dataclass
class SyncedFrame:
    """同步帧：传感器数据（关节角度列填 0，无舵机数据）"""
    timestamp: float
    sync_id: int
    sensor_data: Dict[str, RawSensorFrame] = field(default_factory=dict)
    stale_sensors: Dict[str, float] = field(default_factory=dict)  # {sensor_id: staleness_ms}

    def to_csv_row(self) -> List:
        row = [self.sync_id, f"{self.timestamp:.4f}"]

        # 8个关节角度数据（无舵机，全部填 0）
        for joint_name in JOINT_NAMES:
            row.extend([0.0, 0.0, 0.0])  # yaw, pitch, roll

        # 8个传感器数据（每个传感器 9 个数据列 + 1 个 stale_ms 列）
        for sensor_id in SENSOR_NAMES:
            frame = self.sensor_data.get(sensor_id)
            if frame:
                stale = self.stale_sensors.get(sensor_id, 0.0)
                row.extend([frame.acc[0], frame.acc[1], frame.acc[2],
                           frame.gyro[0], frame.gyro[1], frame.gyro[2],
                           frame.mag[0], frame.mag[1], frame.mag[2],
                           round(stale, 1)])  # stale_ms: 0.0=实时, >0=hold填充(ms), NaN=无数据
            else:
                row.extend([float('nan')] * 10)  # 9 数据 + 1 stale

        return row

# ==================== 传感器配置指令 ====================

# 维特 WT901WiFi 传感器可通过串口发送寄存器命令配置输出频率。
# 默认输出频率仅 10Hz，8 路传感器共享 WiFi 导致严重丢包。
# 提高到 100Hz 后，80ms 窗口内每传感器有 8 帧，即使丢一半也有 4 帧。
#
# 配置方法（任选其一）：
#   方法1：用维特上位机软件 WitMotion.exe → 配置 → OutputRate → 选 100Hz → 保存
#   方法2：通过串口发送寄存器写入命令（下面自动执行）
#
# 传感器寄存器地址（WT协议）：
#   0x03: Output Rate (1=0.5Hz, 2=1Hz, 3=2Hz, 4=5Hz, 5=10Hz, 6=20Hz, 7=50Hz, 8=100Hz, 9=200Hz)
#   0x04: Bandwidth (同上编码)
#
# 注意：WiFi 传感器通过 UDP 通信，无法直接写寄存器。
#       需要用 USB Type-C 连接传感器，通过串口 COM 口写入。
#       如果传感器已经通过上位机配好 100Hz，下面代码不需要执行。

SENSOR_OUTPUT_RATE_REG = 0x03   # 输出频率寄存器
SENSOR_BANDWIDTH_REG = 0x04     # 带宽寄存器
SENSOR_RATE_100HZ = 8           # 寄存器值：100Hz
SENSOR_RATE_200HZ = 9           # 寄存器值：200Hz
SENSOR_BW_100HZ = 8             # 带宽 100Hz（消除重复数据）

def configure_sensor_rate(sensor_com_port: str, baudrate: int = 9600, rate_reg_val: int = SENSOR_RATE_100HZ):
    """通过串口配置传感器输出频率和带宽。

    ⚠️ 需要逐个传感器用 USB Type-C 连接电脑执行！
    ⚠️ WiFi 模式下无法写寄存器，必须用有线连接！

    WT901WiFi 写寄存器协议（维特标准）：
      帧头: FF AA
      寄存器地址: 1 byte
      数据低字节: 1 byte
      数据高字节: 1 byte
      写寄存器前必须先发 Unlock: FF AA 69 88 B5

    寄存器值（Output Rate）:
      0x01=0.5Hz, 0x02=1Hz, 0x03=2Hz, 0x04=5Hz, 0x05=10Hz(默认),
      0x06=20Hz, 0x07=50Hz, 0x08=100Hz, 0x09=200Hz

    Args:
        sensor_com_port: 传感器连接的 COM 口（如 'COM5'）
        baudrate: 串口波特率（维特默认 9600）
        rate_reg_val: 输出频率寄存器值（推荐 0x08=100Hz）
    """
    import serial

    try:
        ser = serial.Serial(sensor_com_port, baudrate, timeout=1)
        print(f"[配置] 已打开 {sensor_com_port} @ {baudrate}bps")

        # Step 1: Unlock — 必须先解锁才能写寄存器
        unlock_cmd = bytearray([0xFF, 0xAA, 0x69, 0x88, 0xB5])
        ser.write(unlock_cmd)
        time.sleep(0.3)
        resp = ser.read(64)
        print(f"  Unlock 响应: {resp.hex() if resp else '无'}")

        # Step 2: 写 Output Rate 寄存器
        # 格式: FF AA <reg> <DL> <DH>
        for reg_addr, reg_val, desc in [
            (SENSOR_OUTPUT_RATE_REG, rate_reg_val, "Output Rate"),
            (SENSOR_BANDWIDTH_REG, SENSOR_BW_100HZ, "Bandwidth"),
        ]:
            write_cmd = bytearray([
                0xFF, 0xAA,           # 帧头
                reg_addr,             # 寄存器地址
                reg_val & 0xFF,       # 数据低字节
                (reg_val >> 8) & 0xFF # 数据高字节
            ])
            ser.write(write_cmd)
            time.sleep(0.3)
            resp = ser.read(64)

            if resp and len(resp) >= 5 and resp[0] == 0xFF:
                print(f"  [OK] {desc} 写入: reg=0x{reg_addr:02X}, val={reg_val}")
            else:
                print(f"  [??] {desc} 响应: {resp.hex() if resp else '无响应'}")

        # Step 3: 保存配置
        save_cmd = bytearray([0xFF, 0xAA, 0x00, 0x00, 0x00])
        ser.write(save_cmd)
        time.sleep(0.5)
        resp = ser.read(64)
        print(f"  Save 响应: {resp.hex() if resp else '无'}")

        ser.close()
        print(f"[完成] 传感器配置已保存。拔掉 USB 后传感器以新频率工作。")

    except Exception as e:
        print(f"[错误] 传感器配置失败: {e}")
        print("  备用方案: 用维特上位机软件 WitMotion.exe → 配置 → Output Rate = 100Hz")


# ==================== 传感器数据采集 ====================

def get_sign_int16(value: int) -> int:
    """无符号16位转有符号"""
    return value if value < 32768 else value - 65536

def calculate_battery(voltage: int) -> int:
    """根据电压值计算电量百分比"""
    levels = [
        (396, 100), (393, 90), (387, 75), (382, 60),
        (379, 50), (377, 40), (373, 30), (370, 20),
        (368, 15), (350, 10), (340, 5)
    ]
    for v, pct in levels:
        if voltage > v:
            return pct
    return 0

def is_battery_low(voltage: int) -> bool:
    """判断电量是否低于预警阈值"""
    return voltage < BATTERY_WARNING_VOLTAGE

_TEMP_BUFFER = bytearray()  # 用 bytearray 替代 List[int]，性能更好
_TEMP_BUFFER_LOCK = threading.Lock()
_UNKNOWN_DEVICES: set[str] = set()  # 记录未知设备ID
_UNKNOWN_DEVICES_PRINTED: set[str] = set()  # 已打印过的未知设备（避免重复打印）

def parse_sensor_packets(data: bytes, recv_time: float, silent: bool = False) -> List[RawSensorFrame]:
    """解析传感器UDP数据包

    修复说明（2026-06-03）：
      - 原代码解析后未移除已消费字节，导致重复解析 + 缓冲区只增不减
      - 原代码 _TEMP_BUFFER.clear() 会丢弃未处理的半帧数据
      - 现改为 del _TEMP_BUFFER[:i] 只移除已消费字节，保留尾部半帧
      - TEMP_BUFFER_MAX_SIZE 从 100 提升到 4096（8路×54字节=432，需容纳多周期）

    Args:
        data: UDP接收的原始数据
        recv_time: 接收时间戳
        silent: 是否静默模式（不打印发现新设备的信息）
    """
    frames = []

    with _TEMP_BUFFER_LOCK:
        _TEMP_BUFFER.extend(data)
        buffer_len = len(_TEMP_BUFFER)
        i = 0

        while i + SENSOR_FRAME_SIZE <= buffer_len:
            # 检查帧头 WT (0x57, 0x54)
            if _TEMP_BUFFER[i] != 0x57 or _TEMP_BUFFER[i + 1] != 0x54:
                i += 1
                continue

            frame_data = _TEMP_BUFFER[i:i + SENSOR_FRAME_SIZE]
            i += SENSOR_FRAME_SIZE

            try:
                device_name = bytes(frame_data[:12]).decode('ascii', errors='replace').rstrip('\x00')
                if device_name not in SENSOR_CONFIG:
                    # 记录未知设备ID（静默记录，不打印）
                    if device_name and device_name not in _UNKNOWN_DEVICES:
                        _UNKNOWN_DEVICES.add(device_name)
                    continue

                sensor_id = SENSOR_CONFIG[device_name]

                # 片上时间戳
                ms = (frame_data[19] << 8) | frame_data[18]
                chip_time_ms = (frame_data[15] * 3600000 + frame_data[16] * 60000 +
                               frame_data[17] * 1000 + ms)

                # 加速度 (16g)
                scale_acc = 16.0 / 32768.0
                acc = (
                    round(get_sign_int16((frame_data[21] << 8) | frame_data[20]) * scale_acc, 3),
                    round(get_sign_int16((frame_data[23] << 8) | frame_data[22]) * scale_acc, 3),
                    round(get_sign_int16((frame_data[25] << 8) | frame_data[24]) * scale_acc, 3),
                )

                # 陀螺仪 (2000 deg/s)
                scale_gyro = 2000.0 / 32768.0
                gyro = (
                    round(get_sign_int16((frame_data[27] << 8) | frame_data[26]) * scale_gyro, 3),
                    round(get_sign_int16((frame_data[29] << 8) | frame_data[28]) * scale_gyro, 3),
                    round(get_sign_int16((frame_data[31] << 8) | frame_data[30]) * scale_gyro, 3),
                )

                # 磁力计 (100 uT)
                scale_mag = 100.0 / 1024.0
                mag = (
                    round(get_sign_int16((frame_data[33] << 8) | frame_data[32]) * scale_mag, 3),
                    round(get_sign_int16((frame_data[35] << 8) | frame_data[34]) * scale_mag, 3),
                    round(get_sign_int16((frame_data[37] << 8) | frame_data[36]) * scale_mag, 3),
                )

                # 电量 (字节46-47)
                voltage = (frame_data[47] << 8) | frame_data[46]
                battery = calculate_battery(voltage)

                frames.append(RawSensorFrame(
                    device_name=device_name,
                    sensor_id=sensor_id,
                    recv_time=recv_time,
                    chip_time_ms=chip_time_ms,
                    acc=acc,
                    gyro=gyro,
                    mag=mag,
                    battery=battery,
                    voltage=voltage,
                ))
            except Exception as e:
                # 记录解析异常，便于调试
                print(f"[解析错误] 数据包解析失败: {e}")
                continue

        # 【关键修复】只移除已消费的字节，保留尾部不完整的半帧
        del _TEMP_BUFFER[:i]

        # 有界保护：仅在异常膨胀时裁掉最老的字节，保留最新的
        if len(_TEMP_BUFFER) > TEMP_BUFFER_MAX_SIZE:
            del _TEMP_BUFFER[:len(_TEMP_BUFFER) - TEMP_BUFFER_MAX_SIZE]

    return frames

class TimeSynchronizer:
    """传感器时间同步器"""
    def __init__(self):
        self._calib_samples: Dict[str, deque] = defaultdict(lambda: deque(maxlen=TIME_SYNC_SAMPLE_BUFFER_SIZE))
        self._time_offset: Dict[str, float] = {}
        self._lock = threading.Lock()

    def add_sample(self, device: str, chip_time_ms: int, recv_time: float):
        with self._lock:
            chip_sec = chip_time_ms / 1000.0
            self._calib_samples[device].append((chip_sec, recv_time))
            if len(self._calib_samples[device]) >= TIME_SYNC_MIN_SAMPLES:
                samples = self._calib_samples[device]
                chip_times = np.array([s[0] for s in samples])
                sys_times = np.array([s[1] for s in samples])
                offsets = sys_times - chip_times
                self._time_offset[device] = float(np.median(offsets))

    def chip_to_sys_time(self, device: str, chip_time_ms: int) -> Optional[float]:
        with self._lock:
            if device not in self._time_offset:
                return None
            return chip_time_ms / 1000.0 + self._time_offset[device]

    def is_ready(self, devices: List[str]) -> bool:
        with self._lock:
            return all(d in self._time_offset for d in devices)

class SensorReceiver:
    """传感器UDP接收器"""
    def __init__(self, synchronizer: TimeSynchronizer):
        self.sync = synchronizer
        self._sock: Optional[socket.socket] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self.frame_buffer: Dict[str, deque] = {dev: deque(maxlen=SENSOR_FRAME_BUFFER_SIZE) for dev in SENSOR_CONFIG}
        self._connected_devices: set[str] = set()
        # 记录每个传感器最后一次收到数据的时间 {device_name: last_recv_time}
        self._last_recv_time: Dict[str, float] = {}
        self._lock = threading.Lock()

    @property
    def connected_devices(self) -> set[str]:
        with self._lock:
            return set(self._connected_devices)

    def get_active_devices(self, timeout_seconds: float = 2.0) -> Tuple[set[str], set[str]]:
        """获取活跃设备列表，返回 (active_devices, inactive_devices)

        判断逻辑：如果某设备 last_recv_time 超过 timeout_seconds 没更新，视为掉线
        """
        now = time.time()
        active = set()
        inactive = set()
        with self._lock:
            for dev in SENSOR_CONFIG:
                last_time = self._last_recv_time.get(dev, 0)
                if now - last_time > timeout_seconds:
                    inactive.add(dev)
                else:
                    active.add(dev)
        return active, inactive

    def get_battery_info(self) -> Dict[str, Tuple[int, int]]:
        """获取各传感器电量信息，返回 {sensor_id: (battery_pct, voltage)}

        注意：需要在传感器连接并接收数据后调用，否则返回空或旧数据
        """
        result = {}
        with self._lock:
            for dev_name, buffer in self.frame_buffer.items():
                if buffer:
                    latest_frame = buffer[-1]
                    sensor_id = SENSOR_CONFIG.get(dev_name, dev_name)
                    result[sensor_id] = (latest_frame.battery, latest_frame.voltage)
        return result

    def start(self) -> None:
        """启动UDP接收线程"""
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            # 增大内核接收缓冲区到 1MB，防止 8 路 IMU 突发流量导致内核静默丢包
            self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024 * 1024)
            actual_buf = self._sock.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)
            print(f"[UDP] 接收缓冲区: {actual_buf} bytes (目标 1MB)")
            self._sock.bind(('', UDP_PORT))
            self._sock.settimeout(1.0)
            self._running = True
            self._thread = threading.Thread(target=self._recv_loop, daemon=True)
            self._thread.start()
            print(f"[UDP] 监听端口 {UDP_PORT}")
        except Exception as e:
            self._sock.close()
            raise RuntimeError(f"[错误] UDP启动失败: {e}")

    def stop(self) -> None:
        """停止UDP接收"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=1.0)
        if self._sock:
            self._sock.close()

    def _recv_loop(self) -> None:
        """UDP数据接收循环（静默模式，不打印）"""
        while self._running:
            try:
                data, _ = self._sock.recvfrom(4096)
                recv_time = time.time()
                # 静默解析，避免后台线程打印干扰用户交互
                frames = parse_sensor_packets(data, recv_time, silent=True)
                for frame in frames:
                    self.sync.add_sample(frame.device_name, frame.chip_time_ms, recv_time)
                    with self._lock:
                        self.frame_buffer[frame.device_name].append(frame)
                        self._connected_devices.add(frame.device_name)
                        self._last_recv_time[frame.device_name] = recv_time
            except socket.timeout:
                continue
            except OSError as e:
                if not self._running:
                    break
                print(f"[UDP错误] {e}")
                continue
            except Exception as e:
                if not self._running:
                    break
                print(f"[UDP异常] {e}")
                continue

# ==================== 统一数据合并 ====================

class UnifiedFrameMerger:
    """统一时间合并：以系统时间间隔为锚点，最近邻匹配 IMU 传感器数据。

    核心思路：
      - 以系统时间按 _min_emit_interval（100ms）生成时间锚点，输出 ~10Hz
      - 对每个锚点，每个 IMU 传感器找时间最近的帧（容差 SYNC_WINDOW_MS/2）
      - 未匹配的传感器用 hold-last-valid 填充（MAX_STALE_MS 内）
      - 关节角度列始终填 0（无舵机数据）
    """
    def __init__(self, sensor_receiver: SensorReceiver,
                 synchronizer: TimeSynchronizer):
        self.sensor = sensor_receiver
        self.sync = synchronizer
        self._sync_id = 0
        self._processed_up_to: float = 0.0
        # hold-last-valid: 每个传感器最后一次有效数据 {sensor_id: (sys_time, RawSensorFrame)}
        self._last_valid: Dict[str, Tuple[float, RawSensorFrame]] = {}
        self._last_valid_lock = threading.Lock()
        # 降采样：基于时间间隔，距上次输出 ≥ min_interval 才 emit（避免批次积攒导致输出频率偏移）
        self._last_emit_time: float = 0.0
        self._min_emit_interval: float = 0.10  # 100ms → 10Hz
        # 每个传感器已匹配的最大时间（防止同一 IMU 帧被多个锚点重复匹配）
        self._last_matched_time: Dict[str, float] = {}
        # 合并操作整体锁（防止多线程竞态）
        self._merge_lock = threading.Lock()

    def merge_available_frames(self) -> List[SyncedFrame]:
        """以系统时间为锚点，最近邻匹配传感器数据（线程安全）"""
        with self._merge_lock:
            return self._merge_available_frames_inner()

    def _merge_available_frames_inner(self) -> List[SyncedFrame]:
        """合并逻辑内部实现（调用者需持有 _merge_lock）"""
        if not self.sync.is_ready(list(SENSOR_CONFIG.keys())):
            return []

        match_tol = SYNC_WINDOW_MS / 1000.0 / 2.0  # 最近邻匹配容差：60ms
        stale_sec = MAX_STALE_MS / 1000.0
        window_sec = SYNC_WINDOW_MS / 1000.0

        # 1. 收集传感器帧按 sensor_id 分组并排序（便于最近邻搜索）
        sensor_by_id: Dict[str, List[Tuple[float, RawSensorFrame]]] = defaultdict(list)
        with self.sensor._lock:
            for device_name, buf in self.sensor.frame_buffer.items():
                for frame in buf:
                    sys_t = self.sync.chip_to_sys_time(device_name, frame.chip_time_ms)
                    if sys_t is not None and sys_t > self._processed_up_to - stale_sec:
                        sensor_by_id[frame.sensor_id].append((sys_t, frame))
        for sid in sensor_by_id:
            sensor_by_id[sid].sort(key=lambda x: x[0])

        # 2. 以系统时间按间隔生成锚点
        now = time.time()
        if self._last_emit_time == 0.0:
            # 首次调用：将锚点起点设为安全截止时间之前一个间隔
            self._last_emit_time = now - window_sec - self._min_emit_interval

        safe_deadline = now - window_sec
        synced_frames: List[SyncedFrame] = []
        anchor_t = self._last_emit_time + self._min_emit_interval
        while anchor_t <= safe_deadline:
            self._last_emit_time = anchor_t
            sf = SyncedFrame(timestamp=anchor_t, sync_id=self._sync_id)
            self._sync_id += 1

            self._match_sensors(sf, anchor_t, sensor_by_id, match_tol, stale_sec)
            synced_frames.append(sf)
            anchor_t += self._min_emit_interval

        if synced_frames:
            self._processed_up_to = safe_deadline

        return synced_frames

    def _match_sensors(self, sf: SyncedFrame, anchor_t: float,
                       sensor_by_id: Dict[str, List[Tuple[float, RawSensorFrame]]],
                       match_tol: float, stale_sec: float):
        """对给定锚点时间，为每个传感器做最近邻匹配 + hold-last-valid 填充。"""
        for sensor_name in SENSOR_NAMES:
            candidates = sensor_by_id.get(sensor_name, [])
            last_matched = self._last_matched_time.get(sensor_name, -float('inf'))
            best = self._find_nearest_after(candidates, anchor_t, match_tol, last_matched)
            if best:
                sys_t, frame = best
                sf.sensor_data[sensor_name] = frame
                sf.stale_sensors[sensor_name] = 0.0
                self._last_valid[sensor_name] = best
                self._last_matched_time[sensor_name] = sys_t
            else:
                # hold-last-valid 填充
                if sensor_name in self._last_valid:
                    last_time, last_frame = self._last_valid[sensor_name]
                    staleness = anchor_t - last_time
                    if 0 <= staleness < stale_sec:
                        sf.sensor_data[sensor_name] = last_frame
                        sf.stale_sensors[sensor_name] = staleness * 1000

    @staticmethod
    def _find_nearest_after(candidates: List[Tuple[float, RawSensorFrame]],
                            target_t: float, tolerance: float,
                            min_time: float) -> Optional[Tuple[float, RawSensorFrame]]:
        """在已排序的候选帧中，找时间上最近的帧（且时间 > min_time，防止重复匹配）

        Args:
            candidates: 已按时间排序的 (sys_time, frame) 列表
            target_t: 目标时间（舵机锚点时间）
            tolerance: 最大允许时间差
            min_time: 已匹配的最大时间，新匹配必须 > 此值
        """
        if not candidates:
            return None

        # 二分搜索：找到第一个时间 >= target_t 的位置
        lo, hi = 0, len(candidates)
        while lo < hi:
            mid = (lo + hi) // 2
            if candidates[mid][0] < target_t:
                lo = mid + 1
            else:
                hi = mid

        # 比较 lo-1 和 lo 两个候选（边界安全 + 防重复匹配 + 容差含边界）
        best = None
        best_dt = tolerance + 1e-9  # 含边界：dt == tolerance 也接受
        for idx in [lo - 1, lo]:
            if 0 <= idx < len(candidates):
                sys_t = candidates[idx][0]
                if sys_t <= min_time:
                    continue  # 跳过已匹配的帧
                dt = abs(sys_t - target_t)
                if dt <= best_dt:
                    best_dt = dt
                    best = candidates[idx]
        return best

# ==================== CSV写入 ====================

class CSVWriter:
    """CSV数据写入器（保留原始数据，不插值填充NaN）"""

    HEADER = (
        ['sync_id', 'timestamp_s'] +
        [f"{joint}_{axis}" for joint in JOINT_NAMES for axis in ['yaw', 'pitch', 'roll']] +
        [f"{sensor}_{axis}" for sensor in SENSOR_NAMES
         for axis in ['acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z', 'mag_x', 'mag_y', 'mag_z', 'stale_ms']]
    )

    def __init__(self, filepath: str):
        self.filepath = filepath
        self._frames: List[SyncedFrame] = []
        self._total = 0
        self._saved_total = 0  # 已保存的帧数

    def write(self, frame: SyncedFrame):
        self._frames.append(frame)
        self._total += 1

    def auto_save(self):
        """自动保存当前数据（追加模式，保留原始数据）"""
        if len(self._frames) == 0:
            return

        # 转换为CSV行（不插值，保留原始NaN）
        rows = [frame.to_csv_row() for frame in self._frames]

        # 判断是否需要写header（首次保存）
        need_header = self._saved_total == 0

        # 写入文件
        with open(self.filepath, 'a' if not need_header else 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            if need_header:
                writer.writerow(self.HEADER)
            for row in rows:
                writer.writerow(row)

        self._saved_total += len(self._frames)
        print(f"\n[自动保存] 已保存 {self._saved_total} 帧数据（原始数据，无插值）")
        self._frames.clear()  # 清除已保存的数据

    def save(self):
        """保存到CSV文件（保留原始数据，不插值）"""
        # 转换为CSV行
        rows = [frame.to_csv_row() for frame in self._frames]

        # 统计NaN数量
        nan_count = 0
        sensor_col_start = 2 + 24  # sync_id + timestamp + 24个关节角度列
        sensor_col_end = sensor_col_start + 80  # 8传感器 × 10值 (9数据 + 1 stale_ms)
        for row in rows:
            for col in range(sensor_col_start, sensor_col_end):
                if row[col] == 'nan' or (isinstance(row[col], float) and np.isnan(row[col])):
                    nan_count += 1

        # 写入文件
        with open(self.filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(self.HEADER)
            for row in rows:
                writer.writerow(row)

        print(f"[保存] 已写入 {self._total} 帧原始数据 -> {self.filepath}")
        if nan_count > 0:
            print(f"[数据] 传感器数据中有 {nan_count} 个NaN值（保留原始状态）")

# ==================== 实时关节角推理 ====================

def _load_leg_factorized_net(ckpt_path: str, module_path: str):
    """按文件路径加载 model.py 中的 LegFactorizedNet（避免 sys.path 污染与命名冲突）。

    返回 (model, stats, use_validity, device)。逻辑对照 predict.py 的 JointPredictor.__init__。
    """
    device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    stats = ckpt["stats"]
    sd = ckpt["model_state"]
    # 自动检测训练时是否启用 validity：leg_encoder 输入维 16=无, 20=有
    ih_len = sd["leg_encoder.weight_ih_l0"].shape[1]
    use_val = (ih_len == 20)

    spec = importlib.util.spec_from_file_location("_leg_factorized_model", module_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = mod.LegFactorizedNet(imu_dim=48, servo_dim=24, use_validity=use_val, chunk_size=1)
    model.load_state_dict(sd)
    model.eval()
    model.to(device)
    return model, stats, use_val, device


class RealtimeJointPredictor:
    """实时关节角预测器：维护 32 帧滑窗，每次新帧产出中心帧的 12 关节角预测。

    推理逻辑逐行对照 imu_joint_predictor/infer/predict.py 的 predict()。
    门控逻辑逐行对照 imu_joint_predictor/infer/gate.py 的 apply_gate()。
    输出 12 角度（度，[0,360)），顺序见 PRED_JOINT_NAMES。
    """

    def __init__(self, ckpt_path: str = MODEL_CKPT_PATH, module_path: str = MODEL_MODULE_PATH,
                 calib_path: str = MODEL_CALIB_PATH, gate_enabled: bool = GATE_ENABLED,
                 gate_threshold: float = GATE_THRESHOLD, gate_smooth_alpha: float = GATE_SMOOTH_ALPHA):
        model, stats, use_val, device = _load_leg_factorized_net(ckpt_path, module_path)
        self.model = model
        self.device = device
        self.use_validity = use_val
        self.imu_mean = np.array(stats["imu_mean"], dtype=np.float32)
        self.imu_std = np.array(stats["imu_std"], dtype=np.float32)
        self.sc_mean = np.array(stats["sincos_mean"], dtype=np.float32)
        self.sc_std = np.array(stats["sincos_std"], dtype=np.float32)
        self.imu_buffer: deque = deque(maxlen=INFER_WINDOW)   # 每元素 (48,) float32
        self.meta_buffer: deque = deque(maxlen=INFER_WINDOW)  # 每元素 (sync_id, timestamp)
        # per-joint 标定偏移（消除本机与训练机舵机零点差异）。逻辑对照 predict.py 的 calib 套用。
        # calib.json: {"joints": [...], "offset_deg": [...], "rest_pose_deg": [...]}；
        # 按关节名映射到 PRED_JOINT_NAMES 顺序。
        self.calib_offsets = np.zeros(len(PRED_JOINT_NAMES), dtype=np.float32)
        self.calib_active = False
        self.calib_source = ""
        # rest_pose（门控用）：静态腿钉在此姿态（度，已含标定偏移）
        self.rest_pose = None   # (12,) or None
        if calib_path and os.path.isfile(calib_path):
            try:
                # calibrate.py 在 Windows 下可能以 GBK 写入，兼容 UTF-8/GBK 两种
                try:
                    calib = json.load(open(calib_path, encoding="utf-8"))
                except UnicodeDecodeError:
                    calib = json.load(open(calib_path, encoding="gbk"))
                off = np.array(calib["offset_deg"], dtype=np.float32)
                names = calib.get("joints", PRED_JOINT_NAMES)
                for j, name in enumerate(names):
                    if name in PRED_JOINT_NAMES:
                        self.calib_offsets[PRED_JOINT_NAMES.index(name)] = off[j]
                self.calib_active = True
                self.calib_source = calib_path
                # 加载 rest_pose（门控时静态腿钉在此）
                if "rest_pose_deg" in calib:
                    rp = np.array(calib["rest_pose_deg"], dtype=np.float32)
                    rp_names = calib.get("joints", PRED_JOINT_NAMES)
                    self.rest_pose = np.zeros(len(PRED_JOINT_NAMES), dtype=np.float32)
                    for j, name in enumerate(rp_names):
                        if name in PRED_JOINT_NAMES:
                            self.rest_pose[PRED_JOINT_NAMES.index(name)] = rp[j]
            except Exception as e:
                print(f"[警告] 标定文件加载失败，本次不标定: {e}")
        # per-leg 运动门控（对照 gate.py）
        self.gate_enabled = gate_enabled
        self.gate_threshold = gate_threshold
        self.gate_smooth_alpha = gate_smooth_alpha
        self.gate_auto_threshold = (gate_threshold <= 0)  # 0 = 自动估阈值
        # 门控状态（每条腿），4条腿各维护
        self._gate_last_valid = None   # (4,3) 最近一次"动"时的预测
        self._gate_has_valid = np.zeros(4, dtype=bool)
        self._gate_was_static = np.zeros(4, dtype=bool)   # 上一帧是否静止
        self._gate_energy_history = deque(maxlen=100)      # 最近的 4-leg 能量，用于自动阈值

    def reset(self):
        """每个 session 开始前清空缓冲，避免跨 session 窗口。"""
        self.imu_buffer.clear()
        self.meta_buffer.clear()
        # 重置门控状态
        self._gate_last_valid = None
        self._gate_has_valid = np.zeros(4, dtype=bool)
        self._gate_was_static = np.zeros(4, dtype=bool)
        self._gate_energy_history.clear()

    def _leg_energy(self, window_norm: np.ndarray) -> np.ndarray:
        """计算当前窗口内每条腿的 IMU 运动能量（归一化空间）。
        window_norm: (W, 48) 归一化后的 IMU。
        返回: (4,) 每条腿的平均帧间差分能量。
        对照 gate.py 的 leg_imu_energy()。
        """
        d = np.abs(np.diff(window_norm, axis=0))   # (W-1, 48)
        energy = np.zeros(4)
        for li in range(4):
            energy[li] = d[:, li*12:(li+1)*12].mean()
        return energy

    def _apply_gate(self, angles: np.ndarray, energy: np.ndarray) -> np.ndarray:
        """对当前帧的 12 角度应用 per-leg 门控。
        angles: (12,) 已标定的角度（度）。
        energy: (4,) 每腿 IMU 能量。
        对照 gate.py 的 apply_gate()。
        """
        gated = angles.copy()

        # 自动阈值：用能量历史的中位数估计
        if self.gate_auto_threshold:
            self._gate_energy_history.append(energy)
            if len(self._gate_energy_history) >= 10:
                all_e = np.array(list(self._gate_energy_history))   # (H, 4)
                base = np.percentile(all_e, 20)
                threshold = max(base * 2.5, 0.15)
            else:
                threshold = 0.18  # 默认值，数据不够时用
        else:
            threshold = self.gate_threshold

        # 初始化 last_valid
        if self._gate_last_valid is None:
            self._gate_last_valid = angles.reshape(4, 3).copy()

        for li in range(4):
            cur = angles[li*3:(li+1)*3]
            if energy[li] > threshold:
                # 动 → 保留模型预测
                gated[li*3:(li+1)*3] = cur
                self._gate_last_valid[li] = cur
                self._gate_has_valid[li] = True
                self._gate_was_static[li] = False
            else:
                # 静止 → 钉在 rest_pose（彻底零抖动），否则 last-valid
                if self.rest_pose is not None:
                    target = self.rest_pose[li*3:(li+1)*3]
                elif self._gate_has_valid[li]:
                    target = self._gate_last_valid[li]
                else:
                    target = cur
                if self._gate_was_static[li]:
                    gated[li*3:(li+1)*3] = target
                else:
                    # 刚从动转静：平滑过渡一帧
                    blended = (1 - self.gate_smooth_alpha) * target + self.gate_smooth_alpha * cur
                    gated[li*3:(li+1)*3] = blended
                self._gate_was_static[li] = True
        return gated

    def infer_window(self, window: np.ndarray) -> np.ndarray:
        """window: (INFER_WINDOW, 48) float32 → (12,) 角度（度）。对照 predict.py predict()。"""
        valid = np.isfinite(window).astype(np.float32)
        x = np.where(np.isfinite(window), window, 0.0)
        x_norm = (x - self.imu_mean) / (self.imu_std + 1e-8)
        xt = torch.from_numpy(x_norm).unsqueeze(0).to(self.device)        # (1,W,48)
        v = torch.from_numpy(valid).unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = self.model(xt, validity=v).cpu().numpy()[0]         # (24,) sincos
        sc = out * self.sc_std + self.sc_mean                        # 反归一化
        sin_part = sc[:12]
        cos_part = sc[12:]
        angles = np.rad2deg(np.arctan2(sin_part, cos_part)) % 360.0   # (12,)
        # 套用 per-joint 标定偏移（消除本机舵机零点差异），对照 predict.py calib 逻辑
        if self.calib_active:
            angles = (angles + self.calib_offsets) % 360.0
        # 套用 per-leg 运动门控（对照 gate.py）
        if self.gate_enabled:
            energy = self._leg_energy(x_norm)
            angles = self._apply_gate(angles, energy)
        return angles

    def feed_frame(self, imu_vec: np.ndarray, sync_id: int, timestamp: float):
        """追加一帧；窗口满后返回中心帧 (sync_id, timestamp, 12 角度)，否则返回 None。

        中心帧索引 = INFER_WINDOW//2 = 16，即落后最新帧 15 帧（~1.5s @10Hz），
        与 predict.py stride-1 中心帧完全一致。
        """
        self.imu_buffer.append(np.asarray(imu_vec, dtype=np.float32))
        self.meta_buffer.append((sync_id, timestamp))
        if len(self.imu_buffer) == INFER_WINDOW:
            window = np.stack(list(self.imu_buffer), axis=0)         # (W,48)
            angles = self.infer_window(window)
            center_idx = INFER_WINDOW // 2
            cid, cts = self.meta_buffer[center_idx]
            return cid, cts, angles
        return None


def synced_frame_to_imu(frame: SyncedFrame) -> np.ndarray:
    """从 SyncedFrame 提取 48 维 IMU 向量（8 传感器 × acc_xyz + gyro_xyz）。

    顺序按 SENSOR_NAMES，与模型 IMU_SENSOR_ORDER 一致；缺失传感器填 NaN
    （模型经 validity 处理）。acc/gyro 已是物理量（g、deg/s），与训练 CSV 同源。
    """
    vec = np.full(48, np.nan, dtype=np.float32)
    for i, sensor_name in enumerate(SENSOR_NAMES):
        sf = frame.sensor_data.get(sensor_name)
        if sf is None:
            continue
        base = i * 6
        vec[base + 0] = sf.acc[0]
        vec[base + 1] = sf.acc[1]
        vec[base + 2] = sf.acc[2]
        vec[base + 3] = sf.gyro[0]
        vec[base + 4] = sf.gyro[1]
        vec[base + 5] = sf.gyro[2]
    return vec


class PredictionCSVWriter:
    """预测关节角 CSV 写入器（独立文件，不污染原始采集 CSV）。"""

    HEADER = ['sync_id', 'timestamp_s'] + [f"pred_{name}" for name in PRED_JOINT_NAMES]

    def __init__(self, filepath: str):
        # session_XX_action_run1.csv → session_XX_action_run1_pred.csv
        stem = os.path.splitext(filepath)[0]
        self.filepath = stem + "_pred.csv"
        self._rows: List[List] = []
        self._total = 0

    def write(self, sync_id: int, timestamp: float, angles: np.ndarray):
        row = [sync_id, f"{timestamp:.4f}"] + [round(float(a), 2) for a in angles]
        self._rows.append(row)
        self._total += 1

    def save(self):
        with open(self.filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(self.HEADER)
            for row in self._rows:
                writer.writerow(row)
        print(f"[预测] 已写入 {self._total} 帧预测 -> {self.filepath}")

# ==================== Session 管理 ====================

class SessionManager:
    """Session 录制管理器 - 支持用户选择录制"""

    # 动作基础描述（每个 session 还有自己的 instruction 覆盖）
    ACTION_DESCRIPTIONS = {
        "stand":        "保持自然站立姿势，不要动",
        "walk_slow":    "缓慢直线行走，速度尽量均匀",
        "walk_fast":    "较快的直线行走",
        "trot":         "对角步态小跑",
        "turn_left":    "持续左转",
        "turn_right":   "持续右转",
        "start_stop":   "反复：静止→起步→走几步→停下→静止，循环",
        "mixed":        "随机切换步态",
    }

    def __init__(self):
        self.sessions = SESSION_CONFIG
        self._labels = {}
        # 记录每个session的状态和实际帧数 {session_id: {"status": "completed", "frames": 1234}}
        self._session_status: Dict[int, dict] = {}

    def get_session_by_id(self, session_id: int) -> Optional[dict]:
        """根据用户输入的数字(1-55)获取session配置"""
        for session in self.sessions:
            if session['id'] == session_id:
                return session
        return None

    def get_filename(self, session: dict, run: int = 1) -> str:
        """生成文件名: session_XX_action[_variant]_runN.csv
        每次重复录制存成单独文件，run 编号区分。
        例：session_16_turn_left_radius0_run1.csv / _run2.csv
        """
        base = f"session_{session['id']:02d}_{session['action']}"
        variant = session.get('variant', '')
        if variant:
            base += f"_{variant}"
        base += f"_run{run}"
        return base + ".csv"

    def get_label_key(self, session: dict) -> str:
        """标签 JSON 里的 key：session_XX"""
        return f"session_{session['id']:02d}"

    def show_menu(self):
        """显示 session 进度总览（扁平列表，任意顺序录制，多个学生可并行）"""
        n_total = len(self.sessions)
        completed_count = sum(
            1 for s in self.sessions
            if self._session_status.get(s['id'], {}).get("status") == "completed"
        )
        total_runs = sum(self._session_status.get(s['id'], {}).get("runs", 0) for s in self.sessions)

        print("\n" + "=" * 80)
        print(f"  录制进度：{completed_count}/{n_total} 任务完成 | 共录 {total_runs} 次"
              f"（任意顺序，多人可并行，每任务可重复录）")
        print("  输入数字选 session（可重复录多次），dayN 看某组，over 退出")
        print("=" * 80)

        # 紧凑网格：每个 session 显示已录次数（·=0次）
        print("\n  进度网格（数字=已录次数，·=未录）：")
        line = "  "
        for i, session in enumerate(self.sessions):
            sid = session['id']
            runs = self._session_status.get(sid, {}).get("runs", 0)
            mark = str(runs) if runs > 0 else "·"
            line += f"[{sid:02d}]{mark} "
            if (i + 1) % 8 == 0:  # 每 8 个换行
                print(line)
                line = "  "
        if line.strip():
            print(line)

        # 列出未录制的（方便学生领号）
        unrecorded = [s for s in self.sessions
                      if self._session_status.get(s['id'], {}).get("runs", 0) == 0]
        if unrecorded:
            print(f"\n  尚未录制（{len(unrecorded)} 个）：" )
            nums = [f"{s['id']:02d}" for s in unrecorded]
            for i in range(0, len(nums), 12):
                print("    " + " ".join(nums[i:i+12]))

        print("\n  提示：每个任务建议至少录 2-3 次（重复录越多，数据越充分）")
        print("-" * 80)

    def show_day_menu(self, day: int):
        """只显示某个录制日的 session"""
        day_sessions = [s for s in self.sessions if s.get('day', 1) == day]
        if not day_sessions:
            print(f"[错误] 没有 Day {day} 的 session")
            return
        print("\n" + "=" * 80)
        print(f"  {RECORDING_DAYS.get(day, f'Day {day}')}（{len(day_sessions)} 个 session）")
        print("=" * 80)
        for session in day_sessions:
            sid = session['id']
            status_info = self._session_status.get(sid, {})
            status = status_info.get("status", "unrecorded")
            mark = "✓" if status == "completed" else " "
            print(f"  [{mark}] {sid:02d}  {session['action']:<12} {session.get('instruction', '')}")
        print("=" * 80)

    def get_session_status(self, session_id: int) -> str:
        """获取session状态：completed/unrecorded"""
        status_info = self._session_status.get(session_id, {})
        return status_info.get("status", "unrecorded")

    def mark_completed(self, session: dict, actual_frames: int, run: int = 1):
        """标记完成，记录实际帧数 + 全部条件元数据 + run 计数（供 leave-one-condition-out 评估用）"""
        session_id = session['id']
        session_key = self.get_label_key(session)

        # 累计 run 计数和总帧数
        prev = self._session_status.get(session_id, {"runs": 0, "frames": 0, "status": "unrecorded"})
        total_runs = prev.get("runs", 0) + 1
        total_frames = prev.get("frames", 0) + actual_frames

        # 每次重复录制都记录到标签（key 带 run 编号）
        run_key = f"{session_key}_run{run}"
        self._labels[run_key] = {
            "action": session['action'],                  # 步态类型（D1）
            "variant": session.get('variant', ''),         # 变体标签
            "speed": session.get('speed', 'medium'),       # 速度（D4）
            "surface": session.get('surface', 'tile'),     # 地形（D2）
            "payload": session.get('payload', 'none'),     # 负载（D3）
            "imu_config": session.get('imu_config', 'standard'),  # IMU配置（D5）
            "day": session.get('day', 1),                  # 计划录制日（可靠性）
            "run": run,
            "frames": actual_frames,
            "min_frames": session.get('min_frames', 0),
        }
        self._session_status[session_id] = {
            "status": "completed",
            "runs": total_runs,
            "frames": total_frames,
        }
        print(f"[完成] Session {session_id:02d} 第{run}次 已录制 {actual_frames} 帧（累计 {total_runs} 次 / {total_frames} 帧）")

    def save_labels(self):
        """保存 session_labels.json（含全部条件元数据）"""
        filepath = os.path.join(SESSIONS_DIR, "session_labels.json")
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self._labels, f, indent=2, ensure_ascii=False)
        print(f"[Labels] 已保存 session_labels.json ({len(self._labels)} 条)")

    def show_checklist(self, session: dict):
        """显示录制前检查清单 + 本次录制的条件"""
        instruction = session.get('instruction') or self.ACTION_DESCRIPTIONS.get(session['action'], "执行目标动作")
        print("\n" + "=" * 70)
        print(f"  准备录制 Session {session['id']:02d}")
        print("=" * 70)
        print(f"  动作类型: {session['action']}")
        print(f"  操作说明: {instruction}")
        cond_parts = []
        if session.get('surface', 'tile') != 'tile':
            cond_parts.append(f"地形={session['surface']}")
        if session.get('payload', 'none') != 'none':
            cond_parts.append(f"负载={session['payload']}")
        if session.get('imu_config', 'standard') != 'standard':
            cond_parts.append(f"IMU={session['imu_config']}")
        if cond_parts:
            print(f"  特殊条件: {' | '.join(cond_parts)}")
        print(f"  目标帧数: {session['min_frames']}（约 {session['min_frames']/10/60:.1f} 分钟）")
        print("-" * 70)
        print("[检查清单]")
        print("  □ 8 个 IMU 传感器全部在线（预热后 IMU 有效率显示 ≥95%）")
        print("  □ 采样率稳定 ~10Hz")
        print("  □ IMU 电池充足（>30%）")
        print("=" * 70)

# ==================== 主系统 ====================

class ServoDogDataCollector:
    """舵机狗 IMU 数据采集主系统（关节角度列填 0，无舵机）"""

    def __init__(self):
        self.synchronizer = TimeSynchronizer()
        self.sensor_receiver = SensorReceiver(self.synchronizer)
        self.merger = None
        self.session_mgr = None  # Session 管理器
        self.predictor = None    # 实时关节角预测器（RealtimeJointPredictor），缺失则 None
        self._stop_event = threading.Event()
        self._is_recording = False

    def run(self) -> None:
        signal.signal(signal.SIGINT, self._handle_interrupt)

        print("=" * 70)
        print("  舵机狗 IMU 数据采集系统 - 75 Session 多条件录制")
        print(f"  共 {len(SESSION_CONFIG)} 个 session，任意顺序录制，多人可并行")
        print("  输入数字选 session，dayN 看某组，over 退出")
        print("  关节角度列全部填 0（无舵机数据）")
        print("=" * 70)

        # Step 1: 启动传感器UDP（捕获异常防止崩溃）
        try:
            self.sensor_receiver.start()
        except RuntimeError as e:
            print(f"[错误] {e}")
            return

        try:
            # Step 2: 等待传感器连接
            if not self._wait_for_sensors():
                print("[警告] 传感器未全部连接，继续采集...")

            # Step 3: 创建合并器
            self.merger = UnifiedFrameMerger(self.sensor_receiver, self.synchronizer)

            # Step 6: 显示传感器电量信息
            self._show_battery_status()

            # Step 7: 等待数据稳定
            print("\n[稳定] 等待数据稳定...")
            time.sleep(DATA_STABILIZATION_WAIT)

            # Step 7.5: 加载实时关节角预测模型（失败不阻塞采集）
            if INFER_ENABLED and _TORCH_AVAILABLE:
                try:
                    self.predictor = RealtimeJointPredictor(
                        MODEL_CKPT_PATH, MODEL_MODULE_PATH,
                        gate_enabled=GATE_ENABLED, gate_threshold=GATE_THRESHOLD,
                        gate_smooth_alpha=GATE_SMOOTH_ALPHA)
                    print(f"[加载] 关节预测模型 leg_factorized.pt (validity={self.predictor.use_validity}, "
                          f"device={self.predictor.device})")
                    if self.predictor.calib_active:
                        print(f"[标定] 已加载 per-joint 偏移: {os.path.basename(self.predictor.calib_source)}")
                    else:
                        print(f"[标定] 未找到 calib.json（{MODEL_CALIB_PATH}）")
                        print("       预测会有舵机零点偏移；用 calibrate.py 生成一次 calib.json 即可修正")
                    if self.predictor.gate_enabled:
                        th_info = "自动" if self.predictor.gate_auto_threshold else f"{GATE_THRESHOLD:.3f}"
                        rest_info = "有rest_pose" if self.predictor.rest_pose is not None else "无rest_pose"
                        print(f"[门控] 已启用 per-leg 运动门控（阈值={th_info}, {rest_info}）")
                    else:
                        print(f"[门控] 未启用（步态录制场景无需门控；比赛/随机动腿设 GATE_ENABLED=True）")
                    print(f"[推理] 中心帧模式，窗口{INFER_WINDOW}帧，预测写入 *_pred.csv（滞后约1.6s）")
                except Exception as e:
                    self.predictor = None
                    print(f"[警告] 关节预测模型加载失败，本次不产出预测: {e}")
            elif INFER_ENABLED and not _TORCH_AVAILABLE:
                print("[警告] 未安装 torch，跳过实时关节角推理（原始采集不受影响）")

            # Step 8: 创建 SessionManager 并确保目录存在
            self.session_mgr = SessionManager()
            os.makedirs(SESSIONS_DIR, exist_ok=True)

            # Step 9: 用户选择循环（确保显示清晰）
            print("\n" + "=" * 70)
            print("  ★ 系统就绪，开始 Session 选择录制")
            print("=" * 70 + "\n")

            while not self._stop_event.is_set():
                # 清除可能的刷新行残留
                print(" " * 80 + "\r", end="")
                self.session_mgr.show_menu()

                try:
                    user_input = input(f"\n>>> 输入 session 编号(1-{len(SESSION_CONFIG)}) 或 dayN 或 over: ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    print("\n[中断] 收到停止信号")
                    self._stop_event.set()
                    break

                if user_input == 'over':
                    print("\n[退出] 用户选择结束录制")
                    break

                # 支持 dayN 输入：看某一组的详情（仅参考，不强制顺序）
                if user_input.startswith('day'):
                    try:
                        day = int(user_input[3:])
                        self.session_mgr.show_day_menu(day)
                    except ValueError:
                        print(f"[错误] day 后跟数字，如 day1")
                    continue

                # 解析数字
                try:
                    session_id = int(user_input)
                    if not (1 <= session_id <= len(SESSION_CONFIG)):
                        print(f"[错误] 请输入 1-{len(SESSION_CONFIG)} 之间的数字")
                        continue
                except ValueError:
                    print(f"[错误] 请输入有效数字、'dayN' 或 'over'")
                    continue

                # 获取session配置
                session = self.session_mgr.get_session_by_id(session_id)
                if not session:
                    print(f"[错误] Session {session_id} 不存在")
                    continue

                # 显示检查清单
                self.session_mgr.show_checklist(session)

                # 等待用户确认开始
                try:
                    confirm = input("按 Enter 开始录制，输入其他取消: ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    print("\n[中断] 收到停止信号")
                    self._stop_event.set()
                    break

                if confirm != '':
                    print("[取消] 用户取消录制")
                    continue

                # 重复录制循环：同一个 session 可以录多次，每次存单独文件
                run = 1
                while not self._stop_event.is_set():
                    filename = self.session_mgr.get_filename(session, run)
                    filepath = os.path.join(SESSIONS_DIR, filename)
                    self._is_recording = True
                    if run > 1:
                        print(f"\n[第 {run} 次录制] 同一个动作再录一遍 → {filename}")
                    actual_frames = self._record_session(session, filepath)
                    self._is_recording = False

                    # Ctrl+C 后直接退出
                    if self._stop_event.is_set():
                        break

                    # 标记完成（含 run 计数）
                    self.session_mgr.mark_completed(session, actual_frames, run)

                    # 问是否再录一次同一个动作
                    try:
                        again = input(
                            f"\n[第 {run} 次完成] 已存 {actual_frames} 帧。"
                            f"再录一次这个动作？（数据越多越好）\n"
                            f"  Enter = 再录一次  |  其他键 = 换下一个任务: "
                        ).strip().lower()
                    except (EOFError, KeyboardInterrupt):
                        print("\n[中断] 收到停止信号")
                        self._stop_event.set()
                        break

                    if again != '':
                        print("[换号] 回到主菜单")
                        break
                    run += 1

            # Step 9: 保存labels并统计
            self.session_mgr.save_labels()

            # 统计完成数量和总录制次数
            completed_count = sum(
                1 for sid in range(1, len(SESSION_CONFIG) + 1)
                if self.session_mgr.get_session_status(sid) == "completed"
            )
            total_runs = sum(
                self.session_mgr._session_status.get(sid, {}).get("runs", 0)
                for sid in range(1, len(SESSION_CONFIG) + 1)
            )

            print(f"\n{'='*70}")
            print(f"[完成] {completed_count}/{len(SESSION_CONFIG)} 个任务已录，共 {total_runs} 次录制")
            print(f"[文件] 保存在: {SESSIONS_DIR}")
            print(f"{'='*70}")

        finally:
            # 确保所有资源被清理
            self.sensor_receiver.stop()

    def _wait_for_sensors(self) -> bool:
        """等待传感器连接，使用单行刷新显示状态"""
        print(f"\n[等待] 等待 {len(SENSOR_CONFIG)} 个传感器连接...")
        print(f"[配置] 需要的设备ID: {list(SENSOR_CONFIG.keys())}")
        deadline = time.time() + WAIT_TIMEOUT
        last_count = -1
        last_devices = set()

        while time.time() < deadline and not self._stop_event.is_set():
            connected = self.sensor_receiver.connected_devices
            count = len(connected)

            # 只在设备列表变化时更新显示（单行刷新）
            if connected != last_devices:
                missing = [d for d in SENSOR_CONFIG.keys() if d not in connected]
                status_line = f"  已连接: {count}/{len(SENSOR_CONFIG)} | 设备: {sorted(connected)}"
                if missing:
                    status_line += f" | 等待: {sorted(missing)}"
                # 使用 \r 刷新当前行，而不是打印新行
                print(status_line, end="\r")
                last_devices = connected.copy()
                last_count = count

            if count >= len(SENSOR_CONFIG):
                # 清除刷新行并打印完成信息
                print("\n" + " " * 80 + "\r", end="")  # 清除当前行
                print("[OK] 所有传感器已连接")
                time.sleep(SENSOR_CONNECT_CONFIRM_WAIT)
                return True

            time.sleep(0.5)

        # 清除刷新行
        print("\n" + " " * 80 + "\r", end="")

        # 最终打印连接状态（固定显示）
        connected = self.sensor_receiver.connected_devices
        missing = [d for d in SENSOR_CONFIG.keys() if d not in connected]
        print(f"\n[最终状态] 已连接: {len(connected)}/{len(SENSOR_CONFIG)}")
        print(f"  已连接设备: {sorted(connected)}")
        if missing:
            print(f"  未连接设备: {sorted(missing)}")

        return False

    def _show_battery_status(self):
        """显示所有传感器的电量状态"""
        print("\n" + "=" * 60)
        print("传感器电量状态")
        print("=" * 60)

        battery_info = self.sensor_receiver.get_battery_info()
        if not battery_info:
            print("[提示] 暂无电量数据，等待传感器数据...")
            return

        # 按传感器名称排序显示
        for sensor_id in SENSOR_NAMES:
            if sensor_id in battery_info:
                battery_pct, voltage = battery_info[sensor_id]
                # 电量低于20%时显示警告
                if battery_pct < 20:
                    status = "⚠ 低电量"
                elif battery_pct < 50:
                    status = "电量中等"
                else:
                    status = "电量充足"
                print(f"  {sensor_id:25s}: {battery_pct:3d}% ({voltage}mV) - {status}")
            else:
                print(f"  {sensor_id:25s}: 无数据")

        print("=" * 60)

    def _record_session(self, session: dict, filepath: str) -> int:
        """录制单个 session，返回实际帧数"""
        target_frames = session['min_frames']
        session_id = session['id']

        # 传感器掉线检测参数
        SENSOR_TIMEOUT = 2.0  # 传感器超时判定时间（秒）
        PAUSE_CHECK_INTERVAL = 0.5  # 暂停时检测间隔（秒）

        # 为每个 session 创建新 writer，重置合并器的状态
        writer = CSVWriter(filepath)
        self.merger._sync_id = 0
        self.merger._processed_up_to = 0.0
        self.merger._last_emit_time = 0.0
        self.merger._last_matched_time.clear()

        # 推理：每个 session 重置滑窗缓冲，独立写预测 CSV
        pred_writer = PredictionCSVWriter(filepath) if self.predictor is not None else None
        if self.predictor is not None:
            self.predictor.reset()
        pred_count = 0

        frame_count = 0
        skipped = 0
        start_time = time.time()
        target_reached = False
        warmup_ready = False  # 内容检测：等到 8 路传感器都有至少一次有效数据

        # IMU 有效率实时统计
        imu_valid_count = 0
        imu_total_count = 0
        imu_fresh_count = 0   # 8路全部新鲜的帧数（非 hold-last-valid）
        battery_check_counter = 0
        battery_info = self.sensor_receiver.get_battery_info()
        low_battery_sensors = []
        battery_str = ""
        if battery_info:
            voltages = [v for _, v in battery_info.values()]
            min_v = min(voltages)
            max_v = max(voltages)
            battery_str = f" | 电压: {min_v}-{max_v}"
            for sensor_id, (pct, voltage) in battery_info.items():
                if is_battery_low(voltage):
                    low_battery_sensors.append(sensor_id)

        print(f"\n[录制] 按 Q 停止并保存...")
        print(f"[提示] 达到 {target_frames} 帧后会提示，可继续录制更多")
        print(f"[提示] 等待 8 路传感器全部有数据后开始正式录制（超时{WARMUP_TIMEOUT_S}秒）...")

        while not self._stop_event.is_set():
            # 检测按键 (Windows)
            if msvcrt.kbhit():
                key = msvcrt.getch()
                if key.lower() == b'q':
                    print(f"\n[停止] 用户停止录制")
                    break

            # 检测传感器掉线
            active_devices, inactive_devices = self.sensor_receiver.get_active_devices(SENSOR_TIMEOUT)
            if inactive_devices:
                # 暂停录制，等待恢复
                missing_names = [SENSOR_CONFIG.get(dev, dev) for dev in inactive_devices]
                print(f"\n[警告] 传感器掉线: {missing_names}")
                print("[暂停] 等待传感器重新连接...")

                # 等待恢复循环
                user_cancelled = False
                while not self._stop_event.is_set():
                    active_devices, inactive_devices = self.sensor_receiver.get_active_devices(SENSOR_TIMEOUT)
                    if not inactive_devices:
                        print("\n[恢复] 所有传感器已重新连接，继续录制")
                        break

                    # 显示等待状态
                    missing_ids = list(inactive_devices)
                    print(f"[等待] 仍掉线: {missing_ids} | 按 Q 取消录制", end="\r")

                    # 检测用户取消
                    if msvcrt.kbhit():
                        key = msvcrt.getch()
                        if key.lower() == b'q':
                            print("\n[取消] 用户取消录制")
                            user_cancelled = True
                            break

                    time.sleep(PAUSE_CHECK_INTERVAL)

                # 用户取消或仍掉线，退出录制
                if user_cancelled or inactive_devices:
                    break

            # 合并数据帧
            frames = self.merger.merge_available_frames()
            if not frames:
                # 无帧可处理时短暂等待，避免 CPU 空转（同步未就绪 / 等待数据）
                time.sleep(0.05)
                continue
            for frame in frames:
                # 内容检测：等到 8 路传感器都有有效数据（hold-last-valid 也算）才开始录制
                if not warmup_ready:
                    elapsed = time.time() - start_time
                    if len(frame.sensor_data) == len(SENSOR_NAMES):
                        warmup_ready = True
                        print(f"\n[预热完成] 8路传感器全部有数据，开始正式录制")
                    elif elapsed > WARMUP_TIMEOUT_S:
                        warmup_ready = True
                        n_have = len(frame.sensor_data)
                        print(f"\n[预热超时] {WARMUP_TIMEOUT_S}秒内仅 {n_have}/8 路传感器有数据")
                        print(f"[警告] 继续录制但部分传感器数据可能为空")
                    else:
                        skipped += 1
                        continue

                writer.write(frame)
                frame_count += 1

                # 实时关节角推理：喂入最新帧 IMU，窗口满则产出中心帧预测
                if self.predictor is not None:
                    res = self.predictor.feed_frame(
                        synced_frame_to_imu(frame), frame.sync_id, frame.timestamp)
                    if res is not None:
                        pred_writer.write(res[0], res[1], res[2])
                        pred_count += 1

                # 统计 IMU 有效率（8路传感器全有数据 = hold-last-valid 也算有效）
                imu_total_count += 1
                if len(frame.sensor_data) == len(SENSOR_NAMES):
                    imu_valid_count += 1
                    # 统计全新鲜（没有任何 stale）的帧数
                    if not frame.stale_sensors:
                        imu_fresh_count += 1

                # 每100帧更新电量信息
                battery_check_counter += 1
                if battery_check_counter % 100 == 0:
                    battery_info = self.sensor_receiver.get_battery_info()
                    low_battery_sensors = []
                    battery_str = ""
                    if battery_info:
                        voltages = [v for _, v in battery_info.values()]
                        min_v = min(voltages)
                        max_v = max(voltages)
                        battery_str = f" | 电压: {min_v}-{max_v}"
                        for sensor_id, (pct, voltage) in battery_info.items():
                            if is_battery_low(voltage):
                                low_battery_sensors.append(sensor_id)

                # 实时显示（简洁模式）
                elapsed = time.time() - start_time
                imu_rate = f"{imu_valid_count/max(imu_total_count,1):.0%}" if imu_total_count > 0 else "N/A"
                fresh_rate = f"{imu_fresh_count/max(imu_total_count,1):.0%}" if imu_total_count > 0 else "N/A"
                status_line = f"[Session {session_id:02d}] {frame_count}帧 | " \
                              f"IMU有效:{imu_rate}(鲜:{fresh_rate}) | " \
                              f"{elapsed:.1f}s{battery_str}"

                # 低电量警告
                if low_battery_sensors:
                    status_line += f" | ⚠ 低电量: {low_battery_sensors[:2]}"

                print(status_line, end="\r")

                # 达标提示（只提示一次）
                if not target_reached and frame_count >= target_frames:
                    target_reached = True
                    print(f"\n★ 已达到目标帧数 {target_frames}！按 Q 结束或继续录制")

            time.sleep(RECORDING_LOOP_INTERVAL)

        # 保存 CSV
        writer.save()
        if pred_writer is not None:
            pred_writer.save()
            # 中心帧模式：首部约16帧、尾部约15帧无预测（无足够邻域构成中心窗口），属正常
            print(f"[Session {session_id:02d}] 预测 {pred_count}/{frame_count} 帧"
                  f"（中心帧模式，首尾各约16帧无预测）")
        self._is_recording = False
        print(f"[Session {session_id:02d}] 共 {frame_count} 帧已保存")

        return frame_count

    def _handle_interrupt(self, signum, frame) -> None:
        """处理 SIGINT 信号（Ctrl+C）"""
        if self._stop_event.is_set():
            return  # 防止 Windows 下信号处理器被重复触发
        print("\n[停止] 收到停止信号...")
        self._stop_event.set()

# ==================== 入口 ====================

if __name__ == "__main__":
    system = ServoDogDataCollector()
    system.run()