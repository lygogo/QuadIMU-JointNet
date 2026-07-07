# coding=utf-8
"""
dog_pred_tcp_server.py
从模型预测 CSV 读取关节角，取前 N 帧为初始姿态，
后续帧与初始值取差值（角度差），转为弧度后按 Unity 协议发送。

Unity 协议格式（与 dog_server.py / dog_offline_tcp_server.py 一致）：
  j0x,j0y,j0z, j1x,j1y,j1z, ..., j7x,j7y,j7z # rx,ry,rz $
  - 8 关节 × 3 轴角(弧度)，展平为 24 个值
  - 根位移 3 个值（本脚本固定为 0,0,0）

用法:
  python dog_pred_tcp_server.py
  python dog_pred_tcp_server.py --pred session_04_walk_slow_run1_pred.csv
  python dog_pred_tcp_server.py --pred session_04_walk_slow_run1_pred.csv --init-frames 10
"""

import socket
import time
import os
import argparse
import csv
import math
import glob

# ========== 全局配置 ==========
HOST = "127.0.0.1"
PORT = 8888
JOINT_NUM = 8          # Unity 骨骼总数，固定 8
FRAME_DELAY = 0.033    # 30帧每秒
INIT_FRAMES = 5        # 取前 N 帧均值作为初始姿态
DATA_FOLDER = "./data" # 默认搜索 pred CSV 的目录
ANGLE_SCALE = 100.0    # 角度倍率，Unity 显示太小可调大（如 2.0, 3.0, 5.0）

# 默认预测 CSV 文件（直接运行即使用此文件发送到 Unity）
DEFAULT_PRED_CSV = r"E:\lcs_project\Python\深度学习-动捕\data\sessions\session_44_trot_battery_run1_pred.csv"

# ========== 模型预测 12 关节角 → Unity 8 关节 × 3 轴角 映射 ==========
PRED_JOINT_NAMES = [
    "left_front_shoulder_pitch",    # 0
    "left_front_shoulder_roll",     # 1
    "left_front_elbow_pitch",       # 2
    "right_front_shoulder_pitch",   # 3
    "right_front_shoulder_roll",    # 4
    "right_front_elbow_pitch",      # 5
    "left_back_shoulder_pitch",     # 6
    "left_back_shoulder_roll",      # 7
    "left_back_elbow_pitch",        # 8
    "right_back_shoulder_pitch",    # 9
    "right_back_shoulder_roll",     # 10
    "right_back_elbow_pitch",       # 11
]

# Unity 8 关节，每关节 3 轴 (x=pitch, y=yaw, z=roll)
# shoulder: x=pitch, z=roll;  elbow: x=pitch
UNITY_JOINT_MAP = [
    # Unity关节0: left_front_shoulder  ← 实际取 right 数据（物理左右与Unity标签相反）
    {"x": "right_front_shoulder_pitch", "y": None, "z": "right_front_shoulder_roll",
     "negate_x": True},
    # Unity关节1: left_front_elbow  ← 实际取 right 数据
    {"x": "right_front_elbow_pitch", "y": None, "z": None,
     "negate_x": True},
    # Unity关节2: right_front_shoulder  ← 实际取 left 数据
    {"x": "left_front_shoulder_pitch", "y": None, "z": "left_front_shoulder_roll",
     "negate_x": True},
    # Unity关节3: right_front_elbow  ← 实际取 left 数据
    {"x": "left_front_elbow_pitch", "y": None, "z": None,
     "negate_x": True},
    # Unity关节4: left_back_shoulder  ← 实际取 right 数据
    {"x": "right_back_shoulder_pitch", "y": None, "z": "right_back_shoulder_roll"},
    # Unity关节5: left_back_elbow  ← 实际取 right 数据
    {"x": "right_back_elbow_pitch", "y": None, "z": None},
    # Unity关节6: right_back_shoulder  ← 实际取 left 数据
    {"x": "left_back_shoulder_pitch", "y": None, "z": "left_back_shoulder_roll"},
    # Unity关节7: right_back_elbow  ← 实际取 left 数据
    {"x": "left_back_elbow_pitch", "y": None, "z": None,
     },
]


def angular_diff(a, b):
    """计算角度差 a - b，结果在 [-180, 180) 范围内，处理 0~360 环绕。"""
    return (a - b + 180.0) % 360.0 - 180.0


def load_pred_csv(csv_path):
    """
    读取预测 CSV，返回 (N, 12) 二维列表，单位度 [0, 360)。
    列名: pred_left_front_shoulder_pitch, ...
    """
    col_names = [f"pred_{name}" for name in PRED_JOINT_NAMES]
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            vals = []
            for col in col_names:
                v = row.get(col, "0")
                try:
                    vals.append(float(v))
                except ValueError:
                    vals.append(0.0)
            rows.append(vals)
    if not rows:
        print(f"错误：CSV 无有效数据行 {csv_path}")
        exit()
    n_joints = len(rows[0])
    print(f"预测数据加载完成：{csv_path}，共 {len(rows)} 帧，{n_joints} 关节")
    return rows


def col_mean(data_2d, col, n_rows):
    """计算二维列表某列的均值（纯 Python）。"""
    return sum(data_2d[r][col] for r in range(n_rows)) / n_rows


def pred_to_unity_frame(pred_row_12, init_row_12):
    """
    将 12 维预测角度（度）转为 Unity 8关节×3轴角（弧度）差值格式。

    pred_row_12: 当前帧 12 个预测角度（度，0~360）
    init_row_12: 初始帧 12 个角度（度，0~360）

    返回: 24 个值的列表 [j0x, j0y, j0z, j1x, j1y, j1z, ...]，单位弧度
    """
    # 建立 joint_name → 角度差(度) 的字典
    name_to_diff = {}
    for i, name in enumerate(PRED_JOINT_NAMES):
        name_to_diff[name] = angular_diff(pred_row_12[i], init_row_12[i])

    # 按 Unity 8 关节 × 3 轴 填充
    unity_vals = []
    for jmap in UNITY_JOINT_MAP:
        for axis in ["x", "y", "z"]:
            joint_name = jmap[axis]
            if joint_name is None:
                unity_vals.append(0.0)
            else:
                val = math.radians(name_to_diff[joint_name]) * ANGLE_SCALE
                # 前腿 pitch 取负（方向与 Unity 相反）
                if axis == "x" and jmap.get("negate_x", False):
                    val = -val
                unity_vals.append(val)

    return unity_vals


def frames_to_motion_txt(pred_data, init_frames_count):
    """
    将预测数据转为 Unity 协议帧列表。

    pred_data: list of list, (N, 12)
    init_frames_count: 取前 N 帧均值作为初始值

    返回: (frame_list, init_mean)
      frame_list: list of str，每行 "v0,v1,...,v23#0,0,0"
      init_mean: list of 12 floats
    """
    n_total = len(pred_data)
    n_init = min(init_frames_count, n_total)

    # 纯 Python 计算前 n_init 帧每列均值
    init_mean = [col_mean(pred_data, c, n_init) for c in range(12)]

    print(f"初始姿态（前 {n_init} 帧均值，度）:")
    for i, name in enumerate(PRED_JOINT_NAMES):
        print(f"  {name:35s}: {init_mean[i]:7.2f}")

    frame_list = []
    for row_idx in range(n_total):
        unity_vals = pred_to_unity_frame(pred_data[row_idx], init_mean)
        val_strs = [f"{v:.4f}" for v in unity_vals]
        root_str = "0,0,0"
        frame_line = ",".join(val_strs) + "#" + root_str
        frame_list.append(frame_line)

    return frame_list, init_mean


def auto_find_pred_csv():
    """在 DATA_FOLDER 中自动搜索第一个 _pred.csv 文件。"""
    pattern = os.path.join(DATA_FOLDER, "*_pred.csv")
    matches = glob.glob(pattern)
    if not matches:
        return None
    # 优先选最新修改的文件
    matches.sort(key=os.path.getmtime, reverse=True)
    return matches[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="从预测CSV发送关节角差值到Unity")
    parser.add_argument("--pred", default=DEFAULT_PRED_CSV,
                        help="预测 CSV 文件路径（_pred.csv），默认使用内置的 session_44_trot_battery_run1_pred.csv")
    parser.add_argument("--init-frames", type=int, default=INIT_FRAMES,
                        help=f"取前 N 帧均值作为初始姿态（默认 {INIT_FRAMES}）")
    parser.add_argument("--host", default=HOST, help=f"TCP 地址（默认 {HOST}）")
    parser.add_argument("--port", type=int, default=PORT, help=f"TCP 端口（默认 {PORT}）")
    parser.add_argument("--fps", type=int, default=30, help="发送帧率（默认 30）")
    parser.add_argument("--scale", type=float, default=ANGLE_SCALE,
                        help=f"角度倍率，Unity 显示太小可调大（默认 {ANGLE_SCALE}）")
    parser.add_argument("--save-txt", default=None,
                        help="同时保存为 motion_data.txt 格式到指定路径")
    args = parser.parse_args()

    # 应用角度倍率
    ANGLE_SCALE = args.scale
    if ANGLE_SCALE != 1.0:
        print(f"角度倍率: {ANGLE_SCALE}")

    # 确定 pred CSV 路径
    pred_path = args.pred
    if pred_path is None or not os.path.isfile(pred_path):
        if pred_path is not None and not os.path.isfile(pred_path):
            print(f"警告：指定的预测文件不存在：{pred_path}")
        # 回退：在 DATA_FOLDER 中自动搜索
        pred_path = auto_find_pred_csv()
        if pred_path is None:
            print(f"错误：未找到预测文件，且 {DATA_FOLDER} 中无 *_pred.csv 文件")
            print("用法: python dog_pred_tcp_server.py --pred 你的文件_pred.csv")
            exit()
        print(f"自动找到预测文件: {pred_path}")
    else:
        print(f"使用预测文件: {pred_path}")

    # 1. 加载预测数据
    pred_data = load_pred_csv(pred_path)

    # 2. 转换为 Unity 帧格式（差值 + 弧度）
    frame_list, init_mean = frames_to_motion_txt(pred_data, args.init_frames)
    print(f"转换完成：{len(frame_list)} 帧（差值模式，初始值 = 前 {args.init_frames} 帧均值）")

    # 3. 可选：保存为 motion_data.txt
    if args.save_txt:
        save_dir = os.path.dirname(args.save_txt)
        if save_dir and not os.path.exists(save_dir):
            os.makedirs(save_dir)
        with open(args.save_txt, "w", encoding="utf-8") as f:
            for line in frame_list:
                f.write(line + "\n")
        print(f"已保存 motion_data.txt 格式到: {args.save_txt}")

    # 4. 启动 TCP 服务，逐帧发送给 Unity
    frame_delay = 1.0 / args.fps
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((args.host, args.port))
    server.listen(1)
    print(f"TCP 服务启动 {args.host}:{args.port}，等待 Unity 客户端连接...")
    conn = None
    frame_index = 0

    while True:
        if conn is None:
            conn, addr = server.accept()
            print(f"Unity 已成功连接：{addr}")
            frame_index = 0  # 新连接从头播放
        try:
            send_frame = frame_list[frame_index] + "$"
            conn.sendall(send_frame.encode("utf-8"))
            if frame_index % 30 == 0:  # 每 30 帧打印一次
                print(f"发送帧 {frame_index}/{len(frame_list)}")
            frame_index += 1
            if frame_index >= len(frame_list):
                frame_index = 0  # 循环播放
            time.sleep(frame_delay)
        except Exception as err:
            print(f"Unity 断开连接，等待重连：{err}")
            conn.close()
            conn = None
