"""
per-joint 标定对齐：消除学生机器人与训练机器人之间的舵机零点差异。

原理：
  模型在训练机器人的舵机标定下训练，输出训练标定的角度。
  学生机器人的舵机零点可能不同 → 同一物理姿态读出不同角度。
  偏移 offset[j] = 学生舵机读数 - 模型预测，取环形中位数（按关节）。
  推理时 corrected = (model_pred + offset) mod 360。

用法:
  # 1. 标定：用学生机器人录一段（含舵机读数），算偏移
  python calibrate.py --ckpt leg_factorized.pt --input 学生数据.csv --save calib.json

  # 2. 推理时套用标定
  python predict.py --input 新数据.csv --output pred.csv --calib calib.json

标定用的 CSV 最好覆盖各关节的实际运动范围（走/跑几步即可）。
"""
import argparse
import json
import numpy as np
import pandas as pd
from predict import JointPredictor, imu_columns, sincos_to_angles, angular_error, SERVO_NAMES


def circular_mean(diff_deg):
    """环形均值（处理 0/360 跳变）。"""
    rad = np.deg2rad(diff_deg)
    return np.rad2deg(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean()))


def calibrate(predictor, csv_path):
    """计算 per-joint 偏移 + 静态姿态。

    Returns:
        (servo_cols, offsets, rest_pose, report_str)
    """
    df = pd.read_csv(csv_path, low_memory=False)
    df = df[pd.to_numeric(df["sync_id"], errors="coerce").notna()].reset_index(drop=True)

    imu = df[imu_columns()].values.astype(np.float32)
    centers, pred = predictor.predict(imu)

    servo_cols = [c for c in SERVO_NAMES if c in df.columns]
    if not servo_cols:
        raise ValueError(
            "CSV 没有 servo 真值列，无法标定。"
            "需要含 left_front_shoulder_pitch 等 12 列。"
        )
    true = df.loc[centers, servo_cols].values.astype(np.float32)

    # 静态姿态：取 IMU 能量最低 15% 帧的 servo 环形中位数
    imu_filled = np.where(np.isfinite(imu), imu, 0.0)
    imu_norm = (imu_filled - predictor.imu_mean) / (predictor.imu_std + 1e-8)
    d_imu = np.abs(np.diff(imu_norm, axis=0))
    energy_full = np.zeros(len(imu_norm))
    energy_full[1:] = d_imu.mean(axis=1)
    energy_at_centers = energy_full[centers] if len(centers) <= len(imu_norm) else energy_full
    static_cutoff = np.percentile(energy_at_centers, 15)
    static_mask = energy_at_centers < static_cutoff
    rest_pose = np.zeros(len(servo_cols))
    for j in range(len(servo_cols)):
        if static_mask.sum() > 10:
            vals = true[static_mask, j]
            rad = np.deg2rad(vals)
            mr = np.rad2deg(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360
            rest_pose[j] = mr
        else:
            rest_pose[j] = np.median(true[:, j]) % 360

    lines = [
        f"标定帧数: {len(centers)} | 静态帧: {static_mask.sum()}\n",
        f"{'关节':<32}{'偏移°':>8}{'静态姿态°':>10}{'修正前MAE°':>11}{'修正后MAE°':>11}"
    ]
    offsets = np.zeros(len(servo_cols))
    for j, name in enumerate(servo_cols):
        diff = (true[:, j] - pred[:, j]) % 360.0
        off = circular_mean(diff)
        offsets[j] = off
        corrected = (pred[:, j] + off) % 360.0
        mae_before = angular_error(pred[:, j:j+1], true[:, j:j+1]).mean()
        mae_after = angular_error(corrected.reshape(-1, 1), true[:, j:j+1]).mean()
        flag = " ⚠大偏移" if abs(off) > 20 else ""
        lines.append(
            f"{name:<32}{off:>8.1f}{rest_pose[j]:>9.1f}"
            f"{mae_before:>11.1f}{mae_after:>11.1f}{flag}"
        )
    return servo_cols, offsets, rest_pose, "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="per-joint 标定偏移计算")
    p.add_argument("--ckpt", default="leg_factorized.pt", help="模型权重路径")
    p.add_argument("--input", required=True, help="学生机器人录的 CSV（须含 servo 真值）")
    p.add_argument("--save", default="calib.json", help="保存偏移的 JSON")
    args = p.parse_args()

    predictor = JointPredictor(args.ckpt)
    print(f"[加载] 模型 {args.ckpt}")
    names, offsets, rest_pose, report = calibrate(predictor, args.input)
    print("\n" + report)

    out = {
        "joints": names,
        "offset_deg": offsets.tolist(),
        "rest_pose_deg": rest_pose.tolist(),
        "note": "推理时 corrected = (model_pred + offset_deg) mod 360；"
                "门控时静态腿钉在 rest_pose_deg",
    }
    with open(args.save, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n[完成] 偏移 + 静态姿态已保存 → {args.save}")
    print(f"       推理: python predict.py --input 新数据.csv --calib {args.save} --gate")
