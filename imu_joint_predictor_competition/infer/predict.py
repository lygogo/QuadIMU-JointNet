"""
推理脚本：从 8 路 IMU 数据预测 12 个关节角。

用法:
  # 1. 对 CSV 文件批量预测
  python predict.py --input session_XX.csv --output predictions.csv

  # 2. 验证模式（CSV 含 servo 真值时算 MAE）
  python predict.py --input session_XX.csv --eval

  # 3. 代码调用
  #   from predict import JointPredictor
  #   pred = JointPredictor('leg_factorized.pt')
  #   centers, angles = pred.predict(imu_array)   # imu_array: (N, 48)

输入 IMU（48 维，顺序固定）:
  每个传感器 6 列 acc_x,acc_y,acc_z,gyro_x,gyro_y,gyro_z，传感器顺序：
  left_front_upper_leg, left_front_lower_leg,
  right_front_upper_leg, right_front_lower_leg,
  left_back_upper_leg, left_back_lower_leg,
  right_back_upper_leg, right_back_lower_leg

输出关节角（12 维，度，[0, 360)）:
  left_front_shoulder_pitch/roll, left_front_elbow_pitch,
  right_front_shoulder_pitch/roll, right_front_elbow_pitch,
  left_back_..., right_back_...  (每腿 3 DOF)
"""
import argparse
import numpy as np
import pandas as pd
import torch
from model import LegFactorizedNet

WINDOW = 32  # 滑窗大小（与训练一致）

IMU_SENSOR_ORDER = [
    "left_front_upper_leg", "left_front_lower_leg",
    "right_front_upper_leg", "right_front_lower_leg",
    "left_back_upper_leg", "left_back_lower_leg",
    "right_back_upper_leg", "right_back_lower_leg",
]

SERVO_NAMES = [
    "left_front_shoulder_pitch", "left_front_shoulder_roll", "left_front_elbow_pitch",
    "right_front_shoulder_pitch", "right_front_shoulder_roll", "right_front_elbow_pitch",
    "left_back_shoulder_pitch", "left_back_shoulder_roll", "left_back_elbow_pitch",
    "right_back_shoulder_pitch", "right_back_shoulder_roll", "right_back_elbow_pitch",
]


def imu_columns():
    """生成 48 个 IMU 列名（顺序固定）。"""
    cols = []
    for s in IMU_SENSOR_ORDER:
        for axis in ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]:
            cols.append(f"{s}_{axis}")
    return cols


def sincos_to_angles(sincos):
    """[sin(12), cos(12)] → 12 个角度（度，[0,360)）。"""
    D = sincos.shape[-1] // 2
    sin_part = sincos[..., :D]
    cos_part = sincos[..., D:]
    return np.rad2deg(np.arctan2(sin_part, cos_part)) % 360.0


def angular_error(pred, true):
    """环形 MAE（处理 0/360 跳变）。"""
    diff = np.abs(pred - true)
    return np.minimum(diff, 360 - diff)


class JointPredictor:
    """IMU → 12 关节角推理器。

    加载训练好的 checkpoint（含模型权重 + 归一化统计量），
    对滑窗 IMU 数据做中心帧预测。
    """

    def __init__(self, ckpt_path="leg_factorized.pt", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # 从 checkpoint 加载模型权重和归一化统计量
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.stats = ckpt["stats"]

        # 自动检测 validity 模式（从编码器输入维度推断）
        sd = ckpt["model_state"]
        ih_len = sd["leg_encoder.weight_ih_l0"].shape[1]
        use_val = (ih_len == 20)

        self.model = LegFactorizedNet(
            imu_dim=48, servo_dim=24, use_validity=use_val, chunk_size=1,
        ).to(self.device)
        self.model.load_state_dict(sd)
        self.model.eval()

        # 归一化统计量（从 checkpoint 读取，非硬编码）
        self.imu_mean = np.array(self.stats["imu_mean"], dtype=np.float32)
        self.imu_std = np.array(self.stats["imu_std"], dtype=np.float32)
        self.sc_mean = np.array(self.stats["sincos_mean"], dtype=np.float32)
        self.sc_std = np.array(self.stats["sincos_std"], dtype=np.float32)

    def predict(self, imu):
        """对 IMU 序列做滑窗预测。

        Args:
            imu: (N, 48) numpy 数组，帧序排列。

        Returns:
            centers: (M,) 每个预测对应的中心帧索引
            angles:  (M, 12) 预测角度（度，[0, 360)）
        """
        imu = np.asarray(imu, dtype=np.float32)
        valid = np.isfinite(imu).astype(np.float32)
        imu_filled = np.where(np.isfinite(imu), imu, 0.0)
        imu_norm = (imu_filled - self.imu_mean) / (self.imu_std + 1e-8)

        N = imu_norm.shape[0]
        preds_sincos = []
        centers = []

        with torch.no_grad():
            for start in range(0, max(1, N - WINDOW + 1)):
                window = imu_norm[start:start + WINDOW]
                vwindow = valid[start:start + WINDOW]
                if window.shape[0] < WINDOW:
                    pad = np.zeros((WINDOW - window.shape[0], 48), dtype=np.float32)
                    window = np.vstack([window, pad])
                    vwindow = np.vstack([vwindow, np.zeros_like(pad)])
                x = torch.from_numpy(window).unsqueeze(0).to(self.device)
                v = torch.from_numpy(vwindow).unsqueeze(0).to(self.device)
                out = self.model(x, validity=v).cpu().numpy()[0]
                preds_sincos.append(out)
                centers.append(start + WINDOW // 2)

        if not preds_sincos:
            padded = np.zeros((WINDOW, 48), dtype=np.float32)
            padded[:N] = imu_norm
            vpadded = np.zeros((WINDOW, 48), dtype=np.float32)
            vpadded[:N] = valid
            x = torch.from_numpy(padded).unsqueeze(0).to(self.device)
            v = torch.from_numpy(vpadded).unsqueeze(0).to(self.device)
            out = self.model(x, validity=v).cpu().numpy()[0]
            preds_sincos = [out]
            centers = [N // 2]

        preds_sincos = np.stack(preds_sincos)
        preds_sc = preds_sincos * self.sc_std + self.sc_mean
        angles = sincos_to_angles(preds_sc)
        return centers, angles


def predict_csv(predictor, csv_path, eval_mode=False, calib_path=None,
                gate=False, gate_threshold=None):
    """对 CSV 文件做端到端预测（含可选标定和门控）。"""
    df = pd.read_csv(csv_path, low_memory=False)
    df = df[pd.to_numeric(df["sync_id"], errors="coerce").notna()].reset_index(drop=True)
    cols = imu_columns()
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"CSV 缺少 IMU 列: {missing[:3]}...")

    imu = df[cols].values.astype(np.float32)
    centers, angles = predictor.predict(imu)

    # 套用标定偏移
    if calib_path:
        import json
        calib = json.load(open(calib_path))
        off = np.array(calib["offset_deg"], dtype=np.float32)
        names = calib.get("joints", SERVO_NAMES)
        for j, name in enumerate(names):
            if name in SERVO_NAMES:
                idx = SERVO_NAMES.index(name)
                angles[:, idx] = (angles[:, idx] + off[j]) % 360.0
        print(f"[标定] 已套用 {calib_path}（{len(off)} 个关节偏移）")

    # per-leg 运动门控
    if gate:
        from gate import apply_gate, auto_threshold
        imu_filled = np.where(np.isfinite(imu), imu, 0.0)
        imu_norm = (imu_filled - predictor.imu_mean) / (predictor.imu_std + 1e-8)
        th = gate_threshold or auto_threshold(imu_norm, centers)
        rest = None
        if calib_path:
            import json as _j
            cdata = _j.load(open(calib_path))
            if "rest_pose_deg" in cdata:
                rp = np.array(cdata["rest_pose_deg"], dtype=np.float32)
                rp_names = cdata.get("joints", SERVO_NAMES)
                rest = np.zeros(12)
                for j, n in enumerate(rp_names):
                    if n in SERVO_NAMES:
                        rest[SERVO_NAMES.index(n)] = rp[j]
        angles = apply_gate(angles, imu_norm, centers, threshold=th, rest_pose=rest)
        print(f"[门控] 已启用，阈值={th:.3f}")

    out = pd.DataFrame(angles, columns=SERVO_NAMES)
    out.insert(0, "frame", centers)
    if eval_mode:
        servo_cols = [c for c in SERVO_NAMES if c in df.columns]
        if servo_cols:
            true = df.loc[centers, servo_cols].values.astype(np.float32)
            err = angular_error(angles[:, :len(servo_cols)], true)
            print(f"[验证] 帧数={len(centers)} | 整体 MAE = {err.mean():.2f}°")
            for i, name in enumerate(servo_cols):
                print(f"  {name:35s}: {err[:, i].mean():.2f}°")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="从 IMU 预测关节角")
    p.add_argument("--ckpt", default="leg_factorized.pt", help="模型权重路径")
    p.add_argument("--input", required=True, help="输入 CSV（含 IMU 列）")
    p.add_argument("--output", default="predictions.csv", help="输出预测 CSV")
    p.add_argument("--eval", action="store_true", help="CSV 有 servo 真值时算 MAE")
    p.add_argument("--calib", default=None, help="标定偏移 JSON")
    p.add_argument("--gate", action="store_true",
                   help="启用 per-leg 运动门控（随机动腿场景，抑制静态腿幻觉）")
    p.add_argument("--gate_threshold", type=float, default=None, help="门控阈值（默认自动）")
    args = p.parse_args()

    predictor = JointPredictor(args.ckpt)
    print(f"[加载] 模型 {args.ckpt}")
    out = predict_csv(predictor, args.input, eval_mode=args.eval,
                      calib_path=args.calib, gate=args.gate,
                      gate_threshold=args.gate_threshold)
    out.to_csv(args.output, index=False)
    print(f"[完成] 预测 {len(out)} 帧 → {args.output}")
