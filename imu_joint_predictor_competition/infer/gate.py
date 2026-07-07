"""
per-leg 运动门控：抑制静态腿的幻觉运动。

原理：
  对每帧每个腿，算该腿 IMU 的运动能量。
  能量高 → 该腿真在动 → 保留模型预测。
  能量低 → 该腿静止 → 钉在最近一次动态位置或静态姿态。

适用场景：
  - 随机动腿 / 单腿隔离 / 自由动作（非协调步态）
  - 比赛可视化：动哪条腿可视化就显示哪条腿动，其他腿静止

调用:
  from gate import apply_gate, auto_threshold
  gated_angles = apply_gate(angles_pred, imu_normalized, centers, threshold=auto_threshold(...))
"""
import numpy as np

DEFAULT_THRESHOLD = 0.18
DEFAULT_WINDOW = 5


def leg_imu_energy(imu_norm, centers, window=DEFAULT_WINDOW):
    """每帧每腿的 IMU 运动能量（归一化空间）。

    Args:
        imu_norm: (N, 48) 归一化后的 IMU
        centers: (M,) 每个预测的中心帧索引
        window: 前后各 window 帧算能量

    Returns:
        energy: (M, 4) 每腿运动能量
    """
    M = len(centers)
    d = np.abs(np.diff(imu_norm, axis=0))  # (N-1, 48)
    energy = np.zeros((M, 4))
    for m, c in enumerate(centers):
        w_lo = max(0, c - window)
        w_hi = min(len(d), c + window)
        if w_hi <= w_lo:
            continue
        seg = d[w_lo:w_hi]
        for li in range(4):
            energy[m, li] = seg[:, li*12:(li+1)*12].mean()
    return energy


def apply_gate(angles_pred, imu_norm, centers,
               threshold=DEFAULT_THRESHOLD, window=DEFAULT_WINDOW,
               smooth_alpha=0.3, rest_pose=None):
    """对预测加 per-leg 运动门控。

    Args:
        angles_pred: (M, 12) 模型原始预测（度，已套标定）
        imu_norm: (N, 48) 归一化 IMU
        centers: (M,) 预测中心帧索引
        threshold: 能量阈值，低于此值视为静止
        window: 算能量的前后帧数
        smooth_alpha: 静止腿从当前过渡到 rest_pose 的平滑系数
        rest_pose: (12,) 静态姿态角度（度），提供时静态腿钉在此

    Returns:
        gated: (M, 12) 门控后预测
    """
    M = angles_pred.shape[0]
    energy = leg_imu_energy(imu_norm, centers, window)
    gated = angles_pred.copy()

    rest = rest_pose.reshape(4, 3) if rest_pose is not None else None
    last_valid_pose = angles_pred[0].reshape(4, 3).copy()
    has_valid = np.zeros(4, dtype=bool)
    was_static = np.zeros(4, dtype=bool)

    for m in range(M):
        for li in range(4):
            cur = angles_pred[m, li*3:(li+1)*3]
            if energy[m, li] > threshold:
                # 动态：保留预测
                gated[m, li*3:(li+1)*3] = cur
                last_valid_pose[li] = cur
                has_valid[li] = True
                was_static[li] = False
            else:
                # 静态：钉在 rest_pose 或 last-valid
                target = rest[li] if rest is not None else (
                    last_valid_pose[li] if has_valid[li] else cur)
                if was_static[li]:
                    gated[m, li*3:(li+1)*3] = target
                else:
                    blended = (1 - smooth_alpha) * target + smooth_alpha * cur
                    gated[m, li*3:(li+1)*3] = blended
                was_static[li] = True
    return gated


def auto_threshold(imu_norm, centers, percentile=20):
    """从数据自动估阈值：取 20 分位数的 2.5 倍。"""
    e = leg_imu_energy(imu_norm, centers)
    base = np.percentile(e, percentile)
    return max(base * 2.5, 0.15)
