"""
LegFactorizedNet — 腿部因子化 LSTM 网络（推理用）。

核心思路：4条腿各自编码 → 跨腿融合 → 每腿回归3个关节角的sin/cos编码。

输入: (batch, window, 48)  — 8 IMU × 6 轴 (acc_xyz + gyro_xyz)
输出: (batch, 24) sincos  — 12 关节角 × (sin, cos)

IMU 通道顺序:
  0–5:  left_front_upper_leg   acc_x,acc_y,acc_z,gyro_x,gyro_y,gyro_z
  6–11: left_front_lower_leg   (同上)
  12–17: right_front_upper_leg  (同上)
  18–23: right_front_lower_leg  (同上)
  24–29: left_back_upper_leg    (同上)
  30–35: left_back_lower_leg    (同上)
  36–41: right_back_upper_leg   (同上)
  42–47: right_back_lower_leg   (同上)

关节角输出顺序（atan2 解码后 12 维，度，[0, 360)）:
  每条腿 3 DOF: shoulder_pitch, shoulder_roll, elbow_pitch
  腿顺序: left_front, right_front, left_back, right_back
"""
import torch
import torch.nn as nn


class LegFactorizedNet(nn.Module):
    """腿部因子化网络：每腿独立 LSTM 编码 + 跨腿融合 LSTM + 每腿回归。

    参数量约 245K，推理延迟 <2ms（CPU 单帧）。
    """

    def __init__(self, imu_dim=48, servo_dim=24, leg_hidden=64,
                 fusion_hidden=128, n_legs=4, emb_dim=4, dropout=0.2,
                 chunk_size=1, use_validity=False, **kwargs):
        super().__init__()
        self.n_legs = n_legs
        self.leg_dim = imu_dim // n_legs          # 12
        self.servo_dim = servo_dim
        self.dof_per_leg = servo_dim // n_legs    # 6 (sincos: 3 DOF × 2)
        self.chunk_size = chunk_size
        self.use_validity = use_validity

        self.sensor_extra_ch = 2 if use_validity else 0
        leg_input_dim = self.leg_dim + self.sensor_extra_ch * 2

        # --- 每腿可学习标识 embedding ---
        self.leg_embedding = nn.Embedding(n_legs, emb_dim)

        # --- 每腿 BiLSTM 编码器 ---
        self.leg_encoder = nn.LSTM(
            input_size=leg_input_dim + emb_dim,
            hidden_size=leg_hidden, num_layers=1,
            batch_first=True, bidirectional=True,
        )
        self.leg_encoder_proj = nn.Linear(leg_hidden * 2, leg_hidden)

        # --- 跨腿 BiLSTM 融合 ---
        self.fusion = nn.LSTM(
            input_size=leg_hidden * n_legs,
            hidden_size=fusion_hidden // 2, num_layers=1,
            batch_first=True, bidirectional=True,
        )
        self.fusion_proj = nn.Linear(fusion_hidden, fusion_hidden)

        # --- 每腿回归头：融合特征 + 腿编码 + 腿 embedding → 6-dim sincos ---
        self.regressor = nn.Sequential(
            nn.Linear(fusion_hidden + leg_hidden + emb_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, self.dof_per_leg),
        )
        self.dropout = nn.Dropout(dropout)

        # 每条腿在 48D IMU 中的列索引
        self.LEG_IMU_INDICES = {
            "left_front":  list(range(0, 12)),
            "right_front": list(range(12, 24)),
            "left_back":   list(range(24, 36)),
            "right_back":  list(range(36, 48)),
        }
        self.LEG_NAMES = ["left_front", "right_front", "left_back", "right_back"]

    def forward(self, x, validity=None):
        B, T, D = x.shape
        if self.use_validity and validity is None:
            validity = torch.ones(B, T, D, device=x.device)

        # ---- Step 1: 每腿独立编码 ----
        all_leg_features = []
        for i, leg_name in enumerate(self.LEG_NAMES):
            idx = self.LEG_IMU_INDICES[leg_name]
            leg_input = x[:, :, idx]

            if self.use_validity and validity is not None:
                leg_validity = validity[:, :, idx]
                imu1_valid = leg_validity[:, :, 0:6].mean(dim=-1, keepdim=True)
                imu2_valid = leg_validity[:, :, 6:12].mean(dim=-1, keepdim=True)
                imu1_age = 1.0 - imu1_valid
                imu2_age = 1.0 - imu2_valid
                leg_input = torch.cat([
                    leg_input[:, :, 0:6], imu1_valid, imu1_age,
                    leg_input[:, :, 6:12], imu2_valid, imu2_age,
                ], dim=-1)

            leg_emb = self.leg_embedding(torch.tensor(i, device=x.device))
            leg_input = torch.cat(
                [leg_input, leg_emb.view(1, 1, -1).expand(B, T, -1)], dim=-1
            )
            h, _ = self.leg_encoder(leg_input)
            h = self.dropout(h)
            h = self.leg_encoder_proj(h)
            all_leg_features.append(h)

        # ---- Step 2: 跨腿融合 ----
        fused = torch.cat(all_leg_features, dim=-1)
        h, _ = self.fusion(fused)
        h = self.fusion_proj(h)

        # ---- Step 3: 中心帧提取 + 每腿回归 ----
        center = T // 2
        half_chunk = self.chunk_size // 2
        chunk_start = center - half_chunk
        chunk_end = chunk_start + self.chunk_size
        h_chunk = h[:, chunk_start:chunk_end, :]

        predictions = []
        for i in range(self.n_legs):
            leg_feature_chunk = all_leg_features[i][:, chunk_start:chunk_end, :]
            leg_emb = self.leg_embedding(torch.tensor(i, device=x.device))
            leg_emb_expanded = leg_emb.view(1, 1, -1).expand(B, self.chunk_size, -1)
            regressor_input = torch.cat([h_chunk, leg_feature_chunk, leg_emb_expanded], dim=-1)
            predictions.append(self.regressor(regressor_input))

        out = torch.cat(predictions, dim=-1)
        if self.chunk_size == 1:
            out = out.squeeze(1)
        return out
