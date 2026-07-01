# 射击稳定性训练（Shooting Stability）

## 任务目标

四足**足端贴地**，周期性**后座力**下，枪口在 **100 m** 处横向脱靶 **< 0.25 m**（穿过 **500 mm×1000 mm** 靶板）。

- 靶距：约 **100 m**（训练时可 95–105 m 随机）
- 靶方位：主训练 **±2.5°**；阶段 14–15 入门 **±1°**
- 命中判定：`lateral_miss_m < 0.25 m` 或 `on_target_hit = 1`
- 后座力：固定每 **80 ms** 一次；幅值为正数 N，方向固定为枪口 **-X**
- 连发保持窗：**160 ms**（`recoil_aim_retention` / `recoil_posture_stability` 在连射期有效）

---

## 奖励结构（两层）

| 层级 | 来源 | 说明 |
|------|------|------|
| **基线正则** | `SHOOTING_BASE_STABILITY_REWARDS` | 各阶段共享：力矩/加速度/接触/高度/零速跟踪等（对齐 velocity Q25） |
| **阶段覆盖** | 各阶段 `reward_weights` | 切换阶段时先清零 `SHOOTING_STAGE_OVERLAY_REWARD_TERMS`，再写入本阶段权重 |

### 主要奖励项含义

| 奖励项 | 含义 |
|--------|------|
| `feet_planted_static` | 四足同时着地 + 足端低速 + 机身 upright |
| `aim_alignment_exp` | exp(-横向脱靶米数/std)，**主瞄准** |
| `on_target_hit` | 100 m 处脱靶 < 0.25 m 为 1 |
| `muzzle_aim_accuracy` | 枪口射线对准（较 aim 更严） |
| `root_yaw_hold_l2` | 惩罚相对 reset 的机身 yaw 漂移（共转阶段保持朝向） |
| `recoil_aim_retention` | 后座冲击后短窗内保持瞄准 |
| `recoil_posture_stability` | 后座冲击后短窗内姿态稳定 |
| `muzzle_stability_at_shooting` | 射击瞬间枪口稳定 |
| `body_twist_motion_planted` | 足端锚定下扭身（yaw 速率受 cap） |
| `body_twist_aim_planted` | 扭身同时保持瞄准 |
| `body_twist_planted` | 足端锚定 + 朝向对准 |
| `feet_slide_static` / `base_xy_drift_l2` | 足端滑动、机身漂移惩罚 |

---

## 晋级与回退（通用规则）

**晋级**（每阶段均需同时满足）：

1. 阶段内 env steps ≥ `min_steps_in_stage`
2. 本批 reset 的 `mean_episode_length` ≥ `min_mean_episode_length`
3. 晋级指标（及可选辅助指标）连续 `stable_checks_required` 次达标

**晋级指标计算**（与 TensorBoard 对齐）：

```text
内核均值 = Episode_Reward/<term> ÷ abs(weight)
达标条件：内核均值 > promotion_reward_ratio
```

TensorBoard 中 `Episode_Reward/<term>` 已是「episode 加权和 ÷ 30 s」，故也可写为：

```text
Episode_Reward/aim_alignment_exp > weight × ratio
例：阶段 2 需 aim > 34 × 0.28 ≈ 9.5，且 on_target_hit > 12 × 0.04 ≈ 0.48
```

**回退**：

- `mean_ep_len` 低于阈值连续多次 → 退一级
- 阶段 **2+** 最低不低于 **2**（不打回阶段 1，避免奖励突变）
- 阶段 4+ 最低 **2**；8+ 最低 **8**；14 最低 **13**；15+ 最低 **14**
- 严重塌陷（`ep_len < 200`）时不低于上述 floor

---

## 26 阶段课程：学习目标与奖励

> 下列权重为**阶段覆盖项**（不含基线正则）。基线始终包含 `joint_torques_l2`、`contact_forces`、`track_lin_vel_xy_exp` 等，见 `constants.SHOOTING_BASE_STABILITY_REWARDS`。

### 阶段 1–2：站稳 → 共转瞄准（无后座）

| 阶段 | 名称 | 学习目标 | 后座 | 靶方位 | 共转 reset | 晋级指标 | 核心奖励权重 |
|:----:|------|----------|:----:|:------:|:----------:|----------|-------------|
| **1** | `stand_no_recoil` | 四足贴地站稳；**轻量瞄准预热**（靶正前方） | 0 | 0° | 否 | `feet_planted` > 45% | feet **38**, aim **14**, hit 4, muzzle 4, root_yaw **-0.8** |
| **2** | `aim_no_recoil` | 共转对准 ±2.5° 靶并保持指向；无后座 | 0 | ±2.5° | **是** | aim > **28%** 且 hit > **4%** | aim **34**, hit **12**, muzzle **8**, feet **32**, root_yaw **-2.5** |

阶段 2 中期 TensorBoard 参考：`aim > 9.5`，`on_target_hit > 0.5`，`feet_planted ≈ 28–32`，`base_fall < 5%`。

---

### 阶段 3–13：共转瞄准 + 递增强后座（2 N → 22 N）

每阶段固定一个后座幅值，reset **共转 yaw**，靶 **±2.5°**。

| 阶段 | 后座 (N) | 学习目标 | 晋级（主 / 辅） | aim_std | 典型 aim 权重 | recoil 相关权重 |
|:----:|:--------:|----------|-----------------|:-------:|:-------------:|-----------------|
| 3 | 2 | 极小后座下保持指向 | aim > **36%** | 0.24 m | 22 | retain 8, posture 12, muzzle 4 |
| 4 | 4 | 同上，略增幅值 | aim > **35.6%** | 0.23 m | 22 | retain 9.5, posture 12.6 |
| 5 | 6 | 同上 | aim > **35.2%** | 0.22 m | 22 | retain 11, posture 13.2 |
| 6 | 8 | 同上 | aim > **34.8%** | 0.21 m | 22 | retain 12.5, posture 13.8 |
| 7 | 10 | 同上 | aim > **34.4%** | 0.20 m | 22 | retain 14, posture 14.4 |
| 8 | 12 | 同上 | aim > **34%** | 0.19 m | 22 | retain 15.5, posture 15 |
| 9 | 14 | 高后座：须同时贴地 | aim > **33.6%** / feet > **40%** | 0.18 m | 20 | retain 17, posture 15.6 |
| 10 | 16 | 同上 | aim > **33.2%** / feet > **40%** | 0.17 m | 20 | retain 18.5, posture 16.2 |
| 11 | 18 | 同上 | aim > **32.8%** / feet > **40%** | 0.16 m | 20 | retain 20, posture 16.8 |
| 12 | 20 | 同上 | aim > **32.4%** / feet > **40%** | 0.15 m | 15 | retain 21.5, posture 17.4 |
| 13 | 22 | 共转满后座封顶 | aim > **32%** / feet > **40%** | 0.14 m | 15 | retain 23, posture 18, muzzle 11 |

阶段 3–8 额外共有：`on_target_hit` 6–8，`feet_planted` 30–36，`body_twist_aim_planted` 4–10，`min_ep_len` 1200–1350。

---

### 阶段 14–17：足端扭身 → 主动瞄准入门（微调段）

| 阶段 | 名称 | 学习目标 | 后座 | 靶方位 | 共转 | 晋级指标 | 核心奖励权重 |
|:----:|------|----------|:----:|:------:|:----:|----------|-------------|
| **14** | `planted_body_twist` | **只练足端锚定扭身**，不要求对准靶 | 0 | ±1° | 否 | `body_twist_motion` > **22%** | twist_motion **44**, feet **38**, slide **-12**, drift **-20** |
| **15** | `active_aim_easy` | ±1° 主动扭身瞄准，无后座 | 0 | ±1° | 否 | `body_twist_aim` > **22%** | twist_aim **24**, twist **14**, aim **16**, feet **38** |
| **16** | `active_aim_micro_recoil_2n` | 主动瞄准 + 2 N 后座 | 2 | ±2.5° | 否 | aim > **30%** | aim **18**, twist_aim **20**, recoil 全套 |
| **17** | `active_aim_micro_recoil_4n` | 主动瞄准 + 4 N 后座 | 4 | ±2.5° | 否 | aim > **29%** | aim **17.5**, twist_aim **21**, recoil 全套 |

---

### 阶段 18–26：主动瞄准 + 递增强后座（6 N → 22 N）

reset **不共转**，靶 **±2.5°**，须关节扭身对准。

| 阶段 | 后座 (N) | 学习目标 | 晋级 | aim 权重 | 特点 |
|:----:|:--------:|----------|------|:--------:|------|
| 18 | 6 | 主动瞄准 + 6 N | aim > **29.6%** | 17.4 | twist_aim 20+ |
| 19 | 8 | 8 N | aim > **29.2%** | 16.8 | |
| 20 | 10 | 10 N | aim > **28.8%** | 16.2 | |
| 21 | 12 | 12 N | aim > **28.4%** | 15.6 | |
| 22 | 14 | 14 N | aim > **28%** | 15.0 | |
| 23 | 16 | 16 N | aim > **27.6%** | 14.4 | |
| 24 | 18 | 18 N | aim > **27.2%** | 13.8 | |
| 25 | 20 | 20 N | aim > **26.8%** | 13.2 | |
| **26** | **22** | **封顶**：主动瞄准 + 满后座 | **不晋级** | 12.6 | `recoil_aim_retention` 晋级项关闭 |

各阶段均含 `recoil_aim_retention`、`recoil_posture_stability`、`muzzle_stability_at_shooting`，权重随后座递增。

---

## 训练命令

### 主训练（阶段 1–26）

```bash
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task RobotLab-Isaac-ShootingStability-Deeprobotics-Q25-v0 \
  --headless
```

### 续训（塌陷前 checkpoint 示例）

```bash
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task RobotLab-Isaac-ShootingStability-Deeprobotics-Q25-v0 \
  --headless --resume \
  --load_run 2026-07-01_17-26-15 \
  --checkpoint model_2900.pt
```

### 阶段 14+ 微调（可选）

```bash
python scripts/reinforcement_learning/rsl_rl/train_shooting_stability.py \
  --robot q25 --headless --finetune_active_aim \
  --resume --load_run <run> --checkpoint model_<N>.pt
```

```bash
tensorboard --logdir=logs
```

---

## Play 验证

```bash
python scripts/reinforcement_learning/rsl_rl/play.py \
  --task RobotLab-Isaac-ShootingStability-Deeprobotics-Q25-v0 \
  --load_run <run> --checkpoint model_<N>.pt \
  --play_log_aim_stats
```

默认阶段 **26**。共转无后座演示：

```bash
--play_curriculum_stage 2 --play_co_rotate --play_no_recoil --play_straight_ahead
```
