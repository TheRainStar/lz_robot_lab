# 射击稳定性训练（Shooting Stability）

完整 30 阶段课程与共享场景/奖励。子项目：

| 文档 | 内容 |
|------|------|
| [Hold（靶正对，1–13）](../shooting_hold/README.md) | 共转、无需扭身，后座 0→22 N |
| [Twist（靶不正对，14–30）](../shooting_twist/README.md) | 足端锚定扭身，后座 0→40 N |
| [瞄准 Aim（1–7）](../shooting_aim/README.md) | 无后座，由宽到严对准 |
| [射击 Shoot（1–16）](../shooting_shoot/README.md) | 先 easy 姿态后座 2→22 N，再 hard 姿态从 2 N 重加 |
| [每周总结](../../../../../../../docs/weekly_summaries/README.md) | 周报目录 |

## 三个训练形态（与 locomotion/velocity 平级）

同一套场景/奖励/课程逻辑，按课程阶段区间拆成三种可独立训练的形态：

| 形态 | 任务包 | Gym 任务 ID | 课程阶段 | 说明 |
|------|--------|-------------|:--------:|------|
| **full**（完整 30 阶段） | `shooting_stability` | `RobotLab-Isaac-ShootingStability-Deeprobotics-Q25-v0` | 1–30 | 靶正对 → 扭身瞄准，一条龙 |
| **hold**（靶正对） | `shooting_hold` | `RobotLab-Isaac-ShootingHold-Deeprobotics-Q25-v0` | 1–13 | 机身正对/共转，**无需扭身**，后座力 0→22 N |
| **twist**（靶不正对） | `shooting_twist` | `RobotLab-Isaac-ShootingTwist-Deeprobotics-Q25-v0` | 14–30 | 足端不动、**扭身瞄准**，后座力 0→40 N |
| **aim**（瞄准） | `shooting_aim` | `RobotLab-Isaac-ShootingAim-Deeprobotics-Q25-v0` | 1–7 | 独立无后座课程。部署时先用这份策略对准 |
| **shoot**（射击） | `shooting_shoot` | `RobotLab-Isaac-ShootingShoot-Deeprobotics-Q25-v0` | 1–16 | 初始姿态来自瞄准库。easy 后座 2→22 N，再 hard 后座 2→22 N |

**迁移关系**：`velocity → hold`（学站稳抗后座）与 `velocity → twist`（学扭身瞄准）**各自独立从 velocity 直训**（方案 A，twist 不继承 hold 的"冻住"先验）。

**训练命令**（均支持 `--pretrain_from_velocity` 从 velocity 迁移）：

```bash
# 项目1 靶正对（从 velocity 直训）
python scripts/reinforcement_learning/rsl_rl/train_shooting_stability.py \
  --headless --robot q25 --num_envs 4096 --project hold \
  --pretrain_from_velocity \
  --velocity_load_run 2026-07-02_03-36-39 --velocity_checkpoint model_9999.pt

# 项目2 靶不正对（从 velocity 直训，方案 A）
python scripts/reinforcement_learning/rsl_rl/train_shooting_stability.py \
  --headless --robot q25 --num_envs 4096 --project twist \
  --pretrain_from_velocity \
  --velocity_load_run 2026-07-02_03-36-39 --velocity_checkpoint model_9999.pt
```

续训用 `--resume --load_run <目录> --checkpoint model_<N>.pt --project <hold|twist>`（不再加 `--pretrain_from_velocity`）。

### 最简命令（从零训练，不带 velocity 迁移）

两个子项目是标准 Gym 任务，可直接用通用 `train.py`；课程会自动从各自起始阶段开始（hold=阶段 1，twist=阶段 14）。

```bash
# 项目1 靶正对
python scripts/reinforcement_learning/rsl_rl/train.py --task=RobotLab-Isaac-ShootingHold-Deeprobotics-Q25-v0 --headless

# 项目2 靶不正对
python scripts/reinforcement_learning/rsl_rl/train.py --task=RobotLab-Isaac-ShootingTwist-Deeprobotics-Q25-v0 --headless
```

或用便捷脚本（默认 **4096** 并行环境；额外参数直接透传，覆盖示例 `--num_envs 2048`，argparse 取最后一个值）：

```bash
bash scripts/reinforcement_learning/rsl_rl/train_shooting_hold.sh
bash scripts/reinforcement_learning/rsl_rl/train_shooting_twist.sh

# 覆盖默认并行数
bash scripts/reinforcement_learning/rsl_rl/train_shooting_twist.sh --num_envs 2048
```

---

## 任务目标

四足**足端贴地**，周期性**后座力**下，枪口在 **100 m** 处横向脱靶 **< 0.25 m**（穿过国标半身靶 **500×1000×10 mm**）。

- 靶板：宽 **500 mm** × 高 **1000 mm** × 厚 **10 mm**，靶心距地 **1.4 m**
- 靶距：约 **100 m**（训练时可 95–105 m 随机）
- 靶方位：主训练 **±2.5°**；扭身入门 **±0.3°**（阶段 14/15）→ **±1°**（阶段 16）→ **±2.5°**（阶段 17+）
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

- **健康度量**：本批 reset 中 `ep_len < 阈值` 的比例 ≥ **30%**，且 ep_len EMA 也低于阈值，才计一次坏批次（避免少数摔倒主导 `reset_ids` 造成假 demote）
- 连续多次坏批次 → 退一级；阶段 **15+** 需连续 **8** 次
- demote 后冷却 **40k** env steps，防止连续 iter 连锁 `18→17→16→15`
- 阶段 **2+** 最低不低于 **2**；8+ 最低 **8**；14 最低 **13**；**15+ 最低 15**
- 历史最高阶段 **≥18** 时，回退最低不低于 **16**
- **塌缩逃生**：`ep_len_EMA < 200` 且短 episode 比例 ≥ **80%** 时，绕过峰值 floor/冷却，允许退回 **15** 学站稳

**晋级停留（稳健档，对齐 7 月可冲到 stage 26 的配置）**：

- 阶段 16：`min_steps` **48k**（≈2000 iter）；17：**60k**（≈2500 iter）；18–20：**60k**；更高后座 **72k–80k**
- 阶段 **16+** 晋级需连续 **12** 次达标
- **勿再对全课程砍半停留**：`2026-08-12` 加速档在 15↔16 空转约 12h，墙钟更慢

**扭身阶段抗冻结（14–30）**：

- `track_ang_vel_z_exp = 0`（不再奖励「偏航速度=0」）
- 阶段 **14–15**：`stand_still = 0`（扭胯学 yaw 对准时关节偏离默认很大，过早惩罚会压死扭身）
- 阶段 **16–30**：`stand_still = -0.5`（后座/硬 aim 段再轻微抑制抖动）
- 阶段 14–15 主方向信号是 **`body_twist_planted`（本地 yaw）**，不用硬 100 m `body_twist_aim` 做晋级
- `aim_std`：14–15 ≈2 m → 16 ≈1.5 m → 17 ≈1.0 m → 18≈0.65 m → 22 N 及更高 ≈0.25 m

---

## 30 阶段课程：学习目标与奖励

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
| **14** | `planted_body_twist` | 足端锚定扭身 + **本地 yaw 朝靶**（解除零速偏航压制） | 0 | **±0.3°** | 否 | `twist_motion` > **18%** 且 `twist_planted` > **18%** | motion **28**, twist_yaw **20**, aim(弱) **4**, feet **38**, `stand_still`=**0** |
| **15** | `active_aim_easy` | ±0.3° **yaw 扭身瞄准**入门，无后座（硬 100 m aim 仅弱辅助） | 0 | **±0.3°** | 否 | `body_twist_planted` > **22%** | twist_yaw **24**, aim(弱) **8**, twist_aim **6**, feet **38**, `stand_still`=**0** |
| **16** | `active_aim_micro_recoil_2n` | 主动瞄准 + 2 N 后座（方位角过渡 ±1°；开始吃硬 aim） | 2 | **±1°** | 否 | aim > **18%**（停留≈2k iter） | aim **16** (std≈1.5 m), twist_yaw **14**, twist_aim **16**, `stand_still`=**-0.5** |
| **17** | `active_aim_micro_recoil_4n` | 主动瞄准 + 4 N 后座 | 4 | ±2.5° | 否 | aim > **18%**（停留≈2.5k iter） | aim **17.5** (std≈1.0 m), twist_aim **18**, recoil 全套 |

---

### 阶段 18–30：主动瞄准 + 递增强后座（5 N → 40 N）

reset **不共转**，靶 **±2.5°**，须关节扭身对准。阶段 18–26 仍为 **5→22 N**（与已训 ckpt 阶段号兼容）；**22 N 之后**改为大台阶 **26→30→34→40**，缩短墙钟。

| 阶段 | 后座 (N) | 学习目标 | 晋级 | aim_std | 最短停留 | 特点 |
|:----:|:--------:|----------|------|:-------:|:--------:|------|
| 18 | 5 | 主动瞄准 + 5 N | aim > **~17.7%** | ~0.68 m | ~2.5k iter | 缓和进入后座 |
| 19 | 8 | 8 N | aim > **~17.2%** | ~0.60 m | ~2.5k iter | |
| 20 | 10 | 10 N | aim > **~16.8%** | ~0.55 m | ~2.5k iter | |
| 21 | 12 | 12 N | aim > **~16.4%** | ~0.50 m | ~3k iter | |
| 22 | 14 | 14 N | aim > **~16.0%** | ~0.45 m | ~3k iter | |
| 23 | 16 | 16 N | aim > **~15.6%** | ~0.40 m | ~3k iter | |
| 24 | 18 | 18 N | aim > **~15.2%** | ~0.35 m | ~3.3k iter | |
| 25 | 20 | 20 N | aim > **~14.8%** | ~0.30 m | ~3.3k iter | |
| 26 | 22 | 22 N | aim > **~16%** | ~0.25 m | ~3.3k iter | 可晋级 |
| 27 | 26 | 26 N（+4 N 台阶） | aim > **~16%** | ~0.25 m | ~3.3k iter | |
| 28 | 30 | 30 N | aim > **~16%** | ~0.25 m | ~3.3k iter | |
| 29 | 34 | 34 N | aim > **~16%** | ~0.25 m | ~3.3k iter | |
| **30** | **40** | **封顶**：主动瞄准 + 满后座 | **不晋级** | ~0.25 m | — | `recoil_aim_retention` 晋级项关闭 |

各阶段均含 `recoil_aim_retention`、`recoil_posture_stability`、`muzzle_stability_at_shooting`，权重随后座递增（>22 N 继续加强抗后座项）。

---

## 训练命令

### 主训练（阶段 1–30）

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

### Velocity 预训练 → 阶段 14+（足端锚定扭身 / 瞄准射击）

在 locomotion velocity 权重基础上，跳过阶段 1–13，从 **阶段 14**（`planted_body_twist`）起训练至 26：

```bash
python scripts/reinforcement_learning/rsl_rl/train_shooting_stability.py \
  --headless --robot q25 --num_envs 4096 \
  --pretrain_from_velocity \
  --velocity_load_run 2026-07-02_03-36-39 \
  --velocity_checkpoint model_9999.pt \
  --pretrain_start_stage 14 \
  --run_name from_velocity_stage14
```

- 阶段 **14**：足端贴地扭身 + 本地 yaw 朝靶（双门槛晋级）
- 阶段 **15**：yaw 扭身瞄准入门（硬 100 m aim 仅弱辅助）
- 阶段 **15–26**：主动扭身瞄准 + 递增强后座

若只需阶段 **15+**（已有阶段 14 checkpoint 或跳过扭身预热），用 `--finetune_active_aim`。

### 阶段 15+ 微调（从已有 shooting checkpoint 续训）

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

射击 play 与训练对齐的要点：

| 项 | 默认 | 说明 |
|----|------|------|
| 地面 | PhysX **无限平面** | 不要改成网格平地，大三角面片会让足端打颤、整机乱晃 |
| 靶板 | 500×1000×10 mm，心高 1.4 m，距 100 m | 国标半身靶；play 不再放大靶板 |
| 绿射线 | 100 m | 从枪口接到靶 |
| 并行台数 | **16**（未写 `--num_envs`） | GUI 稳定区间 16/32；64 台易 `GetPrimAtPath` / 卡顿 |
| timeout | 关闭 | 否则约 30 s 整屏闪一次、靶位重抽 |
| `clip_actions` | **1.0** | 与训练一致，不裁会把关节打飞 |
| 相机 | 静态侧后/高机位 | 默认不 follow；后座时 follow 会像画面在闪 |
| Hold 默认阶段 | **13** | Twist / full 默认最高阶段 **30** |

Hold 多机演示：

```bash
python scripts/reinforcement_learning/rsl_rl/play.py \
  --task RobotLab-Isaac-ShootingHold-Deeprobotics-Q25-v0 \
  --checkpoint logs/rsl_rl/deeprobotics_q25_shooting_hold/<run>/model_<N>.pt \
  --play_curriculum_stage 13 --play_straight_ahead --play_log_aim_stats
```

Full 任务（默认阶段 30）：

```bash
python scripts/reinforcement_learning/rsl_rl/play.py \
  --task RobotLab-Isaac-ShootingStability-Deeprobotics-Q25-v0 \
  --load_run <run> --checkpoint model_<N>.pt \
  --play_log_aim_stats
```

共转无后座（阶段 2）：

```bash
--play_curriculum_stage 2 --play_co_rotate --play_no_recoil --play_straight_ahead
```

`--play_log_aim_stats` 健康参考：`lateral_miss` 约 0.3–0.6 m，`muzzle_yaw_err` ≪ 1°。刚 reset 很好、随后 miss 到十几米，先查地面是否被改成网格、再查策略。

单机近看加 `--num_envs 1`。多机不要默认 64。Nucleus 地面 USD 偶发加载失败时重试即可，不要为此换网格地形。

### 与 rl_sar（MuJoCo）联合调试

导出与 `rl_sar` 同字段的遥测 CSV（姿态 / 射线落点 / 关节力矩），便于和 MuJoCo `policy/q25/shooting_telemetry.csv` 对比：

```bash
python scripts/reinforcement_learning/rsl_rl/play.py \
  --task RobotLab-Isaac-ShootingStability-Deeprobotics-Q25-v0 \
  --num_envs 1 --play_straight_ahead --play_no_co_rotate \
  --play_telemetry_csv /tmp/isaac_shooting_telemetry.csv \
  --play_telemetry_interval 0.5 \
  --play_telemetry_max_time 20
```

在 `rl_sar` 侧：

```bash
python3 scripts/shooting_sync_config.py --check   # 或 --apply
python3 scripts/shooting_compare_telemetry.py \
  --isaac /tmp/isaac_shooting_telemetry.csv \
  --mujoco policy/q25/shooting_telemetry.csv \
  --out /tmp/shooting_compare
```

详见 `rl_sar/docs/shooting_stability_CN.md` 的「与 robot_lab 联合调试」。
