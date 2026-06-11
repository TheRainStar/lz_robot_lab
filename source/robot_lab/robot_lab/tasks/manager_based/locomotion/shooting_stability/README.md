# 射击稳定性训练（Shooting Stability）

## 任务目标

四足**足端贴地**，周期性**后座力**下，枪口在 **100 m** 处横向脱靶 **< 0.25 m**（穿过 **0.5 m×0.5 m** 靶板）。

- 靶距：约 **100 m**（训练时可 95–105 m 随机）
- 靶方位：**±2.5°**（相对机体 +X，比 ±5° 更易命中）
- 命中判定：`lateral_miss_m < 0.25 m` 或 `on_target_hit = 1`
- 后座力触发：**固定每 80 ms** 一次（`RECOIL_INTERVAL_S = (0.08, 0.08)`，各课程阶段相同）
- 后座力幅值：课程中只写**正数 N**，实际方向在代码中固定为枪口 **-X** 方向
- 连发保持窗：**160 ms**（`RECOIL_AIM_RETENTION_S = 2× 射速`），`recoil_aim_retention` / `recoil_posture_stability` 在连射期几乎全程有效，训练「机枪式一直扛」

---

## 25 阶段课程：每阶段要练成什么

晋级条件（通用）：在阶段内待满 `min_steps` 后，**平均 episode 长度**达标，且 **晋级指标** 连续 **3～5 次**超过门槛。  
**主训练封顶阶段 13**（22 N 共转后座）；阶段 14–25 需 `--finetune_active_aim` 单独微调。  
回退：阶段 4–13 **最多退到阶段 2**（不再直接打回阶段 1）；阶段 14–25 最低退到阶段 14。  
**后座力阶段均为固定幅值**（`recoil_force_range` 上下界相同），不再在阶段内随机采样。

| 阶段 | 名称 | 后座力 | 靶方位 | Reset 时机身转向 | 本阶段要达成的效果 |
|:----:|------|--------|--------|------------------|-------------------|
| **1** | 站稳 | 无 | **0°**（正前方） | — | **只学站稳**：四足贴地、少滑移、少抖腿；不要求瞄准。`base_fall < 5%`，`mean_ep_len > 800`。 |
| **2** | 瞄准（无后座） | 无 | **±2.5°** | **共转 yaw**（reset 时机身对准靶） | **学会保持指向**：在站稳前提下，枪口 100 m 处脱靶量小；`aim_alignment_exp` 持续升高。不要求自己转 yaw。 |
| **3–13** | 递增强后座（共转） | **2, 4, 6, …, 22 N**（每阶段固定） | ±2.5° | 共转 yaw | **逐级适应 80 ms 连发后座**：每阶段只练一个固定幅值，冲击后保持窗口内尽量拉回指向（`recoil_aim_retention`）。 |
| **14** | 主动瞄准入门（微调） | 无 | **±1°** | **不共转** | **先学小偏角主动瞄准**：reset 时机身朝前，靶在 ±1°；无后座。 |
| **15–25** | 主动瞄准 + 递增强后座（微调） | **2, 4, 6, …, 22 N**（每阶段固定） | **±2.5°** | 不共转 | **方位角不变**，在主动瞄准前提下逐级加大后座；阶段 25 为封顶（22 N）。 |

### 各阶段晋级指标（TensorBoard 可参考）

| 阶段 | 晋级看哪项 | 大致门槛（相对该项权重） |
|:----:|------------|-------------------------|
| 1 | `feet_planted_static` | > 45% × 权重 |
| 2–24 | `aim_alignment_exp` | **内核均值** `Episode_Reward/aim ÷ weight` > 28%～48%（非直接比 9.24 这种加权率） |
| 25 | — | 不再晋级 |

### 阶段 2 起建议看到的数值（±2.5° 时）

在 **100 m、0.5 m 靶** 下，±2.5° 横向偏差约 **±4.4 m**；共转 reset 后应能较快做到：

| 指标 | 阶段 2 中期 | 阶段 25 末期（目标） |
|------|-------------|---------------------|
| `mean_episode_length` | > 700 | 接近 1500 |
| `Episode_Termination/base_fall` | < 10% | < 2% |
| `Episode_Reward/aim_alignment_exp` | > 0.15 | > 0.35 |
| `Episode_Reward/on_target_hit` | > 0.05 | > 0.15 |
| Play `lateral_miss_m` | < 0.5 m 居多 | **< 0.25 m** 居多 |

> 注意：阶段 14 先练 ±1° 主动瞄准入门，阶段 15 起方位固定 ±2.5° 并逐级加后座；满后座（>30 N）暂不在课程中引入。

---

## 奖励与机制摘要

| 项目 | 说明 |
|------|------|
| `aim_alignment_exp` | exp(-横向脱靶米数/std)，**主瞄准奖励** |
| `on_target_hit` | 脱靶 < 0.25 m 为 1，**辅助**，不作晋级门槛 |
| `aim_lateral_miss_l2` | 已关闭（权重 0），避免摔倒时回报爆炸 |
| 健康回退 | `mean_ep_len < 200` → 退回阶段 1 |

---

## 训练命令

### 主训练（阶段 1–13，封顶阶段 13）

```bash
cd ~/robot_lab

python scripts/reinforcement_learning/rsl_rl/train_shooting_stability.py \
  --robot q25 --headless --device cuda:0 \
  --num_envs 4096 --max_iterations 50000
```

### 续训主训练

```bash
python scripts/reinforcement_learning/rsl_rl/train_shooting_stability.py \
  --robot q25 --headless --device cuda:0 \
  --resume --load_run 2026-06-08_22-48-15 --checkpoint model_20000.pt \
  --max_iterations 50000
```

### 阶段 14–25 微调（从阶段 13 checkpoint 续训）

```bash
python scripts/reinforcement_learning/rsl_rl/train_shooting_stability.py \
  --robot q25 --headless --device cuda:0 \
  --finetune_active_aim \
  --resume --load_run 2026-06-08_22-48-15 --checkpoint model_20000.pt \
  --max_iterations 50000
```

```bash
tensorboard --logdir=/home/liuzhen/robot_lab/logs/rsl_rl
```

---

## Play 验证

```bash
python scripts/reinforcement_learning/rsl_rl/play.py \
  --task RobotLab-Isaac-ShootingStability-Deeprobotics-Q25-v0 \
  --load_run <run目录> \
  --play_log_aim_stats
```

默认 **阶段 25**（主动瞄准 + 固定 22 N 后座、靶距 95–105 m、方位 ±2.5°、不共转 reset），与最高难度训练一致。

简易演示（共转、无后座）：`--play_curriculum_stage 2 --play_co_rotate --play_no_recoil`
