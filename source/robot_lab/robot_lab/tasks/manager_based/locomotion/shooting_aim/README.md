# 瞄准（Shooting Aim）

Gym 任务：`RobotLab-Isaac-ShootingAim-Deeprobotics-Q25-v0`

只做瞄准，不打开后座力。课程是独立的 **7** 个阶段。后座力全程为 0。每一阶段都在机身上每 0.2 秒加一次 **3–8 N** 的水平随机力，让只能在不受力时打中、一推就偏的姿态拿不到瞄准分。方位角和瞄准核由宽收到严。

| 阶段 | 名称 | 靶方位 | 复位 | 瞄准核 std | 晋级 |
|:----:|------|:------:|:----:|:----------:|------|
| 1 | `stand_no_recoil` | 0° | 不共转 | 0.80 m | 贴地 > 45% |
| 2 | `aim_front_wide` | 0° | 不共转 | 0.80 m | 瞄准 > 12% |
| 3 | `aim_front` | 0° | 不共转 | 0.45 m | 瞄准 > 18%，且命中 > 4% |
| 4 | `aim_az_1deg` | ±1° | 共转 | 0.45 m | 瞄准 > 20%，且命中 > 5% |
| 5 | `aim_az_2deg` | ±2° | 共转 | 0.35 m | 瞄准 > 24%，且命中 > 6% |
| 6 | `aim_az_full` | ±2.5° | 共转 | 0.30 m | 瞄准 > 28%，且命中 > 8% |
| 7 | `aim_tight` | ±2.5° | 共转 | 0.18 m | 瞄准 > 40%，且命中 > 15%；到此后不再晋级 |

阶段 2 起不再退回阶段 1。对准之后抗后座用 [射击](../shooting_shoot/README.md)：先跑本策略，横向脱靶稳定小于 0.25 m 后再换射击策略。

观测、动作和靶场与 Hold 相同。PPO：`init_noise_std=0.2`，`entropy_coef=0.003`。

## 训练

```bash
python scripts/reinforcement_learning/rsl_rl/train_shooting_stability.py \
  --headless --robot q25 --num_envs 4096 --project aim \
  --pretrain_from_velocity \
  --velocity_load_run 2026-07-02_03-36-39 --velocity_checkpoint model_9999.pt
```

续训不要再加 `--pretrain_from_velocity`：

```bash
python scripts/reinforcement_learning/rsl_rl/train_shooting_stability.py \
  --headless --robot q25 --project aim \
  --resume --load_run <目录> --checkpoint model_<N>.pt
```

## Play

默认阶段 **7**（±2.5°、无后座、共转）。看入门阶段可改成 `--play_curriculum_stage 2`。

```bash
python scripts/reinforcement_learning/rsl_rl/play.py \
  --task RobotLab-Isaac-ShootingAim-Deeprobotics-Q25-v0 \
  --checkpoint logs/rsl_rl/deeprobotics_q25_shooting_aim/<run>/model_<N>.pt \
  --play_curriculum_stage 7 --play_co_rotate --play_no_recoil \
  --play_straight_ahead --play_log_aim_stats
```
