# 靶正对（Shooting Hold）

Gym 任务：`RobotLab-Isaac-ShootingHold-Deeprobotics-Q25-v0`

机身正对靶（0° / reset 共转），**不必扭身**即可瞄准。课程只走 **阶段 1–13**（站稳 → 共转瞄准 → 后座力 **0→22 N**）。场景、奖励、课程表与 [shooting_stability](../shooting_stability/README.md) 共用，这里只收课程上限。

靶场几何（国标半身靶）：

- 板面 **500×1000×10 mm**，靶心距地 **1.4 m**，靶距 **100 m**
- 命中：100 m 处横向脱靶 **< 0.25 m**
- 后座：每 **80 ms** 一次，方向固定枪口 **-X**

## 训练

```bash
# 从 velocity 热启动
python scripts/reinforcement_learning/rsl_rl/train_shooting_stability.py \
  --headless --robot q25 --num_envs 4096 --project hold \
  --pretrain_from_velocity \
  --velocity_load_run <velocity_run> --velocity_checkpoint model_9999.pt

# 从零
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task=RobotLab-Isaac-ShootingHold-Deeprobotics-Q25-v0 --headless

bash scripts/reinforcement_learning/rsl_rl/train_shooting_hold.sh
```

续训：`--resume --load_run <目录> --checkpoint model_<N>.pt --project hold`（不要再加 `--pretrain_from_velocity`）。

## Play

默认 **16** 台、课程阶段 **13**（22 N）、PhysX 无限平面（与训练相同）、绿色射线 100 m、关闭 30 s timeout。不要为了躲启动失败去换成网格平地，否则足端会打颤、整机乱晃。

```bash
python scripts/reinforcement_learning/rsl_rl/play.py \
  --task RobotLab-Isaac-ShootingHold-Deeprobotics-Q25-v0 \
  --checkpoint logs/rsl_rl/deeprobotics_q25_shooting_hold/<run>/model_<N>.pt \
  --play_curriculum_stage 13 --play_straight_ahead --play_log_aim_stats
```

覆盖台数：`--num_envs 16` 或 `32`。64 台 GUI 容易在创建场景时失败。单机近看加 `--num_envs 1`。无后座演示加 `--play_no_recoil`。

健康 AimStats：`lateral_miss` 约 0.3–0.6 m，`muzzle_yaw_err` ≪ 1°。刚 reset 很好、随后 yaw 到数度、miss 到十几米，优先查地面是否仍是无限平面、是否误开了网格地形。

更完整的课程表、奖励与 twist/full 说明见 [shooting_stability README](../shooting_stability/README.md)。周报见仓库 `docs/weekly_summaries/`。
